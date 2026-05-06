"""
基于 K-Invariant Set 的 MPC 控制器 (CasADi 实现)

该控制器实现了并列求解K次优化问题的MPC,
每次求解的终端约束为让 x_{N+j} 属于 smallerRegion (j <= K)

作者: Symbolic Control Toolbox
"""

import casadi as ca
import numpy as np
import json
import logging
import os
import io
import contextlib
from datetime import datetime
from typing import Tuple, List, Optional
from pathlib import Path

# ============================================================================
# 可调参数 - 从 MATLAB 代码中提取
# ============================================================================

# 初始状态
X0_INITIAL = np.array([-1, -1 , -3])  # [x1_0, x2_0, theta_0]

# 目标点 (参考轨迹)
X_REF = np.array([2.5, 2.1 , 0.0])  # [x1_ref, x2_ref, theta_ref]

# 采样时间
T = 1.0

# 预测时域
N = 5

# 并列求解次数 (终端约束为 x_{N+j} ∈ smallerRegion, j = 1, 2, ..., K)
K = 8

# 控制约束 [lb, ub]
U_LB = np.array([0.20, -1.0])   # [v_min, omega_min]
U_UB = np.array([1.0, 1.0])     # [v_max, omega_max]

# 扰动/噪声边界 (仅用于仿真, MPC求解使用名义模型)
W_MAX = np.array([0.05, 0.05, 0.05])  # [wx_max, wy_max, wtheta_max]

# 状态约束参数 (shrunkConstraint)
# 原始约束: x1^2 - x2^2 <= 4, 4*x2^2 - x1^2 <= 16
# 缩放后: (x1/r)^2 - (x2/r)^2 <= 4, 4*(x2/r)^2 - (x1/r)^2 <= 16
SHRINK_RATIO_CONSTRAINT = 0.8

# 终端约束 (smallerRegion) - 矩形区域
# 从 biggerRegion = [[-1, -1, -pi], [1, 1, pi]] 按 shrinkRatioRegion 缩小得到
# 只影响 x1, x2 维度
SHRINK_RATIO_REGION = 0.6
# smallerRegion = [[-0.6, -0.6, -pi], [0.6, 0.6, pi]]
SMALLER_REGION_LB = np.array([-0.6, -0.6, -np.pi])
SMALLER_REGION_UB = np.array([0.6, 0.6, np.pi])


# 代价函数权重
Q = np.diag([10.0, 10.0, 0.1])    # 状态权重
R = np.diag([0.1, 0.1])         # 控制权重
Q_TERMINAL = np.diag([10.0, 10.0, 0.1])  # 终端状态权重

# 状态约束松弛变量惩罚权重 (L2惩罚: rho * s^2)
RHO_CONSTRAINT = 10000.0

# 仿真参数
SIM_NUM_STEPS = 20  # 仿真步数
SIM_USE_NOISE = True  # 是否在仿真中添加噪声
SIM_LOG_DIR = 'logs'  # 日志保存目录

# 求解器参数
# SOLVER_OPTS = {
#     'ipopt.print_level': 0,
#     'ipopt.sb': 'yes',
#     'print_time': 0,
#     'ipopt.max_iter': 1000,
#     'ipopt.tol': 1e-6
# }

# 求解器配置 (切换求解器时只需修改下面两处)
# 注意：不同求解器的选项名称完全不同，不可混用！

# --- 选项 A: sqpmethod (当前) --- 不可行时直接抛异常，判断更干净
SOLVER_NAME = 'sqpmethod'
SOLVER_OPTS = {'print_time': False}

# --- 选项 B: ipopt --- 不可行时仍会返回一个点，影响可行性判断
# SOLVER_NAME = 'ipopt'
# SOLVER_OPTS = {
#     'ipopt.print_level': 0,
#     'ipopt.sb': 'yes',
#     'print_time': 0,
#     'ipopt.max_iter': 1000,
#     'ipopt.tol': 1e-6
# }


# ============================================================================
# 热启动策略配置
# ============================================================================

# 热启动策略选择:
# - 'splice': 热启动拼接 (从上一步最优解 + K-Invariant 拼接) - 推荐用于连续仿真
# - 'reference': 参考轨迹 (每步从 K-Invariant 全新生成参考轨迹)
# - 'prev_solution': 使用每个子问题上一次的解
# - 'none': 不使用热启动 (使用默认初始值)
WARM_START_STRATEGY = 'reference'


# ============================================================================
# 状态空间离散化 (StateSpace) - 用于从CSV生成初始轨迹
# ============================================================================

class StateSpace:
    """状态空间离散化类 - 与MATLAB symctrl.StateSpace等价"""
    
    def __init__(self, bound: np.ndarray, d_x: np.ndarray):
        self.bound = np.asarray(bound)
        self.d_x = np.asarray(d_x).flatten()
        self.n_dim = self.bound.shape[0]
        self.lb = self.bound[:, 0]
        self.ub = self.bound[:, 1]
        self.n_x = np.ceil((self.ub - self.lb) / self.d_x).astype(int)
        self.p_x = np.concatenate([[1], np.cumprod(self.n_x)])
        self.n_states = int(self.p_x[-1])
    
    def coord_to_index(self, x: np.ndarray, round_mode: int = 0) -> np.ndarray:
        x = np.asarray(x).flatten()
        if round_mode == 0:
            return np.floor((x - self.lb) / self.d_x).astype(int)
        else:
            return np.ceil((x - self.lb) / self.d_x).astype(int) - 1
    
    def index_to_state(self, I: np.ndarray) -> int:
        return int(np.dot(np.asarray(I).flatten(), self.p_x[:self.n_dim]))
    
    def coord_to_state(self, x: np.ndarray, round_mode: int = 0) -> int:
        return self.index_to_state(self.coord_to_index(x, round_mode))
    
    def correct_angle(self, x: np.ndarray, angle_dim: int = -1) -> np.ndarray:
        x = np.asarray(x).copy()
        if angle_dim < 0:
            angle_dim = self.n_dim + angle_dim
        x[angle_dim] = ((x[angle_dim] + np.pi) % (2 * np.pi)) - np.pi
        return x


class KInvariantData:
    """加载K-Invariant数据并生成参考轨迹"""
    
    def __init__(self, results_dir: str = None):
        if results_dir is None:
            results_dir = Path(__file__).parent.parent / 'results'
        self.results_dir = Path(results_dir)
        
        # 状态空间参数 (与MATLAB compute_unicycle_kinv.m一致)
        bound_x = np.array([[-3.5, 3.5], [-3.5, 3.5], [-np.pi, np.pi]])
        d_x = np.array([0.1, 0.1, 0.1])
        self.state_space = StateSpace(bound_x, d_x)
        self.dt = 1.0
        
        # 加载CSV数据
        self.controllers = np.loadtxt(self.results_dir / 'controllers.csv', delimiter=',').astype(int)
        self.modes = np.loadtxt(self.results_dir / 'modes.csv', delimiter=',')
        # self.reach_set_nominal = np.genfromtxt(self.results_dir / 'reachSetNominal.csv', delimiter=',')
        self.reach_set_nominal = np.genfromtxt(self.results_dir / 'reachSetRobust.csv', delimiter=',')
    
    def generate_reference_trajectory(self, x0: np.ndarray, N: int, K: int) -> dict:
        """
        生成长度为 N+K 的参考轨迹
        
        Args:
            x0: 初始状态 [3]
            N: 预测时域
            K: 并列求解次数
            
        Returns:
            dict: {'x': [3 x (N+K+1)], 'u': [2 x (N+K)], 'success': bool}
        """
        x = np.asarray(x0).flatten().copy()
        total_steps = N + K
        
        x_traj = [x.copy()]
        u_traj = []
        
        for step in range(total_steps):
            q = self.state_space.coord_to_state(x, round_mode=0)
            mode_idx_matlab = int(self.controllers[q])
            steps_to_target = self.reach_set_nominal[q]
            
            # 检查不可达或无效控制器
            if np.isinf(steps_to_target) or mode_idx_matlab == 0:
                break
            
            mode_idx = mode_idx_matlab - 1
            u = self.modes[:, mode_idx]
            u_traj.append(u.copy())
            
            # 名义动力学
            x_next = np.array([
                x[0] + self.dt * u[0] * np.cos(x[2]),
                x[1] + self.dt * u[0] * np.sin(x[2]),
                x[2] + self.dt * u[1]
            ])
            x_next = self.state_space.correct_angle(x_next)
            x = x_next
            x_traj.append(x.copy())
        
        return {
            'x': np.array(x_traj).T,
            'u': np.array(u_traj).T if u_traj else np.zeros((2, 0)),
            'success': len(u_traj) == total_steps
        }
    
    def generate_trajectory_from_state(self, x0: np.ndarray, num_steps: int) -> dict:
        """
        从给定状态开始，生成指定步数的轨迹 (用于热启动拼接)
        
        Args:
            x0: 起始状态 [3]
            num_steps: 需要生成的步数
            
        Returns:
            dict: {'x': [3 x (num_steps+1)], 'u': [2 x num_steps], 'success': bool}
        """
        x = np.asarray(x0).flatten().copy()
        
        x_traj = [x.copy()]
        u_traj = []
        
        for step in range(num_steps):
            q = self.state_space.coord_to_state(x, round_mode=0)
            mode_idx_matlab = int(self.controllers[q])
            steps_to_target = self.reach_set_nominal[q]
            
            # 检查不可达或无效控制器
            if np.isinf(steps_to_target) or mode_idx_matlab == 0:
                break
            
            mode_idx = mode_idx_matlab - 1
            u = self.modes[:, mode_idx]
            u_traj.append(u.copy())
            
            # 名义动力学
            x_next = np.array([
                x[0] + self.dt * u[0] * np.cos(x[2]),
                x[1] + self.dt * u[0] * np.sin(x[2]),
                x[2] + self.dt * u[1]
            ])
            x_next = self.state_space.correct_angle(x_next)
            x = x_next
            x_traj.append(x.copy())
        
        return {
            'x': np.array(x_traj).T,
            'u': np.array(u_traj).T if u_traj else np.zeros((2, 0)),
            'success': len(u_traj) == num_steps
        }


# ============================================================================
# 日志工具
# ============================================================================

def setup_logger(log_dir: str = SIM_LOG_DIR, prefix: str = 'mpc_sim') -> Tuple[logging.Logger, str]:
    """
    设置日志记录器
    
    参数:
        log_dir: 日志保存目录
        prefix: 日志文件前缀
    
    返回:
        logger: 日志记录器
        log_file: 日志文件路径
    """
    # 创建日志目录
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # 生成带时间戳的日志文件名
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{prefix}_{timestamp}.log')
    
    # 配置日志记录器
    logger = logging.getLogger(f'mpc_controller_{timestamp}')
    logger.setLevel(logging.DEBUG)
    
    # 清除已有的处理器
    logger.handlers.clear()
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    return logger, log_file


def save_simulation_results(result: dict, save_path: str):
    """
    保存仿真结果到 JSON 文件
    
    参数:
        result: 仿真结果字典
        save_path: 保存路径
    """
    # 转换 numpy 数组为列表以便 JSON 序列化
    serializable_result = {
        'x_traj': result['x_traj'].tolist(),
        'u_traj': result['u_traj'].tolist(),
        'costs': result['costs'].tolist(),
        'selected_j': result['selected_j'],
        'num_steps': len(result['u_traj']),
        'final_state': result['x_traj'][-1].tolist(),
        'initial_state': result['x_traj'][0].tolist(),
        'x_ref': result['x_ref'].tolist(),  # 添加参考点
        'predicted_trajs': result.get('predicted_trajs', []),  # 每步预测轨迹
        # 添加参数信息，便于可视化代码读取
        'params': {
            'u_lb': U_LB.tolist(),
            'u_ub': U_UB.tolist(),
            'shrink_ratio_constraint': SHRINK_RATIO_CONSTRAINT,
            'smaller_region_lb': SMALLER_REGION_LB.tolist(),
            'smaller_region_ub': SMALLER_REGION_UB.tolist(),
            'bigger_region_lb': [-1.0, -1.0, -np.pi],
            'bigger_region_ub': [1.0, 1.0, np.pi]
        }
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_result, f, indent=2, ensure_ascii=False)


def load_simulation_results(load_path: str) -> dict:
    """
    从 JSON 文件加载仿真结果
    
    参数:
        load_path: 加载路径
    
    返回:
        仿真结果字典 (numpy 数组格式)
    """
    with open(load_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return {
        'x_traj': np.array(data['x_traj']),
        'u_traj': np.array(data['u_traj']),
        'costs': np.array(data['costs']),
        'selected_j': data['selected_j'],
        'num_steps': data['num_steps'],
        'final_state': np.array(data['final_state']),
        'initial_state': np.array(data['initial_state'])
    }


# ============================================================================
# 模型定义
# ============================================================================

def unicycle_dynamics(x: ca.SX, u: ca.SX, dt: float) -> ca.SX:
    """
    独轮车标称动力学模型 (离散时间)
    
    x = [x1, x2, theta]^T  - 位置和朝向
    u = [v, omega]^T       - 线速度和角速度
    
    x_next = [x1 + dt * v * cos(theta),
              x2 + dt * v * sin(theta),
              theta + dt * omega]
    """
    x_next = ca.vertcat(
        x[0] + dt * u[0] * ca.cos(x[2]),
        x[1] + dt * u[0] * ca.sin(x[2]),
        x[2] + dt * u[1]
    )
    return x_next


def shrunk_state_constraint(x: ca.SX, shrink_ratio: float) -> ca.SX:
    """
    缩放后的状态约束 (shrunkConstraint)
    
    原始约束:
        x1^2 - x2^2 <= 4
        4*x2^2 - x1^2 <= 16
    
    缩放后 (坐标除以 shrink_ratio):
        (x1/r)^2 - (x2/r)^2 <= 4
        4*(x2/r)^2 - (x1/r)^2 <= 16
    
    返回约束违反量 (应 <= 0)
    """
    r = shrink_ratio
    x1_scaled = x[0] / r
    x2_scaled = x[1] / r
    
    g1 = x1_scaled**2 - x2_scaled**2 - 4  # <= 0
    g2 = 4 * x2_scaled**2 - x1_scaled**2 - 16  # <= 0
    
    return ca.vertcat(g1, g2)


def angle_wrap(theta: ca.SX) -> ca.SX:
    """
    将角度包装到 [-pi, pi] 范围
    """
    return ca.fmod(theta + ca.pi, 2 * ca.pi) - ca.pi


# ============================================================================
# MPC 控制器类
# ============================================================================

class ParallelMPCController:
    """
    并列求解 K 次的 MPC 控制器
    
    对于每个时刻, 并列求解 K 个优化问题:
    - 第 j 个问题 (j = 1, ..., K): 终端约束为 x_{N+j} ∈ smallerRegion
    """
    
    def __init__(self,
                 dt: float = T,
                 horizon: int = N,
                 num_parallel: int = K,
                 u_lb: np.ndarray = U_LB,
                 u_ub: np.ndarray = U_UB,
                 smaller_region_lb: np.ndarray = SMALLER_REGION_LB,
                 smaller_region_ub: np.ndarray = SMALLER_REGION_UB,
                 w_max: np.ndarray = W_MAX,
                 shrink_ratio_constraint: float = SHRINK_RATIO_CONSTRAINT,
                 Q: np.ndarray = Q,
                 R: np.ndarray = R,
                 Q_terminal: np.ndarray = Q_TERMINAL,
                 x_ref: np.ndarray = X_REF,
                 rho_constraint: float = RHO_CONSTRAINT,
                 solver_name: str = SOLVER_NAME,
                 solver_opts: dict = SOLVER_OPTS,
                 warm_start_strategy: str = WARM_START_STRATEGY):
        """
        初始化 MPC 控制器
            
        参数:
            dt: 采样时间
            horizon: 预测时域 N
            num_parallel: 并列求解次数 K
            u_lb, u_ub: 控制约束
            x_lb, x_ub: 状态边界
            smaller_region_lb, smaller_region_ub: 终端约束区域
            shrink_ratio_constraint: 状态约束缩放比例
            Q, R, Q_terminal: 代价函数权重
            solver_opts: 求解器选项
            warm_start_strategy: 热启动策略 ('splice' | 'reference' | 'prev_solution' | 'none')
        """
        self.dt = dt
        self.horizon = horizon
        self.num_parallel = num_parallel
        self.u_lb = u_lb
        self.u_ub = u_ub
        self.smaller_region_lb = smaller_region_lb
        self.smaller_region_ub = smaller_region_ub
        self.w_max = w_max
        self.shrink_ratio_constraint = shrink_ratio_constraint
        self.Q = Q
        self.R = R
        self.Q_terminal = Q_terminal
        self.x_ref = x_ref
        self.rho_constraint = rho_constraint
        self.solver_name = solver_name
        self.solver_opts = solver_opts
        self.warm_start_strategy = warm_start_strategy
        
        self.nx = 3  # 状态维度
        self.nu = 2  # 控制维度
        
        # K-Invariant 数据 (用于生成参考轨迹和热启动拼接)
        self.kinv_data = None
        try:
            self.kinv_data = KInvariantData()
            print("K-Invariant 数据加载成功")
        except Exception as e:
            print(f"K-Invariant 数据加载失败：{e}, 将禁用相关功能")
            self.kinv_data = None
        
        # 当前参考轨迹 (每次 solve 时更新，仅当 strategy='reference' 时使用)
        self.ref_trajectory = None
        
        # 构建 K 个 Opti 对象 (支持热启动)
        self.optis = []  # list of (opti, X, U, x0_param, x_ref_param)
        for j in range(1, num_parallel + 1):
            self.optis.append(self._build_opti(horizon + j))
        
        # 热启动缓存：每个子问题保存上一步的 X/U 解 (用于 strategy='prev_solution')
        self.prev_solutions = [None] * num_parallel
        
        # 保存上一步的最优结果 (用于 strategy='splice')
        self.last_best_result = None
    
    def _build_opti(self, total_horizon: int) -> tuple:
        """构建单个 MPC 的 Opti 对象 (支持热启动，不封装为 Function)"""
        opti = ca.Opti()
        X = opti.variable(self.nx, total_horizon + 1)
        U = opti.variable(self.nu, total_horizon)
        x0_param = opti.parameter(self.nx)
        x_ref_param = opti.parameter(self.nx)
        
        # 状态约束松弛变量: 每个时间步2个约束，共 (total_horizon-1) 个时间步
        # S[0, k] 对应 g1, S[1, k] 对应 g2
        n_slack_steps = total_horizon - 1
        S = opti.variable(2, n_slack_steps) if n_slack_steps > 0 else None
        
        # 目标函数 - 只计算前 N 步
        cost = 0
        for k in range(self.horizon):
            state_error = X[:, k] - x_ref_param
            cost += ca.mtimes([state_error.T, self.Q, state_error])
            cost += ca.mtimes([U[:, k].T, self.R, U[:, k]])
        terminal_error = X[:, self.horizon] - x_ref_param
        cost += ca.mtimes([terminal_error.T, self.Q_terminal, terminal_error])
        
        # 添加松弛变量的 L2 惩罚
        if S is not None:
            for k in range(n_slack_steps):
                cost += self.rho_constraint * (S[0, k]**2 + S[1, k]**2)
        
        opti.minimize(cost)
        
        # 约束
        opti.subject_to(X[:, 0] == x0_param)
        for k in range(total_horizon):
            x_next = unicycle_dynamics(X[:, k], U[:, k], self.dt)
            opti.subject_to(X[:, k + 1] == x_next)
        for k in range(total_horizon):
            opti.subject_to(opti.bounded(self.u_lb[0], U[0, k], self.u_ub[0]))
            opti.subject_to(opti.bounded(self.u_lb[1], U[1, k], self.u_ub[1]))
        
        # 状态约束 (软约束): g(x) <= s, s >= 0
        for k in range(1, total_horizon):
            g = shrunk_state_constraint(X[:, k], self.shrink_ratio_constraint)
            slack_idx = k - 1  # 松弛变量索引
            opti.subject_to(g[0] <= S[0, slack_idx])  # g1 <= s1
            opti.subject_to(g[1] <= S[1, slack_idx])  # g2 <= s2
            opti.subject_to(S[0, slack_idx] >= 0)     # s1 >= 0
            opti.subject_to(S[1, slack_idx] >= 0)     # s2 >= 0
        
        # 终端约束 (硬约束)
        opti.subject_to(opti.bounded(
            self.smaller_region_lb[0], X[0, total_horizon], self.smaller_region_ub[0]))
        opti.subject_to(opti.bounded(
            self.smaller_region_lb[1], X[1, total_horizon], self.smaller_region_ub[1]))
        
        return opti, X, U, x0_param, x_ref_param, S
    
    def generate_warm_start_trajectory(self, prev_X_opt: np.ndarray, prev_U_opt: np.ndarray, 
                                        j: int) -> dict:
        """
        从上一步的优化结果生成热启动初始轨迹
        
        逻辑:
        1. 从 t-1 时刻的 X_opt 中提取第 1 到 N 项 (共 N 个状态)
        2. 根据第 N 项的位置，使用 K-Invariant 生成后续 p = j+1 步轨迹
        3. 拼接两部分形成完整的初始值
        
        Args:
            prev_X_opt: 上一步的最优状态轨迹 [3 x (total_horizon+1)]
            prev_U_opt: 上一步的最优控制轨迹 [2 x total_horizon]
            j: 子问题索引 (0-based), 对应终端约束 x_{N+j+1}
            
        Returns:
            dict: {'X_init': [3 x (N+j+2)], 'U_init': [2 x (N+j+1)], 'success': bool}
                  X_init 的长度为 N+j+2 (N+j+1 个控制 + 1 个初始状态)
        """
        if self.kinv_data is None:
            return {'X_init': None, 'U_init': None, 'success': False}
        
        N = self.horizon
        p = j + 1  # 需要从 K-Invariant 生成的步数
        total_horizon = N + p  # 子问题 j 的总时域
        
        # 检查 prev_X_opt 是否有足够的状态 (至少需要 N+1 个状态: x_0 到 x_N)
        if prev_X_opt.shape[1] < N + 1:
            return {'X_init': None, 'U_init': None, 'success': False}
        
        # 步骤1: 从上一步结果提取第 1 到 N 项 (共 N 个状态, 但这里我们需要 N+1 个点作为前 N 步)
        # prev_X_opt[:, 1:N+1] 是 t 时刻的前 N 个状态 (x_1 到 x_N)
        # 但实际上我们需要从 x_1 开始的轨迹, 作为新的 x_0 到 x_{N-1}
        # 所以要提取 prev_X_opt[:, 1:N+1] 作为新的 x_0 到 x_{N-1}
        X_from_prev = prev_X_opt[:, 1:N+1]  # [3 x N]
        U_from_prev = prev_U_opt[:, 1:N] if prev_U_opt.shape[1] >= N else prev_U_opt[:, 1:]  # [2 x (N-1)]
        
        # 步骤2: 从 x_N 的位置生成后续 p+1 步的轨迹 (p 个控制 + 1 个连接状态)
        # x_N 是 prev_X_opt[:, N]的位置, 也是 X_from_prev 的最后一个状态
        x_N = X_from_prev[:, -1]  # 新轨迹的 x_{N-1} 位置
        
        # 从 x_N 生成 p+1 步 (包含最后一个控制和终端状态)
        kinv_traj = self.kinv_data.generate_trajectory_from_state(x_N, p + 1)
        
        if not kinv_traj['success']:
            # K-Invariant 生成失败，回退到原来的方法
            return {'X_init': None, 'U_init': None, 'success': False}
        
        X_from_kinv = kinv_traj['x']  # [3 x (p+2)], 包含 x_N 和后续 p+1 个状态
        U_from_kinv = kinv_traj['u']  # [2 x (p+1)]
        
        # 步骤3: 拼接两部分
        # X_init: [x_1, x_2, ..., x_N, x_{N+1}(from kinv), ..., x_{N+p+1}(from kinv)]
        # 注意: X_from_kinv[:, 0] == x_N == X_from_prev[:, -1], 所以拼接时去掉重复
        X_init = np.hstack([X_from_prev, X_from_kinv[:, 1:]])  # [3 x (N + p + 1)]
        
        # U_init: 前 N-1 个来自 prev, 第 N 个和后续 p 个来自 kinv
        # 总共需要 N + p 个控制
        # U_from_prev 有 N-1 个, U_from_kinv 有 p+1 个
        U_init = np.hstack([U_from_prev, U_from_kinv])  # [2 x (N-1 + p+1)] = [2 x (N+p)]
        
        # 验证尺寸
        expected_x_len = total_horizon + 1  # N + p + 1
        expected_u_len = total_horizon      # N + p
        
        if X_init.shape[1] != expected_x_len or U_init.shape[1] != expected_u_len:
            return {'X_init': None, 'U_init': None, 'success': False}
        
        return {
            'X_init': X_init,
            'U_init': U_init,
            'success': True
        }
    
    def _solve_one(self, j: int, x0: np.ndarray, x_ref: np.ndarray) -> dict:
        """求解第 j 个子问题，支持多种热启动策略和 sqp→ipopt 双阶段回退"""
        opti, X_var, U_var, x0_param, x_ref_param, S_var = self.optis[j]
        total_horizon = self.horizon + j + 1  # N + (j+1)
        n_slack_steps = total_horizon - 1
        
        # 注入参数
        opti.set_value(x0_param, x0)
        opti.set_value(x_ref_param, x_ref)
        
        # 根据配置的策略设置初始猜测
        init_set = False
        
        if self.warm_start_strategy == 'splice':
            # 策略 1: 热启动拼接 (从上一步最优解 + K-Invariant 拼接)
            if self.last_best_result is not None:
                warm_start = self.generate_warm_start_trajectory(
                    self.last_best_result['X_opt'], 
                    self.last_best_result['U_opt'], 
                    j
                )
                if warm_start['success']:
                    opti.set_initial(X_var, warm_start['X_init'])
                    opti.set_initial(U_var, warm_start['U_init'])
                    init_set = True
        
        elif self.warm_start_strategy == 'reference':
            # 策略 2: 参考轨迹 (K-Invariant 全新生成)
            if self.ref_trajectory is not None and self.ref_trajectory['success']:
                ref_x = self.ref_trajectory['x']  # [3 x (N+K+1)]
                ref_u = self.ref_trajectory['u']  # [2 x (N+K)]
                n_x_needed = total_horizon + 1
                n_u_needed = total_horizon
                if ref_x.shape[1] >= n_x_needed and ref_u.shape[1] >= n_u_needed:
                    opti.set_initial(X_var, ref_x[:, :n_x_needed])
                    opti.set_initial(U_var, ref_u[:, :n_u_needed])
                    init_set = True
        
        elif self.warm_start_strategy == 'prev_solution':
            # 策略 3: 使用每个子问题上一次的解
            if self.prev_solutions[j] is not None:
                opti.set_initial(X_var, self.prev_solutions[j]['X'])
                opti.set_initial(U_var, self.prev_solutions[j]['U'])
                init_set = True
        
        # strategy='none' 时不使用任何热启动，让 CasADI 使用默认初始值
        
        def _extract(sol):
            X_opt = np.array(sol.value(X_var))
            U_opt = np.array(sol.value(U_var))
            # 提取松弛变量值
            S_opt = np.array(sol.value(S_var)) if S_var is not None else None
            max_slack = np.max(S_opt) if S_opt is not None else 0.0
            u0 = np.clip(U_opt[:, 0], self.u_lb, self.u_ub)
            U_opt[0, :] = np.clip(U_opt[0, :], self.u_lb[0], self.u_ub[0])
            U_opt[1, :] = np.clip(U_opt[1, :], self.u_lb[1], self.u_ub[1])
            cost_val = 0
            for k in range(self.horizon):
                e = X_opt[:, k] - x_ref
                cost_val += float(e @ self.Q @ e)
                cost_val += float(U_opt[:, k] @ self.R @ U_opt[:, k])
            et = X_opt[:, self.horizon] - x_ref
            cost_val += float(et @ self.Q_terminal @ et)
            return X_opt, U_opt, u0, cost_val, max_slack
        
        # 阶段一：sqpmethod
        opti.solver('sqpmethod', {'print_time': False})
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                sol = opti.solve()
            X_opt, U_opt, u0, cost_val, max_slack = _extract(sol)
            self.prev_solutions[j] = {'X': X_opt, 'U': U_opt}
            return {'j': j+1, 'feasible': True, 'solver_used': 'sqpmethod',
                    'u_opt': u0, 'X_opt': X_opt, 'U_opt': U_opt, 'cost': cost_val,
                    'max_slack': max_slack}
        except Exception:
            pass
        
        # 阶段二：ipopt 热启动回退
        opti.solver('ipopt', {'ipopt.print_level': 0, 'ipopt.sb': 'yes',
                              'print_time': 0, 'ipopt.max_iter': 2000,
                              'ipopt.tol': 1e-6})
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                sol = opti.solve()
            X_opt, U_opt, u0, cost_val, max_slack = _extract(sol)
            self.prev_solutions[j] = {'X': X_opt, 'U': U_opt}
            return {'j': j+1, 'feasible': True, 'solver_used': 'ipopt(fallback)',
                    'u_opt': u0, 'X_opt': X_opt, 'U_opt': U_opt, 'cost': cost_val,
                    'max_slack': max_slack}
        except Exception as e:
            return {'j': j+1, 'feasible': False, 'solver_used': 'both_failed', 'error': str(e)}

    def solve(self, x0: np.ndarray, x_ref: Optional[np.ndarray] = None) -> dict:
        """
        并列求解 K 个 MPC 问题 (sqpmethod 优先，失败后 ipopt 热启动回退)
        
        热启动策略:
        - 'splice': 从上一步最优解拼接 K-Invariant 轨迹
        - 'reference': 每步从 K-Invariant 生成完整参考轨迹
        - 'prev_solution': 使用每个子问题上一次的解
        - 'none': 不使用热启动
        """
        if x_ref is None:
            x_ref = self.x_ref
        
        # 生成参考轨迹 (仅当 strategy='reference' 时)
        if self.warm_start_strategy == 'reference' and self.kinv_data is not None:
            self.ref_trajectory = self.kinv_data.generate_reference_trajectory(
                x0, self.horizon, self.num_parallel)
        else:
            self.ref_trajectory = None
        
        results = [self._solve_one(j, x0, x_ref) for j in range(self.num_parallel)]
        
        # 选择最优解: 从所有可行解中选择代价最小的
        feasible_results = [r for r in results if r['feasible']]
        
        if not feasible_results:
            return {
                'u_opt': None,
                'results': results,
                'best_idx': None,
                'feasible': False
            }
        
        # 找到代价最小的
        best_result = min(feasible_results, key=lambda r: r['cost'])
        best_idx = results.index(best_result)
        
        # 保存最优结果用于下一步热启动
        self.last_best_result = {
            'X_opt': best_result['X_opt'],
            'U_opt': best_result['U_opt'],
            'j': best_idx
        }
        
        return {
            'u_opt': best_result['u_opt'],
            'results': results,
            'best_idx': best_idx,
            'feasible': True,
            'best_cost': best_result['cost']
        }
    
    def simulate(self, x0: np.ndarray, num_steps: int = SIM_NUM_STEPS, 
                 use_noise: bool = SIM_USE_NOISE, 
                 save_log: bool = True,
                 log_dir: str = SIM_LOG_DIR) -> dict:
        """
        闭环仿真
        
        参数:
            x0: 初始状态
            num_steps: 仿真步数 (默认使用 SIM_NUM_STEPS)
            use_noise: 是否在仿真中添加噪声 (默认使用 SIM_USE_NOISE)
            save_log: 是否保存日志文件
            log_dir: 日志保存目录
        
        返回:
            仿真结果字典
        """
        # 设置日志
        logger = None
        log_file = None
        result_file = None
        
        if save_log:
            logger, log_file = setup_logger(log_dir)
            result_file = log_file.replace('.log', '_result.json')
            logger.info("=" * 60)
            logger.info("并列 MPC 控制器 - 闭环仿真")
            logger.info("=" * 60)
            logger.debug(f"参数配置:")
            logger.debug(f"  采样时间 T = {self.dt}")
            logger.debug(f"  预测时域 N = {self.horizon}")
            logger.debug(f"  并列求解次数 K = {self.num_parallel}")
            logger.debug(f"  控制约束: v ∈ [{self.u_lb[0]}, {self.u_ub[0]}], ω ∈ [{self.u_lb[1]}, {self.u_ub[1]}]")
            logger.debug(f"  状态约束缩放比例: {self.shrink_ratio_constraint}")
            logger.debug(f"  终端区域: x1 ∈ [{self.smaller_region_lb[0]}, {self.smaller_region_ub[0]}], "
                        f"x2 ∈ [{self.smaller_region_lb[1]}, {self.smaller_region_ub[1]}]")
            logger.debug(f"  仿真步数: {num_steps}")
            logger.debug(f"  使用噪声: {use_noise}")
            logger.debug(f"  噪声边界: {self.w_max}")
            logger.info(f"\n初始状态: x0 = [{x0[0]:.4f}, {x0[1]:.4f}, {x0[2]:.4f}]")
            logger.info(f"目标状态: x_ref = [{self.x_ref[0]:.4f}, {self.x_ref[1]:.4f}, {self.x_ref[2]:.4f}]")
            logger.info(f"\n开始闭环仿真...")
            logger.info("-" * 60)
        else:
            print(f"初始状态: x0 = {x0}")
            print(f"仿真步数: {num_steps}")
        
        x_traj = [x0.copy()]
        u_traj = []
        costs = []
        selected_j = []
        disturbances = []  # 记录每步的扰动
        predicted_trajs = []  # 记录每步最优预测轨迹 X_opt
        
        x = x0.copy()
        
        for step in range(num_steps):
            result = self.solve(x)
            
            if not result['feasible']:
                # 所有 K 个问题都 infeasible
                msg = (f"Step {step}: 所有 {self.num_parallel} 个并列问题均无可行解! "
                       f"\n  当前状态 x = [{x[0]:.4f}, {x[1]:.4f}, {x[2]:.4f}]")
                if logger:
                    logger.error(msg)
                else:
                    print(msg)
                break
            
            u = result['u_opt']
            u_traj.append(u)
            costs.append(result['best_cost'])
            selected_j.append(result['best_idx'] + 1)
            
            # 保存最优预测轨迹 (X_opt 来自最优问题)
            best_result = result['results'][result['best_idx']]
            solver_used = best_result.get('solver_used', '?')
            max_slack = best_result.get('max_slack', 0.0)
            predicted_trajs.append(best_result['X_opt'].T.tolist())  # shape: (total_horizon+1, nx)
            
            # 状态更新 (使用实际模型, 带扰动)
            if use_noise:
                # 随机扰动 w ∈ [-w_max, w_max]
                w = np.random.uniform(-self.w_max, self.w_max)
            else:
                w = np.zeros(3)
            disturbances.append(w.copy())
            
            x_next = np.array([
                x[0] + self.dt * u[0] * np.cos(x[2]) + self.dt * w[0],
                x[1] + self.dt * u[0] * np.sin(x[2]) + self.dt * w[1],
                x[2] + self.dt * u[1] + self.dt * w[2]
            ])
            # 注意: 角度不在仿真中包装，只在画图和K-Invariant索引查找时变换
            
            x = x_next
            x_traj.append(x.copy())
            
            msg = (f"Step {step:3d}: u = [{u[0]:7.4f}, {u[1]:7.4f}], "
                   f"x = [{x[0]:7.4f}, {x[1]:7.4f}, {x[2]:7.4f}], "
                   f"j = {selected_j[-1]}, cost = {costs[-1]:8.3f}, slack = {max_slack:.2e}, solver = {solver_used}")
            if logger:
                logger.info(msg)
            else:
                print(msg)
        
        sim_result = {
            'x_traj': np.array(x_traj),
            'u_traj': np.array(u_traj),
            'costs': np.array(costs),
            'selected_j': selected_j,
            'disturbances': np.array(disturbances) if disturbances else np.array([]),
            'predicted_trajs': predicted_trajs,  # 每步的预测轨迹
            'x0': x0,
            'x_ref': self.x_ref,
            'use_noise': use_noise,
            'num_steps': len(u_traj)
        }
        
        # 保存结果和日志
        if save_log and logger:
            logger.info("-" * 60)
            logger.info(f"\n仿真完成!")
            logger.info(f"实际步数: {len(u_traj)}")
            logger.info(f"最终状态: [{x_traj[-1][0]:.4f}, {x_traj[-1][1]:.4f}, {x_traj[-1][2]:.4f}]")
            
            # 检查是否进入终端区域
            in_terminal = (np.all(x_traj[-1][:2] >= self.smaller_region_lb[:2]) and 
                          np.all(x_traj[-1][:2] <= self.smaller_region_ub[:2]))
            logger.info(f"是否进入终端区域: {in_terminal}")
            
            # 保存结果到文件
            save_simulation_results(sim_result, result_file)
            logger.info(f"\n结果已保存到: {result_file}")
            logger.info(f"日志已保存到: {log_file}")
            
            sim_result['log_file'] = log_file
            sim_result['result_file'] = result_file
        
        return sim_result


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("并列 MPC 控制器 (K-Invariant Set)")
    print("=" * 60)
    
    # 打印参数
    print("\n参数配置:")
    print(f"  采样时间 T = {T}")
    print(f"  预测时域 N = {N}")
    print(f"  并列求解次数 K = {K}")
    print(f"  控制约束: v ∈ [{U_LB[0]}, {U_UB[0]}], ω ∈ [{U_LB[1]}, {U_UB[1]}]")
    print(f"  状态约束缩放比例: {SHRINK_RATIO_CONSTRAINT}")
    print(f"  终端区域: x1 ∈ [{SMALLER_REGION_LB[0]}, {SMALLER_REGION_UB[0]}], "
          f"x2 ∈ [{SMALLER_REGION_LB[1]}, {SMALLER_REGION_UB[1]}]")
    print(f"  仿真步数: {SIM_NUM_STEPS}")
    print(f"  使用噪声: {SIM_USE_NOISE}")
    
    # 创建控制器
    print("\n创建 MPC 控制器...")
    controller = ParallelMPCController(warm_start_strategy=WARM_START_STRATEGY)
    print(f"  已创建 {K} 个并列求解器")
    print(f"  热启动策略：{WARM_START_STRATEGY}")
    
    # 使用配置的初始状态
    x0 = X0_INITIAL.copy()
    
    # 运行闭环仿真
    print("\n" + "=" * 60)
    print("开始闭环仿真")
    print("=" * 60)
    
    sim_result = controller.simulate(
        x0, 
        num_steps=SIM_NUM_STEPS, 
        use_noise=SIM_USE_NOISE,
        save_log=True,
        log_dir=SIM_LOG_DIR
    )
    
    print("\n" + "=" * 60)
    print("仿真完成!")
    print(f"总步数: {sim_result['num_steps']}")
    print(f"最终状态: {sim_result['x_traj'][-1]}")
    
    # 检查是否进入终端区域
    in_terminal = (np.all(sim_result['x_traj'][-1][:2] >= SMALLER_REGION_LB[:2]) and 
                  np.all(sim_result['x_traj'][-1][:2] <= SMALLER_REGION_UB[:2]))
    print(f"是否进入终端区域: {in_terminal}")
    
    if 'log_file' in sim_result:
        print(f"\n日志文件: {sim_result['log_file']}")
        print(f"结果文件: {sim_result['result_file']}")