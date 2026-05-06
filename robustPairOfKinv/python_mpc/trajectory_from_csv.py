"""
从CSV文件读取K-Invariant数据并生成轨迹

该模块实现了与MATLAB StateSpace.m 等价的状态空间离散化功能，
并使用controllers.csv、modes.csv和reachSetNominal.csv生成轨迹。

MATLAB到Python的索引转换说明:
- MATLAB状态索引从1开始, Python从0开始
- controllers.csv中的值: 0表示无效, >0表示mode索引(1-based)
- 在Python中, mode索引需要-1转为0-based
"""

import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt


class StateSpace:
    """
    状态空间离散化类 - Python版本
    
    与MATLAB的symctrl.StateSpace类功能等价
    注意: Python使用0-based索引, MATLAB使用1-based索引
    """
    
    def __init__(self, bound: np.ndarray, d_x: np.ndarray):
        """
        初始化状态空间
        
        Args:
            bound: 状态空间边界 [n_dim x 2], 每行为 [lb, ub]
            d_x: 各维度离散化步长 [n_dim]
        """
        self.bound = np.asarray(bound)
        self.d_x = np.asarray(d_x).flatten()
        self.n_dim = self.bound.shape[0]
        self.lb = self.bound[:, 0]
        self.ub = self.bound[:, 1]
        
        # 计算每个维度的离散点数 (向上取整)
        self.n_x = np.ceil((self.ub - self.lb) / self.d_x).astype(int)
        
        # 计算状态索引的累积乘积向量 (用于多维索引转换)
        # p_x[k] = product(n_x[0:k])
        self.p_x = np.concatenate([[1], np.cumprod(self.n_x)])
        
        # 总状态数
        self.n_states = int(self.p_x[-1])
    
    def coord_to_index(self, x: np.ndarray, round_mode: int = 0) -> np.ndarray:
        """
        连续坐标转换为多维索引 (0-based)
        
        Args:
            x: 连续坐标 [n_dim]
            round_mode: 取整模式: 0=floor, 1=ceil
            
        Returns:
            多维索引 [n_dim], 0-based
        """
        x = np.asarray(x).flatten()
        if round_mode == 0:
            I = np.floor((x - self.lb) / self.d_x).astype(int)
        else:
            I = np.ceil((x - self.lb) / self.d_x).astype(int) - 1
        return I
    
    def index_to_coord(self, I: np.ndarray) -> np.ndarray:
        """
        多维索引转换为连续坐标 (单元中心)
        
        Args:
            I: 多维索引 [n_dim], 0-based
            
        Returns:
            连续坐标 (单元中心)
        """
        I = np.asarray(I).flatten()
        # 0-based索引: 第I个格子的中心 = lb + (I + 0.5) * d_x
        x = self.lb + (I + 0.5) * self.d_x
        return x
    
    def index_to_state(self, I: np.ndarray) -> int:
        """
        多维索引转换为离散状态索引 (0-based)
        
        Args:
            I: 多维索引 [n_dim], 0-based
            
        Returns:
            离散状态索引, 0-based
        """
        I = np.asarray(I).flatten()
        q = int(np.dot(I, self.p_x[:self.n_dim]))
        return q
    
    def state_to_index(self, q: int) -> np.ndarray:
        """
        离散状态索引转换为多维索引 (0-based)
        
        Args:
            q: 离散状态索引, 0-based
            
        Returns:
            多维索引 [n_dim], 0-based
        """
        I = np.zeros(self.n_dim, dtype=int)
        for k in range(self.n_dim):
            I[k] = (q % self.p_x[k+1]) // self.p_x[k]
        return I
    
    def coord_to_state(self, x: np.ndarray, round_mode: int = 0) -> int:
        """
        连续坐标转换为离散状态索引 (0-based)
        
        Args:
            x: 连续坐标
            round_mode: 取整模式: 0=floor, 1=ceil
            
        Returns:
            离散状态索引, 0-based
        """
        I = self.coord_to_index(x, round_mode)
        return self.index_to_state(I)
    
    def state_to_coord(self, q: int) -> np.ndarray:
        """
        离散状态索引转换为连续坐标 (单元中心)
        
        Args:
            q: 离散状态索引, 0-based
            
        Returns:
            连续坐标 (单元中心)
        """
        I = self.state_to_index(q)
        return self.index_to_coord(I)
    
    def is_in_bound(self, x: np.ndarray) -> bool:
        """
        检查坐标是否在状态空间边界内
        
        Args:
            x: 连续坐标 [n_dim]
            
        Returns:
            是否在边界内
        """
        x = np.asarray(x).flatten()
        return np.all(x >= self.lb) and np.all(x <= self.ub)
    
    def correct_angle(self, x: np.ndarray, angle_dim: int = -1) -> np.ndarray:
        """
        角度校正 - 将角度维度限制在 [-pi, pi] 范围内
        
        Args:
            x: 状态向量
            angle_dim: 角度维度索引 (默认为最后一个维度)
            
        Returns:
            校正后的状态向量
        """
        x = np.asarray(x).copy()
        if angle_dim < 0:
            angle_dim = self.n_dim + angle_dim
        
        # 将角度归一化到 [-pi, pi]
        x[angle_dim] = ((x[angle_dim] + np.pi) % (2 * np.pi)) - np.pi
        return x


def unicycle_dynamics(x: np.ndarray, u: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    独轮车标称动力学模型 (离散时间)
    
    x = [x1, x2, theta]^T  - 位置和朝向
    u = [v, omega]^T       - 线速度和角速度
    
    x_next = [x1 + dt * v * cos(theta),
              x2 + dt * v * sin(theta),
              theta + dt * omega]
    
    Args:
        x: 当前状态 [3]
        u: 控制输入 [2]
        dt: 采样时间
        
    Returns:
        下一状态 [3]
    """
    x = np.asarray(x).flatten()
    u = np.asarray(u).flatten()
    
    x_next = np.array([
        x[0] + dt * u[0] * np.cos(x[2]),
        x[1] + dt * u[0] * np.sin(x[2]),
        x[2] + dt * u[1]
    ])
    return x_next


class KInvariantTrajectory:
    """
    使用K-Invariant数据生成轨迹
    """
    
    def __init__(self, results_dir: str):
        """
        加载CSV数据
        
        Args:
            results_dir: 包含CSV文件的目录路径
        """
        self.results_dir = Path(results_dir)
        
        # 加载数据
        self._load_data()
        
        # 创建状态空间 (与MATLAB compute_unicycle_kinv.m一致)
        bound_x = np.array([
            [-3.5, 3.5],   # x1 范围
            [-3.5, 3.5],   # x2 范围
            [-np.pi, np.pi]  # theta 范围
        ])
        d_x = np.array([0.1, 0.1, 0.1])
        
        self.state_space = StateSpace(bound_x, d_x)
        self.dt = 1.0  # 采样时间
        
        print(f"状态空间信息:")
        print(f"  - 维度: {self.state_space.n_dim}")
        print(f"  - 每维离散点数: {self.state_space.n_x}")
        print(f"  - 总状态数: {self.state_space.n_states}")
        print(f"  - 控制模式数: {self.modes.shape[1]}")
    
    def _load_data(self):
        """加载CSV文件"""
        # 加载controllers (每行一个值)
        ctrl_path = self.results_dir / 'controllers.csv'
        self.controllers = np.loadtxt(ctrl_path, delimiter=',').astype(int)
        print(f"加载 controllers.csv: {len(self.controllers)} 个状态")
        
        # 加载modes (2行 x n_modes列)
        modes_path = self.results_dir / 'modes.csv'
        self.modes = np.loadtxt(modes_path, delimiter=',')
        print(f"加载 modes.csv: {self.modes.shape[0]} x {self.modes.shape[1]}")
        
        # 加载reachSetNominal (每行一个值, 可能含有Inf)
        reach_path = self.results_dir / 'reachSetNominal.csv'
        # 使用genfromtxt处理Inf值
        self.reach_set_nominal = np.genfromtxt(reach_path, delimiter=',')
        print(f"加载 reachSetNominal.csv: {len(self.reach_set_nominal)} 个状态")
    
    def get_control(self, x: np.ndarray) -> Tuple[Optional[np.ndarray], int, int]:
        """
        获取给定状态的控制输入
        
        Args:
            x: 连续状态
            
        Returns:
            (控制输入, 状态索引, mode索引)
            如果状态不可达，返回 (None, q, -1)
        """
        # 转换为离散状态索引 (0-based)
        q = self.state_space.coord_to_state(x, round_mode=0)
        
        # 获取controller值 (MATLAB 1-based索引)
        # controllers[q] 在MATLAB中是1-based, 0表示无效
        mode_idx_matlab = int(self.controllers[q])
        
        if mode_idx_matlab == 0:
            return None, q, -1
        
        # 转换为Python 0-based索引
        mode_idx = mode_idx_matlab - 1
        
        # 获取控制输入
        u = self.modes[:, mode_idx]
        return u, q, mode_idx
    
    def get_steps_to_target(self, x: np.ndarray) -> Tuple[float, int]:
        """
        获取从给定状态到目标的步数
        
        Args:
            x: 连续状态
            
        Returns:
            (步数, 状态索引)
        """
        q = self.state_space.coord_to_state(x, round_mode=0)
        steps = self.reach_set_nominal[q]
        return steps, q
    
    def simulate_trajectory(self, x0: np.ndarray, max_steps: int = 100,
                           repeat_final: bool = True) -> dict:
        """
        从初始状态生成轨迹
        
        Args:
            x0: 初始状态 [3]
            max_steps: 最大仿真步数
            repeat_final: 是否在最后一步根据reachSetNominal重复
            
        Returns:
            轨迹字典: {'x': 状态轨迹, 'u': 控制轨迹, 'q': 状态索引轨迹, 'steps': 实际步数}
        """
        x = np.asarray(x0).flatten().copy()
        
        # 检查初始状态有效性
        u0, q0, mode0 = self.get_control(x)
        steps0, _ = self.get_steps_to_target(x)
        
        if u0 is None:
            print(f"警告: 初始状态 {x} (索引 {q0}) 不在可达集内!")
            return {'x': x.reshape(-1, 1), 'u': np.array([]), 
                    'q': [q0], 'steps': 0}
        
        print(f"初始状态: {x}, 离散索引: {q0}, 到目标步数: {steps0}")
        
        # 存储轨迹
        x_traj = [x.copy()]
        u_traj = []
        q_traj = [q0]
        
        step = 0
        while step < max_steps:
            # 获取控制输入
            u, q, mode_idx = self.get_control(x)
            steps_to_target, _ = self.get_steps_to_target(x)
            
            if u is None:
                print(f"步骤 {step}: 状态 {x} (索引 {q}) 不可达, 终止仿真")
                break
            
            # 检查是否已到达目标
            if steps_to_target == 0 or np.isinf(steps_to_target):
                if steps_to_target == 0:
                    print(f"步骤 {step}: 已到达目标区域 (smallerRegion)")
                break
            
            # 应用控制并计算下一状态
            u_traj.append(u.copy())
            x_next = unicycle_dynamics(x, u, self.dt)
            
            # 角度校正
            x_next = self.state_space.correct_angle(x_next)
            
            # 检查是否在边界内
            if not self.state_space.is_in_bound(x_next):
                print(f"步骤 {step}: 下一状态 {x_next} 超出边界, 终止仿真")
                break
            
            x = x_next
            q_next = self.state_space.coord_to_state(x, round_mode=0)
            
            x_traj.append(x.copy())
            q_traj.append(q_next)
            
            step += 1
            
            # 在最后一步重复 (根据用户要求)
            if repeat_final and step == max_steps - 1:
                final_steps, _ = self.get_steps_to_target(x)
                if not np.isinf(final_steps) and final_steps > 0:
                    p = int(final_steps)
                    print(f"步骤 {step}: 最后一步, 根据reachSetNominal={p} 重复 {p} 次")
                    for _ in range(p):
                        u, q, mode_idx = self.get_control(x)
                        if u is None:
                            break
                        u_traj.append(u.copy())
                        x_next = unicycle_dynamics(x, u, self.dt)
                        x_next = self.state_space.correct_angle(x_next)
                        if not self.state_space.is_in_bound(x_next):
                            break
                        x = x_next
                        x_traj.append(x.copy())
                        q_traj.append(self.state_space.coord_to_state(x, round_mode=0))
                break
        
        # 转换为数组
        x_traj = np.array(x_traj).T  # [n_dim x n_steps]
        u_traj = np.array(u_traj).T if len(u_traj) > 0 else np.array([])  # [n_u x n_steps-1]
        
        return {
            'x': x_traj,
            'u': u_traj,
            'q': q_traj,
            'steps': step
        }
    
    def plot_trajectory(self, traj: dict, title: str = "轨迹"):
        """
        绘制轨迹
        
        Args:
            traj: simulate_trajectory返回的轨迹字典
            title: 图标题
        """
        x = traj['x']
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 2D轨迹
        ax1 = axes[0]
        ax1.plot(x[0, :], x[1, :], 'b-o', linewidth=1.5, markersize=4)
        ax1.plot(x[0, 0], x[1, 0], 'go', markersize=10, label='起点')
        ax1.plot(x[0, -1], x[1, -1], 'r*', markersize=12, label='终点')
        
        # 绘制smallerRegion (shrinkRatioRegion=0.6)
        smaller_region = np.array([[-0.6, 0.6], [-0.6, 0.6], [-np.pi, np.pi]])
        rect = plt.Rectangle(
            (smaller_region[0, 0], smaller_region[1, 0]),
            smaller_region[0, 1] - smaller_region[0, 0],
            smaller_region[1, 1] - smaller_region[1, 0],
            fill=False, edgecolor='c', linestyle='--', linewidth=2, label='目标区域'
        )
        ax1.add_patch(rect)
        
        ax1.set_xlabel('$x_1$')
        ax1.set_ylabel('$x_2$')
        ax1.set_title(f'{title} - 2D视图')
        ax1.legend()
        ax1.axis('equal')
        ax1.grid(True)
        
        # 3D轨迹
        ax2 = axes[1]
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.plot(x[0, :], x[1, :], x[2, :], 'b-o', linewidth=1.5, markersize=4)
        ax2.scatter(x[0, 0], x[1, 0], x[2, 0], color='g', s=100, label='起点')
        ax2.scatter(x[0, -1], x[1, -1], x[2, -1], color='r', s=100, marker='*', label='终点')
        ax2.set_xlabel('$x_1$')
        ax2.set_ylabel('$x_2$')
        ax2.set_zlabel('$\\theta$')
        ax2.set_title(f'{title} - 3D视图')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()


def generate_reference_trajectory(x: np.ndarray, N: int, K: int = 8, results_dir: str = None) -> dict:
    """
    生成长度为 N+K 的参考轨迹 (用于MPC初始化)
    
    逻辑:
    1. 从初始状态开始，执行 N+K 步
    2. 每步从controller提取控制并执行
    3. 最终轨迹长度固定为 N+K
    
    Args:
        x: 初始状态 [3]
        N: 预测时域
        K: 并列求解次数 (默认8)
        results_dir: 结果目录路径
        
    Returns:
        dict: 包含轨迹信息
    """
    if results_dir is None:
        script_dir = Path(__file__).parent
        results_dir = script_dir.parent / 'results'
    
    # 创建轨迹生成器
    kinv = KInvariantTrajectory(results_dir)
    
    x = np.asarray(x).flatten().copy()
    dt = 1.0
    total_steps = N + K
    
    print(f"\n初始状态: {x}")
    print(f"N={N}, K={K}, 目标轨迹长度: {total_steps}")
    print("-" * 60)
    
    # 存储轨迹
    x_traj = [x.copy()]
    u_traj = []
    q_traj = []
    mode_traj = []
    reach_values = []
    
    for step in range(total_steps):
        # 1. 状态转换为离散索引 (0-based)
        q = kinv.state_space.coord_to_state(x, round_mode=0)
        
        # 2. 从controllers获取mode索引 (MATLAB 1-based)
        mode_idx_matlab = int(kinv.controllers[q])
        
        # 3. 获取当前状态的reach值
        steps_to_target = kinv.reach_set_nominal[q]
        
        q_traj.append(q)
        mode_traj.append(mode_idx_matlab)
        reach_values.append(steps_to_target)
        
        print(f"步骤 {step}: x={np.round(x, 4)}, q={q}, mode={mode_idx_matlab}, reach={steps_to_target}")
        
        # 检查是否不可达
        if np.isinf(steps_to_target):
            print(f"  -> reach=inf, 不可达! 终止")
            break
        
        if mode_idx_matlab == 0:
            print(f"  -> 无效控制器 (mode=0), 终止")
            break
        
        # 4. 转换为Python 0-based索引
        mode_idx = mode_idx_matlab - 1
        
        # 5. 从modes获取控制输入
        u = kinv.modes[:, mode_idx]
        u_traj.append(u.copy())
        print(f"  -> u={u}")
        
        # 6. 名义动力学计算下一状态
        x_next = unicycle_dynamics(x, u, dt)
        x_next = kinv.state_space.correct_angle(x_next)
        
        x = x_next
        x_traj.append(x.copy())
    
    # 记录最终状态的信息
    if len(x_traj) > len(q_traj):
        q_final = kinv.state_space.coord_to_state(x_traj[-1], round_mode=0)
        q_traj.append(q_final)
        mode_traj.append(int(kinv.controllers[q_final]))
        reach_values.append(kinv.reach_set_nominal[q_final])
    
    actual_steps = len(u_traj)
    success = (actual_steps == total_steps)
    
    print("-" * 60)
    print(f"轨迹生成完成:")
    print(f"  - 目标步数: {total_steps}, 实际步数: {actual_steps}")
    print(f"  - 状态轨迹点数: {len(x_traj)}")
    print(f"  - 控制输入数: {len(u_traj)}")
    print(f"  - 起点: {x_traj[0]}")
    print(f"  - 终点: {x_traj[-1]}")
    print(f"  - 终点reach值: {reach_values[-1]}")
    print(f"  - 成功生成N+K长度轨迹: {success}")
    
    return {
        'x': np.array(x_traj).T,  # [3 x (N+K+1)]
        'u': np.array(u_traj).T if u_traj else np.array([]),  # [2 x (N+K)]
        'q': q_traj,
        'mode': mode_traj,
        'reach_values': reach_values,
        'N': N,
        'K': K,
        'total_steps': actual_steps,
        'success': success
    }


def main():
    """主函数 - 生成N+K参考轨迹"""
    import sys
    
    N = 5  # 预测时域
    K = 8  # 并列求解次数
    
    # 测试状态 (使用mpc_controller.py的初始状态)
    # x0 = np.array([-1.0, -1.0, 3.0])
    x0 = [1.0369, 1.9110, 0.2152]
    print("=" * 60, flush=True)
    print("生成 N+K 参考轨迹 (用于MPC初始化)", flush=True)
    print("=" * 60, flush=True)
    sys.stdout.flush()
    
    result = generate_reference_trajectory(x0, N, K)
    
    if result['success']:
        print(f"\n成功! 轨迹长度: {result['total_steps']} = N({N}) + K({K})", flush=True)
    else:
        print(f"\n失败! 实际步数: {result['total_steps']}, 目标: {N+K}", flush=True)


if __name__ == "__main__":
    main()
