import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import scipy.linalg

# ==========================================
# 1. 系统定义 (System Definition) - 共用
# ==========================================
A = np.array([[1.0, 0.2], 
              [0.0, 1.0]])
B = np.array([[0.0], 
              [0.2]])
E = np.array([[1], 
              [1]]) 

n = 2  # State dimension
m = 1  # Input dimension
n_w = 1 # Disturbance dimension

# 权重 (Weights)
Q_diag = np.array([1.0, 1.0])
R_diag = np.array([0.01])
Q = np.diag(Q_diag)
R = np.diag(R_diag)

# 物理约束 (Constraints)
x_max = np.array([10.0, 10.0])    
u_max = np.array([2.5])          
barw = 1  # 扰动边界
omega_bound = np.array([1.5, 1.5]) 

# 初始状态
x0 = np.array([-5.8, 4.6]) 

# MPC 参数
N = 5   
p = 9   

# 仿真设置
T_sim = 30
# **关键**: 生成一个固定的随机扰动序列，确保两个控制器面对的是完全一样的环境
np.random.seed(42) 
w_sequence = np.random.uniform(-barw, barw, size=(n_w, T_sim))

# ==========================================
# 2. LQR 实现 (LQR Implementation)
# ==========================================
def solve_lqr(A, B, Q, R):
    """求解离散代数 Riccati 方程 (DARE) 获取增益 K"""
    # P = A^T P A - (A^T P B) (R + B^T P B)^-1 (B^T P A) + Q
    P = scipy.linalg.solve_discrete_are(A, B, Q, R)
    
    # K = (R + B^T P B)^-1 (B^T P A)
    # u = -Kx
    inv_term = np.linalg.inv(R + B.T @ P @ B)
    K = inv_term @ (B.T @ P @ A)
    return K

def simulate_lqr(x0, T, A, B, E, K, w_seq, x_max, u_max):
    x_hist = np.zeros((n, T+1))
    u_hist = np.zeros((m, T))
    x_hist[:, 0] = x0
    
    for t in range(T):
        x_curr = x_hist[:, t]
        
        # LQR 控制律: u = -Kx
        u = -K @ x_curr
        
        # **模拟物理限制**: LQR 不知道约束，所以我们必须手动截断 (Saturation)
        # 如果不截断，LQR 可能会输出无限大的控制量
        u_applied = np.clip(u, -u_max, u_max)
        
        # 动力学演化
        w = w_seq[:, t]
        x_next = A @ x_curr + B @ u_applied + (E @ w).flatten()
        
        x_hist[:, t+1] = x_next
        u_hist[:, t] = u_applied.flatten()
        
    return x_hist, u_hist

# ==========================================
# 3. Robust MPC 实现 (封装你的代码)
# ==========================================
def create_mpc_solver(Horizon, N_cost):
    # (这是你原代码中 create_solver 的简化封装版本)
    opti = ca.Opti()
    X = opti.variable(n * (Horizon + 1))
    V = opti.variable(m * Horizon)
    L = opti.variable(m * Horizon, n_w * Horizon)
    x0_p = opti.parameter(n)
    
    opti.subject_to(X[0:n] == x0_p)
    
    # Causality for L
    for i in range(Horizon):
        for j in range(Horizon):
            if j >= i:
                opti.subject_to(L[i*m:(i+1)*m, j*n_w:(j+1)*n_w] == 0)
    
    cost = 0
    for k in range(Horizon):
        x_k = X[k*n : (k+1)*n]
        v_k = V[k*m : (k+1)*m]
        x_next_nominal = ca.mtimes(A, x_k) + ca.mtimes(B, v_k)
        opti.subject_to(X[(k+1)*n : (k+2)*n] == x_next_nominal)
        
        x_next_var = X[(k+1)*n : (k+2)*n]
        
        # Robust State Constraints
        for state_i in range(n):
            limit = omega_bound[state_i] if k == Horizon - 1 else x_max[state_i]
            deviation_slacks = []
            for j in range(k + 1):
                A_pow_E = np.linalg.matrix_power(A, k - j) @ E
                direct_val = A_pow_E[state_i, 0]
                feedback_expr = 0
                for l in range(j + 1, k + 1):
                    A_pow_B = np.linalg.matrix_power(A, k - l) @ B
                    for input_i in range(m):
                        L_elem = L[l*m + input_i, j*n_w:(j+1)*n_w]
                        feedback_expr += A_pow_B[state_i, input_i] * L_elem[0]
                C_kj = direct_val + feedback_expr
                mu = opti.variable(1)
                opti.subject_to(mu >= 0)
                opti.subject_to(mu >= C_kj * barw)
                opti.subject_to(mu >= -C_kj * barw)
                deviation_slacks.append(mu)
            
            total_margin = sum(deviation_slacks)
            opti.subject_to(x_next_var[state_i] + total_margin <= limit)
            opti.subject_to(x_next_var[state_i] - total_margin >= -limit)

        # Robust Input Constraints
        for input_i in range(m):
            input_slacks = []
            for j in range(k):
                L_elem = L[k*m + input_i, j*n_w:(j+1)*n_w]
                lam = opti.variable(1)
                opti.subject_to(lam >= 0)
                opti.subject_to(lam >= L_elem[0] * barw)
                opti.subject_to(lam >= -L_elem[0] * barw)
                input_slacks.append(lam)
            
            total_input_margin = sum(input_slacks)
            opti.subject_to(v_k[input_i] + total_input_margin <= u_max[input_i])
            opti.subject_to(v_k[input_i] - total_input_margin >= -u_max[input_i])
            
        if k < N_cost:
            cost += ca.sum1(Q_diag * x_k**2) + ca.sum1(R_diag * v_k**2)
            
    # Terminal cost approx
    x_N = X[N_cost*n : (N_cost+1)*n]
    cost += ca.sum1(Q_diag * 10 * x_N**2) 
    
    opti.minimize(cost)
    p_opts = {'expand': True, 'print_time': False, 'error_on_fail': False}
    s_opts = {'max_iter': 100, 'print_level': 0, 'tol': 1e-6}
    opti.solver('ipopt', p_opts, s_opts)
    return opti, x0_p, V, cost

# 预编译 MPC 求解器
print("Compiling MPC solvers...")
solvers_cache = []
for j in range(1, p + 1):
    Horizon = N + j
    opti, x0_par, V_var, cost_fn = create_mpc_solver(Horizon, N)
    solvers_cache.append({'opti': opti, 'x0': x0_par, 'V': V_var, 'cost': cost_fn})

def solve_mpc_step(x_curr):
    best_cost = np.inf
    best_u = np.zeros(m)
    feasible = False
    
    # 尝试所有 Horizon，取最优
    for solver in solvers_cache:
        opti = solver['opti']
        opti.set_value(solver['x0'], x_curr)
        try:
            sol = opti.solve()
            if sol.stats()['success']:
                cost = sol.value(solver['cost'])
                if cost < best_cost:
                    best_cost = cost
                    v_val = sol.value(solver['V'])
                    best_u = v_val[0:m]
                    feasible = True
        except: continue
    return best_u, feasible

def simulate_mpc(x0, T, w_seq):
    x_hist = np.zeros((n, T+1))
    u_hist = np.zeros((m, T))
    x_hist[:, 0] = x0
    x_curr = x0.copy()
    
    print("Running MPC Simulation...")
    for t in range(T):
        u_opt, feasible = solve_mpc_step(x_curr)
        
        if not feasible:
            print(f"Warning: MPC Infeasible at step {t}, using u=0")
            u_opt = np.zeros(m) 
            
        w = w_seq[:, t]
        x_next = A @ x_curr + B @ u_opt + (E @ w).flatten()
        
        x_hist[:, t+1] = x_next
        u_hist[:, t] = u_opt
        x_curr = x_next
    return x_hist, u_hist

# ==========================================
# 4. 执行对比 (Execution)
# ==========================================

# A. 运行 LQR
print("\n--- Computing LQR ---")
K_lqr = solve_lqr(A, B, Q, R)
print(f"LQR Gain K: {K_lqr}")
x_lqr, u_lqr = simulate_lqr(x0, T_sim, A, B, E, K_lqr, w_sequence, x_max, u_max)

# B. 运行 Robust MPC
print("\n--- Running Robust MPC ---")
x_mpc, u_mpc = simulate_mpc(x0, T_sim, w_sequence)

# ==========================================
# 5. 绘图结果 (Plotting)
# ==========================================
fig, axes = plt.subplots(3, 1, figsize=(10, 12))

# 1. 轨迹对比 (Phase Plane)
ax1 = axes[0]
rect = Rectangle((-x_max[0], -x_max[1]), 2*x_max[0], 2*x_max[1], 
                 linewidth=2, edgecolor='k', facecolor='none', linestyle='--', label='Constraint')
ax1.add_patch(rect)
ax1.plot(x_lqr[0, :], x_lqr[1, :], 'r-o', label='LQR (Clipped)', alpha=0.6, markersize=4)
ax1.plot(x_mpc[0, :], x_mpc[1, :], 'b-s', label='Robust MPC', alpha=0.6, markersize=4)
ax1.plot(x0[0], x0[1], 'gx', markersize=10, markeredgewidth=3, label='Start')
ax1.set_title('Phase Plane Comparison (State Space)')
ax1.set_xlabel('$x_1$')
ax1.set_ylabel('$x_2$')
ax1.legend()
ax1.grid(True)
ax1.axis('equal')

# 2. 控制输入对比
ax2 = axes[1]
time = np.arange(T_sim)
ax2.step(time, u_lqr[0, :], 'r-', where='post', label='LQR Input', alpha=0.6)
ax2.step(time, u_mpc[0, :], 'b-', where='post', label='MPC Input', alpha=0.6)
ax2.axhline(u_max[0], color='k', linestyle='--', label='Max Input')
ax2.axhline(-u_max[0], color='k', linestyle='--')
ax2.set_title('Control Input Comparison')
ax2.set_ylabel('u')
ax2.legend()
ax2.grid(True)

# 3. 状态分量随时间变化
ax3 = axes[2]
time_x = np.arange(T_sim + 1)
ax3.plot(time_x, x_lqr[0, :], 'r--', label='LQR $x_1$')
ax3.plot(time_x, x_mpc[0, :], 'b--', label='MPC $x_1$')
# ax3.plot(time_x, x_lqr[1, :], 'r-', label='LQR $x_2$') # 可选：为了清晰只画x1
# ax3.plot(time_x, x_mpc[1, :], 'b-', label='MPC $x_2$')
ax3.axhline(x_max[0], color='k', linestyle=':', alpha=0.5, label='Constraint')
ax3.axhline(-x_max[0], color='k', linestyle=':', alpha=0.5)
ax3.set_title('State $x_1$ Evolution vs Time')
ax3.set_xlabel('Time Step')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.savefig('comparison_mpc_vs_lqr.png')
print("\nPlot saved as comparison_mpc_vs_lqr.png")
plt.show()