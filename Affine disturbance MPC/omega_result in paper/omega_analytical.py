import numpy as np
import polytope as pc
import matplotlib.pyplot as plt

# ==============================
# 1. User Parameters
# ==============================
A = np.array([[1.0, 0.2],
              [0.0, 1.0]])
B = np.array([[0.0],
              [0.2]])
E = np.array([[1],
              [1]])

# Rotated Omega rectangle parameters.
# Negative angle means the long axis goes from upper-left to lower-right.
OMEGA_CENTER = np.array([0.0, 0.0])
OMEGA_HALF_LENGTH = 1.10
OMEGA_HALF_WIDTH = 0.4
OMEGA_ANGLE_DEG = -35.0

n = 2  
m = 1 
barw = 0.1
u_max = 1.5
max_steps = 4
# Constraints
x_max = np.array([10.0, 10.0])
X = pc.Polytope(np.vstack([np.eye(n), -np.eye(n)]),
                np.hstack([x_max, x_max]))


U = pc.Polytope(np.array([[1], [-1]]), np.array([u_max, u_max]))

W = pc.Polytope(np.array([[1], [-1]]), np.array([barw, barw]))




def rotated_rectangle_polytope(center, half_length, half_width, angle_deg):
    """Build a 2D rotated rectangle polytope from intuitive geometry parameters."""
    local_vertices = np.array([
        [-half_length, -half_width],
        [half_length, -half_width],
        [half_length, half_width],
        [-half_length, half_width],
    ])
    theta = np.deg2rad(angle_deg)
    rotation = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])
    vertices = local_vertices @ rotation.T + np.asarray(center)
    return pc.qhull(vertices)


Omega = rotated_rectangle_polytope(
    OMEGA_CENTER,
    OMEGA_HALF_LENGTH,
    OMEGA_HALF_WIDTH,
    OMEGA_ANGLE_DEG,
)

# ==============================
# 2. Algebraic Method Implementation
# ==============================

def minkowski_diff(P, W, E):
    """ 计算 P ⊖ E*W (保持不变) """
    W_verts = pc.extreme(W)
    EW_verts = (E @ W_verts.T).T
    H = P.A
    k = P.b
    k_new = k.copy()
    for i in range(len(k)):
        # Support function subtraction
        delta = np.max(EW_verts @ H[i])
        k_new[i] -= delta
    return pc.Polytope(H, k_new)

def minkowski_sum_with_segment(P, segment_verts):
    """ 计算多面体 P 与线段的 Minkowski Sum (顶点法) """
    # 获取 P 的顶点
    V1 = pc.extreme(P)
    
    # 计算所有顶点对的和
    sum_verts = []
    for v1 in V1:
        for v2 in segment_verts:
            sum_verts.append(v1 + v2)
    sum_verts = np.array(sum_verts)
    
    # 返回凸包
    return pc.qhull(sum_verts)

def algebraic_robust_pre(Target, X_constraints, U_constraints, A, B, E, W):
    """
    使用代数法计算: Pre(S) = ( A^-1 * ( (S ⊖ EW) ⊕ (-BU) ) ) ∩ X
    """
    # 1. Shrink: Target ⊖ EW (对抗干扰)
    S_shrunk = minkowski_diff(Target, W, E)
    if pc.is_empty(S_shrunk):
        return None

    # 2. Expand: S_shrunk ⊕ (-BU) (利用控制输入扩大范围)
    # U 是 1D 的，映射到状态空间后是一条线段
    U_verts = pc.extreme(U_constraints)  # 获取 U 的顶点
    # 映射顶点: v_new = -B * v_old
    NegBU_verts = (-B @ U_verts.T).T
    
    # 执行 Minkowski Sum (使用顶点法，避免 qhull 对线段的问题)
    S_expanded = minkowski_sum_with_segment(S_shrunk, NegBU_verts)
    
    # 3. Inverse Dynamics: x = A^-1 * y  =>  Ax = y
    # 如果 S_expanded 由 Hy <= k 定义
    # 那么 x 必须满足 H(Ax) <= k
    # 这种做法比求 A逆矩阵更数值稳定
    H_new = S_expanded.A @ A
    b_new = S_expanded.b
    
    S_pre_unconstrained = pc.Polytope(H_new, b_new)

    # 4. Clip: Intersect with state constraints X
    S_final = S_pre_unconstrained.intersect(X_constraints)
    
    # 如果为了保持多面体简洁，可以做一次 reduce (可选，耗时)
    # S_final = pc.reduce(S_final) 
    
    return S_final

def compute_reachable_sets(Omega, max_steps=10):
    K_list = [Omega]
    print(f"Step 0: Omega volume approx {Omega.volume}")
    
    for i in range(max_steps):
        print(f"Computing Step {i+1} (Algebraic)...")
        K_prev = K_list[-1]
        
        # 使用代数法函数
        K_new = algebraic_robust_pre(K_prev, X, U, A, B, E, W)
        
        if K_new is None or pc.is_empty(K_new):
            print("  Feasible set became empty.")
            break
            
        # Check convergence
        if K_new <= K_prev and K_prev <= K_new:
             print("  Converged.")
             break
             
        K_list.append(K_new)
        
    return K_list

# ==============================
# 3. Execution & Plotting (保持完全一致)
# ==============================
feasible_sets = compute_reachable_sets(Omega, max_steps)
p_steps = len(feasible_sets) - 1

fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)

constraint_x = [-10, 10, 10, -10, -10]
constraint_y = [-10, -10, 10, 10, -10]
ax.plot(constraint_x, constraint_y, linestyle='--', color='black', linewidth=2, label='State Constraints')

colors = plt.cm.viridis(np.linspace(0, 1, len(feasible_sets)))

for i, P in enumerate(reversed(feasible_sets)):
    step_num = len(feasible_sets) - 1 - i
    color = colors[i]
    if step_num == 0:
        label = r'$\Omega$ (Target)'
        alpha = 1.0
        color = 'red'
    else:
        label = f'$K_{{{step_num}}}$'
        alpha = 0.4

    try:
        P.plot(ax, color=color, alpha=alpha, edgecolor='k', linewidth=1.0)
    except:
        pass

ax.set_xlabel('$x_1$')
ax.set_ylabel('$x_2$')
ax.set_title(f'Robust Backward Reachable Sets (Algebraic Method)\nTarget $\Omega$ (Red) -> Outer Sets')
ax.grid(True)

plt.show()
