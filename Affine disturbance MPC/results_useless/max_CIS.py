import numpy as np
import polytope as pc
import matplotlib.pyplot as plt

# ==============================
# 1. System Definition
# ==============================
A = np.array([[1.0, 0.2],
              [0.0, 1.0]])
B = np.array([[0.0],
              [0.2]])
E = np.array([[1],
              [1]])

n = 2  # State dimension
m = 1  # Input dimension
barw = 0.05 # 扰动边界

# 状态约束 X: -10 <= x <= 10
x_max = np.array([10.0, 10.0])
X = pc.Polytope(np.vstack([np.eye(n), -np.eye(n)]),
                np.hstack([x_max, x_max]))

# 控制约束 U: -2.5 <= u <= 2.5
u_max = 2.5
U = pc.Polytope(np.array([[1], [-1]]), np.array([u_max, u_max]))

# 扰动约束 W: -barw <= w <= barw
W = pc.Polytope(np.array([[1], [-1]]), np.array([barw, barw]))

# ==============================
# 2. Core Algorithm: Robust Predecessor Set
# ==============================
def minkowski_diff(P, W, E):
    """
    计算 Pontryagin Difference: P ⊖ E*W
    用于在目标集合中扣除最坏情况的扰动影响
    """
    W_verts = pc.extreme(W)
    EW_verts = (E @ W_verts.T).T
    
    H = P.A
    k = P.b.copy()
    
    for i in range(len(k)):
        # 寻找在法向量方向上的最大扰动投影
        delta = np.max(EW_verts @ H[i])
        k[i] -= delta
        
    return pc.Polytope(H, k)

def robust_pre(Target, X_constraints, U_constraints, A, B, E, W):
    """
    计算一步鲁棒反向可达集 Pre(Target)
    返回满足存在 u 使得 Ax+Bu+Ew \in Target 的所有状态 x
    """
    # 1. 收缩目标集抵御扰动: Target_shrunk = Target ⊖ EW
    S_shrunk = minkowski_diff(Target, W, E)
    if pc.is_empty(S_shrunk):
        return None

    # 2. 在联合空间 [x; u] 中构建多面体
    # 条件: S_shrunk.A * (A*x + B*u) <= S_shrunk.b
    H_dyn = np.hstack([S_shrunk.A @ A, S_shrunk.A @ B])
    b_dyn = S_shrunk.b
    
    # 联合状态与输入本身的约束
    H_x = np.hstack([X_constraints.A, np.zeros((X_constraints.A.shape[0], m))])
    b_x = X_constraints.b
    
    H_u = np.hstack([np.zeros((U_constraints.A.shape[0], n)), U_constraints.A])
    b_u = U_constraints.b
    
    H_aug = np.vstack([H_dyn, H_x, H_u])
    b_aug = np.hstack([b_dyn, b_x, b_u])
    
    P_aug = pc.Polytope(H_aug, b_aug)
    
    if pc.is_empty(P_aug):
        return None
        
    # 3. 投影回状态空间 x (去除 u 维度)
    P_pre = P_aug.project([1, 2]) 
    return P_pre

# ==============================
# 3. Compute Maximal Robust Control Invariant Set (MRCIS)
# ==============================
def compute_mrcis(max_iters=50):
    K_list = [X] # 初始化 K_0 = X
    print(f"Step 0: K_0 (Original X constraints)")
    
    for i in range(max_iters):
        print(f"Computing Step {i+1}...")
        K_prev = K_list[-1]
        
        # K_{i+1} = Pre(K_i) ∩ X
        P_pre = robust_pre(K_prev, X, U, A, B, E, W)
        
        if P_pre is None or pc.is_empty(P_pre):
            print("  [Failed] The invariant set is empty. Disturbance is too large or constraints too tight.")
            return K_list
            
        # 与状态约束求交集 (也可以和上一步求交 K_prev，因为是单调递减的)
        K_new = P_pre.intersect(X)
        
        # 收敛性检查: 如果 K_new 和 K_prev 几何相等，则找到最大不变集
        if K_prev <= K_new and K_new <= K_prev:
            print(f"  [Success] Converged to Maximal Robust Control Invariant Set at step {i+1}!")
            # 简化最终多面体以去除冗余约束
            K_final = pc.reduce(K_new)
            K_list.append(K_final)
            break
            
        K_list.append(K_new)
        
    return K_list

# ==============================
# 4. Execute and Plot
# ==============================
K_sets = compute_mrcis(50)

fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)

# 绘制状态约束边界
constraint_x = [-10, 10, 10, -10, -10]
constraint_y = [-10, -10, 10, 10, -10]
ax.plot(constraint_x, constraint_y, linestyle='--', color='black', linewidth=2, label='State Constraints $\mathbb{X}$')

# 绘制收缩过程
colors = plt.cm.Blues(np.linspace(0.2, 1, len(K_sets)))
for i, K in enumerate(K_sets):
    # 最后一步用红色高亮显示
    if i == len(K_sets) - 1:
        color = 'red'
        alpha = 0.6
        label = 'MRCIS (Final Invariant Set)'
        # 打印超平面数量
        num_facets = K.A.shape[0]
        print(f"\nFinal MRCIS has {num_facets} facets (hyperplanes).")
    else:
        color = colors[i]
        alpha = 0.2
        label = f'Iter {i}' if i == 0 else None

    try:
        K.plot(ax, color=color, alpha=alpha, edgecolor='k', linewidth=0.5)
    except TypeError:
        verts = pc.extreme(K)
        if verts.shape[0] >= 2:
            hull = plt.Polygon(verts, facecolor=color, alpha=alpha, edgecolor='k', linewidth=0.5)
            ax.add_patch(hull)

# 图例和标签
from matplotlib.patches import Patch
legend_elements = [
    plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='State Constraint $\mathbb{X}$'),
    Patch(facecolor='red', edgecolor='k', alpha=0.6, label='MRCIS (Maximal robust CIS)'),
    Patch(facecolor=colors[len(colors)//2], edgecolor='k', alpha=0.2, label='Intermediate Iterations')
]
ax.legend(handles=legend_elements, loc='upper right')

ax.set_xlabel('$x_1$')
ax.set_ylabel('$x_2$')
ax.set_title('Computation of Maximal Robust Control Invariant Set (MRCIS)')
ax.grid(True)
plt.savefig('mrcis_computation.png', dpi=150, bbox_inches='tight')
print("Plot saved as mrcis_computation.png")
plt.show()