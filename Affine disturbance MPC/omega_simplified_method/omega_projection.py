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
barw = 0.05 # 稍微调小一点干扰，以便看得清楚集合扩张

# Constraint definition
x_max = np.array([10.0, 10.0])
# Box constraints for state X: -10 <= x <= 10
X = pc.Polytope(np.vstack([np.eye(n), -np.eye(n)]),
                np.hstack([x_max, x_max]))

u_max = 2.5
# Box constraints for input U: -2.5 <= u <= 2.5
U = pc.Polytope(np.array([[1], [-1]]), np.array([u_max, u_max]))

# Disturbance W (H-rep): -barw <= w <= barw
W = pc.Polytope(np.array([[1], [-1]]), np.array([barw, barw]))

# Terminal set Omega (Target)
omega_bound = np.array([1.5, 1.5])
Omega = pc.Polytope(np.vstack([np.eye(n), -np.eye(n)]),
                    np.hstack([omega_bound, omega_bound]))

max_steps = 9 # 计算步数

# ==============================
# 2. Core Algorithm: Robust Backward Reachable Sets
# ==============================

def minkowski_diff(P, W, E):
    """
    Calculate Pontryagin Difference: P ⊖ E*W
    P: {x | Hx <= k}
    W: Disturbance set vertices
    """
    # Get W vertices and map to state space
    W_verts = pc.extreme(W)
    EW_verts = (E @ W_verts.T).T
    
    H = P.A
    k = P.b
    k_new = k.copy()
    
    # Robust contraction boundary
    for i in range(len(k)):
        # support function: max(h^T * v)
        # We subtract the maximum possible disturbance in the direction of the normal vector
        delta = np.max(EW_verts @ H[i])
        k_new[i] -= delta
        
    return pc.Polytope(H, k_new)

def robust_pre(Target, X_constraints, U_constraints, A, B, E, W):
    """
    Calculate one-step robust backward reachable set Pre(Target)
    """
    # 1. Contract target set (Target ⊖ EW)
    S_shrunk = minkowski_diff(Target, W, E)
    if pc.is_empty(S_shrunk):
        return None

    # 2. Build augmented polyhedron P_aug in [x; u] space (dimension n+m)
    # The constraints are:
    # A*x + B*u \in S_shrunk  =>  [S_shrunk.A*A, S_shrunk.A*B] * [x; u]^T <= S_shrunk.b
    
    # Constraint 1: Dynamics (Next state must be in shrunk target)
    H_dyn = np.hstack([S_shrunk.A @ A, S_shrunk.A @ B])
    b_dyn = S_shrunk.b
    
    # Constraint 2: x \in X
    H_x = np.hstack([X_constraints.A, np.zeros((X_constraints.A.shape[0], m))])
    b_x = X_constraints.b
    
    # Constraint 3: u \in U
    H_u = np.hstack([np.zeros((U_constraints.A.shape[0], n)), U_constraints.A])
    b_u = U_constraints.b
    
    # Merge all constraints
    H_aug = np.vstack([H_dyn, H_x, H_u])
    b_aug = np.hstack([b_dyn, b_x, b_u])
    
    P_aug = pc.Polytope(H_aug, b_aug)
    
    # 3. Project back to state space x
    if pc.is_empty(P_aug):
        return None
        
    # Project onto the first n dimensions (the state variables)
    # Note: Python polytope package behavior can vary slightly, 
    # but usually P.project([1, 2]) projects onto dimensions 1 and 2.
    P_pre = P_aug.project([1, 2]) 
    
    return P_pre

def compute_reachable_sets(Omega, max_steps=10):
    K_list = [Omega]
    print(f"Step 0: Omega volume approx {Omega.volume}")
    
    for i in range(max_steps):
        print(f"Computing Step {i+1}...")
        # Pre(K_i) ∩ X
        K_prev = K_list[-1]
        K_new = robust_pre(K_prev, X, U, A, B, E, W)
        
        if K_new is None or pc.is_empty(K_new):
            print("  Feasible set became empty (Disturbance too large or Constraints too tight).")
            break
            
        # Ensure it satisfies state constraints (redundant but safe)
        K_current = K_new.intersect(X)
        
        # Check for convergence (Maximal Robust Control Invariant Set)
        if K_current <= K_prev and K_prev <= K_current:
             print("  Converged to Maximal Robust Control Invariant Set.")
             break
             
        K_list.append(K_current)
        
    return K_list

# ==============================
# 3. Execute Computation and Plotting
# ==============================
feasible_sets = compute_reachable_sets(Omega, max_steps)
p_steps = len(feasible_sets) - 1
print(f"Computed {p_steps} backward steps.")

# Plotting
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)

# Draw state constraints box (skip problematic plot)
# X.plot(ax, color='white', alpha=0.0, linestyle='--', edgecolor='k', linewidth=2)
# Manually draw the constraint box instead
constraint_x = [-10, 10, 10, -10, -10]
constraint_y = [-10, -10, 10, 10, -10]
ax.plot(constraint_x, constraint_y, linestyle='--', color='black', linewidth=2, label='State Constraints')

# Draw in reverse order (Largest/Oldest first, so smaller sets sit on top)
colors = plt.cm.viridis(np.linspace(0, 1, len(feasible_sets)))

# We need to be careful with plotting order. 
# Usually we plot the largest (last computed) first so it's at the back.
for i, P in enumerate(reversed(feasible_sets)):
    # Calculate the step number for this set
    step_num = len(feasible_sets) - 1 - i
    
    # Color logic
    color = colors[i]
    
    # Label logic
    if step_num == 0:
        label = r'$\Omega$ (Target)'
        alpha = 1.0
        color = 'red' # Highlight target
    else:
        label = f'$K_{{{step_num}}}$'
        alpha = 0.4

    # P.plot(ax, color=color, alpha=alpha, edgecolor='k', linewidth=1.0)
    # Alternative plotting for polytope
    try:
        P.plot(ax, color=color, alpha=alpha, edgecolor='k', linewidth=1.0)
    except TypeError:
        # Fallback: manually plot the polytope vertices
        verts = pc.extreme(P)
        if verts.shape[0] >= 2:
            hull = plt.Polygon(verts, facecolor=color, alpha=alpha, edgecolor='k', linewidth=1.0)
            ax.add_patch(hull)
    
    # Add text label near the centroid of the set (optional, for clarity)
    # center = P.cheby_ball()[1] # getting chebyshev center
    # ax.text(center[0], center[1], str(step_num), fontsize=8)

ax.set_xlabel('$x_1$')
ax.set_ylabel('$x_2$')
ax.set_title(f'Robust Backward Reachable Sets (N={p_steps})\nTarget $\Omega$ (Red) -> Outer Sets')
ax.grid(True)

# Custom Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='red', edgecolor='k', label=r'$\Omega$'),
                   Patch(facecolor=colors[0], edgecolor='k', alpha=0.4, label=f'$K_{{{p_steps}}}$ (Largest)')]
ax.legend(handles=legend_elements, loc='upper right')

plt.savefig('omega_reachable_sets.png', dpi=150, bbox_inches='tight')
print(f"Plot saved: omega_reachable_sets.png")
plt.show()