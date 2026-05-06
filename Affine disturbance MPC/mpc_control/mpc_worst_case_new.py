import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import sys

# ==========================================
# 0. Logger Setup
# ==========================================
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()

# Redirect output
logger = Logger('mpc_robust_fixed_log.txt')
sys.stdout = logger

# ==========================================
# 1. System Definition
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

# Weights
Q_diag = np.array([1.0, 1.0])
R_diag = np.array([0.01])
P_diag = np.array([10.0, 10.0])

# Physical constraints
x_max = np.array([10.0, 10.0])    
u_max = np.array([2.5])         

# --- Robust Parameters ---
barw = 0.05 # Bound for w: w \in [-0.05, 0.05]

# Terminal set Omega
# Hint: If this is too small, robust MPC often fails. 
# Relaxed slightly for stability demo.
omega_bound = np.array([1.5, 1.5]) 

# Initial State
x0 = np.array([-5.8, 4.6]) 

# Horizon parameters
N = 5   # Cost Horizon
p = 9  # Feasibility Horizon

# ==========================================
# 2. Dynamic Matrix Construction
# ==========================================
def get_batch_matrices(A, B, E, Horizon):
    n_states = A.shape[0]
    n_inputs = B.shape[1]
    n_dist = E.shape[1]
    
    Sx = np.zeros((n_states*(Horizon+1), n_states))
    Su = np.zeros((n_states*(Horizon+1), n_inputs*Horizon))
    Sw = np.zeros((n_states*(Horizon+1), n_dist*Horizon))
    
    Sx[0:n_states, :] = np.eye(n_states)
    
    for k in range(Horizon):
        Sx[n_states*(k+1):n_states*(k+2), :] = A @ Sx[n_states*k:n_states*(k+1), :]
        for j in range(k+1):
            power = k - j
            A_pow = np.linalg.matrix_power(A, power)
            row_start = n_states * (k+1)
            
            # Su
            col_start_u = n_inputs * j
            Su[row_start:row_start+n_states, col_start_u:col_start_u+n_inputs] = A_pow @ B
            
            # Sw
            col_start_w = n_dist * j
            Sw[row_start:row_start+n_states, col_start_w:col_start_w+n_dist] = A_pow @ E
            
    return Sx, Su, Sw

# ==========================================
# 3. Solver Builder (FIXED VERSION)
# ==========================================
def create_solver(Horizon, N_cost):
    opti = ca.Opti()
    
    # Variables
    X = opti.variable(n * (Horizon + 1))
    V = opti.variable(m * Horizon)
    # L is strictly lower triangular
    L = opti.variable(m * Horizon, n_w * Horizon)
    
    x0_p = opti.parameter(n)
    
    # Initial Constraint
    opti.subject_to(X[0:n] == x0_p)
    
    # Causality Constraints for L (Lower Triangular)
    for i in range(Horizon):
        for j in range(Horizon):
            if j >= i:
                opti.subject_to(L[i*m:(i+1)*m, j*n_w:(j+1)*n_w] == 0)
    
    cost = 0
    
    # --- Loop over prediction horizon ---
    for k in range(Horizon):
        # 1. Nominal Dynamics
        x_k = X[k*n : (k+1)*n]
        v_k = V[k*m : (k+1)*m]
        x_next_nominal = ca.mtimes(A, x_k) + ca.mtimes(B, v_k)
        opti.subject_to(X[(k+1)*n : (k+2)*n] == x_next_nominal)
        
        x_next_var = X[(k+1)*n : (k+2)*n]
        
        # 2. State Constraints with Linearized Robust Margins
        # We need to ensure: x_nom +/- sum(|C_kj|*barw) <= limit
        
        for state_i in range(n):
            limit = omega_bound[state_i] if k == Horizon - 1 else x_max[state_i]
            
            # Collect slack variables for the sum of absolute deviations
            deviation_slacks = []
            
            for j in range(k + 1):
                # Calculate sensitivity C_kj
                # Direct effect from E
                A_pow_E = np.linalg.matrix_power(A, k - j) @ E
                direct_val = A_pow_E[state_i, 0]
                
                # Feedback effect from L
                feedback_expr = 0
                for l in range(j + 1, k + 1):
                    A_pow_B = np.linalg.matrix_power(A, k - l) @ B
                    for input_i in range(m):
                        L_elem = L[l*m + input_i, j*n_w:(j+1)*n_w]
                        feedback_expr += A_pow_B[state_i, input_i] * L_elem[0]
                
                C_kj = direct_val + feedback_expr
                
                # --- THE FIX: Linearization of Absolute Value ---
                # Instead of fabs(C_kj), we use a slack variable mu
                # mu >= C_kj * barw  AND  mu >= -C_kj * barw
                mu = opti.variable(1)
                opti.subject_to(mu >= 0)
                opti.subject_to(mu >= C_kj * barw)
                opti.subject_to(mu >= -C_kj * barw)
                
                deviation_slacks.append(mu)
            
            # Total robust margin for this state
            total_margin = sum(deviation_slacks)
            
            # Robust State Constraints
            opti.subject_to(x_next_var[state_i] + total_margin <= limit)
            opti.subject_to(x_next_var[state_i] - total_margin >= -limit)

        # 3. Input Constraints with Linearized Robust Margins
        # u = v + L*w. We limit v +/- sum(|L|*barw)
        for input_i in range(m):
            input_slacks = []
            for j in range(k):
                L_elem = L[k*m + input_i, j*n_w:(j+1)*n_w]
                
                # Slack for |L_kj| * barw
                lam = opti.variable(1)
                opti.subject_to(lam >= 0)
                opti.subject_to(lam >= L_elem[0] * barw)
                opti.subject_to(lam >= -L_elem[0] * barw)
                
                input_slacks.append(lam)
            
            total_input_margin = sum(input_slacks)
            
            opti.subject_to(v_k[input_i] + total_input_margin <= u_max[input_i])
            opti.subject_to(v_k[input_i] - total_input_margin >= -u_max[input_i])
            
        # Cost Accumulation
        if k < N_cost:
            cost += ca.sum1(Q_diag * x_k**2) + ca.sum1(R_diag * v_k**2)
            
    # Terminal Cost
    x_N = X[N_cost*n : (N_cost+1)*n]
    cost += ca.sum1(P_diag * x_N**2)
    
    opti.minimize(cost)
    
    # Solver Options (IPOPT)
    p_opts = {'expand': True, 'print_time': False, 'error_on_fail': False}
    s_opts = {'max_iter': 500, 'print_level': 0, 'tol': 1e-6}
    opti.solver('ipopt', p_opts, s_opts)
    
    return opti, x0_p, X, V, L, cost

# ==========================================
# 4. Pre-compilation & Warm Start Cache
# ==========================================
prev_solutions_cache = {}
solvers_cache = []

print(f"Compiling p={p} robust solvers with LINEARIZED slack variables...")
for j in range(1, p + 1):
    Horizon = N + j
    opti, x0_par, X_var, V_var, L_var, cost_fn = create_solver(Horizon, N)
    solvers_cache.append({
        'j': j, 'Horizon': Horizon, 'opti': opti, 
        'x0': x0_par, 'X': X_var, 'V': V_var, 'L': L_var, 'cost': cost_fn
    })
print("Compilation done.")

# ==========================================
# 5. Online MPC Execution
# ==========================================
def solve_mpc_robust(x_curr, time_step):
    best_cost = np.inf
    best_u = None
    best_v = None
    best_L = None
    best_X = None
    best_horizon = None
    feasible_found = False
    new_cache = {}
    
    # Try all horizon lengths
    for solver in solvers_cache:
        opti = solver['opti']
        
        opti.set_value(solver['x0'], x_curr)
        
        # Warm start
        key = f"h_{solver['j']}"
        if key in prev_solutions_cache and time_step > 0:
            prev = prev_solutions_cache[key]
            try:
                opti.set_initial(solver['X'], prev['X'])
                opti.set_initial(solver['V'], prev['V'])
                opti.set_initial(solver['L'], prev['L'])
            except: pass

        try:
            sol = opti.solve()
            if sol.stats()['success']:
                curr_cost = sol.value(solver['cost'])
                if curr_cost < best_cost:
                    best_cost = curr_cost
                    best_v = sol.value(solver['V'])
                    best_L = sol.value(solver['L'])
                    best_X = sol.value(solver['X'])
                    best_horizon = solver['Horizon']
                    # u0 = v0 (causality)
                    best_u = best_v[0:m]
                    feasible_found = True
                    
                    # Store for warm start
                    new_cache[key] = {
                        'X': best_X,
                        'V': best_v,
                        'L': best_L
                    }
        except RuntimeError as e:
            continue
            
    return best_u, feasible_found, best_v, best_L, best_X, best_horizon, best_cost, new_cache

# ==========================================
# 6. Simulation Loop
# ==========================================
T_sim = 30
x_hist = np.zeros((n, T_sim+1))
u_hist = np.zeros((m, T_sim))
w_hist = np.zeros((n_w, T_sim))
x_current = x0.copy()
x_hist[:, 0] = x0

# Set random seed for reproducibility
np.random.seed(42)

# Print system parameters
print("\n" + "="*60)
print("SYSTEM PARAMETERS")
print("="*60)
print(f"A = \n{A}")
print(f"B = \n{B}")
print(f"E = \n{E}")
print(f"\nQ_diag = {Q_diag}, R_diag = {R_diag}, P_diag = {P_diag}")
print(f"\nState constraints: |x| <= {x_max}")
print(f"Input constraints: |u| <= {u_max}")
print(f"Disturbance bound: |w| <= {barw}")
print(f"Terminal set Omega: |x| <= {omega_bound}")
print(f"\nCost horizon N = {N}, Feasibility horizon p = {p}")
print(f"Initial state x0 = {x0}")
print("="*60)

print("\n" + "="*60)
print("STARTING SIMULATION")
print("="*60)

for t in range(T_sim):
    u_opt, feasible, v_seq, L_mat, X_pred, opt_horizon, opt_cost, cache = solve_mpc_robust(x_current, t)
    
    prev_solutions_cache = cache
    
    print(f"\n{'='*60}")
    print(f"STEP {t:02d}")
    print(f"{'='*60}")
    print(f"Current state: x = [{x_current[0]:>8.4f}, {x_current[1]:>8.4f}]")
    
    if not feasible:
        print(f"\n!!! INFEASIBLE - No solution found !!!")
        print(f"State {x_current} has exceeded robust feasibility region.")
        break
    
    print(f"\n--- MPC Solution ---")
    print(f"Optimal horizon: N+j = {opt_horizon} (j={opt_horizon - N})")
    print(f"Optimal cost: {opt_cost:.4f}")
    print(f"Applied control: u_0 = v_0 = {u_opt[0]:.4f}")
    
    # Print nominal control sequence
    print(f"\n--- Nominal Control Sequence v_k ---")
    print(f"{'k':>3} | {'v_k':>10}")
    print("-" * 18)
    for k in range(min(opt_horizon, N+3)):
        v_k = v_seq[k*m:(k+1)*m][0]
        print(f"{k:>3} | {v_k:>10.4f}")
    
    # Print predicted nominal state trajectory
    print(f"\n--- Predicted Nominal State Trajectory X_k ---")
    print(f"{'k':>3} | {'x1':>10} | {'x2':>10}")
    print("-" * 30)
    for k in range(min(opt_horizon+1, N+4)):
        x_k = X_pred[k*n:(k+1)*n]
        print(f"{k:>3} | {x_k[0]:>10.4f} | {x_k[1]:>10.4f}")
    
    # Print L matrix (non-zero lower triangular part)
    print(f"\n--- Feedback Gain Matrix L (lower triangular, non-zero entries) ---")
    L_reshaped = L_mat.reshape(opt_horizon, opt_horizon) if L_mat is not None else None
    has_nonzero_L = False
    if L_reshaped is not None:
        print(f"{'(i,j)':>8} | {'L[i,j]':>12} | {'|L|*barw':>12}")
        print("-" * 38)
        for i in range(opt_horizon):
            for j in range(i):  # j < i (strictly lower triangular)
                L_ij = L_reshaped[i, j]
                if abs(L_ij) > 1e-6:
                    has_nonzero_L = True
                    print(f"({i:>2},{j:>2}) | {L_ij:>12.6f} | {abs(L_ij)*barw:>12.6f}")
    if not has_nonzero_L:
        print("  (All L entries are zero or near-zero)")
    
    # Simulate Real System with random disturbance
    w_real = np.random.uniform(-barw, barw, size=(n_w,))
    x_next = A @ x_current + B @ u_opt + (E @ w_real).flatten()
    
    # Record data
    u_hist[:, t] = u_opt
    w_hist[:, t] = w_real
    x_hist[:, t+1] = x_next
    
    print(f"\n--- Actual System Evolution ---")
    print(f"Actual disturbance (random): w = {w_real[0]:.6f}")
    print(f"Next state: x' = A*x + B*u + E*w = [{x_next[0]:.4f}, {x_next[1]:.4f}]")
    
    # Check constraint satisfaction
    x_viol = max(0, abs(x_next[0]) - x_max[0], abs(x_next[1]) - x_max[1])
    u_viol = max(0, abs(u_opt[0]) - u_max[0])
    if x_viol > 1e-6 or u_viol > 1e-6:
        print(f"  WARNING: Constraint violation! x_viol={x_viol:.6f}, u_viol={u_viol:.6f}")
    else:
        print(f"  Constraints satisfied.")
    
    x_current = x_next

print(f"\n{'='*60}")
print(f"SIMULATION COMPLETE")
print(f"{'='*60}")

# ==========================================
# 7. Summary Statistics
# ==========================================
valid_steps = t + 1 if not feasible else T_sim
x1_data = x_hist[0, :valid_steps+1]
x2_data = x_hist[1, :valid_steps+1]

print(f"\n--- Summary Statistics ---")
print(f"Total simulation steps: {valid_steps}")
print(f"Final state: [{x_hist[0, valid_steps]:.4f}, {x_hist[1, valid_steps]:.4f}]")
print(f"Max |x1|: {np.max(np.abs(x1_data)):.4f}, Max |x2|: {np.max(np.abs(x2_data)):.4f}")
print(f"Max |u|: {np.max(np.abs(u_hist[:, :valid_steps])):.4f}")
print(f"Disturbance range: [{np.min(w_hist[:, :valid_steps]):.6f}, {np.max(w_hist[:, :valid_steps]):.6f}]")

# Check if reached terminal set
final_in_omega = (abs(x_hist[0, valid_steps]) <= omega_bound[0]) and (abs(x_hist[1, valid_steps]) <= omega_bound[1])
print(f"Final state in terminal set Omega: {final_in_omega}")

# ==========================================
# 8. Plotting
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: State trajectory in phase plane
ax1 = axes[0, 0]
rect_constr = Rectangle((-x_max[0], -x_max[1]), 2*x_max[0], 2*x_max[1],
                        linewidth=1.5, edgecolor='k', facecolor='none', linestyle='--', label='Constraint')
rect_omega = Rectangle((-omega_bound[0], -omega_bound[1]), 2*omega_bound[0], 2*omega_bound[1],
                       linewidth=1.5, edgecolor='g', facecolor='g', alpha=0.2, label='Terminal Set')
ax1.add_patch(rect_constr)
ax1.add_patch(rect_omega)
ax1.plot(x1_data, x2_data, 'b-o', markersize=4, label='Trajectory')
ax1.plot(x0[0], x0[1], 'rx', markersize=10, markeredgewidth=2, label='Start')
ax1.plot(x1_data[-1], x2_data[-1], 'g*', markersize=12, label='End')
ax1.set_xlabel('$x_1$')
ax1.set_ylabel('$x_2$')
ax1.set_title('State Trajectory (Phase Plane)')
ax1.grid(True)
ax1.legend()
ax1.axis('equal')

# Plot 2: State time series
ax2 = axes[0, 1]
time = np.arange(valid_steps + 1)
ax2.plot(time, x1_data, 'b-o', markersize=3, label='$x_1$')
ax2.plot(time, x2_data, 'r-s', markersize=3, label='$x_2$')
ax2.axhline(y=x_max[0], color='k', linestyle='--', alpha=0.5)
ax2.axhline(y=-x_max[0], color='k', linestyle='--', alpha=0.5)
ax2.axhline(y=omega_bound[0], color='g', linestyle=':', alpha=0.5)
ax2.axhline(y=-omega_bound[0], color='g', linestyle=':', alpha=0.5)
ax2.set_xlabel('Time step')
ax2.set_ylabel('State')
ax2.set_title('State Evolution')
ax2.grid(True)
ax2.legend()

# Plot 3: Control input
ax3 = axes[1, 0]
time_u = np.arange(valid_steps)
ax3.step(time_u, u_hist[0, :valid_steps], 'b-', where='post', label='$u$')
ax3.axhline(y=u_max[0], color='r', linestyle='--', label=f'$u_{{max}}={u_max[0]}$')
ax3.axhline(y=-u_max[0], color='r', linestyle='--')
ax3.set_xlabel('Time step')
ax3.set_ylabel('Control input')
ax3.set_title('Control Input')
ax3.grid(True)
ax3.legend()

# Plot 4: Disturbance
ax4 = axes[1, 1]
ax4.step(time_u, w_hist[0, :valid_steps], 'g-', where='post', label='$w$ (actual)')
ax4.axhline(y=barw, color='r', linestyle='--', label=f'$\\bar{{w}}={barw}$')
ax4.axhline(y=-barw, color='r', linestyle='--')
ax4.set_xlabel('Time step')
ax4.set_ylabel('Disturbance')
ax4.set_title('Actual Disturbance')
ax4.grid(True)
ax4.legend()

plt.suptitle(f'Robust ADF-MPC Results\n$N={N}, p={p}, \\bar{{w}}={barw}$', fontsize=12)
plt.tight_layout()
plt.savefig('mpc_robust_fixed.png', dpi=150, bbox_inches='tight')
print("\nPlot saved as mpc_robust_fixed.png")
plt.show()