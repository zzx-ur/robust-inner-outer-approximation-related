import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import re

# ==========================================
# Configuration: Select which step to visualize
# ==========================================
TARGET_STEP = 7 # Change this to visualize different time steps

# Log file paths
LOG_WITH_L = 'mpc_robust_fixed_log.txt'
LOG_WITHOUT_L = 'mpc_robust_L0_log.txt'


def check_feasibility(content):
    """Check if the MPC problem was feasible from log content"""
    # Check total simulation steps
    match = re.search(r"Total simulation steps: (\d+)", content)
    total_steps = int(match.group(1)) if match else 0
    
    # Check if INFEASIBLE appears
    if "INFEASIBLE" in content:
        match = re.search(r"STEP (\d+).*?INFEASIBLE", content, re.DOTALL)
        infeas_step = int(match.group(1)) if match else 0
        return False, infeas_step, total_steps
    return True, -1, total_steps


def parse_system_parameters(content):
    """Extract system parameters from log file content"""
    params = {}
    
    # Extract matrix A
    m = re.search(r"A = \n\[\[([\d.\s]+)\]\n \[([\d.\s]+)\]\]", content)
    if m:
        row1 = [float(x) for x in m.group(1).split()]
        row2 = [float(x) for x in m.group(2).split()]
        params['A'] = np.array([row1, row2])
    
    # Extract matrix B
    m = re.search(r"B = \n\[\[([\d.\s]+)\]\n \[([\d.\s]+)\]\]", content)
    if m:
        params['B'] = np.array([[float(m.group(1))], [float(m.group(2))]])
    
    # Extract matrix E
    m = re.search(r"E = \n\[\[([\d]+)\]\n \[([\d]+)\]\]", content)
    if m:
        params['E'] = np.array([[float(m.group(1))], [float(m.group(2))]])
    
    # Extract disturbance bound barw
    m = re.search(r"Disturbance bound: \|w\| <= ([\d.]+)", content)
    if m:
        params['barw'] = float(m.group(1))
    
    # Extract state constraints x_max
    m = re.search(r"State constraints: \|x\| <= \[([\d.\s]+)\]", content)
    if m:
        params['x_max'] = np.array([float(x) for x in m.group(1).split()])
    
    # Extract terminal set omega_bound
    m = re.search(r"Terminal set Omega: \|x\| <= \[([\d.\s]+)\]", content)
    if m:
        params['omega_bound'] = np.array([float(x) for x in m.group(1).split()])
    
    # Extract initial state
    m = re.search(r"Initial state x0 = \[([^\]]+)\]", content)
    if m:
        params['x0'] = np.array([float(x) for x in m.group(1).split()])
    
    return params


def parse_step_data(content, target_step):
    """Parse data for a specific step from log content"""
    step_str = f"STEP {target_step:02d}"
    step_idx = content.find(step_str)
    
    if step_idx == -1:
        return None
    
    next_step_idx = content.find(f"STEP {target_step+1:02d}", step_idx)
    if next_step_idx == -1:
        next_step_idx = len(content)
    
    block = content[step_idx:next_step_idx]
    
    data = {}
    
    # Current state
    m = re.search(r"Current state: x = \[\s*([\d.-]+),\s*([\d.-]+)\]", block)
    if m:
        data['current_state'] = np.array([float(m.group(1)), float(m.group(2))])
    
    # Optimal horizon
    m = re.search(r"Optimal horizon: N\+j = (\d+)", block)
    data['horizon'] = int(m.group(1)) if m else 0
    
    # Optimal cost
    m = re.search(r"Optimal cost: ([\d.]+)", block)
    data['cost'] = float(m.group(1)) if m else 0
    
    # Applied control
    m = re.search(r"Applied control: u_0 = v_0 = ([\d.-]+)", block)
    data['u0'] = float(m.group(1)) if m else 0
    
    # Predicted nominal state trajectory
    states = []
    if "Predicted Nominal State Trajectory X_k" in block:
        state_section = block.split("Predicted Nominal State Trajectory X_k")[1].split("Feedback Gain Matrix")[0]
        for line in state_section.split('\n'):
            parts = [p.strip() for p in line.split('|')]
            if len(parts) == 3:
                try:
                    states.append([float(parts[1]), float(parts[2])])
                except ValueError:
                    pass
    data['predicted_states'] = np.array(states) if states else np.array([])
    
    # Feedback gain matrix L (read from log, not computed)
    H = data['horizon']
    L = np.zeros((H, H))
    if "Feedback Gain Matrix L" in block:
        l_section = block.split("Feedback Gain Matrix L")[1].split("Actual System Evolution")[0]
        for line in l_section.split('\n'):
            mm = re.search(r"\(\s*(\d+),\s*(\d+)\)\s*\|\s*([-.\d]+)", line)
            if mm:
                i, j, val = int(mm.group(1)), int(mm.group(2)), float(mm.group(3))
                if i < H and j < H:
                    L[i, j] = val
    data['L'] = L
    
    return data


def get_zonotope_vertices(center, generators):
    """Compute Zonotope vertices from generators"""
    if len(generators) == 0:
        return np.array([center])
    vecs = np.vstack((generators, -generators))
    angles = np.arctan2(vecs[:, 1], vecs[:, 0])
    order = np.argsort(angles)
    sorted_vecs = vecs[order]
    path = np.vstack([[0,0], np.cumsum(sorted_vecs, axis=0)])
    path_center = (np.max(path, axis=0) + np.min(path, axis=0)) / 2.0
    return path - path_center + center


def compute_zonotope_generators(A, B, E, L, barw, i):
    """Compute Zonotope generators for step i using the L matrix from log"""
    generators = []
    for j in range(i):
        term1 = np.linalg.matrix_power(A, i - j - 1) @ E
        term2 = np.zeros((2, 1))
        for l in range(j + 1, i):
            term2 += np.linalg.matrix_power(A, i - l - 1) @ B * L[l, j]
        C_ij = term1 + term2
        generators.append((C_ij * barw).flatten())
    return np.array(generators) if generators else np.array([])


def compute_constraint_tightening(A, B, E, L, barw, i):
    """
    Compute constraint tightening at step i (sum of |C_ij| * barw)
    This is the margin used in MPC constraints
    """
    total_tightening = np.zeros(2)
    for j in range(i):
        term1 = np.linalg.matrix_power(A, i - j - 1) @ E
        term2 = np.zeros((2, 1))
        for l in range(j + 1, i):
            term2 += np.linalg.matrix_power(A, i - l - 1) @ B * L[l, j]
        C_ij = term1 + term2
        total_tightening += np.abs(C_ij.flatten()) * barw
    return total_tightening


def plot_two_logs_comparison(file_with_L, file_without_L, target_step):
    """
    Compare two log files: one with L feedback and one without (L=0).
    All data is read from log files, no simulation parameters are set.
    """
    # Read both log files
    with open(file_with_L, 'r', encoding='utf-8') as f:
        content_with_L = f.read()
    with open(file_without_L, 'r', encoding='utf-8') as f:
        content_without_L = f.read()
    
    # Parse system parameters
    params_with_L = parse_system_parameters(content_with_L)
    params_without_L = parse_system_parameters(content_without_L)
    
    # Check feasibility
    feasible_with_L, infeas_step_with, total_steps_with = check_feasibility(content_with_L)
    feasible_without_L, infeas_step_without, total_steps_without = check_feasibility(content_without_L)
    
    # Print summary
    print("=" * 70)
    print("COMPARISON: With L Feedback vs Without L (L=0)")
    print("=" * 70)
    print(f"\nDisturbance bound: |w| <= {params_with_L.get('barw', 'N/A')}")
    print(f"Initial state: x0 = {params_with_L.get('x0', 'N/A')}")
    print(f"State constraints: |x| <= {params_with_L.get('x_max', 'N/A')}")
    print(f"Terminal set: |x| <= {params_with_L.get('omega_bound', 'N/A')}")
    print()
    print(f"With L Feedback:")
    print(f"  - Feasible: {feasible_with_L}")
    print(f"  - Total simulation steps: {total_steps_with}")
    if not feasible_with_L:
        print(f"  - Became infeasible at step: {infeas_step_with}")
    print()
    print(f"Without L (L=0):")
    print(f"  - Feasible: {feasible_without_L}")
    print(f"  - Total simulation steps: {total_steps_without}")
    if not feasible_without_L:
        print(f"  - Became infeasible at step: {infeas_step_without}")
    print()
    
    if feasible_with_L and not feasible_without_L:
        print("*** KEY FINDING: L feedback EXPANDS the feasible region! ***")
        print("*** The initial state is only feasible WITH affine disturbance feedback ***")
    
    # Parse step data (only if feasible at that step)
    data_with_L = parse_step_data(content_with_L, target_step) if feasible_with_L else None
    # Fix: when feasible, infeas_step_without=-1, so we should not check target_step < infeas_step_without
    if feasible_without_L:
        data_without_L = parse_step_data(content_without_L, target_step)
    elif target_step < infeas_step_without:
        data_without_L = parse_step_data(content_without_L, target_step)
    else:
        data_without_L = None
    
    # Get system matrices
    A = params_with_L['A']
    B = params_with_L['B']
    E = params_with_L['E']
    barw = params_with_L['barw']
    x_max = params_with_L['x_max']
    omega_bound = params_with_L['omega_bound']
    x0 = params_with_L['x0']
    
    # Create figure - 1 row, 2 columns for larger plots
    fig = plt.figure(figsize=(16, 7))
    
    # ===== Plot 1: L Matrix Visualization (larger) =====
    ax1 = fig.add_subplot(1, 2, 1)
    
    if data_with_L is not None:
        L = data_with_L['L']
        H = data_with_L['horizon']
        
        # Count non-zero elements
        nonzero_mask = np.abs(L) > 1e-6
        nonzero_count = np.sum(nonzero_mask)
        
        if np.max(np.abs(L)) > 0:
            vmax = np.max(np.abs(L))
            im = ax1.imshow(L, cmap='RdBu_r', aspect='auto', vmin=-vmax, vmax=vmax)
            plt.colorbar(im, ax=ax1, label='L value')
        else:
            ax1.imshow(L, cmap='gray', aspect='auto')
            ax1.text(H/2, H/2, 'All zeros', ha='center', va='center', fontsize=14)
        
        ax1.set_xlabel('Past disturbance index $j$', fontsize=11)
        ax1.set_ylabel('Control index $k$', fontsize=11)
        ax1.set_title(f'Feedback Matrix L at Step {target_step} (from log)\nNon-zero: {nonzero_count}, Horizon: {H}', fontsize=11)
        
        # Print L values
        print(f"\n--- L Matrix at Step {target_step} (from with-L log) ---")
        print(f"Horizon: {H}, Non-zero elements: {nonzero_count}")
        if nonzero_count > 0:
            print(f"{'(k,j)':>8} | {'L[k,j]':>12}")
            print("-" * 25)
            for k in range(H):
                for j in range(k):
                    if abs(L[k, j]) > 1e-6:
                        print(f"({k:>2},{j:>2}) | {L[k, j]:>12.6f}")
    else:
        ax1.text(0.5, 0.5, f'No data at step {target_step}\n(with-L log)', 
                ha='center', va='center', fontsize=12, transform=ax1.transAxes)
        ax1.set_title('L Matrix (no data)')
    
    # ===== Plot 2: Constraint Tightening Comparison (larger) =====
    ax2 = fig.add_subplot(1, 2, 2)
    
    if data_with_L is not None:
        H = data_with_L['horizon']
        L_with = data_with_L['L']
        
        # Compute constraint tightening for with-L case (using L from log)
        tightening_with_x1 = []
        tightening_with_x2 = []
        for i in range(1, min(H+1, len(data_with_L['predicted_states']))):
            ct = compute_constraint_tightening(A, B, E, L_with, barw, i)
            tightening_with_x1.append(ct[0])
            tightening_with_x2.append(ct[1])
        
        # Compute constraint tightening for L=0 case (theoretical)
        L_zero = np.zeros((H, H))
        tightening_zero_x1 = []
        tightening_zero_x2 = []
        for i in range(1, min(H+1, len(data_with_L['predicted_states']))):
            ct = compute_constraint_tightening(A, B, E, L_zero, barw, i)
            tightening_zero_x1.append(ct[0])
            tightening_zero_x2.append(ct[1])
        
        steps = list(range(1, len(tightening_with_x1) + 1))
        
        width = 0.35
        x = np.arange(len(steps))
        
        # Total tightening (x1 + x2)
        total_with = np.array(tightening_with_x1) + np.array(tightening_with_x2)
        total_zero = np.array(tightening_zero_x1) + np.array(tightening_zero_x2)
        
        ax2.bar(x - width/2, total_zero, width, label='L=0 (no feedback)', color='salmon', edgecolor='darkred')
        ax2.bar(x + width/2, total_with, width, label='With L (from log)', color='royalblue', edgecolor='darkblue')
            
        ax2.set_xlabel('Prediction Step $k$', fontsize=12)
        ax2.set_ylabel('Constraint Tightening (sum of $|C_{kj}|\cdot\\bar{w}$)', fontsize=12)
        ax2.set_title(f'Constraint Tightening Comparison\n$\\bar{{w}}={barw}$', fontsize=13)
        ax2.set_xticks(x)
        ax2.set_xticklabels(steps)
        ax2.legend(fontsize=10)
        ax2.grid(True, axis='y', linestyle=':')
            
        # Add reduction percentage annotations
        for i, (v0, v1) in enumerate(zip(total_zero, total_with)):
            reduction = (v0 - v1) / v0 * 100 if v0 > 0 else 0
            if reduction > 0:
                ax2.annotate(f'-{reduction:.0f}%', xy=(x[i] + width/2, v1), 
                            ha='center', va='bottom', fontsize=9, color='green')
    else:
        ax2.text(0.5, 0.5, 'No data available', ha='center', va='center', 
                fontsize=12, transform=ax2.transAxes)
        
    # Print summary info to console instead of plot
    print("\n" + "="*60)
    print(f"SUMMARY (Step {target_step})")
    print("="*60)
    print(f"Disturbance bound: |w| <= {barw}")
    print(f"State constraints: |x| <= {x_max}")
    print(f"Terminal set: |x| <= {omega_bound}")
    print(f"Initial state: x0 = {x0}")
    print()
    print(f"WITH L Feedback: Feasible={feasible_with_L}, Steps={total_steps_with}")
    if data_with_L is not None:
        print(f"  Cost: {data_with_L['cost']:.4f}, Horizon: {data_with_L['horizon']}")
    print(f"WITHOUT L (L=0): Feasible={feasible_without_L}, Steps={total_steps_without}")
    if data_without_L is not None:
        print(f"  Cost: {data_without_L['cost']:.4f}, Horizon: {data_without_L['horizon']}")
        
    plt.suptitle(f'Two Logs Comparison at Step {target_step}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('two_logs_comparison.pdf', bbox_inches='tight')
    plt.show()
    
    print(f"\nFigure saved: two_logs_comparison.pdf")


def plot_tube_comparison_from_logs(file_with_L, file_without_L, target_step):
    """
    Compare tubes from two log files.
    Tube is computed using L matrix READ FROM each log file.
    """
    # Read both log files
    with open(file_with_L, 'r', encoding='utf-8') as f:
        content_with_L = f.read()
    with open(file_without_L, 'r', encoding='utf-8') as f:
        content_without_L = f.read()
    
    # Parse system parameters
    params = parse_system_parameters(content_with_L)
    A = params['A']
    B = params['B']
    E = params['E']
    barw = params['barw']
    x_max = params['x_max']
    omega_bound = params['omega_bound']
    
    # Check feasibility
    feasible_with_L, _, _ = check_feasibility(content_with_L)
    feasible_without_L, infeas_step_without, _ = check_feasibility(content_without_L)
    
    # Parse step data
    data_with_L = parse_step_data(content_with_L, target_step) if feasible_with_L else None
    # Fix: when feasible, infeas_step_without=-1, so we should not check target_step < infeas_step_without
    if feasible_without_L:
        data_without_L = parse_step_data(content_without_L, target_step)
    elif target_step < infeas_step_without:
        data_without_L = parse_step_data(content_without_L, target_step)
    else:
        data_without_L = None
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # ===== Left: Tube with L=0 (from L=0 log) =====
    ax1 = axes[0]
    
    rect_constr1 = Rectangle((-x_max[0], -x_max[1]), 2*x_max[0], 2*x_max[1],
                             linewidth=1.5, edgecolor='k', facecolor='none', 
                             linestyle='--', label='Constraint $\\mathbb{X}$')
    rect_omega1 = Rectangle((-omega_bound[0], -omega_bound[1]), 2*omega_bound[0], 2*omega_bound[1],
                            linewidth=1.5, edgecolor='g', facecolor='g', alpha=0.2, 
                            label='Terminal $\\Omega$')
    ax1.add_patch(rect_constr1)
    ax1.add_patch(rect_omega1)
    
    if data_without_L is not None and len(data_without_L['predicted_states']) > 0:
        states = data_without_L['predicted_states']
        L_from_log = data_without_L['L']  # L matrix from L=0 log (should be zeros)
        
        for i in range(len(states)):
            if i == 0:
                ax1.plot(states[0, 0], states[0, 1], 'ro', markersize=6, label='Current State')
                continue
            
            # Compute tube using L from log
            generators = compute_zonotope_generators(A, B, E, L_from_log, barw, i)
            if len(generators) > 0:
                vertices = get_zonotope_vertices(states[i], generators)
                poly = Polygon(vertices, closed=True, facecolor='salmon', alpha=0.4, 
                              edgecolor='darkred', linewidth=1)
                if i == 1:
                    poly.set_label('Tube (L from log)')
                ax1.add_patch(poly)
            ax1.plot(states[i, 0], states[i, 1], 'k.', markersize=4)
        
        ax1.plot(states[:, 0], states[:, 1], 'k-', alpha=0.5, label='Nominal Traj.')
        
        min_x, max_x = np.min(states[:, 0]), np.max(states[:, 0])
        min_y, max_y = np.min(states[:, 1]), np.max(states[:, 1])
        ax1.set_xlim(min(min_x - 1, -omega_bound[0]-1), max(max_x + 1, omega_bound[0]+1))
        ax1.set_ylim(min(min_y - 1, -omega_bound[1]-1), max(max_y + 1, omega_bound[1]+1))
        ax1.set_title(f'L=0 Version at Step {target_step}\n(L matrix from log: all zeros)', fontsize=11)
    else:
        ax1.text(0.5, 0.5, f'L=0 Version INFEASIBLE\nat step {infeas_step_without}\n(No data at step {target_step})', 
                ha='center', va='center', fontsize=12, color='red', fontweight='bold',
                transform=ax1.transAxes)
        ax1.set_xlim(-x_max[0]-1, x_max[0]+1)
        ax1.set_ylim(-x_max[1]-1, x_max[1]+1)
        ax1.set_title(f'L=0 Version: INFEASIBLE', fontsize=11, color='red')
    
    ax1.set_xlabel('$x_1$', fontsize=11)
    ax1.set_ylabel('$x_2$', fontsize=11)
    ax1.legend(loc='best', fontsize=8)
    ax1.grid(True, linestyle=':')
    ax1.set_aspect('equal', adjustable='box')
    
    # ===== Right: Tube with L (from with-L log) =====
    ax2 = axes[1]
    
    rect_constr2 = Rectangle((-x_max[0], -x_max[1]), 2*x_max[0], 2*x_max[1],
                             linewidth=1.5, edgecolor='k', facecolor='none', 
                             linestyle='--', label='Constraint $\\mathbb{X}$')
    rect_omega2 = Rectangle((-omega_bound[0], -omega_bound[1]), 2*omega_bound[0], 2*omega_bound[1],
                            linewidth=1.5, edgecolor='g', facecolor='g', alpha=0.2, 
                            label='Terminal $\\Omega$')
    ax2.add_patch(rect_constr2)
    ax2.add_patch(rect_omega2)
    
    if data_with_L is not None and len(data_with_L['predicted_states']) > 0:
        states = data_with_L['predicted_states']
        L_from_log = data_with_L['L']  # L matrix from with-L log
        
        for i in range(len(states)):
            if i == 0:
                ax2.plot(states[0, 0], states[0, 1], 'ro', markersize=6, label='Current State')
                continue
            
            # Compute tube using L from log
            generators = compute_zonotope_generators(A, B, E, L_from_log, barw, i)
            if len(generators) > 0:
                vertices = get_zonotope_vertices(states[i], generators)
                poly = Polygon(vertices, closed=True, facecolor='royalblue', alpha=0.4, 
                              edgecolor='darkblue', linewidth=1)
                if i == 1:
                    poly.set_label('Tube (L from log)')
                ax2.add_patch(poly)
            ax2.plot(states[i, 0], states[i, 1], 'k.', markersize=4)
        
        ax2.plot(states[:, 0], states[:, 1], 'k-', alpha=0.5, label='Nominal Traj.')
        
        min_x, max_x = np.min(states[:, 0]), np.max(states[:, 0])
        min_y, max_y = np.min(states[:, 1]), np.max(states[:, 1])
        ax2.set_xlim(min(min_x - 1, -omega_bound[0]-1), max(max_x + 1, omega_bound[0]+1))
        ax2.set_ylim(min(min_y - 1, -omega_bound[1]-1), max(max_y + 1, omega_bound[1]+1))
        
        nonzero_L = np.sum(np.abs(L_from_log) > 1e-6)
        ax2.set_title(f'With L Version at Step {target_step}\n(L from log: {nonzero_L} non-zero)', fontsize=11)
    else:
        ax2.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=12,
                transform=ax2.transAxes)
    
    ax2.set_xlabel('$x_1$', fontsize=11)
    ax2.set_ylabel('$x_2$', fontsize=11)
    ax2.legend(loc='best', fontsize=8)
    ax2.grid(True, linestyle=':')
    ax2.set_aspect('equal', adjustable='box')
    
    plt.suptitle(f'Tube Comparison at Step {target_step} (L matrices read from log files)\n$\\bar{{w}}={barw}$', 
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    # plt.savefig('tube_comparison_from_logs.png', dpi=200, bbox_inches='tight')
    plt.savefig('tube_comparison_from_logs.pdf', bbox_inches='tight')
    plt.show()
    
    print(f"\nFigure saved: tube_comparison_from_logs.png")
    print(f"Figure saved: tube_comparison_from_logs.pdf")


# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(f"Tube Visualization - Comparing Two Log Files")
    print(f"Target Step: {TARGET_STEP}")
    print(f"Log with L: {LOG_WITH_L}")
    print(f"Log without L: {LOG_WITHOUT_L}")
    print("=" * 70)
    
    # Compare two log files
    plot_two_logs_comparison(LOG_WITH_L, LOG_WITHOUT_L, TARGET_STEP)
    
    # Tube comparison from logs
    plot_tube_comparison_from_logs(LOG_WITH_L, LOG_WITHOUT_L, TARGET_STEP)
