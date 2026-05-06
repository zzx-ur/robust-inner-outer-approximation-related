"""
MPC Prediction Trajectory Visualizer

Load simulation result, select any time step, and plot the MPC predicted trajectory
at that step alongside the actual trajectory and constraints.

Usage:
    python visualize_prediction.py              # auto load latest result, interactive step selection
    python visualize_prediction.py --step 5     # directly plot step 5
    python visualize_prediction.py --file <path> --step 3
    python visualize_prediction.py --all        # plot all steps

Author: Symbolic Control Toolbox
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import argparse
import glob
import os
import json

# ============================================================================
# Font settings
# ============================================================================

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# Data loading
# ============================================================================

def load_result(file_path: str) -> dict:
    """Load simulation result from JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    result = {
        'x_traj': np.array(data['x_traj']),
        'u_traj': np.array(data['u_traj']),
        'costs': np.array(data['costs']),
        'selected_j': data['selected_j'],
        'num_steps': data['num_steps'],
        'final_state': np.array(data['final_state']),
        'initial_state': np.array(data['initial_state']),
        'x_ref': np.array(data['x_ref']),
        'predicted_trajs': data.get('predicted_trajs', []),
        # Load parameters from log
        'shrink_ratio_constraint': data['params']['shrink_ratio_constraint'],
        'smaller_region_lb': np.array(data['params']['smaller_region_lb']),
        'smaller_region_ub': np.array(data['params']['smaller_region_ub']),
        'bigger_region_lb': np.array(data['params']['bigger_region_lb']),
        'bigger_region_ub': np.array(data['params']['bigger_region_ub']),
        'axis_limits': data['params'].get('axis_limits', [-3.5, 3.5, -3.5, 3.5])
    }
    return result


def find_latest_result(log_dir: str = 'logs') -> str:
    """Find the most recent result JSON file"""
    files = glob.glob(os.path.join(log_dir, '*_result.json'))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


# ============================================================================
# Drawing helpers (shared with visualize_mpc.py)
# ============================================================================

def draw_feasible_region(ax, axis_limits):
    X1, X2 = np.meshgrid(
        np.linspace(axis_limits[0], axis_limits[1], 200),
        np.linspace(axis_limits[2], axis_limits[3], 200)
    )
    feasible = (X1**2 - X2**2 <= 4) & (4*X2**2 - X1**2 <= 16)
    ax.contourf(X1, X2, feasible.astype(float),
                levels=[0.5, 1.5], colors=[[0.9, 0.9, 0.9]], alpha=0.8)
    return patches.Patch(facecolor=[0.9, 0.9, 0.9], edgecolor='none',
                         label='Feasible Region $\mathcal{X}$')


def draw_constraint_boundary(ax, shrink_ratio, axis_limits, color, linestyle, linewidth, label):
    r = shrink_ratio
    t = np.linspace(-2, 2, 300)

    curves = [
        (2*r*np.cosh(t),  2*r*np.sinh(t)),
        (-2*r*np.cosh(t), 2*r*np.sinh(t)),
        (4*r*np.sinh(t),  2*r*np.cosh(t)),
        (4*r*np.sinh(t), -2*r*np.cosh(t)),
    ]
    x1_lim, x2_lim = axis_limits[:2], axis_limits[2:]
    for x1c, x2c in curves:
        mask = ((x1c >= x1_lim[0]) & (x1c <= x1_lim[1]) &
                (x2c >= x2_lim[0]) & (x2c <= x2_lim[1]))
        if np.any(mask):
            ax.plot(x1c[mask], x2c[mask], color=color, linestyle=linestyle,
                    linewidth=linewidth, alpha=0.9)

    return plt.Line2D([0], [0], color=color, linestyle=linestyle,
                      linewidth=linewidth, label=label)


def draw_regions(ax, bigger_region_lb, bigger_region_ub, smaller_region_lb, smaller_region_ub):
    ax.add_patch(patches.Rectangle(
        (bigger_region_lb[0], bigger_region_lb[1]),
        bigger_region_ub[0]-bigger_region_lb[0], bigger_region_ub[1]-bigger_region_lb[1],
        fill=False, edgecolor='blue', linewidth=2, linestyle='-'))
    ax.add_patch(patches.Rectangle(
        (smaller_region_lb[0], smaller_region_lb[1]),
        smaller_region_ub[0]-smaller_region_lb[0], smaller_region_ub[1]-smaller_region_lb[1],
        fill=True, facecolor='cyan', alpha=0.2,
        edgecolor='cyan', linewidth=2, linestyle='--'))
    return (
        plt.Line2D([0], [0], color='blue', linestyle='-', linewidth=2, label='biggerRegion'),
        plt.Line2D([0], [0], color='cyan', linestyle='--', linewidth=2, label='smallerRegion')
    )


# ============================================================================
# Main plot function
# ============================================================================

def plot_step(result: dict, step: int, save_path: str = None):
    """
    Plot MPC prediction at a given time step.

    Shows:
    - Full actual trajectory (faded)
    - Actual trajectory up to current step (solid)
    - MPC predicted trajectory from current step (dashed with markers)
    - Current state (highlighted)
    - Target reference point
    - Constraint boundaries and regions
    """
    x_traj = result['x_traj']           # shape (num_steps+1, 3)
    predicted_trajs = result['predicted_trajs']   # list of lists, len = num_steps
    x_ref = result['x_ref']
    num_steps = result['num_steps']
    
    # Load parameters from result
    SHRINK_RATIO_CONSTRAINT = result['shrink_ratio_constraint']
    SMALLER_REGION_LB = result['smaller_region_lb']
    SMALLER_REGION_UB = result['smaller_region_ub']
    BIGGER_REGION_LB = result['bigger_region_lb']
    BIGGER_REGION_UB = result['bigger_region_ub']
    AXIS_LIMITS = result['axis_limits']

    if len(predicted_trajs) == 0:
        print("No prediction trajectory data found. Please re-run mpc_controller.py to regenerate results.")
        return None

    if step < 0 or step >= num_steps:
        print(f"Step must be in range [0, {num_steps - 1}], got {step}.")
        return None

    pred = np.array(predicted_trajs[step])   # shape: (total_horizon+1, 3)
    x_current = x_traj[step]

    fig, ax = plt.subplots(figsize=(10, 9))
    handles = []

    # Feasible region
    h = draw_feasible_region(ax, AXIS_LIMITS)
    handles.append(h)

    # True constraint boundary - solid red
    h = draw_constraint_boundary(ax, shrink_ratio=1.0, axis_limits=AXIS_LIMITS,
                                 color='crimson', linestyle='-', linewidth=2.0,
                                 label='True Constraint (stateConstraint)')
    handles.append(h)

    # MPC shrunk constraint boundary - dashed orange
    h = draw_constraint_boundary(ax, shrink_ratio=SHRINK_RATIO_CONSTRAINT, axis_limits=AXIS_LIMITS,
                                 color='darkorange', linestyle='--', linewidth=1.8,
                                 label=f'Shrunk Constraint (r={SHRINK_RATIO_CONSTRAINT})')
    handles.append(h)

    # Regions
    h_bigger, h_smaller = draw_regions(ax, BIGGER_REGION_LB, BIGGER_REGION_UB, 
                                       SMALLER_REGION_LB, SMALLER_REGION_UB)
    handles.extend([h_bigger, h_smaller])

    # Full actual trajectory (faded gray)
    ax.plot(x_traj[:, 0], x_traj[:, 1], '-', color='lightgray',
            linewidth=1.2, zorder=2)

    # Actual trajectory up to current step (solid magenta)
    ax.plot(x_traj[:step+1, 0], x_traj[:step+1, 1],
            'm-s', linewidth=1.8, markersize=5, zorder=3)
    handles.append(plt.Line2D([0], [0], color='m', linestyle='-', marker='s',
                              markersize=5, label='Actual Trajectory (past)'))

    # MPC predicted trajectory from current step (dashed green with circles)
    ax.plot(pred[:, 0], pred[:, 1],
            'g--o', linewidth=1.8, markersize=5, zorder=4)
    handles.append(plt.Line2D([0], [0], color='g', linestyle='--', marker='o',
                              markersize=5, label=f'MPC Prediction (horizon={len(pred)-1})'))

    # Current state (large red dot)
    ax.plot(x_current[0], x_current[1], 'ro', markersize=14,
            markerfacecolor='red', zorder=5)
    ax.text(x_current[0] + 0.15, x_current[1] + 0.15,
            f'Step {step}', fontsize=10, fontweight='bold', color='red')
    handles.append(plt.Line2D([0], [0], color='red', marker='o', linestyle='None',
                              markersize=10, markerfacecolor='red',
                              label=f'Current State (step={step})'))

    # Start point
    x0 = result['initial_state']
    ax.plot(x0[0], x0[1], 'ko', markersize=10, markerfacecolor='black', zorder=5)
    ax.text(x0[0] + 0.15, x0[1] + 0.15, 'Start', fontsize=9, fontweight='bold')
    handles.append(plt.Line2D([0], [0], color='k', marker='o', linestyle='None',
                              markersize=8, markerfacecolor='k', label='Start'))

    # Target reference point
    ax.plot(x_ref[0], x_ref[1], 'g*', markersize=18, markerfacecolor='green', zorder=5)
    ax.text(x_ref[0] + 0.15, x_ref[1] - 0.3,
            f'Target ({x_ref[0]:.1f}, {x_ref[1]:.1f})',
            fontsize=10, fontweight='bold', color='green')
    handles.append(plt.Line2D([0], [0], color='green', marker='*', linestyle='None',
                              markersize=12, markerfacecolor='green',
                              label=f'Target $x_{{ref}}$'))

    # Axis settings
    ax.set_xlim(AXIS_LIMITS[:2])
    ax.set_ylim(AXIS_LIMITS[2:])
    ax.set_aspect('equal')
    ax.set_xlabel('$x_1$', fontsize=12)
    ax.set_ylabel('$x_2$', fontsize=12)
    ax.set_title(f'MPC Prediction at Step {step} / {num_steps - 1}', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(handles=handles, loc='upper left', fontsize=9,
              bbox_to_anchor=(0.0, 1.02), ncol=2)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")

    plt.show()
    return fig


def interactive_select(result: dict, save_dir: str = None):
    """Interactively select a time step from terminal input"""
    num_steps = result['num_steps']
    print(f"\nSimulation has {num_steps} steps (0 ~ {num_steps - 1}).")
    print("Enter step number to visualize, or 'q' to quit.")

    while True:
        user_input = input("Step: ").strip()
        if user_input.lower() == 'q':
            break
        try:
            step = int(user_input)
        except ValueError:
            print("Invalid input, please enter an integer.")
            continue

        save_path = None
        if save_dir:
            save_path = os.path.join(save_dir, f'prediction_step{step:03d}.png')

        plot_step(result, step, save_path=save_path)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MPC Prediction Trajectory Visualizer')
    parser.add_argument('--file', '-f', type=str, help='Path to result JSON file')
    parser.add_argument('--step', '-s', type=int, default=None,
                        help='Time step to visualize (default: interactive)')
    parser.add_argument('--all', '-a', action='store_true',
                        help='Plot all steps sequentially')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save figures')
    args = parser.parse_args()

    # Find result file
    result_file = args.file or find_latest_result()
    if result_file is None or not os.path.exists(result_file):
        print("Error: No result file found. Run mpc_controller.py first.")
        exit(1)

    print(f"Loading: {result_file}")
    result = load_result(result_file)
    print(f"Loaded {result['num_steps']} steps.")

    if len(result['predicted_trajs']) == 0:
        print("Warning: No prediction data in this file.")
        print("Please re-run mpc_controller.py to regenerate results with prediction trajectories.")
        exit(1)

    save_dir = None
    if not args.no_save:
        save_dir = os.path.dirname(result_file)

    if args.all:
        for step in range(result['num_steps']):
            save_path = os.path.join(save_dir, f'prediction_step{step:03d}.png') if save_dir else None
            plot_step(result, step, save_path=save_path)
    elif args.step is not None:
        save_path = os.path.join(save_dir, f'prediction_step{args.step:03d}.png') if save_dir else None
        plot_step(result, args.step, save_path=save_path)
    else:
        interactive_select(result, save_dir=save_dir)
