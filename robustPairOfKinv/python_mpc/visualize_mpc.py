"""
MPC 仿真结果可视化

功能: 加载 mpc_controller.py 生成的仿真结果并绘图
运行: python visualize_mpc.py [--file <结果文件>] [--latest]

作者: Symbolic Control Toolbox
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import argparse
import glob
import os
import json

# ============================================================================
# 图形参数
# ============================================================================
FIGURE_SIZE = (10, 9)
AXIS_LIMITS = [-3.5, 3.5, -3.5, 3.5]
LOG_DIR = 'logs'

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 数据加载函数
# ============================================================================

def load_result(file_path: str) -> dict:
    """从 JSON 文件加载仿真结果"""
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
        'x_ref': np.array(data['x_ref'])  # 从文件加载参考点
    }
    
    # 从数据中推断参数
    if 'params' in data:
        params = data['params']
        result['u_lb'] = np.array(params.get('u_lb', [0.20, -1.0]))
        result['u_ub'] = np.array(params.get('u_ub', [1.0, 1.0]))
        result['shrink_ratio'] = params.get('shrink_ratio_constraint', 0.9)
        result['smaller_region_lb'] = np.array(params.get('smaller_region_lb', [-0.6, -0.6]))
        result['smaller_region_ub'] = np.array(params.get('smaller_region_ub', [0.6, 0.6]))
        result['bigger_region_lb'] = np.array(params.get('bigger_region_lb', [-1.0, -1.0]))
        result['bigger_region_ub'] = np.array(params.get('bigger_region_ub', [1.0, 1.0]))
    else:
        # 如果日志中没有 params 字段，使用默认值
        result['u_lb'] = np.array([0.20, -1.0])
        result['u_ub'] = np.array([1.0, 1.0])
        result['shrink_ratio'] = 0.9
        result['smaller_region_lb'] = np.array([-0.6, -0.6])
        result['smaller_region_ub'] = np.array([0.6, 0.6])
        result['bigger_region_lb'] = np.array([-1.0, -1.0])
        result['bigger_region_ub'] = np.array([1.0, 1.0])
    
    return result


def find_latest_result(log_dir: str = LOG_DIR) -> str:
    """查找最新的仿真结果文件"""
    pattern = os.path.join(log_dir, '*_result.json')
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=os.path.getmtime)


# ============================================================================
# 绘图函数
# ============================================================================

def plot_feasible_region(ax):
    """绘制可行域 (满足原始约束的区域)"""
    X1, X2 = np.meshgrid(
        np.linspace(AXIS_LIMITS[0], AXIS_LIMITS[1], 200),
        np.linspace(AXIS_LIMITS[2], AXIS_LIMITS[3], 200)
    )
    
    # 原始约束: x1^2 - x2^2 <= 4, 4*x2^2 - x1^2 <= 16
    constraint1 = X1**2 - X2**2 <= 4
    constraint2 = 4*X2**2 - X1**2 <= 16
    feasible_region = constraint1 & constraint2
    
    ax.contourf(X1, X2, feasible_region.astype(float), 
                levels=[0.5, 1.5], colors=[[0.9, 0.9, 0.9]], alpha=0.8)
    
    return patches.Patch(facecolor=[0.9, 0.9, 0.9], edgecolor='none', 
                        label='可行域 $\\mathcal{X}$')


def plot_constraint_boundary(ax, shrink_ratio, color, linestyle, linewidth, label):
    """
    绘制约束边界 (使用参数化曲线)
    
    shrink_ratio=1.0: 真实约束 (stateConstraint)
    shrink_ratio<1.0: MPC使用的缩小约束 (shrunkConstraint)
    """
    r = shrink_ratio
    t = np.linspace(-2, 2, 300)
    
    # 约束1: x1^2 - x2^2 = 4*r^2
    c1_x1_pos = 2 * r * np.cosh(t)
    c1_x1_neg = -2 * r * np.cosh(t)
    c1_x2 = 2 * r * np.sinh(t)
    
    # 约束2: 4*x2^2 - x1^2 = 16*r^2
    c2_x1 = 4 * r * np.sinh(t)
    c2_x2_pos = 2 * r * np.cosh(t)
    c2_x2_neg = -2 * r * np.cosh(t)
    
    x1_lim, x2_lim = AXIS_LIMITS[:2], AXIS_LIMITS[2:]
    
    def draw(x1, x2):
        mask = (x1 >= x1_lim[0]) & (x1 <= x1_lim[1]) & (x2 >= x2_lim[0]) & (x2 <= x2_lim[1])
        if np.any(mask):
            ax.plot(x1[mask], x2[mask], color=color, linestyle=linestyle, 
                   linewidth=linewidth, alpha=0.9)
    
    draw(c1_x1_pos, c1_x2)
    draw(c1_x1_neg, c1_x2)
    draw(c2_x1, c2_x2_pos)
    draw(c2_x1, c2_x2_neg)
    
    return plt.Line2D([0], [0], color=color, linestyle=linestyle, 
                      linewidth=linewidth, label=label)


def plot_regions(ax, smaller_region_lb, smaller_region_ub, bigger_region_lb, bigger_region_ub):
    """绘制 biggerRegion 和 smallerRegion"""
    # biggerRegion - 蓝色实线
    rect_bigger = patches.Rectangle(
        (bigger_region_lb[0], bigger_region_lb[1]),
        bigger_region_ub[0] - bigger_region_lb[0],
        bigger_region_ub[1] - bigger_region_lb[1],
        fill=False, edgecolor='blue', linewidth=2, linestyle='-'
    )
    ax.add_patch(rect_bigger)
    
    # smallerRegion - 青色虚线填充
    rect_smaller = patches.Rectangle(
        (smaller_region_lb[0], smaller_region_lb[1]),
        smaller_region_ub[0] - smaller_region_lb[0],
        smaller_region_ub[1] - smaller_region_lb[1],
        fill=True, facecolor='cyan', alpha=0.2,
        edgecolor='cyan', linewidth=2, linestyle='--'
    )
    ax.add_patch(rect_smaller)
    
    h_bigger = plt.Line2D([0], [0], color='blue', linestyle='-', linewidth=2, label='biggerRegion')
    h_smaller = plt.Line2D([0], [0], color='cyan', linestyle='--', linewidth=2, label='smallerRegion')
    
    return h_bigger, h_smaller


def visualize(result: dict, save_path: str = None):
    """
    绘制 MPC 仿真结果 - 多张图
    
    Figure 1: 2D 轨迹与约束
    Figure 2: 状态时间序列
    Figure 3: 控制输入
    Figure 4: 代价与选择的 j
    """
    x_traj = result['x_traj']
    u_traj = result['u_traj']
    costs = result['costs']
    selected_j = result['selected_j']
    x0 = result['initial_state']
    x_final = result['final_state']
    x_ref = result['x_ref']  # 从结果中获取参考点
    num_steps = result['num_steps']
    
    # 从结果中获取参数
    u_lb = result['u_lb']
    u_ub = result['u_ub']
    shrink_ratio = result['shrink_ratio']
    smaller_region_lb = result['smaller_region_lb']
    smaller_region_ub = result['smaller_region_ub']
    bigger_region_lb = result['bigger_region_lb']
    bigger_region_ub = result['bigger_region_ub']
    
    # 确定保存路径前缀
    save_prefix = save_path.replace('_plot.png', '') if save_path else None
    
    # ========== Figure 1: 2D 轨迹与约束 ==========
    fig1, ax1 = plt.subplots(figsize=FIGURE_SIZE)
    handles = []
    
    # 可行域
    h = plot_feasible_region(ax1)
    handles.append(h)
    
    # 真实约束边界 - 红色实线
    h = plot_constraint_boundary(ax1, shrink_ratio=1.0, 
                                 color='crimson', linestyle='-', linewidth=2.0,
                                 label='True Constraint Boundary (stateConstraint)')
    handles.append(h)
    
    # MPC 缩小约束边界 - 橙色虚线
    h = plot_constraint_boundary(ax1, shrink_ratio=shrink_ratio,
                                 color='darkorange', linestyle='--', linewidth=1.8,
                                 label=f'Shrunk Constraint Boundary (r={shrink_ratio})')
    handles.append(h)
    
    # biggerRegion 和 smallerRegion
    h_bigger, h_smaller = plot_regions(ax1, smaller_region_lb, smaller_region_ub, bigger_region_lb, bigger_region_ub)
    handles.extend([h_bigger, h_smaller])
    
    # MPC 轨迹
    ax1.plot(x_traj[:, 0], x_traj[:, 1], 'm-s', linewidth=1.5, markersize=5)
    handles.append(plt.Line2D([0], [0], color='m', linestyle='-', marker='s', 
                              markersize=5, label='MPC Trajectory'))
    
    # 起点
    ax1.plot(x0[0], x0[1], 'ko', markersize=12, markerfacecolor='black')
    ax1.text(x0[0] + 0.15, x0[1] + 0.15, 'Start', fontsize=10, fontweight='bold')
    handles.append(plt.Line2D([0], [0], color='k', marker='o', linestyle='None',
                              markersize=8, markerfacecolor='k', label='Start'))
    
    # 终点
    ax1.plot(x_final[0], x_final[1], 'bD', markersize=10, markerfacecolor='blue')
    ax1.text(x_final[0] + 0.15, x_final[1] - 0.25, 'End', fontsize=10, fontweight='bold')
    handles.append(plt.Line2D([0], [0], color='b', marker='D', linestyle='None',
                              markersize=8, markerfacecolor='b', label='End'))
    
    # 参考点 (目标点)
    ax1.plot(x_ref[0], x_ref[1], 'g*', markersize=18, markerfacecolor='green')
    ax1.text(x_ref[0] + 0.15, x_ref[1] - 0.3, f'Target ({x_ref[0]:.1f}, {x_ref[1]:.1f})', 
            fontsize=10, fontweight='bold', color='green')
    handles.append(plt.Line2D([0], [0], color='green', marker='*', linestyle='None',
                              markersize=12, markerfacecolor='green', label=f'Target $x_{{ref}}$'))
    
    ax1.set_xlim(AXIS_LIMITS[:2])
    ax1.set_ylim(AXIS_LIMITS[2:])
    ax1.set_aspect('equal')
    ax1.set_xlabel('$x_1$', fontsize=12)
    ax1.set_ylabel('$x_2$', fontsize=12)
    ax1.set_title(f'Figure 1: 2D Trajectory and Constraints (Steps: {num_steps})', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(handles=handles, loc='upper left', fontsize=9, bbox_to_anchor=(0.0, 1.02))
    plt.tight_layout()
    
    if save_prefix:
        fig1.savefig(f'{save_prefix}_fig1_trajectory.png', dpi=150, bbox_inches='tight')
        print(f"图 1 已保存：{save_prefix}_fig1_trajectory.png")
    
    # ========== Figure 2: 状态时间序列 ==========
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    t = np.arange(len(x_traj))
    
    ax2.plot(t, x_traj[:, 0], 'r-o', markersize=4, label='$x_1$')
    ax2.plot(t, x_traj[:, 1], 'g-s', markersize=4, label='$x_2$')
    ax2.plot(t, x_traj[:, 2], 'b-^', markersize=4, label='$\\theta$')
    
    # 目标状态参考线 (虚线)
    ax2.axhline(y=x_ref[0], color='r', linestyle='--', alpha=0.5, linewidth=1.5, label=f'Target $x_{{ref}}$ ({x_ref[0]:.1f}, {x_ref[1]:.1f})')
    ax2.axhline(y=x_ref[1], color='g', linestyle='--', alpha=0.5, linewidth=1.5)
    ax2.axhline(y=x_ref[2], color='b', linestyle='--', alpha=0.5, linewidth=1.5)
    
    ax2.set_xlabel('Time step', fontsize=12)
    ax2.set_ylabel('State', fontsize=12)
    ax2.set_title('Figure 2: State Trajectory', fontsize=14)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_prefix:
        fig2.savefig(f'{save_prefix}_fig2_states.png', dpi=150, bbox_inches='tight')
        print(f"图2已保存: {save_prefix}_fig2_states.png")
    
    # ========== Figure 3: 控制输入 ==========
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    t_u = np.arange(len(u_traj))
    
    ax3.step(t_u, u_traj[:, 0], 'r-', where='post', linewidth=2, label='$v$ (线速度)')
    ax3.step(t_u, u_traj[:, 1], 'b-', where='post', linewidth=2, label='$\\omega$ (角速度)')
    
    # 控制约束边界
    ax3.axhline(y=u_ub[0], color='r', linestyle='--', alpha=0.5, label=f'$v$ 边界 [{u_lb[0]}, {u_ub[0]}]')
    ax3.axhline(y=u_lb[0], color='r', linestyle='--', alpha=0.5)
    ax3.axhline(y=u_ub[1], color='b', linestyle=':', alpha=0.5, label=f'$\\omega$ 边界 [{u_lb[1]}, {u_ub[1]}]')
    ax3.axhline(y=u_lb[1], color='b', linestyle=':', alpha=0.5)
    
    ax3.set_xlabel('Time step', fontsize=12)
    ax3.set_ylabel('Control input', fontsize=12)
    ax3.set_title('Figure 3: Control Inputs', fontsize=14)
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_prefix:
        fig3.savefig(f'{save_prefix}_fig3_control.png', dpi=150, bbox_inches='tight')
        print(f"图3已保存: {save_prefix}_fig3_control.png")
    
    # ========== Figure 4: 代价与选择的 j ==========
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    ax4_twin = ax4.twinx()
    
    line1, = ax4.plot(t_u, costs, 'b-o', markersize=4, label='Cost')
    line2, = ax4_twin.plot(t_u, selected_j, 'r-s', markersize=4, label='Selected j')
    
    ax4.set_xlabel('Time step', fontsize=12)
    ax4.set_ylabel('Cost', color='b', fontsize=12)
    ax4_twin.set_ylabel('Selected j', color='r', fontsize=12)
    ax4.set_title('Figure 4: Cost and Selected Terminal Constraint j', fontsize=14)
    ax4.tick_params(axis='y', labelcolor='b')
    ax4_twin.tick_params(axis='y', labelcolor='r')
    ax4.grid(True, alpha=0.3)
    
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc='upper right')
    plt.tight_layout()
    
    if save_prefix:
        fig4.savefig(f'{save_prefix}_fig4_cost.png', dpi=150, bbox_inches='tight')
        print(f"图4已保存: {save_prefix}_fig4_cost.png")
    
    plt.show()
    
    return fig1, fig2, fig3, fig4


# ============================================================================
# 主程序
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MPC 仿真结果可视化')
    parser.add_argument('--file', '-f', type=str, help='指定结果文件路径 (.json)')
    parser.add_argument('--latest', '-l', action='store_true', help='加载最新的结果文件')
    parser.add_argument('--no-save', action='store_true', help='不保存图像')
    args = parser.parse_args()
    
    # 确定要加载的文件
    if args.file:
        result_file = args.file
    elif args.latest:
        result_file = find_latest_result()
    else:
        # 默认加载最新的结果
        result_file = find_latest_result()
    
    if result_file is None or not os.path.exists(result_file):
        print("错误: 未找到仿真结果文件!")
        print("请先运行 mpc_controller.py 生成结果:")
        print("  python mpc_controller.py")
        exit(1)
    
    print(f"加载结果文件: {result_file}")
    result = load_result(result_file)
    
    print(f"初始状态: {result['initial_state']}")
    print(f"最终状态: {result['final_state']}")
    print(f"仿真步数: {result['num_steps']}")
    
    # 确定保存路径
    save_path = None
    if not args.no_save:
        save_path = result_file.replace('_result.json', '_plot.png')
    
    # 绘图
    visualize(result, save_path=save_path)
