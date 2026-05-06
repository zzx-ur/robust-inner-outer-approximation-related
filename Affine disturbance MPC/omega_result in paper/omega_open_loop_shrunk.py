import os
from pathlib import Path

CACHE_DIR = Path("/tmp/omega_open_loop_cache")
(CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import polytope as pc


# ==============================
# User Parameters
# ==============================
A = np.array([[1.0, 0.2],
              [0.0, 1.0]])
B = np.array([[0.0],
              [0.2]])

OMEGA_CENTER = np.array([0.0, 0.0])
OMEGA_HALF_LENGTH = 1.10
OMEGA_HALF_WIDTH = 0.40
OMEGA_ANGLE_DEG = -35.0
OMEGA_SHRINK_FACTOR = 0.60
# (-1.130498,  0.303273)
# ( 0.671637, -0.958595)
# ( 1.130498, -0.303273)
# (-0.671637,  0.958595)


X_BOUNDS = np.array([4.0, 4.0])
X_SHRINK_FACTOR = 0.8
U_BOUND = 2.5
P_STEPS = 4

# Plot parameters
FIG_SIZE = (8, 8)
PLOT_MARGIN = 0.8
STATE_CONSTRAINT_LINEWIDTH = 1.8
SHRUNK_STATE_LINEWIDTH = 1.8
STATE_CONSTRAINT_ALPHA = 0.55
SHRUNK_STATE_ALPHA = 0.45
STATE_CONSTRAINT_COLOR = "#c1121f"
ORIGINAL_TARGET_FACE_COLOR = "#1f77b4"
SHRUNK_TARGET_FACE_COLOR = "#1f77b4"
ORIGINAL_TARGET_ALPHA = 0.32
ORIGINAL_TARGET_LINEWIDTH = 1.5
SHRUNK_TARGET_ALPHA = 0.62
SHRUNK_TARGET_LINEWIDTH = 1.6
REACHABLE_SET_FACE_COLOR = "#c1121f"
SET_ALPHA_BASE = 0.24
SET_ALPHA_SPAN = 0.10
SET_LINEWIDTH = 1.2
GRID_ALPHA = 0.25
TITLE_FONTSIZE = 18
TITLE_FONTWEIGHT = "bold"
LEGEND_FONTSIZE = 14
LEGEND_FONTWEIGHT = "bold"
LEGEND_COLUMNS = 1
SAVE_FIGURE = True
SHOW_FIGURE = True
OUTPUT_NAME = "omega_open_loop_shrunk_sets.png"


# ==============================
# Derived Dimensions and Sets
# ==============================
n = A.shape[0]
m = B.shape[1]

X = pc.box2poly(np.column_stack((-X_BOUNDS, X_BOUNDS)))
X_S_BOUNDS = X_BOUNDS * X_SHRINK_FACTOR
X_S = pc.box2poly(np.column_stack((-X_S_BOUNDS, X_S_BOUNDS)))
U = pc.box2poly(np.array([[-U_BOUND, U_BOUND]]))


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


OMEGA = rotated_rectangle_polytope(
    OMEGA_CENTER,
    OMEGA_HALF_LENGTH,
    OMEGA_HALF_WIDTH,
    OMEGA_ANGLE_DEG,
)

OMEGA_S = rotated_rectangle_polytope(
    OMEGA_CENTER,
    OMEGA_HALF_LENGTH * OMEGA_SHRINK_FACTOR,
    OMEGA_HALF_WIDTH * OMEGA_SHRINK_FACTOR,
    OMEGA_ANGLE_DEG,
)


def lifted_dynamics(A_mat, B_mat, horizon):
    """Construct lifted prediction matrices for x_1,...,x_N."""
    nx = A_mat.shape[0]
    nu = B_mat.shape[1]

    a_bar = np.zeros((horizon * nx, nx))
    b_bar = np.zeros((horizon * nx, horizon * nu))

    for i in range(horizon):
        row = slice(i * nx, (i + 1) * nx)
        a_bar[row, :] = np.linalg.matrix_power(A_mat, i + 1)
        for j in range(i + 1):
            col_u = slice(j * nu, (j + 1) * nu)
            b_bar[row, col_u] = np.linalg.matrix_power(A_mat, i - j) @ B_mat

    return a_bar, b_bar


def ordered_vertices(poly):
    verts = np.asarray(pc.extreme(poly), dtype=float)
    if verts.size == 0:
        return verts
    center = verts.mean(axis=0)
    angles = np.arctan2(verts[:, 1] - center[1], verts[:, 0] - center[0])
    return verts[np.argsort(angles)]


def polygon_area(poly):
    verts = ordered_vertices(poly)
    if verts.shape[0] < 3:
        return 0.0
    x_coords = verts[:, 0]
    y_coords = verts[:, 1]
    return 0.5 * abs(np.dot(x_coords, np.roll(y_coords, -1)) -
                     np.dot(y_coords, np.roll(x_coords, -1)))


def plot_polytope(
    ax,
    poly,
    *,
    facecolor,
    edgecolor,
    alpha,
    label,
    linewidth=1.5,
    linestyle="-",
    zorder=2,
):
    verts = ordered_vertices(poly)
    if verts.size == 0:
        return
    closed = np.vstack([verts, verts[0]])
    ax.fill(closed[:, 0], closed[:, 1], facecolor=facecolor, edgecolor=edgecolor,
            alpha=alpha, linewidth=linewidth, linestyle=linestyle, label=label, zorder=zorder)


def build_open_loop_feasibility_polytope(horizon, x_set, u_set, terminal_set):
    """
    Build the joint polytope in variables (x0, u_0,...,u_{N-1}).

    No disturbance and no feedback policy are used here: the decision variables
    are only the open-loop control sequence over the selected horizon.
    """
    a_bar, b_bar = lifted_dynamics(A, B, horizon)
    total_dim = n + horizon * m
    x_slice = slice(0, n)
    u_slice = slice(n, total_dim)

    h_rows = []
    rhs = []

    def add_constraint(row, bound):
        h_rows.append(row)
        rhs.append(bound)

    for hx, bx in zip(x_set.A, x_set.b):
        row = np.zeros(total_dim)
        row[x_slice] = hx
        add_constraint(row, bx)

    for stage in range(1, horizon):
        state_block = slice((stage - 1) * n, stage * n)
        a_t = a_bar[state_block, :]
        b_t = b_bar[state_block, :]
        for hx, bx in zip(x_set.A, x_set.b):
            row = np.zeros(total_dim)
            row[x_slice] = hx @ a_t
            row[u_slice] = hx @ b_t
            add_constraint(row, bx)

    for stage in range(horizon):
        input_block = slice(stage * m, (stage + 1) * m)
        for hu, bu in zip(u_set.A, u_set.b):
            row = np.zeros(total_dim)
            row[n + input_block.start:n + input_block.stop] = hu
            add_constraint(row, bu)

    terminal_block = slice((horizon - 1) * n, horizon * n)
    a_n = a_bar[terminal_block, :]
    b_n = b_bar[terminal_block, :]
    for ht, bt in zip(terminal_set.A, terminal_set.b):
        row = np.zeros(total_dim)
        row[x_slice] = ht @ a_n
        row[u_slice] = ht @ b_n
        add_constraint(row, bt)

    return pc.Polytope(np.vstack(h_rows), np.asarray(rhs))


def compute_controllable_set(horizon, x_set, terminal_set):
    feasibility_poly = build_open_loop_feasibility_polytope(horizon, x_set, U, terminal_set)
    projected = feasibility_poly.project(list(range(1, n + 1)))
    return pc.reduce(projected)


def compute_sets(horizons, x_set, terminal_set):
    sets = {}
    for horizon in horizons:
        print(f"Computing X_{horizon}(Omega_s) inside shrunk state bounds...")
        poly = compute_controllable_set(horizon, x_set, terminal_set)
        if pc.is_empty(poly):
            raise RuntimeError(f"Projected set X_{horizon}(Omega_s) is empty.")
        sets[horizon] = poly
        print(f"  facets: {poly.A.shape[0]}, polygon area: {polygon_area(poly):.6f}")
    return sets


def plot_sets(sets, omega, omega_s, x_bounds, x_s_bounds):
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    ax.plot([-x_bounds[0], x_bounds[0], x_bounds[0], -x_bounds[0], -x_bounds[0]],
            [-x_bounds[1], -x_bounds[1], x_bounds[1], x_bounds[1], -x_bounds[1]],
            linestyle="-", color=STATE_CONSTRAINT_COLOR, linewidth=STATE_CONSTRAINT_LINEWIDTH,
            alpha=STATE_CONSTRAINT_ALPHA,
            label=r"Original state bounds $\mathcal{B}$", zorder=1)

    ax.plot([-x_s_bounds[0], x_s_bounds[0], x_s_bounds[0], -x_s_bounds[0], -x_s_bounds[0]],
            [-x_s_bounds[1], -x_s_bounds[1], x_s_bounds[1], x_s_bounds[1], -x_s_bounds[1]],
            linestyle="--", color=STATE_CONSTRAINT_COLOR, linewidth=SHRUNK_STATE_LINEWIDTH,
            alpha=SHRUNK_STATE_ALPHA,
            label=r"Shrunk state bounds $\mathcal{B}_s$", zorder=1)

    plot_polytope(ax, omega, facecolor=ORIGINAL_TARGET_FACE_COLOR, edgecolor="black",
                  alpha=ORIGINAL_TARGET_ALPHA, label=r"Original target $\Omega$",
                  linewidth=ORIGINAL_TARGET_LINEWIDTH, zorder=4)
    plot_polytope(ax, omega_s, facecolor=SHRUNK_TARGET_FACE_COLOR, edgecolor="black",
                  alpha=SHRUNK_TARGET_ALPHA,
                  label=r"Shrunk target $\Omega_s$",
                  linewidth=SHRUNK_TARGET_LINEWIDTH, linestyle="--", zorder=5)

    horizons = sorted(sets.keys(), reverse=True)
    for idx, horizon in enumerate(horizons):
        alpha = SET_ALPHA_BASE + SET_ALPHA_SPAN * (len(horizons) - idx) / max(len(horizons), 1)
        plot_polytope(ax, sets[horizon], facecolor=REACHABLE_SET_FACE_COLOR, edgecolor="black",
                      alpha=alpha, label=rf"$Cpre^{horizon}(\Omega_s, B_s)$",
                      linewidth=SET_LINEWIDTH, zorder=2)

    ax.set_xlim(-x_bounds[0] - PLOT_MARGIN, x_bounds[0] + PLOT_MARGIN)
    ax.set_ylim(-x_bounds[1] - PLOT_MARGIN, x_bounds[1] + PLOT_MARGIN)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    # ax.set_title(
    #     r"Open-Loop Backward Controllable Sets from $\mathcal{B}_s$ to $\Omega_s$",
    #     fontsize=TITLE_FONTSIZE,
    #     fontweight=TITLE_FONTWEIGHT,
    # )
    ax.grid(True, alpha=GRID_ALPHA)
    # legend = ax.legend(
    #     loc="upper left",
    #     ncol=LEGEND_COLUMNS,
    #     fontsize=LEGEND_FONTSIZE,
    #     frameon=True,
    # )
    # legend.set_zorder(0)
    # for text in legend.get_texts():
    #     text.set_fontweight(LEGEND_FONTWEIGHT)

    output_path = Path(__file__).with_name(OUTPUT_NAME)
    if SAVE_FIGURE:
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"Saved plot to {output_path}")
    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close(fig)


def main():
    horizons = range(1, P_STEPS + 1)
    sets = compute_sets(horizons, X_S, OMEGA_S)
    plot_sets(sets, OMEGA, OMEGA_S, X_BOUNDS, X_S_BOUNDS)


if __name__ == "__main__":
    main()
