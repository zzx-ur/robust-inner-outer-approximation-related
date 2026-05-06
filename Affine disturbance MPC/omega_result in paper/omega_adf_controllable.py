import os
from pathlib import Path

CACHE_DIR = Path("/tmp/omega_adf_cache")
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
E = np.array([[1.0],
              [1.0]])

# Rotated Omega rectangle parameters.
# Negative angle means the long axis goes from upper-left to lower-right.
# (-1.130498,  0.303273)
# ( 0.671637, -0.958595)
# ( 1.130498, -0.303273)
# (-0.671637,  0.958595)


OMEGA_CENTER = np.array([0.0, 0.0])
OMEGA_HALF_LENGTH = 1.10
OMEGA_HALF_WIDTH = 0.4
OMEGA_ANGLE_DEG = -35.0

X_BOUNDS = np.array([4.0, 4.0])

P_STEPS = 3

U_BOUND = 2.5
W_BOUND = 0.1

# Plot parameters
FIG_SIZE = (8, 8)
PLOT_MARGIN = 0.8
STATE_CONSTRAINT_LINEWIDTH = 1.8
STATE_CONSTRAINT_COLOR = "#c1121f"
TARGET_FACE_COLOR = "#1f77b4"
TARGET_ALPHA = 0.72
TARGET_LINEWIDTH = 1.6
REACHABLE_SET_FACE_COLOR = "#c1121f"
SET_ALPHA_BASE = 0.24
SET_ALPHA_SPAN = 0.10
SET_LINEWIDTH = 1.3
GRID_ALPHA = 0.25
TITLE_FONTSIZE = 18
TITLE_FONTWEIGHT = "bold"
LEGEND_FONTSIZE = 14
LEGEND_FONTWEIGHT = "bold"
LEGEND_COLUMNS = 1
SAVE_FIGURE = True
SHOW_FIGURE = True
OUTPUT_NAME = "omega_adf_controllable_sets.png"

# ==============================
# Derived Dimensions and Sets
# ==============================
n = A.shape[0]
m = B.shape[1]
p = E.shape[1]

X = pc.box2poly(np.column_stack((-X_BOUNDS, X_BOUNDS)))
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


def lifted_dynamics(A_mat, B_mat, E_mat, horizon):
    """Construct lifted prediction matrices for x_1,...,x_N."""
    nx = A_mat.shape[0]
    nu = B_mat.shape[1]
    nw = E_mat.shape[1]

    a_bar = np.zeros((horizon * nx, nx))
    b_bar = np.zeros((horizon * nx, horizon * nu))
    e_bar = np.zeros((horizon * nx, horizon * nw))

    for i in range(horizon):
        row = slice(i * nx, (i + 1) * nx)
        a_bar[row, :] = np.linalg.matrix_power(A_mat, i + 1)
        for j in range(i + 1):
            col_u = slice(j * nu, (j + 1) * nu)
            col_w = slice(j * nw, (j + 1) * nw)
            gain = np.linalg.matrix_power(A_mat, i - j)
            b_bar[row, col_u] = gain @ B_mat
            e_bar[row, col_w] = gain @ E_mat

    return a_bar, b_bar, e_bar


def strictly_lower_block_basis(horizon, input_dim, disturbance_dim):
    """Return a basis for strictly lower block-triangular L."""
    basis = []
    metadata = []
    for block_row in range(horizon):
        for block_col in range(block_row):
            for input_row in range(input_dim):
                for disturbance_col in range(disturbance_dim):
                    mat = np.zeros((horizon * input_dim, horizon * disturbance_dim))
                    row = block_row * input_dim + input_row
                    col = block_col * disturbance_dim + disturbance_col
                    mat[row, col] = 1.0
                    basis.append(mat)
                    metadata.append((block_row, block_col, input_row, disturbance_col))
    return basis, metadata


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


def plot_polytope(ax, poly, *, facecolor, edgecolor, alpha, label, linewidth=1.5, zorder=2):
    verts = ordered_vertices(poly)
    if verts.size == 0:
        return
    closed = np.vstack([verts, verts[0]])
    ax.fill(closed[:, 0], closed[:, 1], facecolor=facecolor, edgecolor=edgecolor,
            alpha=alpha, linewidth=linewidth, label=label, zorder=zorder)


def build_adf_feasibility_polytope(horizon, x_set, u_set, omega_set):
    """
    Build the expanded-space polytope in variables (x0, v, vec(L), z).

    The auxiliary variables z linearize the worst-case box-disturbance support
    function row by row, so the final set remains polyhedral and projectable.
    """
    a_bar, b_bar, e_bar = lifted_dynamics(A, B, E, horizon)
    l_basis, _ = strictly_lower_block_basis(horizon, m, p)

    nx = n
    nu_stack = horizon * m
    nw_stack = horizon * p
    nl = len(l_basis)

    num_state_rows = x_set.A.shape[0] * max(horizon - 1, 0)
    num_input_rows = u_set.A.shape[0] * horizon
    num_terminal_rows = omega_set.A.shape[0]
    num_robust_rows = num_state_rows + num_input_rows + num_terminal_rows

    base_dim = nx + nu_stack + nl
    total_dim = base_dim + num_robust_rows * nw_stack

    x_slice = slice(0, nx)
    v_slice = slice(nx, nx + nu_stack)
    l_slice = slice(nx + nu_stack, base_dim)

    lifted_l_effects = [b_bar @ basis for basis in l_basis]

    h_rows = []
    rhs = []

    def zero_row():
        return np.zeros(total_dim)

    def append_constraint(coeffs, bound):
        h_rows.append(coeffs)
        rhs.append(bound)

    def append_robust_constraint(alpha_coeffs, beta_const, beta_l_coeffs, bound, robust_idx):
        z_start = base_dim + robust_idx * nw_stack
        z_slice = slice(z_start, z_start + nw_stack)

        main_row = zero_row()
        main_row[:base_dim] = alpha_coeffs
        main_row[z_slice] = W_BOUND
        append_constraint(main_row, bound)

        for j in range(nw_stack):
            row_upper = zero_row()
            row_upper[l_slice] = beta_l_coeffs[j]
            row_upper[z_start + j] = -1.0
            append_constraint(row_upper, -beta_const[j])

            row_lower = zero_row()
            row_lower[l_slice] = -beta_l_coeffs[j]
            row_lower[z_start + j] = -1.0
            append_constraint(row_lower, beta_const[j])

    for hx, bx in zip(x_set.A, x_set.b):
        row = zero_row()
        row[x_slice] = hx
        append_constraint(row, bx)

    robust_idx = 0

    for stage in range(1, horizon):
        state_block = slice((stage - 1) * nx, stage * nx)
        a_t = a_bar[state_block, :]
        b_t = b_bar[state_block, :]
        e_t = e_bar[state_block, :]

        for hx, bx in zip(x_set.A, x_set.b):
            alpha = np.zeros(base_dim)
            alpha[x_slice] = hx @ a_t
            alpha[v_slice] = hx @ b_t

            beta_const = np.asarray(hx @ e_t).reshape(-1)
            beta_l_coeffs = np.zeros((nw_stack, nl))
            for q, effect in enumerate(lifted_l_effects):
                beta_l_coeffs[:, q] = np.asarray(hx @ effect[state_block, :]).reshape(-1)

            append_robust_constraint(alpha, beta_const, beta_l_coeffs, bx, robust_idx)
            robust_idx += 1

    for stage in range(horizon):
        input_block = slice(stage * m, (stage + 1) * m)
        for hu, bu in zip(u_set.A, u_set.b):
            alpha = np.zeros(base_dim)
            alpha[v_slice.start + input_block.start:v_slice.start + input_block.stop] = hu

            beta_const = np.zeros(nw_stack)
            beta_l_coeffs = np.zeros((nw_stack, nl))
            for q, basis in enumerate(l_basis):
                beta_l_coeffs[:, q] = np.asarray(hu @ basis[input_block, :]).reshape(-1)

            append_robust_constraint(alpha, beta_const, beta_l_coeffs, bu, robust_idx)
            robust_idx += 1

    terminal_block = slice((horizon - 1) * nx, horizon * nx)
    a_n = a_bar[terminal_block, :]
    b_n = b_bar[terminal_block, :]
    e_n = e_bar[terminal_block, :]

    for h_omega, b_omega in zip(omega_set.A, omega_set.b):
        alpha = np.zeros(base_dim)
        alpha[x_slice] = h_omega @ a_n
        alpha[v_slice] = h_omega @ b_n

        beta_const = np.asarray(h_omega @ e_n).reshape(-1)
        beta_l_coeffs = np.zeros((nw_stack, nl))
        for q, effect in enumerate(lifted_l_effects):
            beta_l_coeffs[:, q] = np.asarray(h_omega @ effect[terminal_block, :]).reshape(-1)

        append_robust_constraint(alpha, beta_const, beta_l_coeffs, b_omega, robust_idx)
        robust_idx += 1

    if robust_idx != num_robust_rows:
        raise RuntimeError(f"Expected {num_robust_rows} robust rows, got {robust_idx}.")

    return pc.Polytope(np.vstack(h_rows), np.asarray(rhs))


def compute_controllable_set(horizon):
    feasibility_poly = build_adf_feasibility_polytope(horizon, X, U, OMEGA)
    projected = feasibility_poly.project(list(range(1, n + 1)))
    return pc.reduce(projected)


def compute_sets(horizons):
    sets = {}
    for horizon in horizons:
        print(f"Computing X_{horizon}(Omega) with affine disturbance feedback...")
        poly = compute_controllable_set(horizon)
        if pc.is_empty(poly):
            raise RuntimeError(f"Projected set X_{horizon}(Omega) is empty.")
        sets[horizon] = poly
        print(f"  facets: {poly.A.shape[0]}, polygon area: {polygon_area(poly):.6f}")
    return sets


def plot_sets(sets):
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    ax.plot([-X_BOUNDS[0], X_BOUNDS[0], X_BOUNDS[0], -X_BOUNDS[0], -X_BOUNDS[0]],
            [-X_BOUNDS[1], -X_BOUNDS[1], X_BOUNDS[1], X_BOUNDS[1], -X_BOUNDS[1]],
            linestyle="-", color=STATE_CONSTRAINT_COLOR, linewidth=STATE_CONSTRAINT_LINEWIDTH,
            label=r"State constraints $\mathcal{B}$", zorder=1)

    plot_polytope(ax, OMEGA, facecolor=TARGET_FACE_COLOR, edgecolor="black",
                  alpha=TARGET_ALPHA, label=r"Target set $\Omega$",
                  linewidth=TARGET_LINEWIDTH, zorder=15)

    horizons = sorted(sets.keys(), reverse=True)
    for idx, horizon in enumerate(horizons):
        alpha = SET_ALPHA_BASE + SET_ALPHA_SPAN * (len(horizons) - idx) / max(len(horizons), 1)
        plot_polytope(ax, sets[horizon], facecolor=REACHABLE_SET_FACE_COLOR, edgecolor="black",
                      alpha=alpha, label=rf"$\mathcal{{X}}_{horizon}(\Omega)$",
                      linewidth=SET_LINEWIDTH, zorder=2)

    ax.set_xlim(-X_BOUNDS[0] - PLOT_MARGIN, X_BOUNDS[0] + PLOT_MARGIN)
    ax.set_ylim(-X_BOUNDS[1] - PLOT_MARGIN, X_BOUNDS[1] + PLOT_MARGIN)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    # ax.set_title(
    #     r"Robust Controllable Sets $\mathcal{X}_i(\Omega)$ with ADF",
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
    # legend.set_zorder(20)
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
    sets = compute_sets(horizons)
    plot_sets(sets)


if __name__ == "__main__":
    main()
