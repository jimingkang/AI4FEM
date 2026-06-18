import os
import warnings

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def build_edge_crack_mesh(nx, ny, width, height, crack_length):
    if nx < 3 or ny < 3:
        raise ValueError("nx and ny must be at least 3.")
    if ny % 2 == 0:
        raise ValueError("ny must be odd so the crack lies on a node row.")

    xs = np.linspace(0.0, width, nx)
    ys = np.linspace(0.0, height, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.column_stack([xx.ravel(), yy.ravel()]).tolist()

    j_mid = ny // 2
    y_mid = ys[j_mid]
    tip_col = int(np.searchsorted(xs, crack_length, side="right")) - 1
    tip_col = max(1, min(tip_col, nx - 2))
    crack_tip_x = xs[tip_col]

    lower_dup = {}
    for i in range(tip_col):
        base = j_mid * nx + i
        lower_dup[base] = len(nodes)
        nodes.append([xs[i], y_mid])

    elements = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n00 = j * nx + i
            n10 = n00 + 1
            n01 = n00 + nx
            n11 = n01 + 1
            tris = ([n00, n10, n11], [n00, n11, n01])

            for tri in tris:
                tri_nodes = list(tri)
                centroid_y = np.mean([nodes[idx][1] for idx in tri_nodes])
                if centroid_y < y_mid - 1.0e-12:
                    for local, idx in enumerate(tri_nodes):
                        if idx in lower_dup:
                            tri_nodes[local] = lower_dup[idx]
                elements.append(tri_nodes)

    return (
        np.asarray(nodes, dtype=float),
        np.asarray(elements, dtype=int),
        xx,
        yy,
        y_mid,
        crack_tip_x,
        lower_dup,
    )


def triangle_area_B(xy):
    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]
    detJ = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(detJ)
    if area <= 0.0:
        raise ValueError("Degenerate triangle.")

    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])
    B = np.zeros((3, 6))
    for a in range(3):
        B[0, 2 * a] = b[a]
        B[1, 2 * a + 1] = c[a]
        B[2, 2 * a] = c[a]
        B[2, 2 * a + 1] = b[a]
    B /= (2.0 * area)
    return area, B


def plane_stress_matrix(E, nu):
    scale = E / (1.0 - nu**2)
    return scale * np.array([
        [1.0, nu, 0.0],
        [nu, 1.0, 0.0],
        [0.0, 0.0, 0.5 * (1.0 - nu)],
    ])


def element_dofs(elem):
    dofs = []
    for node in elem:
        dofs.extend([2 * node, 2 * node + 1])
    return np.asarray(dofs, dtype=int)


def assemble_stiffness(nodes, elements, D, thickness):
    rows = []
    cols = []
    data = []
    ndof = 2 * len(nodes)

    for elem in elements:
        area, B = triangle_area_B(nodes[elem])
        Ke = thickness * area * (B.T @ D @ B)
        dofs = element_dofs(elem)
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                value = Ke[a_local, b_local]
                if value != 0.0:
                    rows.append(a_global)
                    cols.append(b_global)
                    data.append(value)

    return csc_matrix((data, (rows, cols)), shape=(ndof, ndof))


def solve_sparse(K, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        x = spsolve(K.tocsc(), rhs)
    if not np.all(np.isfinite(x)):
        raise MatrixRankWarning("non-finite sparse solution")
    return x


def build_dirichlet_bc(nodes, width, height, uy_top, uy_bottom):
    tol = 1.0e-12
    bc = {}
    for node_id, (x, y) in enumerate(nodes):
        if abs(y) < tol:
            bc[2 * node_id + 1] = uy_bottom
        elif abs(y - height) < tol:
            bc[2 * node_id + 1] = uy_top

    left_bottom = np.argmin(np.sum((nodes - np.array([0.0, 0.0])) ** 2, axis=1))
    left_top = np.argmin(np.sum((nodes - np.array([0.0, height])) ** 2, axis=1))
    bc[2 * left_bottom] = 0.0
    bc[2 * left_top] = 0.0
    return bc


def apply_dirichlet(K, f, bc):
    ndof = K.shape[0]
    all_dofs = np.arange(ndof)
    fixed = np.asarray(sorted(bc.keys()), dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    u = np.zeros(ndof)
    for dof, value in bc.items():
        u[dof] = value

    rhs = f[free] - K[free][:, fixed] @ u[fixed]
    Kff = K[free][:, free].tocsc()
    uf = solve_sparse(Kff, rhs)
    u[free] = uf
    return u, free, fixed


def element_stress_strain(u, nodes, elements, D):
    strains = np.zeros((len(elements), 3))
    stresses = np.zeros((len(elements), 3))
    von_mises = np.zeros(len(elements))
    centroids = np.zeros((len(elements), 2))

    for e, elem in enumerate(elements):
        area, B = triangle_area_B(nodes[elem])
        ue = u[element_dofs(elem)]
        strain = B @ ue
        stress = D @ strain
        strains[e] = strain
        stresses[e] = stress
        sx, sy, txy = stress
        von_mises[e] = np.sqrt(max(sx**2 - sx * sy + sy**2 + 3.0 * txy**2, 0.0))
        centroids[e] = np.mean(nodes[elem], axis=0)

    return strains, stresses, von_mises, centroids


def crack_opening_displacement(u, nodes, lower_dup, y_mid, crack_tip_x):
    upper = []
    lower = []
    for upper_node, lower_node in lower_dup.items():
        x = nodes[upper_node, 0]
        if x < crack_tip_x - 1.0e-12:
            upper.append((x, u[2 * upper_node + 1]))
            lower.append((x, u[2 * lower_node + 1]))

    if not upper:
        return np.zeros((0, 2))

    upper = np.asarray(sorted(upper, key=lambda item: item[0]))
    lower = np.asarray(sorted(lower, key=lambda item: item[0]))
    cod = upper[:, 1] - lower[:, 1]
    return np.column_stack([upper[:, 0], cod])


def summarize_result(nodes, elements, u, von_mises, free, crack_tip_x, cod):
    disp = u.reshape(-1, 2)
    disp_norm = np.linalg.norm(disp, axis=1)
    summary = {
        "nodes": len(nodes),
        "elements": len(elements),
        "total_dofs": len(u),
        "free_dofs": len(free),
        "umax": float(np.max(disp_norm)),
        "ux_min": float(np.min(disp[:, 0])),
        "ux_max": float(np.max(disp[:, 0])),
        "uy_min": float(np.min(disp[:, 1])),
        "uy_max": float(np.max(disp[:, 1])),
        "vm_max": float(np.max(von_mises)),
        "vm_mean": float(np.mean(von_mises)),
        "crack_tip_x": float(crack_tip_x),
        "cod_tip": float(cod[-1, 1]) if len(cod) else 0.0,
    }
    return summary


def print_summary(summary):
    print(
        "Static crack summary: "
        f"nodes={summary['nodes']}, elems={summary['elements']}, "
        f"dofs={summary['total_dofs']} (free={summary['free_dofs']}), "
        f"|u|_max={summary['umax']:.4e}, "
        f"ux=[{summary['ux_min']:.4e}, {summary['ux_max']:.4e}], "
        f"uy=[{summary['uy_min']:.4e}, {summary['uy_max']:.4e}], "
        f"vonMises_max={summary['vm_max']:.4e}, "
        f"vonMises_mean={summary['vm_mean']:.4e}, "
        f"crack_tip_x={summary['crack_tip_x']:.4e}, "
        f"COD_tip={summary['cod_tip']:.4e}"
    )


def plot_results(nodes, elements, u, von_mises, cod, width, height, crack_tip_x, out_path):
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection

    scale = float(os.environ.get("CRACK_PLOT_SCALE", "1.0"))
    if scale <= 0.0:
        scale = 1.0

    disp = u.reshape(-1, 2)
    deformed = nodes + scale * disp

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    tri0 = mtri.Triangulation(nodes[:, 0], nodes[:, 1], elements)
    axes[0].triplot(tri0, color="0.35", lw=0.6)
    axes[0].plot([0.0, crack_tip_x], [0.5 * height, 0.5 * height], color="crimson", lw=2.0)
    axes[0].set_title("Original cracked mesh")
    axes[0].set_aspect("equal")
    axes[0].set_xlim(-0.02 * width, 1.02 * width)
    axes[0].set_ylim(-0.05 * height, 1.05 * height)

    tri1 = mtri.Triangulation(deformed[:, 0], deformed[:, 1], elements)
    tpc = axes[1].tripcolor(tri1, facecolors=von_mises, cmap="magma", edgecolors="k", linewidth=0.25)
    fig.colorbar(tpc, ax=axes[1], shrink=0.85, label="von Mises")
    axes[1].set_title(f"Deformed mesh, scale={scale:g}")
    axes[1].set_aspect("equal")

    if len(cod):
        axes[2].plot(cod[:, 0], cod[:, 1], "o-", color="navy", lw=1.8, ms=4.5)
        axes[2].set_xlim(0.0, crack_tip_x * 1.02)
    axes[2].set_title("Crack opening displacement")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("COD")
    axes[2].grid(True, alpha=0.3)

    for ax in axes[:2]:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    print(f"Saved figure to {out_path}")


def save_state(path, nodes, elements, u, stresses, strains, von_mises, cod, summary):
    np.savez_compressed(
        path,
        nodes=nodes,
        elements=elements,
        u=u,
        stresses=stresses,
        strains=strains,
        von_mises=von_mises,
        cod=cod,
        summary_keys=np.asarray(list(summary.keys())),
        summary_values=np.asarray(list(summary.values()), dtype=float),
    )
    print(f"Saved state to {path}")


def run_static_crack_problem():
    width = float(os.environ.get("CRACK_WIDTH", "1.0"))
    height = float(os.environ.get("CRACK_HEIGHT", "1.0"))
    nx = int(os.environ.get("CRACK_NX", "41"))
    ny = int(os.environ.get("CRACK_NY", "21"))
    crack_length = float(os.environ.get("CRACK_LENGTH", "0.35"))
    thickness = float(os.environ.get("CRACK_THICKNESS", "0.01"))
    E = float(os.environ.get("CRACK_E", "2.1e11"))
    nu = float(os.environ.get("CRACK_NU", "0.30"))
    uy_top = float(os.environ.get("CRACK_UY_TOP", "5.0e-4"))
    uy_bottom = float(os.environ.get("CRACK_UY_BOTTOM", "-5.0e-4"))

    nodes, elements, xx, yy, y_mid, crack_tip_x, lower_dup = build_edge_crack_mesh(
        nx, ny, width, height, crack_length
    )
    D = plane_stress_matrix(E, nu)
    K = assemble_stiffness(nodes, elements, D, thickness)
    f = np.zeros(2 * len(nodes))
    bc = build_dirichlet_bc(nodes, width, height, uy_top, uy_bottom)
    u, free, fixed = apply_dirichlet(K, f, bc)

    strains, stresses, von_mises, centroids = element_stress_strain(u, nodes, elements, D)
    cod = crack_opening_displacement(u, nodes, lower_dup, y_mid, crack_tip_x)
    summary = summarize_result(nodes, elements, u, von_mises, free, crack_tip_x, cod)

    return {
        "nodes": nodes,
        "elements": elements,
        "u": u,
        "free": free,
        "fixed": fixed,
        "stresses": stresses,
        "strains": strains,
        "von_mises": von_mises,
        "centroids": centroids,
        "cod": cod,
        "summary": summary,
        "width": width,
        "height": height,
        "crack_tip_x": crack_tip_x,
    }


if __name__ == "__main__":
    result = run_static_crack_problem()
    print_summary(result["summary"])
    figure_path = os.environ.get("CRACK_FIGURE", "static_plane_stress_crack.png")
    state_path = os.environ.get("CRACK_STATE", "static_plane_stress_crack_state.npz")
    plot_results(
        result["nodes"],
        result["elements"],
        result["u"],
        result["von_mises"],
        result["cod"],
        result["width"],
        result["height"],
        result["crack_tip_x"],
        figure_path,
    )
    save_state(
        state_path,
        result["nodes"],
        result["elements"],
        result["u"],
        result["stresses"],
        result["strains"],
        result["von_mises"],
        result["cod"],
        result["summary"],
    )
