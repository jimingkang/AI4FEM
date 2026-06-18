import os
import warnings

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def exp_so3(theta):
    angle = np.linalg.norm(theta)
    if angle < 1.0e-12:
        return np.eye(3) + skew(theta)
    axis = theta / angle
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def build_square_mesh(nx, ny, width=1.0, height=1.0):
    xs = np.linspace(0.0, width, nx)
    ys = np.linspace(0.0, height, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    nodes2 = np.column_stack([xx.ravel(), yy.ravel()])
    nodes = np.column_stack([nodes2, np.zeros(len(nodes2))])

    elements = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n00 = j * nx + i
            n10 = n00 + 1
            n01 = n00 + nx
            n11 = n01 + 1
            elements.append([n00, n10, n11])
            elements.append([n00, n11, n01])

    return nodes, np.asarray(elements, dtype=int), xx, yy


def triangle_geometry(xyz):
    x1, y1 = xyz[0, 0], xyz[0, 1]
    x2, y2 = xyz[1, 0], xyz[1, 1]
    x3, y3 = xyz[2, 0], xyz[2, 1]
    twice_area = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(twice_area)
    if area <= 0.0:
        raise ValueError("Degenerate triangle.")
    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])
    grad = np.column_stack([b, c]) / (2.0 * area)
    return area, grad


def element_dofs(elem):
    dofs = []
    for node in elem:
        base = 6 * node
        dofs.extend([base, base + 1, base + 2, base + 3, base + 4, base + 5])
    return np.asarray(dofs, dtype=int)


def boundary_and_free_dofs(nx, ny):
    fixed = []
    for j in range(ny):
        for i in range(nx):
            if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                base = 6 * (j * nx + i)
                fixed.extend([base, base + 1, base + 2, base + 3, base + 4, base + 5])
    fixed = np.asarray(fixed, dtype=int)
    all_dofs = np.arange(6 * nx * ny)
    free = np.setdiff1d(all_dofs, fixed)
    return fixed, free


def shell_material(E, nu, h, shear_factor=5.0 / 6.0):
    Dm = E * h / (1.0 - nu**2) * np.array([
        [1.0, nu, 0.0],
        [nu, 1.0, 0.0],
        [0.0, 0.0, 0.5 * (1.0 - nu)],
    ])
    Db = E * h**3 / (12.0 * (1.0 - nu**2)) * np.array([
        [1.0, nu, 0.0],
        [nu, 1.0, 0.0],
        [0.0, 0.0, 0.5 * (1.0 - nu)],
    ])
    G = E / (2.0 * (1.0 + nu))
    Ds = shear_factor * G * h * np.eye(2)
    drilling = 1.0e-6 * E * h
    return Dm, Db, Ds, drilling


def element_energy(qe, X, Dm, Db, Ds, drilling):
    area, grad = triangle_geometry(X)
    x = X + qe.reshape(3, 6)[:, 0:3]
    theta = qe.reshape(3, 6)[:, 3:6]
    R = np.array([exp_so3(th) for th in theta])
    d1 = R[:, :, 0]
    d2 = R[:, :, 1]
    d3 = R[:, :, 2]

    a1 = grad[:, 0] @ x
    a2 = grad[:, 1] @ x
    e_mem = np.array([
        0.5 * (a1 @ a1 - 1.0),
        0.5 * (a2 @ a2 - 1.0),
        a1 @ a2,
    ])

    d3_1 = grad[:, 0] @ d3
    d3_2 = grad[:, 1] @ d3
    kappa = np.array([
        d3_1 @ d1.mean(axis=0),
        d3_2 @ d2.mean(axis=0),
        d3_1 @ d2.mean(axis=0) + d3_2 @ d1.mean(axis=0),
    ])

    d3_bar = d3.mean(axis=0)
    d3_bar /= max(np.linalg.norm(d3_bar), 1.0e-12)
    gamma = np.array([a1 @ d3_bar, a2 @ d3_bar])

    drill = np.mean(theta[:, 2]) ** 2

    return 0.5 * area * (
        e_mem @ Dm @ e_mem
        + kappa @ Db @ kappa
        + gamma @ Ds @ gamma
        + drilling * drill
    )


def element_force_tangent(qe, X, Dm, Db, Ds, drilling):
    n = len(qe)
    fe = np.zeros(n)
    Ke = np.zeros((n, n))
    h = 1.0e-6
    e0 = element_energy(qe, X, Dm, Db, Ds, drilling)
    e_plus = np.zeros(n)
    e_minus = np.zeros(n)

    for i in range(n):
        qp = qe.copy()
        qm = qe.copy()
        qp[i] += h
        qm[i] -= h
        e_plus[i] = element_energy(qp, X, Dm, Db, Ds, drilling)
        e_minus[i] = element_energy(qm, X, Dm, Db, Ds, drilling)
        fe[i] = (e_plus[i] - e_minus[i]) / (2.0 * h)
        Ke[i, i] = (e_plus[i] - 2.0 * e0 + e_minus[i]) / (h**2)

    for i in range(n):
        for j in range(i + 1, n):
            qpp = qe.copy()
            qpm = qe.copy()
            qmp = qe.copy()
            qmm = qe.copy()

            qpp[i] += h
            qpp[j] += h
            qpm[i] += h
            qpm[j] -= h
            qmp[i] -= h
            qmp[j] += h
            qmm[i] -= h
            qmm[j] -= h

            hij = (
                element_energy(qpp, X, Dm, Db, Ds, drilling)
                - element_energy(qpm, X, Dm, Db, Ds, drilling)
                - element_energy(qmp, X, Dm, Db, Ds, drilling)
                + element_energy(qmm, X, Dm, Db, Ds, drilling)
            ) / (4.0 * h**2)
            Ke[i, j] = hij
            Ke[j, i] = hij

    return fe, Ke


def assemble_internal_force_tangent(q, nodes, elements, free, Dm, Db, Ds, drilling):
    free_index = {dof: i for i, dof in enumerate(free)}
    f = np.zeros_like(q)
    rows = []
    cols = []
    data = []

    for elem in elements:
        dofs = element_dofs(elem)
        fe, Ke = element_force_tangent(q[dofs], nodes[elem], Dm, Db, Ds, drilling)
        f[dofs] += fe
        for a_local, a_global in enumerate(dofs):
            row = free_index.get(a_global)
            if row is None:
                continue
            for b_local, b_global in enumerate(dofs):
                col = free_index.get(b_global)
                if col is None:
                    continue
                value = Ke[a_local, b_local]
                if value != 0.0:
                    rows.append(row)
                    cols.append(col)
                    data.append(value)

    K = csc_matrix((data, (rows, cols)), shape=(len(free), len(free)))
    return f[free], K


def assemble_lumped_mass(nodes, elements, rho, h):
    mass = np.zeros(6 * len(nodes))
    rotary = rho * h**3 / 12.0
    for elem in elements:
        area, _ = triangle_geometry(nodes[elem])
        m_node = rho * h * area / 3.0
        j_node = rotary * area / 3.0
        for node in elem:
            base = 6 * node
            mass[base:base + 3] += m_node
            mass[base + 3:base + 6] += j_node
    return mass


def solve_sparse(K, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        x = spsolve(K.tocsc(), rhs)
    if not np.all(np.isfinite(x)):
        raise MatrixRankWarning("non-finite sparse solution")
    return x


def initial_shape(nodes, width, height, amplitude):
    q = np.zeros(6 * len(nodes))
    x = nodes[:, 0]
    y = nodes[:, 1]
    q[2::6] = amplitude * np.sin(np.pi * x / width) * np.sin(np.pi * y / height)
    return q


def bilinear_interpolate_field(field, nx_src, ny_src, nx_dst, ny_dst):
    src = field.reshape(ny_src, nx_src)
    dst = np.zeros((ny_dst, nx_dst))
    sx = (nx_src - 1) / max(nx_dst - 1, 1)
    sy = (ny_src - 1) / max(ny_dst - 1, 1)

    for j_dst in range(ny_dst):
        y_src = j_dst * sy
        j0 = min(int(np.floor(y_src)), ny_src - 2)
        j1 = j0 + 1
        ty = y_src - j0
        if ny_src == 1:
            j0 = j1 = 0
            ty = 0.0

        for i_dst in range(nx_dst):
            x_src = i_dst * sx
            i0 = min(int(np.floor(x_src)), nx_src - 2)
            i1 = i0 + 1
            tx = x_src - i0
            if nx_src == 1:
                i0 = i1 = 0
                tx = 0.0

            v00 = src[j0, i0]
            v10 = src[j0, i1]
            v01 = src[j1, i0]
            v11 = src[j1, i1]
            dst[j_dst, i_dst] = (
                (1.0 - tx) * (1.0 - ty) * v00
                + tx * (1.0 - ty) * v10
                + (1.0 - tx) * ty * v01
                + tx * ty * v11
            )
    return dst.ravel()


def prolongate_structured_state(q_src, v_src, a_src, nx_src, ny_src, nx_dst, ny_dst):
    q_dst = np.zeros(6 * nx_dst * ny_dst)
    v_dst = np.zeros_like(q_dst)
    a_dst = np.zeros_like(q_dst)

    for dof in range(6):
        q_dst[dof::6] = bilinear_interpolate_field(q_src[dof::6], nx_src, ny_src, nx_dst, ny_dst)
        v_dst[dof::6] = bilinear_interpolate_field(v_src[dof::6], nx_src, ny_src, nx_dst, ny_dst)
        a_dst[dof::6] = bilinear_interpolate_field(a_src[dof::6], nx_src, ny_src, nx_dst, ny_dst)

    return q_dst, v_dst, a_dst


def run_shell_simulation(nx, ny, q0=None, v0=None, a0=None, total_time=None):
    width = 1.0
    height = 1.0

    E = 2.0e9
    nu = 0.30
    rho = 700.0
    h = 1.5e-3
    dt = 5.0e-4
    total_time = float(os.environ.get("SHELL_TOTAL_TIME", "0.006")) if total_time is None else total_time
    n_step = int(total_time / dt)
    beta = 0.25
    gamma = 0.5
    damping_alpha = 0.03
    max_iter = int(os.environ.get("SHELL_MAX_ITER", "4"))
    save_every = int(os.environ.get("SHELL_SAVE_EVERY", "1"))

    nodes, elements, xx, yy = build_square_mesh(nx, ny, width, height)
    _, free = boundary_and_free_dofs(nx, ny)
    Dm, Db, Ds, drilling = shell_material(E, nu, h)

    q = initial_shape(nodes, width, height, float(os.environ.get("SHELL_INITIAL_AMPLITUDE", "0.02"))) if q0 is None else q0.copy()
    v = np.zeros_like(q) if v0 is None else v0.copy()
    a = np.zeros_like(q) if a0 is None else a0.copy()

    mass = assemble_lumped_mass(nodes, elements, rho, h)
    damping = damping_alpha * mass

    qf = q[free].copy()
    vf = v[free].copy()
    af = a[free].copy()

    frames = [q[2::6].reshape(ny, nx).copy()]
    times = [0.0]

    for step in range(1, n_step + 1):
        t = step * dt
        q_pred = qf + dt * vf + dt**2 * (0.5 - beta) * af
        v_pred = vf + dt * (1.0 - gamma) * af
        qf_new = qf.copy()

        for _ in range(max_iter):
            q.fill(0.0)
            q[free] = qf_new
            af_new = (qf_new - q_pred) / (beta * dt**2)
            vf_new = v_pred + gamma * dt * af_new
            fint, Kt = assemble_internal_force_tangent(q, nodes, elements, free, Dm, Db, Ds, drilling)
            R = mass[free] * af_new + damping[free] * vf_new + fint

            if np.linalg.norm(R) < 1.0e-7:
                break

            meff = mass[free] / (beta * dt**2) + damping[free] * gamma / (beta * dt)
            Keff = Kt + diags(meff, offsets=0, format="csc")
            try:
                dq = solve_sparse(Keff, -R)
            except (MatrixRankWarning, RuntimeError, ValueError):
                dq = np.linalg.lstsq(Keff.toarray(), -R, rcond=None)[0]
            qf_new += dq
            if np.linalg.norm(dq) < 1.0e-10:
                break

        af_new = (qf_new - q_pred) / (beta * dt**2)
        vf_new = v_pred + gamma * dt * af_new
        qf, vf, af = qf_new, vf_new, af_new
        q.fill(0.0)
        q[free] = qf

        if step % save_every == 0:
            frames.append(q[2::6].reshape(ny, nx).copy())
            times.append(t)

    return {
        "frames": frames,
        "times": times,
        "xx": xx,
        "yy": yy,
        "q": q.copy(),
        "v": v.copy(),
        "a": a.copy(),
        "nx": nx,
        "ny": ny,
        "width": width,
        "height": height,
        "n_step": n_step,
        "n_saved_frames": len(frames),
        "n_nodes": len(nodes),
        "n_elements": len(elements),
        "n_total_dofs": len(q),
        "n_free_dofs": len(free),
    }


def summarize_result(result):
    w = result["q"][2::6]
    v_norm = np.linalg.norm(result["v"])
    a_norm = np.linalg.norm(result["a"])
    return {
        "nx": result["nx"],
        "ny": result["ny"],
        "nodes": result.get("n_nodes", result["nx"] * result["ny"]),
        "elements": result.get("n_elements", 2 * (result["nx"] - 1) * (result["ny"] - 1)),
        "total_dofs": result.get("n_total_dofs", 6 * result["nx"] * result["ny"]),
        "free_dofs": result.get("n_free_dofs", len(result["q"])),
        "n_step": result.get("n_step", max(len(result["times"]) - 1, 0)),
        "saved_frames": result.get("n_saved_frames", len(result["frames"])),
        "final_time": float(result["times"][-1]) if result["times"] else 0.0,
        "w_min": float(np.min(w)),
        "w_max": float(np.max(w)),
        "w_linf": float(np.max(np.abs(w))),
        "q_norm": float(np.linalg.norm(result["q"])),
        "v_norm": float(v_norm),
        "a_norm": float(a_norm),
    }


def print_level_summary(result, level=None, prefix="Level summary"):
    s = summarize_result(result)
    level_str = f" {level}" if level is not None else ""
    print(
        f"{prefix}{level_str}: "
        f"grid={s['nx']}x{s['ny']}, "
        f"nodes={s['nodes']}, elems={s['elements']}, "
        f"dofs={s['total_dofs']} (free={s['free_dofs']}), "
        f"steps={s['n_step']}, saved_frames={s['saved_frames']}, "
        f"t_final={s['final_time']:.4e}, "
        f"w=[{s['w_min']:.4e}, {s['w_max']:.4e}], "
        f"|w|_max={s['w_linf']:.4e}, "
        f"||q||={s['q_norm']:.4e}, ||v||={s['v_norm']:.4e}, ||a||={s['a_norm']:.4e}"
    )


def save_shell_state(result, path):
    np.savez_compressed(
        path,
        q=result["q"],
        v=result["v"],
        a=result["a"],
        times=np.asarray(result["times"], dtype=float),
        final_frame=result["frames"][-1],
        nx=np.asarray(result["nx"], dtype=int),
        ny=np.asarray(result["ny"], dtype=int),
        width=np.asarray(result["width"], dtype=float),
        height=np.asarray(result["height"], dtype=float),
    )
    print(f"Saved shell state to {path}")


def load_shell_state(path):
    data = np.load(path)
    return {
        "q": data["q"],
        "v": data["v"],
        "a": data["a"],
        "times": data["times"].tolist(),
        "frames": [data["final_frame"]],
        "nx": int(data["nx"]),
        "ny": int(data["ny"]),
        "width": float(data["width"]),
        "height": float(data["height"]),
    }


def refine_saved_state(state, refine_factor):
    fine_nx = (state["nx"] - 1) * refine_factor + 1
    fine_ny = (state["ny"] - 1) * refine_factor + 1
    q_fine0, v_fine0, a_fine0 = prolongate_structured_state(
        state["q"], state["v"], state["a"],
        state["nx"], state["ny"], fine_nx, fine_ny,
    )
    fine = run_shell_simulation(fine_nx, fine_ny, q0=q_fine0, v0=v_fine0, a0=a_fine0)
    print(
        f"Refined saved state: {state['nx']}x{state['ny']} -> "
        f"{fine_nx}x{fine_ny} (factor={refine_factor})"
    )
    return fine


def state_file_for_level(base_path, level, nx, ny):
    root, ext = os.path.splitext(base_path)
    if not ext:
        ext = ".npz"
    return f"{root}_L{level}_{nx}x{ny}{ext}"


def run_multilevel_refinement():
    state_in = os.environ.get("SHELL_STATE_IN")
    state_out = os.environ.get("SHELL_STATE_OUT", "shell_refined_state.npz")
    refine_factor = int(os.environ.get("SHELL_REFINE_FACTOR", "2"))
    refine_levels = int(os.environ.get("SHELL_REFINE_LEVELS", "1"))

    if state_in:
        current = load_shell_state(state_in)
        current["level"] = 0
        previous = current
        print_level_summary(current, level=0, prefix="Loaded state")
    else:
        coarse_nx = int(os.environ.get("SHELL_COARSE_NX", os.environ.get("SHELL_NX", "4")))
        coarse_ny = int(os.environ.get("SHELL_COARSE_NY", os.environ.get("SHELL_NY", "4")))
        current = run_shell_simulation(coarse_nx, coarse_ny)
        current["level"] = 0
        print_level_summary(current, level=0, prefix="Computed level")
        save_shell_state(current, state_file_for_level(state_out, 0, current["nx"], current["ny"]))
        previous = current

    history = [current]

    for level in range(1, refine_levels + 1):
        refined = refine_saved_state(previous, refine_factor)
        refined["level"] = level
        print_level_summary(refined, level=level, prefix="Computed level")
        save_shell_state(refined, state_file_for_level(state_out, level, refined["nx"], refined["ny"]))
        history.append(refined)
        previous = refined

    return history


def run_shell_with_prolongation():
    coarse_nx = int(os.environ.get("SHELL_COARSE_NX", os.environ.get("SHELL_NX", "4")))
    coarse_ny = int(os.environ.get("SHELL_COARSE_NY", os.environ.get("SHELL_NY", "4")))
    refine_factor = int(os.environ.get("SHELL_REFINE_FACTOR", "2"))
    fine_nx = (coarse_nx - 1) * refine_factor + 1
    fine_ny = (coarse_ny - 1) * refine_factor + 1

    coarse = run_shell_simulation(coarse_nx, coarse_ny)
    q_fine0, v_fine0, a_fine0 = prolongate_structured_state(
        coarse["q"], coarse["v"], coarse["a"],
        coarse_nx, coarse_ny, fine_nx, fine_ny,
    )
    fine = run_shell_simulation(fine_nx, fine_ny, q0=q_fine0, v0=v_fine0, a0=a_fine0)

    print(
        f"Prolongation refinement: coarse {coarse_nx}x{coarse_ny} -> "
        f"fine {fine_nx}x{fine_ny} (factor={refine_factor})"
    )
    print_level_summary(coarse, level=0, prefix="Computed level")
    print_level_summary(fine, level=1, prefix="Computed level")
    return coarse, fine


def animate_shell(
    frames,
    times,
    xx,
    yy,
    gif_path="newqwen_dynamic_newark_shell_finite_rotation_refined.gif",
    interval=80,
    force_gif=True,
    show_mesh=True,
):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    vmax = max(np.max(np.abs(frame)) for frame in frames)
    vmax = vmax if vmax > 0.0 else 1.0

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surface = [ax.plot_surface(
        xx,
        yy,
        frames[0],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        linewidth=0.7 if show_mesh else 0.0,
        edgecolor="k" if show_mesh else "none",
        antialiased=True,
        alpha=0.95,
    )]
    title = ax.set_title("")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("w")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_zlim(-1.2 * vmax, 1.2 * vmax)
    ax.view_init(elev=25, azim=-45)
    ax.set_box_aspect((1.0, 1.0, 0.35))
    fig.colorbar(surface[0], ax=ax, shrink=0.72, pad=0.08, label="w")

    def update(frame_id):
        surface[0].remove()
        surface[0] = ax.plot_surface(
            xx,
            yy,
            frames[frame_id],
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            linewidth=0.7 if show_mesh else 0.0,
            edgecolor="k" if show_mesh else "none",
            antialiased=True,
            alpha=0.95,
        )
        title.set_text(
            f"Finite-rotation director shell, grid {xx.shape[1]}x{xx.shape[0]}, "
            f"t={times[frame_id]:.4f}s"
        )
        return surface[0], title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False, repeat=True)
    plt.tight_layout()

    backend = matplotlib.get_backend().lower()
    noninteractive = ("agg", "pdf", "ps", "svg", "template", "cairo")
    if force_gif or any(name in backend for name in noninteractive):
        fps = max(1, int(1000 / interval))
        anim.save(gif_path, writer="pillow", fps=fps)
        print(f"Animation saved to {gif_path}")
    else:
        plt.show()
    return anim


def plot_refinement_snapshot(coarse, fine, image_path="shell_refinement_snapshot.png"):
    import matplotlib.pyplot as plt

    vmax = max(
        np.max(np.abs(coarse["frames"][-1])),
        np.max(np.abs(fine["frames"][-1])),
    )
    vmax = vmax if vmax > 0.0 else 1.0

    fig = plt.figure(figsize=(12, 5))
    axes = [
        fig.add_subplot(121, projection="3d"),
        fig.add_subplot(122, projection="3d"),
    ]
    datasets = [
        (axes[0], coarse, "Coarse mesh"),
        (axes[1], fine, "Refined mesh"),
    ]

    for ax, data, label in datasets:
        ax.plot_surface(
            data["xx"],
            data["yy"],
            data["frames"][-1],
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            linewidth=0.9,
            edgecolor="k",
            antialiased=True,
            alpha=0.95,
        )
        ax.set_title(f"{label}: {data['nx']}x{data['ny']} nodes")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("w")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_zlim(-1.2 * vmax, 1.2 * vmax)
        ax.view_init(elev=25, azim=-45)
        ax.set_box_aspect((1.0, 1.0, 0.35))

    plt.tight_layout()
    plt.savefig(image_path, dpi=180)
    print(f"Refinement snapshot saved to {image_path}")
    return fig


if __name__ == "__main__":
    state_out = os.environ.get("SHELL_STATE_OUT", "shell_refined_state.npz")
    refine_levels = int(os.environ.get("SHELL_REFINE_LEVELS", "1"))

    if refine_levels <= 1:
        state_in = os.environ.get("SHELL_STATE_IN")
        refine_factor = int(os.environ.get("SHELL_REFINE_FACTOR", "2"))

        if state_in:
            coarse = load_shell_state(state_in)
            fine = refine_saved_state(coarse, refine_factor)
        else:
            coarse, fine = run_shell_with_prolongation()

        save_shell_state(fine, state_out)
        if "xx" in coarse and "yy" in coarse:
            plot_refinement_snapshot(coarse, fine)
        animate_shell(fine["frames"], fine["times"], fine["xx"], fine["yy"])
    else:
        history = run_multilevel_refinement()
        coarse = history[-2]
        fine = history[-1]
        if "xx" in coarse and "yy" in coarse:
            plot_refinement_snapshot(coarse, fine)
        animate_shell(fine["frames"], fine["times"], fine["xx"], fine["yy"])
