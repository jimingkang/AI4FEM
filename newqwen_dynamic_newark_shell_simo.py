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


def newmark_finite_rotation_shell():
    width = 1.0
    height = 1.0
    nx = int(os.environ.get("SHELL_NX", "4"))
    ny = int(os.environ.get("SHELL_NY", "4"))

    E = 2.0e9
    nu = 0.30
    rho = 700.0
    h = 1.5e-3
    dt = 5.0e-4
    total_time = float(os.environ.get("SHELL_TOTAL_TIME", "0.006"))
    n_step = int(total_time / dt)
    beta = 0.25
    gamma = 0.5
    damping_alpha = 0.03
    max_iter = int(os.environ.get("SHELL_MAX_ITER", "4"))
    save_every = int(os.environ.get("SHELL_SAVE_EVERY", "1"))

    nodes, elements, xx, yy = build_square_mesh(nx, ny, width, height)
    _, free = boundary_and_free_dofs(nx, ny)
    Dm, Db, Ds, drilling = shell_material(E, nu, h)

    q = initial_shape(nodes, width, height, float(os.environ.get("SHELL_INITIAL_AMPLITUDE", "0.02")))
    v = np.zeros_like(q)
    a = np.zeros_like(q)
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

    return frames, times, xx, yy


def animate_shell(frames, times, xx, yy, gif_path="newqwen_dynamic_newark_shell_finite_rotation.gif", interval=80, force_gif=True):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    vmax = max(np.max(np.abs(frame)) for frame in frames)
    vmax = vmax if vmax > 0.0 else 1.0

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surface = [ax.plot_surface(xx, yy, frames[0], cmap="RdBu_r", vmin=-vmax, vmax=vmax, linewidth=0)]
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
        surface[0] = ax.plot_surface(xx, yy, frames[frame_id], cmap="RdBu_r", vmin=-vmax, vmax=vmax, linewidth=0)
        title.set_text(f"Finite-rotation director shell prototype, t={times[frame_id]:.4f}s")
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


if __name__ == "__main__":
    frames, times, xx, yy = newmark_finite_rotation_shell()
    animate_shell(frames, times, xx, yy)
