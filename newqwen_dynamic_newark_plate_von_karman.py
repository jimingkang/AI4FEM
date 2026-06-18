import os
import warnings

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def build_square_mesh(nx, ny, width=1.0, height=1.0):
    xs = np.linspace(0.0, width, nx)
    ys = np.linspace(0.0, height, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.column_stack([xx.ravel(), yy.ravel()])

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


def triangle_geometry(xy):
    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]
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
        base = 3 * node
        dofs.extend([base, base + 1, base + 2])
    return np.asarray(dofs, dtype=int)


def boundary_and_free_dofs(nx, ny):
    fixed = []
    for j in range(ny):
        for i in range(nx):
            if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                base = 3 * (j * nx + i)
                fixed.extend([base, base + 1, base + 2])

    fixed = np.asarray(fixed, dtype=int)
    all_dofs = np.arange(3 * nx * ny)
    free = np.setdiff1d(all_dofs, fixed)
    return fixed, free


def plate_material_matrices(E, nu, h, shear_factor):
    Db = E * h**3 / (12.0 * (1.0 - nu**2)) * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ]
    )
    G = E / (2.0 * (1.0 + nu))
    Ds = shear_factor * G * h * np.eye(2)
    Dm = E * h / (1.0 - nu**2) * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ]
    )
    return Db, Ds, Dm


def element_linear_plate_stiffness(xy, Db, Ds):
    area, grad = triangle_geometry(xy)
    Ke = np.zeros((9, 9))
    Bb = np.zeros((3, 9))
    Bs = np.zeros((2, 9))

    # One-point P1 triangle. N_a is evaluated at centroid.
    N = np.full(3, 1.0 / 3.0)
    for a in range(3):
        bx, by = grad[a]
        col = 3 * a

        # DOFs per node: [w, theta_x, theta_y].
        # kappa = [theta_x,x, theta_y,y, theta_x,y + theta_y,x].
        Bb[0, col + 1] = bx
        Bb[1, col + 2] = by
        Bb[2, col + 1] = by
        Bb[2, col + 2] = bx

        # Reissner-Mindlin shear: gamma = [w_x - theta_x, w_y - theta_y].
        Bs[0, col] = bx
        Bs[0, col + 1] = -N[a]
        Bs[1, col] = by
        Bs[1, col + 2] = -N[a]

    Ke += area * (Bb.T @ Db @ Bb + Bs.T @ Ds @ Bs)
    return 0.5 * (Ke + Ke.T)


def element_mass_matrix(xy, rho, h):
    area, _ = triangle_geometry(xy)
    M3 = area / 12.0 * np.array(
        [
            [2.0, 1.0, 1.0],
            [1.0, 2.0, 1.0],
            [1.0, 1.0, 2.0],
        ]
    )
    Me = np.zeros((9, 9))
    rotary = rho * h**3 / 12.0
    for a in range(3):
        for b in range(3):
            Me[3 * a, 3 * b] = rho * h * M3[a, b]
            Me[3 * a + 1, 3 * b + 1] = rotary * M3[a, b]
            Me[3 * a + 2, 3 * b + 2] = rotary * M3[a, b]
    return Me


def element_nonlinear_membrane_force_tangent(qe, xy, Dm, membrane_scale=1.0):
    area, grad = triangle_geometry(xy)
    we = qe[0::3]
    gx, gy = grad.T @ we

    strain = np.array([
        0.5 * gx**2,
        0.5 * gy**2,
        gx * gy,
    ])
    stress = membrane_scale * (Dm @ strain)

    Bnl = np.zeros((3, 3))
    for a in range(3):
        bx, by = grad[a]
        Bnl[:, a] = [
            gx * bx,
            gy * by,
            gy * bx + gx * by,
        ]

    fw = area * (Bnl.T @ stress)
    Kww = area * (Bnl.T @ (membrane_scale * Dm) @ Bnl)
    for a in range(3):
        bax, bay = grad[a]
        for b in range(3):
            bbx, bby = grad[b]
            Kww[a, b] += area * (
                stress[0] * bax * bbx
                + stress[1] * bay * bby
                + stress[2] * (bax * bby + bay * bbx)
            )

    fe = np.zeros(9)
    Ke = np.zeros((9, 9))
    fe[0::3] = fw
    for a in range(3):
        for b in range(3):
            Ke[3 * a, 3 * b] = Kww[a, b]

    return fe, 0.5 * (Ke + Ke.T)


def assemble_constant_matrices(nodes, elements, Db, Ds, rho, h):
    rows = []
    cols = []
    k_data = []
    m_data = []
    ndof = 3 * len(nodes)

    for elem in elements:
        dofs = element_dofs(elem)
        Ke = element_linear_plate_stiffness(nodes[elem], Db, Ds)
        Me = element_mass_matrix(nodes[elem], rho, h)
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                rows.append(a_global)
                cols.append(b_global)
                k_data.append(Ke[a_local, b_local])
                m_data.append(Me[a_local, b_local])

    K = csc_matrix((k_data, (rows, cols)), shape=(ndof, ndof))
    M = csc_matrix((m_data, (rows, cols)), shape=(ndof, ndof))
    return K, M


def assemble_nonlinear_membrane(q, nodes, elements, free, Dm, membrane_scale):
    free_index = {dof: i for i, dof in enumerate(free)}
    f = np.zeros(len(q))
    rows = []
    cols = []
    data = []

    for elem in elements:
        dofs = element_dofs(elem)
        fe, Ke = element_nonlinear_membrane_force_tangent(
            q[dofs],
            nodes[elem],
            Dm,
            membrane_scale,
        )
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


def solve_sparse(K, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        x = spsolve(K.tocsc(), rhs)
    if not np.all(np.isfinite(x)):
        raise MatrixRankWarning("non-finite sparse solution")
    return x


def initial_plate_shape(nodes, width, height, amplitude):
    x = nodes[:, 0]
    y = nodes[:, 1]
    envelope = np.sin(np.pi * x / width) * np.sin(np.pi * y / height)
    bump = np.exp(-((x - 0.5 * width) ** 2 + (y - 0.5 * height) ** 2) / (2.0 * (0.16 * width) ** 2))
    w = amplitude * envelope * bump

    q = np.zeros(3 * len(nodes))
    q[0::3] = w
    q[1::3] = 0.0
    q[2::3] = 0.0
    return q


def newmark_plate_dynamics():
    width = 1.0
    height = 1.0
    nx = int(os.environ.get("PLATE_NX", "13"))
    ny = int(os.environ.get("PLATE_NY", "13"))

    E = 2.0e9
    nu = 0.30
    rho = 700.0
    h = 1.5e-3
    shear_factor = 5.0 / 6.0
    membrane_scale = float(os.environ.get("PLATE_MEMBRANE_SCALE", "1.0"))

    dt = 5.0e-4
    total_time = float(os.environ.get("PLATE_TOTAL_TIME", "0.08"))
    n_step = int(total_time / dt)
    beta = 0.25
    gamma = 0.5
    damping_alpha = 0.05
    max_iter = int(os.environ.get("PLATE_MAX_ITER", "8"))
    save_every = int(os.environ.get("PLATE_SAVE_EVERY", "2"))

    initial_amplitude = float(os.environ.get("PLATE_INITIAL_AMPLITUDE", "0.025"))

    nodes, elements, xx, yy = build_square_mesh(nx, ny, width, height)
    Db, Ds, Dm = plate_material_matrices(E, nu, h, shear_factor)
    K_linear, M = assemble_constant_matrices(nodes, elements, Db, Ds, rho, h)
    _, free = boundary_and_free_dofs(nx, ny)

    Klf = K_linear[free][:, free].tocsc()
    Mf = M[free][:, free].tocsc()
    Cf = damping_alpha * Mf

    q = initial_plate_shape(nodes, width, height, initial_amplitude)
    v = np.zeros_like(q)
    a = np.zeros_like(q)

    qf = q[free].copy()
    vf = v[free].copy()
    af = a[free].copy()

    frames = [q[0::3].reshape(ny, nx).copy()]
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

            fnl, Knl = assemble_nonlinear_membrane(q, nodes, elements, free, Dm, membrane_scale)
            residual = Mf @ af_new + Cf @ vf_new + Klf @ qf_new + fnl

            if np.linalg.norm(residual) < 1.0e-7:
                break

            Keff = Mf / (beta * dt**2) + Cf * (gamma / (beta * dt)) + Klf + Knl
            try:
                dq = solve_sparse(Keff, -residual)
            except (MatrixRankWarning, RuntimeError, ValueError):
                dq = np.linalg.lstsq(Keff.toarray(), -residual, rcond=None)[0]

            qf_new += dq
            if np.linalg.norm(dq) < 1.0e-10:
                break

        af_new = (qf_new - q_pred) / (beta * dt**2)
        vf_new = v_pred + gamma * dt * af_new

        qf, vf, af = qf_new, vf_new, af_new
        q.fill(0.0)
        q[free] = qf

        if step % save_every == 0:
            frames.append(q[0::3].reshape(ny, nx).copy())
            times.append(t)

    return frames, times, xx, yy


def animate_plate(
    frames,
    times,
    xx,
    yy,
    gif_path="newqwen_dynamic_newark_plate.gif",
    interval=30,
    force_gif=True,
):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    force_gif = force_gif or os.environ.get("PLATE_SAVE_GIF", "").lower() in {"1", "true", "yes", "on"}
    frame_stride = int(os.environ.get("PLATE_FRAME_STRIDE", "1"))
    frame_stride = max(1, frame_stride)
    if frame_stride > 1:
        frames = frames[::frame_stride]
        times = times[::frame_stride]

    vmax = max(np.max(np.abs(frame)) for frame in frames)
    if vmax == 0.0:
        vmax = 1.0

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surface = [ax.plot_surface(
        xx,
        yy,
        frames[0],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        linewidth=0,
        antialiased=True,
    )]
    title = ax.set_title("")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("w")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_zlim(-1.2 * vmax, 1.2 * vmax)
    ax.view_init(elev=25, azim=-65)
    ax.set_box_aspect((1.0, 1.0, 0.35))
    fig.colorbar(surface[0], ax=ax, shrink=0.72, pad=0.08, label="transverse displacement w")

    def update(frame_id):
        surface[0].remove()
        surface[0] = ax.plot_surface(
            xx,
            yy,
            frames[frame_id],
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            linewidth=0,
            antialiased=True,
        )
        title.set_text(f"Nonlinear Reissner-Mindlin plate, t={times[frame_id]:.4f}s")
        return surface[0], title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False, repeat=True)
    plt.tight_layout()

    backend = matplotlib.get_backend().lower()
    noninteractive_backends = ("agg", "pdf", "ps", "svg", "template", "cairo")
    if force_gif or any(name in backend for name in noninteractive_backends):
        fps = max(1, int(1000 / interval))
        anim.save(gif_path, writer="pillow", fps=fps)
        print(f"Animation saved to {gif_path}")
    else:
        plt.show()

    return anim


if __name__ == "__main__":
    frames, times, xx, yy = newmark_plate_dynamics()
    animate_plate(frames, times, xx, yy)
