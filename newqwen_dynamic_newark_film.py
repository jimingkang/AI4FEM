import os
import warnings

import numpy as np
from scipy.sparse import csc_matrix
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
        raise ValueError("Degenerate triangle in membrane mesh.")

    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])
    grad = np.column_stack([b, c]) / (2.0 * area)

    return area, grad


def triangle_mass_matrix(xy, area_density):
    area, _ = triangle_geometry(xy)
    me = area_density * area / 12.0 * np.array(
        [
            [2.0, 1.0, 1.0],
            [1.0, 2.0, 1.0],
            [1.0, 1.0, 2.0],
        ]
    )
    return me


def assemble_mass_matrix(nodes, elements, area_density):
    rows = []
    cols = []
    m_data = []

    for elem in elements:
        me = triangle_mass_matrix(nodes[elem], area_density)
        for a_local, a_global in enumerate(elem):
            for b_local, b_global in enumerate(elem):
                rows.append(a_global)
                cols.append(b_global)
                m_data.append(me[a_local, b_local])

    n = len(nodes)
    return csc_matrix((m_data, (rows, cols)), shape=(n, n))


def membrane_material_matrix(E, nu, thickness):
    return E * thickness / (1.0 - nu**2) * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ]
    )


def triangle_internal_force_and_tangent(we, xy, tension, D):
    area, grad = triangle_geometry(xy)
    gx, gy = grad.T @ we

    strain = np.array([
        0.5 * gx**2,
        0.5 * gy**2,
        gx * gy,
    ])
    stress = D @ strain

    Bnl = np.zeros((3, 3))
    for a in range(3):
        bx, by = grad[a]
        Bnl[:, a] = [
            gx * bx,
            gy * by,
            gy * bx + gx * by,
        ]

    fe = area * (tension * (grad @ np.array([gx, gy])) + Bnl.T @ stress)

    Ke = area * (tension * (grad @ grad.T) + Bnl.T @ D @ Bnl)
    for a in range(3):
        bax, bay = grad[a]
        for b in range(3):
            bbx, bby = grad[b]
            Ke[a, b] += area * (
                stress[0] * bax * bbx
                + stress[1] * bay * bby
                + stress[2] * (bax * bby + bay * bbx)
            )

    return fe, 0.5 * (Ke + Ke.T)


def assemble_internal_force_and_tangent(w, nodes, elements, free, tension, D):
    free_index = {dof: i for i, dof in enumerate(free)}
    f = np.zeros(len(w))
    rows = []
    cols = []
    data = []

    for elem in elements:
        fe, Ke = triangle_internal_force_and_tangent(w[elem], nodes[elem], tension, D)
        f[elem] += fe

        for a_local, a_global in enumerate(elem):
            row = free_index.get(a_global)
            if row is None:
                continue
            for b_local, b_global in enumerate(elem):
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


def solve_sparse_linear_system(K, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        x = spsolve(K.tocsc(), rhs)
    if not np.all(np.isfinite(x)):
        raise MatrixRankWarning("sparse solve returned non-finite values")
    return x


def boundary_and_free_dofs(nx, ny):
    boundary = []
    for j in range(ny):
        for i in range(nx):
            node = j * nx + i
            if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                boundary.append(node)

    boundary = np.asarray(boundary, dtype=int)
    all_dofs = np.arange(nx * ny)
    free = np.setdiff1d(all_dofs, boundary)
    return boundary, free


def initial_drum_shape(nodes, width, height, amplitude):
    x = nodes[:, 0]
    y = nodes[:, 1]
    sigma = 0.13 * min(width, height)
    r2 = (x - 0.5 * width) ** 2 + (y - 0.5 * height) ** 2
    w = amplitude * np.exp(-r2 / (2.0 * sigma**2))

    # This envelope is exactly zero on the fixed square boundary.
    edge_envelope = (
        np.sin(np.pi * x / width)
        * np.sin(np.pi * y / height)
    )
    return w * edge_envelope


def newmark_drum_dynamics():
    width = 1.0
    height = 1.0
    nx = int(os.environ.get("DRUM_NX", "21"))
    ny = int(os.environ.get("DRUM_NY", "21"))

    tension = 80.0
    E = 2.0e6
    nu = 0.35
    thickness = 7.5e-4
    area_density = 0.25
    damping_alpha = 0.25

    dt = 5.0e-4
    total_time = float(os.environ.get("DRUM_TOTAL_TIME", "0.08"))
    n_step = int(total_time / dt)

    beta = 0.25
    gamma = 0.5

    initial_amplitude = float(os.environ.get("DRUM_INITIAL_AMPLITUDE", "0.035"))
    save_every = int(os.environ.get("DRUM_SAVE_EVERY", "2"))
    max_iter = int(os.environ.get("DRUM_MAX_ITER", "8"))
    tol = 1.0e-8

    nodes, elements, xx, yy = build_square_mesh(nx, ny, width, height)
    M = assemble_mass_matrix(nodes, elements, area_density)
    D = membrane_material_matrix(E, nu, thickness)
    _, free = boundary_and_free_dofs(nx, ny)

    Mf = M[free][:, free].tocsc()
    Cf = damping_alpha * Mf

    w = initial_drum_shape(nodes, width, height, initial_amplitude)
    v = np.zeros_like(w)
    a = np.zeros_like(w)

    wf = w[free].copy()
    vf = v[free].copy()
    af = a[free].copy()

    frames = [w.reshape(ny, nx).copy()]
    times = [0.0]

    for step in range(1, n_step + 1):
        t = step * dt

        w_pred = wf + dt * vf + dt**2 * (0.5 - beta) * af
        v_pred = vf + dt * (1.0 - gamma) * af

        wf_new = wf.copy()
        for _ in range(max_iter):
            w.fill(0.0)
            w[free] = wf_new

            af_new = (wf_new - w_pred) / (beta * dt**2)
            vf_new = v_pred + gamma * dt * af_new

            fint, Kt = assemble_internal_force_and_tangent(
                w,
                nodes,
                elements,
                free,
                tension,
                D,
            )
            residual = Mf @ af_new + Cf @ vf_new + fint

            if np.linalg.norm(residual) < tol:
                break

            Keff = Mf / (beta * dt**2) + Cf * (gamma / (beta * dt)) + Kt
            try:
                dw = solve_sparse_linear_system(Keff, -residual)
            except (MatrixRankWarning, RuntimeError, ValueError):
                dw = np.linalg.lstsq(Keff.toarray(), -residual, rcond=None)[0]

            wf_new += dw
            if np.linalg.norm(dw) < 1.0e-10:
                break

        af_new = (wf_new - w_pred) / (beta * dt**2)
        vf_new = v_pred + gamma * dt * af_new

        wf, vf, af = wf_new, vf_new, af_new
        w.fill(0.0)
        w[free] = wf

        if step % save_every == 0:
            frames.append(w.reshape(ny, nx).copy())
            times.append(t)

    return frames, times, xx, yy


def animate_drum(
    frames,
    times,
    xx,
    yy,
    gif_path="back_deformation_newqwen_dynamic_newark_drum.gif",
    interval=30,
    force_gif=True,
):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    force_gif = force_gif or os.environ.get("DRUM_SAVE_GIF", "").lower() in {"1", "true", "yes", "on"}
    frame_stride = int(os.environ.get("DRUM_FRAME_STRIDE", "1"))
    frame_stride = max(1, frame_stride)
    if frame_stride > 1:
        frames = frames[::frame_stride]
        times = times[::frame_stride]

    vmax = max(np.max(np.abs(frame)) for frame in frames)
    if vmax == 0.0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(
        frames[0],
        origin="lower",
        extent=[xx.min(), xx.max(), yy.min(), yy.max()],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="bilinear",
    )
    title = ax.set_title("")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    fig.colorbar(image, ax=ax, label="transverse displacement w")

    def update(frame_id):
        image.set_data(frames[frame_id])
        title.set_text(f"Nonlinear fixed-edge drum membrane, t={times[frame_id]:.4f}s")
        return image, title

    anim = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval,
        blit=False,
        repeat=True,
    )

    plt.tight_layout()

    backend = matplotlib.get_backend().lower()
    noninteractive_backends = ("agg", "pdf", "ps", "svg", "template", "cairo")
    should_save_gif = force_gif or any(name in backend for name in noninteractive_backends)

    if should_save_gif:
        fps = max(1, int(1000 / interval))
        anim.save(gif_path, writer="pillow", fps=fps)
        print(f"Animation saved to {gif_path}")
    else:
        plt.show()

    return anim


if __name__ == "__main__":
    frames, times, xx, yy = newmark_drum_dynamics()
    animate_drum(frames, times, xx, yy)
