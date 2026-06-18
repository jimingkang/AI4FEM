import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve
import warnings


def rot2(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s], [s, c]])


def beam_energy(q, L, n_node, E, nu, A, I, ks):
    G = E / (2 * (1 + nu))
    Le = L / (n_node - 1)

    EA = E * A
    GA = ks * G * A
    EI = E * I

    U = 0.0

    for e in range(n_node - 1):
        i = e
        j = e + 1

        ri = q[3*i:3*i+2]
        rj = q[3*j:3*j+2]

        thi = q[3*i+2]
        thj = q[3*j+2]

        r_prime = (rj - ri) / Le
        theta_mid = 0.5 * (thi + thj)
        R = rot2(theta_mid)

        strain = R.T @ r_prime - np.array([1.0, 0.0])

        axial = strain[0]
        shear = strain[1]
        kappa = (thj - thi) / Le

        Ue = 0.5 * Le * (
            EA * axial**2 +
            GA * shear**2 +
            EI * kappa**2
        )

        U += Ue

    return U


def element_energy(qe, Le, E, nu, A, I, ks):
    G = E / (2 * (1 + nu))
    EA = E * A
    GA = ks * G * A
    EI = E * I

    ri = qe[0:2]
    rj = qe[3:5]
    thi = qe[2]
    thj = qe[5]

    r_prime = (rj - ri) / Le
    theta_mid = 0.5 * (thi + thj)
    R = rot2(theta_mid)
    strain = R.T @ r_prime - np.array([1.0, 0.0])
    kappa = (thj - thi) / Le

    return 0.5 * Le * (
        EA * strain[0] ** 2
        + GA * strain[1] ** 2
        + EI * kappa ** 2
    )


def element_strain_derivatives(qe, Le):
    ri = qe[0:2]
    rj = qe[3:5]
    theta_mid = 0.5 * (qe[2] + qe[5])

    c = np.cos(theta_mid)
    s = np.sin(theta_mid)
    px, py = (rj - ri) / Le

    axial = c * px + s * py - 1.0
    shear = -s * px + c * py

    B = np.array([
        [-c / Le, -s / Le, 0.5 * shear, c / Le, s / Le, 0.5 * shear],
        [s / Le, -c / Le, -0.5 * (axial + 1.0), -s / Le, c / Le, -0.5 * (axial + 1.0)],
    ])

    H_axial = np.zeros((6, 6))
    H_shear = np.zeros((6, 6))
    theta_dofs = (2, 5)

    for th in theta_dofs:
        H_axial[0, th] = H_axial[th, 0] = s / (2.0 * Le)
        H_axial[1, th] = H_axial[th, 1] = -c / (2.0 * Le)
        H_axial[3, th] = H_axial[th, 3] = -s / (2.0 * Le)
        H_axial[4, th] = H_axial[th, 4] = c / (2.0 * Le)

        H_shear[0, th] = H_shear[th, 0] = c / (2.0 * Le)
        H_shear[1, th] = H_shear[th, 1] = s / (2.0 * Le)
        H_shear[3, th] = H_shear[th, 3] = -c / (2.0 * Le)
        H_shear[4, th] = H_shear[th, 4] = -s / (2.0 * Le)

    for a in theta_dofs:
        for b in theta_dofs:
            H_axial[a, b] = -0.25 * (axial + 1.0)
            H_shear[a, b] = -0.25 * shear

    return axial, shear, B, H_axial, H_shear


def element_internal_force(qe, Le, E, nu, A, I, ks):
    G = E / (2 * (1 + nu))
    EA = E * A
    GA = ks * G * A
    EI = E * I

    axial, shear, B, _, _ = element_strain_derivatives(qe, Le)
    kappa = (qe[5] - qe[2]) / Le

    stress = np.array([EA * axial, GA * shear])
    fe = Le * (B.T @ stress)
    fe[2] -= EI * kappa
    fe[5] += EI * kappa
    return fe


def element_dofs(e):
    return np.array([
        3 * e,
        3 * e + 1,
        3 * e + 2,
        3 * (e + 1),
        3 * (e + 1) + 1,
        3 * (e + 1) + 2,
    ])


def internal_force(q, free_dofs, L, n_node, E, nu, A, I, ks):
    f = np.zeros_like(q)
    Le = L / (n_node - 1)

    for e in range(n_node - 1):
        elem_dofs = element_dofs(e)
        fe = element_internal_force(q[elem_dofs], Le, E, nu, A, I, ks)
        f[elem_dofs] += fe

    return f


def element_tangent_stiffness(qe, Le, E, nu, A, I, ks):
    G = E / (2 * (1 + nu))
    EA = E * A
    GA = ks * G * A
    EI = E * I

    axial, shear, B, H_axial, H_shear = element_strain_derivatives(qe, Le)

    Ke = Le * (
        EA * np.outer(B[0], B[0])
        + GA * np.outer(B[1], B[1])
        + EA * axial * H_axial
        + GA * shear * H_shear
    )

    k_curv = EI / Le
    Ke[2, 2] += k_curv
    Ke[2, 5] -= k_curv
    Ke[5, 2] -= k_curv
    Ke[5, 5] += k_curv

    return 0.5 * (Ke + Ke.T)


def tangent_stiffness(q, free_dofs, L, n_node, E, nu, A, I, ks):
    free_index = {dof: i for i, dof in enumerate(free_dofs)}
    rows = []
    cols = []
    data = []
    Le = L / (n_node - 1)

    for e in range(n_node - 1):
        elem_dofs = element_dofs(e)
        Ke = element_tangent_stiffness(q[elem_dofs], Le, E, nu, A, I, ks)

        for a_local, a_global in enumerate(elem_dofs):
            row = free_index.get(a_global)
            if row is None:
                continue
            for b_local, b_global in enumerate(elem_dofs):
                col = free_index.get(b_global)
                if col is None:
                    continue
                value = Ke[a_local, b_local]
                if value != 0.0:
                    rows.append(row)
                    cols.append(col)
                    data.append(value)

    return csc_matrix((data, (rows, cols)), shape=(len(free_dofs), len(free_dofs)))


def solve_sparse_linear_system(K_sparse, rhs, reg=1e-6):
    K_sparse = K_sparse + reg * diags(
        np.ones(K_sparse.shape[0], dtype=K_sparse.dtype),
        offsets=0,
        format="csc",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        x = spsolve(K_sparse, rhs)

    if not np.all(np.isfinite(x)):
        raise MatrixRankWarning("sparse solve returned non-finite values")

    return x


def initial_static_shape(L, n_node, E, nu, A, I, ks, F0, M0):
    G = E / (2 * (1 + nu))

    s = np.linspace(0, L, n_node)
    ds = s[1] - s[0]

    EI = E * I
    GA = ks * G * A

    moment = M0 + F0 * (L - s)
    kappa = moment / EI
    gamma = F0 / GA * np.ones_like(s)

    theta = np.zeros_like(s)

    for i in range(1, n_node):
        theta[i] = theta[i-1] + 0.5 * (kappa[i-1] + kappa[i]) * ds

    x = np.zeros_like(s)
    y = np.zeros_like(s)

    for i in range(1, n_node):
        R0 = rot2(theta[i-1])
        R1 = rot2(theta[i])

        eps0 = np.array([1.0, gamma[i-1]])
        eps1 = np.array([1.0, gamma[i]])

        r0 = R0 @ eps0
        r1 = R1 @ eps1

        x[i] = x[i-1] + 0.5 * (r0[0] + r1[0]) * ds
        y[i] = y[i-1] + 0.5 * (r0[1] + r1[1]) * ds

    q = np.zeros(3 * n_node)
    q[0::3] = x
    q[1::3] = y
    q[2::3] = theta

    return q


def build_mass_matrix(L, n_node, rho, A, I):
    ndof = 3 * n_node
    M = np.zeros(ndof)

    Le = L / (n_node - 1)

    m_node = rho * A * Le
    j_node = rho * A * Le**3 / 12.0

    M[0::3] = m_node
    M[1::3] = m_node
    M[2::3] = j_node

    return M


def newmark_implicit_dynamics():
    # -------------------------
    # parameters
    # -------------------------
    L = 1.0
    n_node = 20

    E = 210e7
    nu = 0.3
    rho = 7800.0

    A = 1.0e-6
    I = 8.33e-8
    ks = 5.0 / 6.0

    F0 = 50.0
    M0 = 0.0

    dt = 1e-4
    total_time = 0.05
    n_step = int(total_time / dt)

    beta = 0.25
    gamma = 0.5

    damping_alpha = 0.02

    ndof = 3 * n_node

    fixed_dofs = [0, 1, 2]
    free_dofs = [i for i in range(ndof) if i not in fixed_dofs]

    # -------------------------
    # initial condition
    # -------------------------
    q = initial_static_shape(
        L, n_node, E, nu, A, I, ks, F0, M0
    )

    v = np.zeros_like(q)
    a = np.zeros_like(q)

    mass = build_mass_matrix(L, n_node, rho, A, I)
    damping = damping_alpha * mass

    frames = [q.copy()]
    frame_labels = ["initial static shape"]

    # -------------------------
    # time integration
    # -------------------------
    for step in range(n_step):
        t = step * dt

        q_old = q.copy()
        v_old = v.copy()
        a_old = a.copy()

        # Newmark prediction
        q_pred = q_old + dt * v_old + dt**2 * (0.5 - beta) * a_old
        v_pred = v_old + dt * (1.0 - gamma) * a_old

        q_new = q.copy()

        # Newton iteration
        for it in range(20):
            a_new = (q_new - q_pred) / (beta * dt**2)
            v_new = v_pred + gamma * dt * a_new

            fint = internal_force(
                q_new, free_dofs, L, n_node, E, nu, A, I, ks
            )

            # after release: external force = 0
            residual = (
                mass * a_new
                + damping * v_new
                + fint
            )

            R = residual[free_dofs]
            res_norm = np.linalg.norm(R)

            frames.append(q_new.copy())
            frame_labels.append(f"step={step + 1}, iter={it}, t={t:.5f}s, |R|={res_norm:.2e}")

            if res_norm < 1e-6:
                break

            Kt = tangent_stiffness(
                q_new, free_dofs, L, n_node, E, nu, A, I, ks
            )

            meff_diag = (
                mass[free_dofs] / (beta * dt**2)
                + damping[free_dofs] * gamma / (beta * dt)
            )

            Keff = Kt + diags(meff_diag, offsets=0, format="csc")

            try:
                dq = solve_sparse_linear_system(Keff, -R, reg=1e-6)
            except (MatrixRankWarning, RuntimeError, ValueError):
                Keff_dense = Keff.toarray()
                dq = np.linalg.lstsq(Keff_dense + 1e-6 * np.eye(Keff.shape[0]), -R, rcond=None)[0]

            q_new[free_dofs] += dq
            frames.append(q_new.copy())
            frame_labels.append(
                f"step={step + 1}, iter={it + 1}, t={t:.5f}s, |dq|={np.linalg.norm(dq):.2e}"
            )

            if np.linalg.norm(dq) < 1e-9:
                break

        q = q_new.copy()
        a = (q - q_pred) / (beta * dt**2)
        v = v_pred + gamma * dt * a

        q[fixed_dofs] = 0.0
        v[fixed_dofs] = 0.0
        a[fixed_dofs] = 0.0

    return frames, frame_labels, L, n_node


def animate_iterations(
    frames,
    frame_labels,
    L,
    n_node,
    gif_path="back_newqwen_dynamic_newark_iterations.gif",
    interval=60,
    force_gif=True,
    frame_stride=1,
):
    import os
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    force_gif = force_gif or os.environ.get("BEAM_SAVE_GIF", "").lower() in {"1", "true", "yes", "on"}
    frame_stride = int(os.environ.get("BEAM_FRAME_STRIDE", frame_stride))
    frame_stride = max(1, frame_stride)
    if frame_stride > 1:
        frames = frames[::frame_stride]
        frame_labels = frame_labels[::frame_stride]

    fig, ax = plt.subplots(figsize=(10, 5))
    x0 = np.linspace(0, L, n_node)
    ax.plot(x0, np.zeros_like(x0), "--", color="0.5", label="undeformed")

    all_x = np.concatenate([q[0::3] for q in frames] + [x0])
    all_y = np.concatenate([q[1::3] for q in frames] + [np.zeros_like(x0)])
    x_margin = 0.05 * max(1.0, np.ptp(all_x))
    y_margin = 0.05 * max(1.0, np.ptp(all_y))

    line, = ax.plot([], [], "-o", color="tab:red", markersize=3, label="current iteration")
    title = ax.set_title("")

    ax.set_xlim(np.min(all_x) - x_margin, np.max(all_x) + x_margin)
    ax.set_ylim(np.min(all_y) - y_margin, np.max(all_y) + y_margin)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()

    def update(frame_id):
        q = frames[frame_id]
        line.set_data(q[0::3], q[1::3])
        title.set_text(frame_labels[frame_id])
        return line, title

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
        try:
            plt.show()
        except Exception as exc:
            fps = max(1, int(1000 / interval))
            print(f"Matplotlib animation display failed ({exc}); saving GIF instead.")
            anim.save(gif_path, writer="pillow", fps=fps)
            print(f"Animation saved to {gif_path}")

    return anim


if __name__ == "__main__":
    frames, frame_labels, L, n_node = newmark_implicit_dynamics()
    animate_iterations(frames, frame_labels, L, n_node)
