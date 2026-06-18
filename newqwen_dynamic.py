import numpy as np
import matplotlib.pyplot as plt


def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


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


def internal_force_fd(q, fixed_dofs, L, n_node, E, nu, A, I, ks):
    fint = np.zeros_like(q)
    h = 1e-6

    for a in range(len(q)):
        if a in fixed_dofs:
            continue

        q1 = q.copy()
        q2 = q.copy()

        q1[a] += h
        q2[a] -= h

        U1 = beam_energy(q1, L, n_node, E, nu, A, I, ks)
        U2 = beam_energy(q2, L, n_node, E, nu, A, I, ks)

        fint[a] = (U1 - U2) / (2 * h)

    return fint


def simulate_release():
    # -----------------------------
    # Beam parameters
    # -----------------------------
    L = 1.0
    n_node = 20

    E = 210e9
    nu = 0.3
    rho = 7800.0

    A = 1.0e-4
    I = 8.33e-10
    ks = 5.0 / 6.0

    F0 = 30.0
    M0 = 0.0

    dt = 2e-5
    total_time = 0.08
    n_step = int(total_time / dt)

    damping = 0.05

    # -----------------------------
    # Initial deformation caused by force
    # Then release force at t = 0
    # -----------------------------
    q = initial_static_shape(
        L, n_node, E, nu, A, I, ks, F0, M0
    )

    v = np.zeros_like(q)
    v[-2] = 0.02

    # left end fixed: x0, y0, theta0
    fixed_dofs = {0, 1, 2}

    # lumped mass
    Le = L / (n_node - 1)
    m_node = rho * A * Le
    J_node = rho * I * Le

    mass = np.zeros_like(q)
    mass[0::3] = m_node
    mass[1::3] = m_node
    mass[2::3] = 1e-3

    mass[0:3] = 1.0

    snapshots = []
    times = []

    save_every = max(1, n_step // 8)

    # -----------------------------
    # Time integration
    # -----------------------------
    for step in range(n_step):
        t = step * dt

        fint = internal_force_fd(
            q, fixed_dofs, L, n_node, E, nu, A, I, ks
        )

        # after release, external force = 0
        fext = np.zeros_like(q)

        acc = (fext - fint - damping * v) / mass

        for dof in fixed_dofs:
            acc[dof] = 0.0
            v[dof] = 0.0
            q[dof] = 0.0

        v += acc * dt
        q += v * dt

        q[0] = 0.0
        q[1] = 0.0
        q[2] = 0.0

        if step % save_every == 0:
            snapshots.append(q.copy())
            times.append(t)

    return snapshots, times, L, n_node


def plot_dynamic_deformation(snapshots, times, L, n_node):
    plt.figure(figsize=(10, 5))

    x0 = np.linspace(0, L, n_node)
    plt.plot(x0, np.zeros_like(x0), "--", label="undeformed")

    for q, t in zip(snapshots, times):
        x = q[0::3]
        y = q[1::3]
        plt.plot(x, y, label=f"t={t:.3f}s")

    plt.axis("equal")
    plt.grid(True)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Dynamic response after releasing end force")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    snapshots, times, L, n_node = simulate_release()
    plot_dynamic_deformation(snapshots, times, L, n_node)