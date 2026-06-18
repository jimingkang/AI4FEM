import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# 2D rotation matrix
# ==========================================================

def rot2(theta):
    """
    2D rotation matrix.

    R(theta) =
    [ cos(theta)  -sin(theta)
      sin(theta)   cos(theta) ]
    """
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array([
        [c, -s],
        [s,  c]
    ])


# ==========================================================
# Geometrically exact Timoshenko beam solver
# ==========================================================

def solve_geometrically_exact_timoshenko_beam(
        L=1.0,
        n_node=120,
        E=210e9,
        nu=0.3,
        A=1.0e-4,
        I=8.33e-10,
        k_s=5.0 / 6.0,
        F=200.0,
        M=100.0):
    """
    Cantilever geometrically exact Timoshenko beam.

    Left end fixed.
    Right end loaded by:
        - vertical force F
        - end moment M

    Unknowns here are constructed analytically/semi-analytically:
        theta'(s) = kappa(s)
        M_internal(s) = M + F(L-s)
        kappa(s) = M_internal(s) / EI
        gamma(s) = V / (k_s G A)

    Centerline:
        r'(s) = R(theta) [1, gamma]^T

    This is not a full Newton FEM solver.
    It is a geometrically exact integration model.
    """

    # -----------------------------
    # Shear modulus
    # -----------------------------
    G = E / (2.0 * (1.0 + nu))

    # -----------------------------
    # Arc-length coordinate
    # -----------------------------
    s = np.linspace(0.0, L, n_node)
    ds = s[1] - s[0]

    # -----------------------------
    # Section stiffness
    # -----------------------------
    EI = E * I
    GA = k_s * G * A

    # -----------------------------
    # Internal moment distribution
    # M_total(s) = end moment + moment caused by end force
    # -----------------------------
    moment = M + F * (L - s)

    # -----------------------------
    # Curvature
    # kappa = M / EI
    # -----------------------------
    kappa = moment / EI

    # -----------------------------
    # Shear force distribution
    # For an end vertical force, shear is constant
    # -----------------------------
    shear_force = F * np.ones_like(s)

    # -----------------------------
    # Shear strain
    # gamma = V / (k_s G A)
    # -----------------------------
    gamma = shear_force / GA

    # -----------------------------
    # Integrate curvature to get rotation theta
    # theta(s) = integral kappa ds
    # -----------------------------
    theta = np.zeros_like(s)

    for i in range(1, n_node):
        theta[i] = theta[i - 1] + 0.5 * (kappa[i - 1] + kappa[i]) * ds

    # -----------------------------
    # Integrate centerline
    # r'(s) = R(theta) [1, gamma]^T
    # -----------------------------
    x = np.zeros_like(s)
    y = np.zeros_like(s)

    for i in range(1, n_node):
        R0 = rot2(theta[i - 1])
        R1 = rot2(theta[i])

        local_strain_0 = np.array([1.0, gamma[i - 1]])
        local_strain_1 = np.array([1.0, gamma[i]])

        rprime0 = R0 @ local_strain_0
        rprime1 = R1 @ local_strain_1

        x[i] = x[i - 1] + 0.5 * (rprime0[0] + rprime1[0]) * ds
        y[i] = y[i - 1] + 0.5 * (rprime0[1] + rprime1[1]) * ds

    return {
        "s": s,
        "x": x,
        "y": y,
        "theta": theta,
        "kappa": kappa,
        "gamma": gamma,
        "moment": moment,
        "shear_force": shear_force,
        "EI": EI,
        "GA": GA
    }


# ==========================================================
# Euler-Bernoulli comparison
# ==========================================================

def solve_geometrically_exact_euler_bernoulli_beam(
        L=1.0,
        n_node=120,
        E=210e9,
        I=8.33e-10,
        F=200.0,
        M=100.0):
    """
    Geometrically exact Euler-Bernoulli comparison.

    EB condition:
        r'(s) = R(theta) e1

    No shear:
        gamma = 0
    """

    s = np.linspace(0.0, L, n_node)
    ds = s[1] - s[0]

    EI = E * I

    moment = M + F * (L - s)
    kappa = moment / EI

    theta = np.zeros_like(s)

    for i in range(1, n_node):
        theta[i] = theta[i - 1] + 0.5 * (kappa[i - 1] + kappa[i]) * ds

    x = np.zeros_like(s)
    y = np.zeros_like(s)

    for i in range(1, n_node):
        R0 = rot2(theta[i - 1])
        R1 = rot2(theta[i])

        e1 = np.array([1.0, 0.0])

        rprime0 = R0 @ e1
        rprime1 = R1 @ e1

        x[i] = x[i - 1] + 0.5 * (rprime0[0] + rprime1[0]) * ds
        y[i] = y[i - 1] + 0.5 * (rprime0[1] + rprime1[1]) * ds

    return {
        "s": s,
        "x": x,
        "y": y,
        "theta": theta,
        "kappa": kappa,
        "moment": moment
    }


# ==========================================================
# Plot deformed shape
# ==========================================================

def plot_beam(result_tim, result_eb=None, title="Geometrically exact Timoshenko beam"):
    s = result_tim["s"]
    x = result_tim["x"]
    y = result_tim["y"]
    theta = result_tim["theta"]

    plt.figure(figsize=(10, 5))

    # undeformed beam
    plt.plot(s, np.zeros_like(s), "--", linewidth=2, label="undeformed")

    # Timoshenko beam
    plt.plot(x, y, "-o", markersize=3, linewidth=2, label="Timoshenko")

    # EB comparison
    if result_eb is not None:
        plt.plot(
            result_eb["x"],
            result_eb["y"],
            "-",
            linewidth=2,
            label="Euler-Bernoulli, no shear"
        )

    # plot cross-section frames
    step = max(1, len(s) // 12)
    scale = 0.05 * max(1.0, np.max(s))

    for i in range(0, len(s), step):
        R = rot2(theta[i])

        e1 = R @ np.array([1.0, 0.0])
        e2 = R @ np.array([0.0, 1.0])

        plt.arrow(
            x[i], y[i],
            scale * e1[0], scale * e1[1],
            head_width=0.008,
            length_includes_head=True
        )

        plt.arrow(
            x[i], y[i],
            scale * e2[0], scale * e2[1],
            head_width=0.008,
            length_includes_head=True
        )

    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


# ==========================================================
# Plot internal resultants
# ==========================================================

def plot_internal_quantities(result):
    s = result["s"]

    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    axs[0].plot(s, result["moment"], linewidth=2)
    axs[0].set_ylabel("Moment M(s)")
    axs[0].grid(True)

    axs[1].plot(s, result["kappa"], linewidth=2)
    axs[1].set_ylabel("Curvature kappa(s)")
    axs[1].grid(True)

    axs[2].plot(s, result["gamma"], linewidth=2)
    axs[2].set_ylabel("Shear strain gamma(s)")
    axs[2].set_xlabel("s")
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    # -----------------------------
    # Parameters
    # -----------------------------
    L = 1.0
    n_node = 120

    E = 210e9
    nu = 0.3

    A = 1.0e-4
    I = 8.33e-10
    k_s = 5.0 / 6.0

    F = 200.0
    M = 100.0

    # -----------------------------
    # Solve Timoshenko beam
    # -----------------------------
    result_tim = solve_geometrically_exact_timoshenko_beam(
        L=L,
        n_node=n_node,
        E=E,
        nu=nu,
        A=A,
        I=I,
        k_s=k_s,
        F=F,
        M=M
    )

    # -----------------------------
    # Solve EB comparison
    # -----------------------------
    result_eb = solve_geometrically_exact_euler_bernoulli_beam(
        L=L,
        n_node=n_node,
        E=E,
        I=I,
        F=F,
        M=M
    )

    # -----------------------------
    # Plot
    # -----------------------------
    plot_beam(
        result_tim,
        result_eb,
        title="Geometrically exact Timoshenko beam with end force and moment"
    )

    plot_internal_quantities(result_tim)

    # -----------------------------
    # Print tip values
    # -----------------------------
    print("===== Tip response =====")
    print("Tip x =", result_tim["x"][-1])
    print("Tip y =", result_tim["y"][-1])
    print("Tip rotation theta =", result_tim["theta"][-1])
    print("Max curvature =", np.max(np.abs(result_tim["kappa"])))
    print("Max shear strain =", np.max(np.abs(result_tim["gamma"])))
    print("EI =", result_tim["EI"])
    print("k_s G A =", result_tim["GA"])