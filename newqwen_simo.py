import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# Lie algebra tools
# ==========================================================

def hat(w):
    wx, wy, wz = w
    return np.array([
        [0.0, -wz,  wy],
        [wz,  0.0, -wx],
        [-wy, wx,  0.0]
    ])

def exp_so3(w):
    theta = np.linalg.norm(w)
    W = hat(w)

    if theta < 1e-12:
        return np.eye(3) + W + 0.5 * W @ W

    A = np.sin(theta) / theta
    B = (1.0 - np.cos(theta)) / theta**2

    return np.eye(3) + A * W + B * (W @ W)

# ==========================================================
# Beam mesh
# ==========================================================

def create_beam(L=1.0, n_node=30):

    X = np.zeros((n_node, 3))
    X[:, 0] = np.linspace(0, L, n_node)

    return X

# ==========================================================
# Cantilever beam with end torque
# ==========================================================

def solve_cantilever_end_moment(
        X,
        E=210e9,
        I=8.33e-10,
        M=10.0):

    """
    Cantilever beam with end moment Mz

    curvature:
        kappa = M / EI

    rotation:
        theta(x) = Mx/EI

    deformation:
        y(x)=Mx^2/(2EI)
    """

    x = X[:, 0]

    EI = E * I

    theta = M * x / EI

    y = M * x**2 / (2.0 * EI)

    x_def = X.copy()
    x_def[:, 1] = y

    R_all = []

    for th in theta:

        # rotation around z-axis
        w = np.array([0.0, 0.0, th])

        R = exp_so3(w)

        R_all.append(R)

    return x_def, np.array(R_all), theta

# ==========================================================
# Plot
# ==========================================================

def plot_beam(X, x_def, R_all, theta):

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')

    # undeformed
    ax.plot(
        X[:, 0],
        X[:, 1],
        X[:, 2],
        '--',
        linewidth=2,
        label='undeformed'
    )

    # deformed
    ax.plot(
        x_def[:, 0],
        x_def[:, 1],
        x_def[:, 2],
        '-o',
        linewidth=2,
        label='deformed'
    )

    # plot local frames
    scale = 0.05

    step = max(1, len(X)//10)

    for i in range(0, len(X), step):

        p = x_def[i]
        R = R_all[i]

        ex = R[:, 0] * scale
        ey = R[:, 1] * scale
        ez = R[:, 2] * scale

        ax.quiver(
            p[0], p[1], p[2],
            ex[0], ex[1], ex[2]
        )

        ax.quiver(
            p[0], p[1], p[2],
            ey[0], ey[1], ey[2]
        )

        ax.quiver(
            p[0], p[1], p[2],
            ez[0], ez[1], ez[2]
        )

    ax.set_title("Geometrically Exact Beam with End Torque")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.legend()

    ax.set_box_aspect([
        np.ptp(x_def[:, 0]),
        max(np.ptp(x_def[:, 1]), 1e-6),
        0.2
    ])

    plt.show()

def solve_cantilever_end_moment_exact(
        X,
        E=210e9,
        I=8.33e-10,
        M=200.0):

    s = X[:, 0]
    EI = E * I
    kappa = M / EI

    theta = kappa * s

    x_def = np.zeros_like(X)

    if abs(kappa) < 1e-12:
        x_def[:, 0] = s
        x_def[:, 1] = 0.0
    else:
        x_def[:, 0] = np.sin(kappa * s) / kappa
        x_def[:, 1] = (1.0 - np.cos(kappa * s)) / kappa

    R_all = []

    for th in theta:
        R = exp_so3(np.array([0.0, 0.0, th]))
        R_all.append(R)

    return x_def, np.array(R_all), theta
# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    # mesh
    X = create_beam(
        L=1.0,
        n_node=40
    )

    # solve
    x_def, R_all, theta = solve_cantilever_end_moment_exact(
        X,
        E=210e9,
        I=8.33e-10,
        M=500.0
    )

    # plot
    plot_beam(
        X,
        x_def,
        R_all,
        theta
    )