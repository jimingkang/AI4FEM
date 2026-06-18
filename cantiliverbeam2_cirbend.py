import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from gpu_linalg import linalg_backend_name, solve_linear_system, solve_linear_system_regularized


# ================= Lie Group SO(3) Helpers =================
def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def rot_vec_to_mat(theta):
    """Rotation vector -> SO(3) matrix"""
    return expm(skew(theta))


def mat_to_rot_vec(R):
    """SO(3) matrix -> Rotation vector"""
    trace = np.trace(R)
    theta = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    if theta < 1e-10: return np.zeros(3)
    vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    return (theta / np.sin(theta)) * vec


# ================= Simo GEB Element (SIGN-CORRECTED) =================
class SimoBeamElementLie:
    def __init__(self, L, E, nu, A, Iy, Iz, J):
        self.L = L
        self.E = E
        self.G = E / (2.0 * (1.0 + nu))
        self.A = A
        self.Iy = Iy
        self.Iz = Iz
        self.J = J
        self.C_gamma = np.diag([self.E * self.A, self.G * self.A, self.G * self.A])
        self.C_kappa = np.diag([self.G * self.J, self.E * self.Iy, self.E * self.Iz])

    def compute_internal_forces(self, U):
        x1, x2 = U[0:3], U[6:9]
        th1, th2 = U[3:6], U[9:12]
        R1, R2 = rot_vec_to_mat(th1), rot_vec_to_mat(th2)
        R_rel = R1.T @ R2
        omega = mat_to_rot_vec(R_rel)

        f_int = np.zeros(12)
        gp, w = [0.2113, 0.7887], [0.5, 0.5]

        for xi, wg in zip(gp, w):
            R = R1 @ rot_vec_to_mat(xi * omega)
            R_T = R.T
            dx_ds = (x2 - x1) / self.L

            gamma = R_T @ dx_ds - np.array([1.0, 0.0, 0.0])
            kappa = omega / self.L

            N_sec = self.C_gamma @ gamma
            M_sec = self.C_kappa @ kappa

            N, dN = [1 - xi, xi], [-1 / self.L, 1 / self.L]
            B_gamma = np.zeros((3, 12))
            B_kappa = np.zeros((3, 12))

            # δγ = Λᵀ δx' + γ × δθ
            B_gamma[:, 0:3] = dN[0] * R_T;
            B_gamma[:, 3:6] = N[0] * skew(gamma)
            B_gamma[:, 6:9] = dN[1] * R_T;
            B_gamma[:, 9:12] = N[1] * skew(gamma)

            # 🔧 CORRECTED: δκ = δθ' - κ × δθ (minus sign for proper virtual work)
            B_kappa[:, 3:6] = dN[0] * np.eye(3) - N[0] * skew(kappa)
            B_kappa[:, 9:12] = dN[1] * np.eye(3) - N[1] * skew(kappa)

            f_int += wg * self.L * (B_gamma.T @ N_sec + B_kappa.T @ M_sec)
        return f_int

    def compute_tangent_stiffness(self, U, eps=1e-5):
        n, K = 12, np.zeros((12, 12))
        f0 = self.compute_internal_forces(U)
        for i in range(n):
            U_p = U.copy();
            U_p[i] += eps
            K[:, i] = (self.compute_internal_forces(U_p) - f0) / eps
        return K


# ================= Solver with Direction Check =================
def solve_circle_bending(theta_total=np.pi, n_elem=50, n_steps=30):
    L_total = 1.0
    E = 70e9
    nu = 0.3
    h = 0.02
    A = h ** 2
    I = h ** 4 / 12
    J = 0.1406 * h ** 4

    L_elem = L_total / n_elem
    beam = SimoBeamElementLie(L_elem, E, nu, A, I, I, J)

    n_nodes = n_elem + 1
    n_dof = 6 * n_nodes
    U = np.zeros(n_dof)

    R_theory = L_total / theta_total
    M_theory = E * I / R_theory

    tip_dof = np.arange(6 * (n_nodes - 1), 6 * n_nodes)
    fixed_dofs = np.arange(6)
    free_dofs = np.arange(6, n_dof)

    print(f"🎯 Target: θ={np.degrees(theta_total):.0f}°, R={R_theory:.4f}m, M={M_theory:.2f} N·m")
    print(f" Linear solver backend: {linalg_backend_name()}")

    # 🔍 DIRECTION CHECK: Apply tiny moment to check bending direction
    F_test = np.zeros(n_dof)
    F_test[tip_dof[5]] = 1.0  # Unit M_z
    K_test = np.zeros((n_dof, n_dof))
    for e in range(n_elem):
        dm = np.arange(6 * e, 6 * (e + 2))
        K_test[np.ix_(dm, dm)] += beam.compute_tangent_stiffness(np.zeros(12))

    dU_test = solve_linear_system(K_test[np.ix_(free_dofs, free_dofs)], F_test[free_dofs])
    tip_y_disp = dU_test[tip_dof[1] - 6]
    print(f" Direction check: Unit M_z gives tip Y = {tip_y_disp:.4e}")

    # Auto-correct moment sign for CCW bending (towards +Y)
    M_sign = 1.0 if tip_y_disp > 0 else -1.0
    M_dir = np.array([0, 0, M_sign * M_theory])
    print(f" Using moment direction: M = {M_dir} (sign={M_sign})")

    load_factors = np.linspace(0, 1, n_steps + 1)[1:]

    for step, lam in enumerate(load_factors, 1):
        # Follower moment
        R_tip = rot_vec_to_mat(U[tip_dof[3:6]])
        M_global = R_tip @ M_dir

        F_ext = np.zeros(n_dof)
        F_ext[tip_dof[3:6]] = M_global * lam

        for it in range(25):
            F_int = np.zeros(n_dof)
            K_glob = np.zeros((n_dof, n_dof))

            for e in range(n_elem):
                dm = np.arange(6 * e, 6 * (e + 2))
                F_int[dm] += beam.compute_internal_forces(U[dm])
                K_glob[np.ix_(dm, dm)] += beam.compute_tangent_stiffness(U[dm])

            R_vec = F_ext[free_dofs] - F_int[free_dofs]
            if np.linalg.norm(R_vec) < 1e-5: break

            K_free = K_glob[np.ix_(free_dofs, free_dofs)]
            dU = solve_linear_system_regularized(K_free, R_vec, reg=1e-8)

            if np.linalg.norm(dU) > 0.08: dU *= 0.08 / np.linalg.norm(dU)
            U[free_dofs] += dU

    # Verify
    x, y = U[0::6], U[1::6]
    A_mat = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    sol, _, _, _ = np.linalg.lstsq(A_mat, x ** 2 + y ** 2, rcond=None)
    R_fit = np.sqrt(sol[0] ** 2 + sol[1] ** 2 + sol[2])
    error = abs(R_fit - R_theory) / R_theory * 100

    print(f"\n✅ Result: R_fit={R_fit:.4f}m, Error={error:.2f}%")
    print(f" Tip rotation: {np.degrees(U[tip_dof[5]]):.1f}° (target: {np.degrees(theta_total):.0f}°)")
    return x, y, R_theory, R_fit


# ================= Plot =================
if __name__ == "__main__":
    x, y, R_th, R_fit = solve_circle_bending(theta_total=np.pi)

    plt.figure(figsize=(6, 6))
    theta = np.linspace(0, np.pi, 100)
    plt.plot(R_th * (1 - np.cos(theta)), R_th * np.sin(theta), 'k--', lw=2, label='Theoretical')
    plt.plot(x, y, 'ro-', ms=3, lw=1, label=f'FE Solution (R={R_fit:.3f}m)')
    plt.plot([0], [0], 'bs', ms=8, label='Fixed End')
    plt.xlabel('X [m]');
    plt.ylabel('Y [m]')
    plt.grid(True, alpha=0.4);
    plt.legend();
    plt.axis('equal')
    plt.title('Simo GEB: Pure Bending to Semicircle (Corrected)')
    plt.tight_layout()
    plt.show()
