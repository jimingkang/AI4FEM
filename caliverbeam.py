import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from gpu_linalg import linalg_backend_name, solve_linear_system_regularized


# ================= Lie Group SO(3) Helpers =================
def skew(v):
    """v -> skew-symmetric matrix"""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def axial(S):
    """skew-symmetric matrix -> axial vector"""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def rot_vec_to_mat(theta):
    """Rotation vector -> Rotation matrix (Exponential map)"""
    return expm(skew(theta))


def mat_to_rot_vec(R):
    """Rotation matrix -> Rotation vector (Logarithmic map)"""
    trace = np.trace(R)
    theta = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    if theta < 1e-10:
        return np.zeros(3)
    # R - R^T = 2 sin(theta) * skew(n)
    vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    return (theta / np.sin(theta)) * vec


# ================= Simo GEB with Lie Group Interpolation =================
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
        self.C_kappa = np.diag([self.G * self.J, self.E * self.Iz, self.E * self.Iy])

    def shape_funcs(self, xi):
        N = np.array([1 - xi, xi])
        dN_dxi = np.array([-1.0, 1.0])
        return N, dN_dxi

    def compute_internal_forces(self, U):
        x1, x2 = U[0:3], U[6:9]
        th1, th2 = U[3:6], U[9:12]

        # 1. Nodal rotation matrices
        R1 = rot_vec_to_mat(th1)
        R2 = rot_vec_to_mat(th2)

        # 2. Lie group geodesic: relative rotation in material frame
        R_rel = R1.T @ R2
        omega = mat_to_rot_vec(R_rel)  # Constant material twist vector

        f_int = np.zeros(12)
        gp = [0.211324865405187, 0.788675134594813]
        w = [0.5, 0.5]

        for xi, wg in zip(gp, w):
            # 🔹 SO(3) Geodesic Interpolation
            R = R1 @ rot_vec_to_mat(xi * omega)
            R_T = R.T

            # Position derivative
            _, dN_dxi = self.shape_funcs(xi)
            dx_ds = (dN_dxi[0] * x1 + dN_dxi[1] * x2) / self.L

            # 🔹 Simo Strains (Objective)
            gamma = R_T @ dx_ds - np.array([1.0, 0.0, 0.0])
            kappa = omega / self.L  # Exact: constant along element for geodesic interp

            N_sec = self.C_gamma @ gamma
            M_sec = self.C_kappa @ kappa

            # 🔹 B-Matrices (Virtual strains)
            N, dN_dxi = self.shape_funcs(xi)
            dN_ds = dN_dxi / self.L

            B_gamma = np.zeros((3, 12))
            B_kappa = np.zeros((3, 12))

            # δγ = R^T δx' + γ^× δθ
            B_gamma[:, 0:3] = dN_ds[0] * R_T
            B_gamma[:, 3:6] = N[0] * skew(gamma)
            B_gamma[:, 6:9] = dN_ds[1] * R_T
            B_gamma[:, 9:12] = N[1] * skew(gamma)

            # δκ = δθ' + κ^× δθ
            B_kappa[:, 3:6] = dN_ds[0] * np.eye(3) + N[0] * skew(kappa)
            B_kappa[:, 9:12] = dN_ds[1] * np.eye(3) + N[1] * skew(kappa)

            f_int += wg * self.L * (B_gamma.T @ N_sec + B_kappa.T @ M_sec)

        return f_int

    def compute_tangent_stiffness(self, U, eps=1e-6):
        """Numerical tangent (robust with Lie group kinematics)"""
        n = 12
        K = np.zeros((n, n))
        f0 = self.compute_internal_forces(U)
        for i in range(n):
            U_plus = U.copy()
            U_plus[i] += eps
            f_plus = self.compute_internal_forces(U_plus)
            K[:, i] = (f_plus - f0) / eps
        return K


# ================= Global Solver (Load Stepping) =================
def solve_multi_element_beam(n_elem=100, n_load_steps=25):
    L_total = 1.0
    E = 70e7  # Low stiffness example
    nu = 0.3
    h = 0.05
    A = h ** 2
    Iy = Iz = h ** 4 / 12
    J = 0.1406 * h ** 4

    L_elem = L_total / n_elem
    beam = SimoBeamElementLie(L_elem, E, nu, A, Iy, Iz, J)

    n_nodes = n_elem + 1
    n_dof = 6 * n_nodes
    U_global = np.zeros(n_dof)

    tip_node = n_nodes - 1
    dof_tip = np.arange(6 * tip_node, 6 * (tip_node + 1))

    F_target = np.zeros(n_dof)
    F_target[dof_tip[0:3]] = [0.0, 0, 0]  # Forces
    F_target[dof_tip[3:6]] = [0, 0, 200.0]  # Moments
    #F_target[dof_tip[3:6]] = [800.0, -300.0, 200.0]  # Moments

    fixed_dofs = np.arange(6)
    free_dofs = np.arange(6, n_dof)

    tol = 1e-4
    max_iter = 25
    load_factors = np.linspace(0, 1, n_load_steps + 1)[1:]
    print(f"Linear solver backend: {linalg_backend_name()}")

    for step, factor in enumerate(load_factors, 1):
        F_ext = F_target * factor
        print(f"\n🔄 Load Step {step}/{n_load_steps} (λ={factor:.2f})")

        for it in range(max_iter):
            F_int_global = np.zeros(n_dof)
            K_global = np.zeros((n_dof, n_dof))

            for e in range(n_elem):
                i, j = e, e + 1
                dof_map = np.arange(6 * i, 6 * (i + 2))
                U_elem = U_global[dof_map]

                F_int_global[dof_map] += beam.compute_internal_forces(U_elem)
                K_global[np.ix_(dof_map, dof_map)] += beam.compute_tangent_stiffness(U_elem)

            R = F_ext[free_dofs] - F_int_global[free_dofs]
            res_norm = np.linalg.norm(R)

            if res_norm < tol:
                print(f"  ✅ Converged (iter {it + 1}, res {res_norm:.2e})")
                break

            K_free = K_global[np.ix_(free_dofs, free_dofs)]

            try:
                dU = solve_linear_system_regularized(K_free, R, reg=1e-8)
            except np.linalg.LinAlgError:
                print("  ⚠️ Tangent ill-conditioned after regularization, stopping this step...")
                break

            # Step control
            dU_norm = np.linalg.norm(dU)
            if dU_norm > 0.05:
                dU *= 0.05 / dU_norm

            U_global[free_dofs] += dU
        else:
            print(f"  ⚠️ Step {step} did not converge, proceeding...")

    return U_global, n_nodes, L_total


# ================= Visualization =================
def plot_deformed_multi(U_global, n_nodes, L_total):
    x_ref = np.linspace(0, L_total, n_nodes)
    y_ref = np.zeros(n_nodes)
    x_def = U_global[0::6]
    y_def = U_global[1::6]

    plt.figure(figsize=(8, 5))
    plt.plot(x_ref, y_ref, 'k--', lw=2, label='Reference')
    plt.plot(x_def, y_def, 'r-o', lw=2, label='Deformed (XY)')
    plt.xlabel('X [m]');
    plt.ylabel('Y [m]')
    plt.grid(True, alpha=0.6);
    plt.legend()
    plt.axis('equal')
    plt.title('Simo GEB: Lie Group SO(3) Interpolation (100 Elements)')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    U_global, n_nodes, L_total = solve_multi_element_beam(n_elem=100, n_load_steps=25)
    plot_deformed_multi(U_global, n_nodes, L_total)

    tip_dof = 6 * (n_nodes - 1)
    print(f"\n📍 Tip Node Results:")
    print(f"  Translation [m]: {U_global[tip_dof:tip_dof + 3]}")
    print(f"  Rotation   [rad]: {U_global[tip_dof + 3:tip_dof + 6]}")
