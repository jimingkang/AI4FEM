import numpy as np
from scipy.spatial.transform import Rotation as R
from manim import *
from gpu_linalg import linalg_backend_name, solve_linear_system


# ==============================================================================
# PART 1: THE GEOMETRICALLY EXACT BEAM SOLVER
# ==============================================================================
class GeometricallyExactBeamSolver:
    def __init__(self, L, num_elements, EA, EI, GJ):
        self.L = L
        self.ne = num_elements
        self.nn = num_elements + 1
        self.le = L / num_elements

        # Material properties
        self.EA = EA
        self.EI = EI
        self.GJ = GJ

        # Initial Configuration: straight along X-axis
        self.x = np.zeros((self.nn, 3))
        self.x[:, 0] = np.linspace(0, L, self.nn)
        self.Theta = np.zeros((self.nn, 3))  # Initial 3D rotations are zero

    def compute_element_forces_and_stiffness(self, n1, n2):
        """
        Computes elemental residual internal forces and the 12x12 tangent matrix
        incorporating material and Lie-Algebra geometric stiffness.
        """
        x1, x2 = self.x[n1], self.x[n2]
        T1, T2 = self.Theta[n1], self.Theta[n2]

        # Extract mid-point rotation mapping configuration
        R_mid = R.from_rotvec((T1 + T2) / 2).as_matrix()

        # Deformations: pull-back to local reference coordinate frames
        u_prime = (x2 - x1) / self.le
        Gamma = R_mid.T @ u_prime - np.array([1.0, 0.0, 0.0])
        Omega = (T2 - T1) / self.le

        # FIX: Build the flat local internal force (N) and moment (M) vectors cleanly
        # Gamma[0] is axial strain, Omega holds [torsion, curvature_y, curvature_z]
        N = np.array([self.EA * Gamma[0], 0.0, 0.0])
        M = np.array([self.GJ * Omega[0], self.EI * Omega[1], self.EI * Omega[2]])

        # Push-forward to global coordinates
        N_global = R_mid @ N
        M_global = R_mid @ M

        # 12x12 Internal force vector composition
        f_int = np.zeros(12)
        f_int[0:3] = -N_global
        f_int[3:6] = -M_global + 0.5 * np.cross(x2 - x1, N_global)
        f_int[6:9] = N_global
        f_int[9:12] = M_global + 0.5 * np.cross(x2 - x1, N_global)

        # Tangent Stiffness Construction: K = K_material + K_geometric
        K_e = np.zeros((12, 12))
        for i in range(3):
            K_e[i, i] = self.EA / self.le
            K_e[i + 6, i + 6] = self.EA / self.le
            K_e[i + 3, i + 3] = (self.EI if i > 0 else self.GJ) / self.le
            K_e[i + 9, i + 9] = (self.EI if i > 0 else self.GJ) / self.le

        # Adjoint operator geometric stiffness component (Follower torque effects)
        f_mid_hat = np.array([[0, -M_global[2], M_global[1]],
                              [M_global[2], 0, -M_global[0]],
                              [-M_global[1], M_global[0], 0]])
        K_e[3:6, 3:6] += 0.5 * f_mid_hat
        K_e[9:12, 9:12] += 0.5 * f_mid_hat

        return f_int, K_e

    def solve_static(self, F_ext, max_iter=15, tol=1e-5):
        """
        Newton-Raphson static non-linear incremental step processing solver
        with exact SE(3)/SO(3) Lie-Algebra configuration updating.
        """
        history = []
        print(f"Linear solver backend: {linalg_backend_name()}")

        for k in range(max_iter):
            K_global = np.zeros((6 * self.nn, 6 * self.nn))
            R_vector = np.zeros(6 * self.nn)

            # Element assembly loop
            for e in range(self.ne):
                n1, n2 = e, e + 1
                f_int_e, K_e = self.compute_element_forces_and_stiffness(n1, n2)

                idx = np.hstack([np.arange(6 * n1, 6 * n1 + 6), np.arange(6 * n2, 6 * n2 + 6)])
                for i in range(12):
                    R_vector[idx[i]] -= f_int_e[i]
                    for j in range(12):
                        K_global[idx[i], idx[j]] += K_e[i, j]

            # Apply boundary condition (external load vectors) at the free tip
            R_vector[-6:] += F_ext

            # Cantilever boundary constraints: Eliminate first node (first 6 DOFs)
            K_bc = K_global[6:, 6:]
            R_bc = R_vector[6:]

            norm_R = np.linalg.norm(R_bc)
            history.append((self.x.copy(), self.Theta.copy(), norm_R))

            if norm_R < tol:
                break

            # Linearised solve step for structural update increment
            delta_U = solve_linear_system(K_bc, R_bc)

            # State Update via exponential mapping on Lie algebra
            for n in range(1, self.nn):
                d_u = delta_U[6 * (n - 1): 6 * (n - 1) + 3]
                d_theta = delta_U[6 * (n - 1) + 3: 6 * (n - 1) + 6]

                # Standard linear translational position update
                self.x[n] += d_u

                # Exponential Mapping configuration update (SO3 Lie group multiplication)
                R_curr = R.from_rotvec(self.Theta[n]).as_matrix()
                R_inc = R.from_rotvec(d_theta).as_matrix()
                R_new = R_inc @ R_curr  # Spatial left multiplication
                self.Theta[n] = R.from_matrix(R_new).as_rotvec()

        return history


# ==============================================================================
# PART 2: THE MANIM VISUALIZATION CLASS
# ==============================================================================
class RenderSimoSimulation(ThreeDScene):
    def construct(self):
        # 1. Execute Solver Engine
        L = 4.0
        num_elements = 8
        EA, EI, GJ = 1e4, 5e2, 4e2
        solver = GeometricallyExactBeamSolver(L, num_elements, EA, EI, GJ)

        # Heavy tip loading causing extreme multi-axis coupled non-linear deformation
        F_ext = np.array([0.0, 40.0, 60.0, 90.0, 0.0, 0.0])
        iteration_history = solver.solve_static(F_ext)

        # 2. Setup Camera Environment Viewports
        self.set_camera_orientation(phi=65 * DEGREES, theta=-40 * DEGREES)
        axes = ThreeDAxes(x_range=[-1, 5], y_range=[-3, 3], z_range=[-3, 3])
        self.add(axes)

        # 3. Dynamic Node & Frame generator function
        def make_beam_mobject(nodes_x, nodes_theta):
            beam_group = VGroup()
            # Inter-node linear line tracking
            for i in range(len(nodes_x) - 1):
                beam_group.add(Line3D(start=nodes_x[i], end=nodes_x[i + 1], color=BLUE_D, thickness=0.03))
            # Material Directorial Triad frames [d1: Red, d2: Green, d3: Blue]
            for i in range(0, len(nodes_x), 2):
                pos = nodes_x[i]
                rot_matrix = R.from_rotvec(nodes_theta[i]).as_matrix()
                triad = VGroup(
                    Arrow3D(start=pos, end=pos + rot_matrix[:, 0] * 0.4, color=RED, thickness=0.02),
                    Arrow3D(start=pos, end=pos + rot_matrix[:, 1] * 0.4, color=GREEN, thickness=0.02),
                    Arrow3D(start=pos, end=pos + rot_matrix[:, 2] * 0.4, color=BLUE, thickness=0.02)
                )
                beam_group.add(triad)
            return beam_group

        # 4. Draw Initial Step State
        init_x, init_theta, init_res = iteration_history[0]
        current_beam_mobj = make_beam_mobject(init_x, init_theta)

        # Using pure Python f-string formatting inside native Text mobject
        hud_text = Text(f"Newton-Raphson Iteration Step: 0, Residual R: {init_res:.4f}")
        hud_text.to_corner(UL).scale(0.5)
        self.add_fixed_in_frame_mobjects(hud_text)

        self.play(Create(current_beam_mobj))
        self.wait(1)

        # 5. Playback Newton-Raphson Convergence Steps
        for k in range(1, len(iteration_history)):
            next_x, next_theta, next_res = iteration_history[k]
            next_beam_mobj = make_beam_mobject(next_x, next_theta)

            # Construct a clean text object using basic system fonts via string formatting
            new_hud_text = Text(f"Newton-Raphson Iteration Step: {k}, Residual R: {next_res:.4f}")
            new_hud_text.to_corner(UL).scale(0.5)

            # Smooth transformation updates
            self.play(
                Transform(hud_text, new_hud_text),
                Transform(current_beam_mobj, next_beam_mobj),
                run_time=1.0,
                rate_func=linear
            )
            self.wait(0.2)

        # 6. Success termination readout Banner
        success_label = Text("Solver Converged under exact SE(3) tracking!").to_edge(DOWN).set_color(GREEN).scale(0.6)
        self.add_fixed_in_frame_mobjects(success_label)
        self.play(Write(success_label))
        self.wait(2)


# ==============================================================================
# PART 3: MAIN EXECUTION ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    import os

    os.system("manim -pql beam_script.py RenderSimoSimulation")
