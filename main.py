import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.animation import FuncAnimation


def skew(v):
    """Cross-product matrix"""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def exp_so3(theta):
    """Exponential map: so(3) -> SO(3)"""
    angle = np.linalg.norm(theta)
    if angle < 1e-10:
        return np.eye(3)
    k = theta / angle
    K = skew(k)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def log_so3(R):
    """Logarithmic map: SO(3) -> so(3) with stability"""
    trace = np.clip((np.trace(R) - 1) / 2, -1, 1)
    angle = np.arccos(trace)

    if angle < 1e-10:
        return np.zeros(3)

    if abs(angle - np.pi) < 1e-8:
        diag = np.diag(R)
        idx = np.argmax(diag)
        axis = np.zeros(3)
        axis[idx] = 1.0
        return axis * np.pi

    k = np.array([R[2, 1] - R[1, 2],
                  R[0, 2] - R[2, 0],
                  R[1, 0] - R[0, 1]]) / (2 * np.sin(angle))
    return k * angle


class SimoBeam3D:
    """Simo geometric exact beam - 3D implementation"""

    def __init__(self, X1, X2, E, G, A, Iy, Iz, J):
        self.X1 = np.array(X1, dtype=float)
        self.X2 = np.array(X2, dtype=float)
        self.L0 = max(np.linalg.norm(X2 - X1), 1e-8)
        self.E = E
        self.G = G
        self.A = A
        self.Iy = Iy
        self.Iz = Iz
        self.J = J

        # Initial director frame (orthonormal)
        t0 = (X2 - X1) / self.L0
        if abs(t0[0]) < 0.9:
            n0 = np.cross(t0, np.array([1, 0, 0]))
        else:
            n0 = np.cross(t0, np.array([0, 1, 0]))
        n0 = n0 / max(np.linalg.norm(n0), 1e-8)
        b0 = np.cross(t0, n0)
        self.R0 = np.column_stack([t0, n0, b0])

        # Constitutive matrix
        self.C = np.diag([E * A, G * A, G * A, E * Iy, E * Iz, G * J])

    def compute_strains(self, x1, x2, R1, R2):
        """Compute geometric exact strains using SO(3) algebra"""
        dx = x2 - x1
        L = max(np.linalg.norm(dx), 1e-8)
        t = dx / L

        R_rel = R1.T @ R2
        theta_vec = log_so3(R_rel)
        theta_norm = np.linalg.norm(theta_vec)

        if theta_norm > 1e-8:
            R_mid = R1 @ exp_so3(theta_vec / 2)
        else:
            R_mid = R1

        e1 = np.array([1, 0, 0])
        Gamma = R_mid.T @ t - e1
        Kappa = theta_vec / self.L0

        return Gamma, Kappa, R_mid

    def get_forces_and_moments(self, u1, theta1, u2, theta2):
        """
        Compute forces and moments in both global and local frames
        Returns: forces_global, moments_global, forces_local, moments_local, R_mid
        """
        # Current configuration
        x1 = self.X1 + u1[:3]
        x2 = self.X2 + u2[:3]

        # Current rotations (SO(3) group elements)
        R1 = exp_so3(theta1) @ self.R0
        R2 = exp_so3(theta2) @ self.R0

        # Compute strains
        Gamma, Kappa, R_mid = self.compute_strains(x1, x2, R1, R2)

        # Section forces (material/local frame)
        strain_vec = np.concatenate([Gamma, Kappa])
        stress_vec = self.C @ strain_vec
        forces_local = stress_vec[:3]  # N, Vy, Vz in local frame
        moments_local = stress_vec[3:6]  # Mx, My, Mz in local frame

        # Transform to global frame
        forces_global = R_mid @ forces_local
        moments_global1 = R1 @ moments_local
        moments_global2 = R2 @ moments_local

        return (forces_global, moments_global1, moments_global2,
                forces_local, moments_local, R_mid, x1, x2, R1, R2)


class SimoAnalyzer:
    """Complete Simo SO(3) beam analyzer with visualization"""

    def __init__(self, L, D, E, nu, n_elements=6):
        self.L = L
        self.D = D
        self.E = E
        self.nu = nu
        self.n_elements = n_elements
        self.n_nodes = n_elements + 1

        # Section properties
        self.A = np.pi * (D / 2) ** 2
        self.I = np.pi * D ** 4 / 64
        self.J = 2 * self.I
        self.G = E / (2 * (1 + nu))

        # Create mesh
        self.elements = []
        self.node_positions = []

        for i in range(n_elements):
            x1 = i * L / n_elements
            x2 = (i + 1) * L / n_elements
            elem = SimoBeam3D(
                X1=np.array([x1, 0, 0]),
                X2=np.array([x2, 0, 0]),
                E=E, G=self.G, A=self.A,
                Iy=self.I, Iz=self.I, J=self.J
            )
            self.elements.append(elem)
            if i == 0:
                self.node_positions.append(elem.X1)
            self.node_positions.append(elem.X2)

        self.node_positions = np.array(self.node_positions)

    def solve(self, F_max, n_steps=15, max_iter=40):
        """Solve with incremental loading and store all steps"""
        n_dofs = self.n_nodes * 6
        u = np.zeros(n_dofs)

        # Store results for each step
        self.step_results = []

        print("\n" + "=" * 70)
        print("Simo SO(3) Geometric Exact Beam Analysis")
        print("=" * 70)
        print(f"L={self.L}m, D={self.D * 1000:.0f}mm, E={self.E / 1e9:.0f}GPa")
        print(f"Elements: {self.n_elements}, Max load: {F_max}N")
        print("-" * 70)

        for step in range(1, n_steps + 1):
            load_factor = step / n_steps
            F_current = F_max * load_factor

            # Newton iteration for this load step
            for it in range(max_iter):
                # Assemble residual
                residual = np.zeros(n_dofs)
                element_forces = []  # Store forces for each element

                for elem_idx, elem in enumerate(self.elements):
                    idx1 = elem_idx
                    idx2 = elem_idx + 1

                    u1 = u[idx1 * 6:idx1 * 6 + 3]
                    theta1 = u[idx1 * 6 + 3:idx1 * 6 + 6]
                    u2 = u[idx2 * 6:idx2 * 6 + 3]
                    theta2 = u[idx2 * 6 + 3:idx2 * 6 + 6]

                    # Get forces and moments
                    (Fg, Mg1, Mg2, Fl, Ml, R_mid, x1, x2, R1, R2) = \
                        elem.get_forces_and_moments(u1, theta1, u2, theta2)

                    # Store for visualization
                    element_forces.append({
                        'force_global': Fg.copy(),
                        'moment_global1': Mg1.copy(),
                        'moment_global2': Mg2.copy(),
                        'force_local': Fl.copy(),
                        'moment_local': Ml.copy(),
                        'R_mid': R_mid.copy(),
                        'x1': x1.copy(),
                        'x2': x2.copy(),
                        'R1': R1.copy(),
                        'R2': R2.copy()
                    })

                    # Assemble residual
                    # Node 1
                    residual[idx1 * 6:idx1 * 6 + 3] += Fg
                    residual[idx1 * 6 + 3:idx1 * 6 + 6] += Mg1
                    # Node 2
                    residual[idx2 * 6:idx2 * 6 + 3] -= Fg
                    residual[idx2 * 6 + 3:idx2 * 6 + 6] += Mg2

                # External load
                F_ext = np.zeros(n_dofs)
                F_ext[(self.n_nodes - 1) * 6 + 1] = -F_current

                # Residual
                R = F_ext - residual

                # Boundary conditions (fixed at left end)
                for d in range(6):
                    R[d] = 0

                norm_res = np.linalg.norm(R)

                if it == 0:
                    print(f"Step {step:2d}/{n_steps}: F={F_current:5.1f}N", end="", flush=True)

                if norm_res < 1e-6:
                    tip_disp = -u[(self.n_nodes - 1) * 6 + 1]
                    print(f" | converged in {it} iters | tip disp={tip_disp:.4f}m")

                    # Store results for this step
                    self.step_results.append({
                        'step': step,
                        'load': F_current,
                        'displacement': tip_disp,
                        'u': u.copy(),
                        'element_forces': element_forces,
                        'node_positions': self.get_deformed_positions(u)
                    })
                    break

                # Damped update
                alpha = 0.05 / (it + 1)
                du = alpha * R
                u = u + du

                if it == max_iter - 1:
                    tip_disp = -u[(self.n_nodes - 1) * 6 + 1]
                    print(f" | not converged! res={norm_res:.2e} w={tip_disp:.4f}m")
                    self.step_results.append({
                        'step': step,
                        'load': F_current,
                        'displacement': tip_disp,
                        'u': u.copy(),
                        'element_forces': element_forces,
                        'node_positions': self.get_deformed_positions(u)
                    })

        return self.step_results

    def get_deformed_positions(self, u):
        """Get deformed node positions"""
        positions = []
        for i in range(self.n_nodes):
            x = self.node_positions[i, 0] + u[i * 6]
            y = self.node_positions[i, 1] + u[i * 6 + 1]
            positions.append([x, y, 0])
        return np.array(positions)

    def visualize_all_steps(self):
        """Create comprehensive visualization of all steps"""
        if not self.step_results:
            print("No results to visualize. Run solve() first.")
            return

        # Create figure with subplots
        fig = plt.figure(figsize=(18, 10))

        # Subplot 1: Load-displacement curve
        ax1 = fig.add_subplot(2, 3, 1)
        loads = [r['load'] for r in self.step_results]
        displacements = [r['displacement'] for r in self.step_results]
        ax1.plot(displacements, loads, 'b-o', linewidth=2, markersize=6)
        ax1.set_xlabel('Tip Displacement (m)')
        ax1.set_ylabel('Load (N)')
        ax1.set_title('Load-Displacement Curve')
        ax1.grid(True, alpha=0.3)

        # Subplot 2: Deformation overlay (all steps)
        ax2 = fig.add_subplot(2, 3, 2)
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.step_results)))

        for idx, result in enumerate(self.step_results):
            pos = result['node_positions']
            alpha = 0.3 if idx < len(self.step_results) - 1 else 1.0
            linewidth = 1 if idx < len(self.step_results) - 1 else 3
            ax2.plot(pos[:, 0], pos[:, 1], color=colors[idx],
                     linewidth=linewidth, alpha=alpha,
                     label=f"Step {result['step']}: {result['load']:.0f}N" if idx % 3 == 0 else "")

        # Initial shape
        initial_x = self.node_positions[:, 0]
        initial_y = np.zeros_like(initial_x)
        ax2.plot(initial_x, initial_y, 'k--', linewidth=2, label='Initial', alpha=0.5)

        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('Deformation Progression')
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')

        # Subplot 3: Final deformation with force vectors
        ax3 = fig.add_subplot(2, 3, 3)
        final = self.step_results[-1]
        pos = final['node_positions']

        # Draw deformed rod
        ax3.plot(pos[:, 0], pos[:, 1], 'b-', linewidth=3, label='Deformed')
        ax3.plot(initial_x, initial_y, 'k--', linewidth=1.5, label='Initial', alpha=0.5)
        ax3.scatter(pos[:, 0], pos[:, 1], c='blue', s=50, zorder=5)

        # Draw force vectors for each element
        for elem_idx, elem_force in enumerate(final['element_forces']):
            # Element center
            cx = (elem_force['x1'][0] + elem_force['x2'][0]) / 2
            cy = (elem_force['x1'][1] + elem_force['x2'][1]) / 2

            # Force vector (scaled for visualization)
            force = elem_force['force_global']
            force_mag = np.linalg.norm(force)
            if force_mag > 0:
                scale = 0.05 / max(force_mag, 1e-6)
                force_dir = force / force_mag

                # Normal direction (perpendicular to element)
                dx = elem_force['x2'][0] - elem_force['x1'][0]
                dy = elem_force['x2'][1] - elem_force['x1'][1]
                length = np.sqrt(dx ** 2 + dy ** 2)
                if length > 0:
                    tangent = np.array([dx, dy]) / length
                    normal = np.array([-tangent[1], tangent[0]])

                    # Draw normal vector
                    ax3.arrow(cx, cy, normal[0] * 0.1, normal[1] * 0.1,
                              head_width=0.02, head_length=0.03, fc='red', ec='red', alpha=0.7)
                    ax3.text(cx + normal[0] * 0.12, cy + normal[1] * 0.12,
                             f'n{elem_idx + 1}', fontsize=8, color='red')

            # Draw internal force vector
            ax3.arrow(cx, cy, force_dir[0] * scale * force_mag, force_dir[1] * scale * force_mag,
                      head_width=0.02, head_length=0.03, fc='green', ec='green', alpha=0.7)
            ax3.text(cx + force_dir[0] * scale * force_mag * 1.2,
                     cy + force_dir[1] * scale * force_mag * 1.2,
                     f'F{elem_idx + 1}={force_mag:.1f}N', fontsize=7, color='green')

        ax3.set_xlabel('X (m)')
        ax3.set_ylabel('Y (m)')
        ax3.set_title(f'Final Deformation with Force Vectors (F={final["load"]:.1f}N)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect('equal')

        # Subplot 4: Animation of deformation progression
        ax4 = fig.add_subplot(2, 3, 4)
        ax4.set_xlim(-0.1, self.L + 0.1)
        ax4.set_ylim(-1.5, 0.5)
        ax4.set_xlabel('X (m)')
        ax4.set_ylabel('Y (m)')
        ax4.set_title('Deformation Animation')
        ax4.grid(True, alpha=0.3)
        ax4.set_aspect('equal')

        line_initial, = ax4.plot(initial_x, initial_y, 'k--', linewidth=1.5, alpha=0.5)
        line_deformed, = ax4.plot([], [], 'b-', linewidth=2)
        scatter_nodes, = ax4.plot([], [], 'ro', markersize=6)
        force_arrows = []

        def animate(frame_idx):
            """Animation function"""
            result = self.step_results[frame_idx]
            pos = result['node_positions']

            line_deformed.set_data(pos[:, 0], pos[:, 1])
            scatter_nodes.set_data(pos[:, 0], pos[:, 1])

            # Clear old arrows
            for arrow in force_arrows:
                arrow.remove()
            force_arrows.clear()

            # Draw force vectors for this frame
            for elem_force in result['element_forces']:
                cx = (elem_force['x1'][0] + elem_force['x2'][0]) / 2
                cy = (elem_force['x1'][1] + elem_force['x2'][1]) / 2
                force = elem_force['force_global']
                force_mag = np.linalg.norm(force)

                if force_mag > 0:
                    scale = 0.03 / max(force_mag, 1e-6)
                    force_dir = force / force_mag
                    arrow = ax4.arrow(cx, cy,
                                      force_dir[0] * scale * force_mag,
                                      force_dir[1] * scale * force_mag,
                                      head_width=0.02, head_length=0.03,
                                      fc='green', ec='green', alpha=0.8)
                    force_arrows.append(arrow)

            ax4.set_title(f'Step {result["step"]}: Load={result["load"]:.1f}N, w={result["displacement"]:.3f}m')
            return [line_deformed, scatter_nodes] + force_arrows

        anim = FuncAnimation(fig, animate, frames=len(self.step_results),
                             interval=500, repeat=True, blit=False)

        # Subplot 5: Normal force distribution along the rod
        ax5 = fig.add_subplot(2, 3, 5)
        for idx, result in enumerate(self.step_results):
            if idx % 3 == 0 or idx == len(self.step_results) - 1:
                forces_local = []
                positions = []
                for elem_idx, elem_force in enumerate(result['element_forces']):
                    forces_local.append(elem_force['force_local'][0])  # Axial force
                    positions.append(elem_idx * self.L / self.n_elements +
                                     self.L / (2 * self.n_elements))

                alpha = 0.5 if idx < len(self.step_results) - 1 else 1.0
                linewidth = 1 if idx < len(self.step_results) - 1 else 2
                ax5.plot(positions, forces_local, '-o', linewidth=linewidth, alpha=alpha,
                         label=f"{result['load']:.0f}N" if idx % 3 == 0 else "")

        ax5.set_xlabel('Position along rod (m)')
        ax5.set_ylabel('Axial Force (N)')
        ax5.set_title('Axial Force Distribution')
        ax5.legend(loc='upper right', fontsize=8)
        ax5.grid(True, alpha=0.3)

        # Subplot 6: Bending moment distribution
        ax6 = fig.add_subplot(2, 3, 6)
        for idx, result in enumerate(self.step_results):
            if idx % 3 == 0 or idx == len(self.step_results) - 1:
                moments = []
                positions = []
                for elem_idx, elem_force in enumerate(result['element_forces']):
                    moments.append(elem_force['moment_local'][2])  # Bending moment
                    positions.append(elem_idx * self.L / self.n_elements +
                                     self.L / (2 * self.n_elements))

                alpha = 0.5 if idx < len(self.step_results) - 1 else 1.0
                linewidth = 1 if idx < len(self.step_results) - 1 else 2
                ax6.plot(positions, moments, '-o', linewidth=linewidth, alpha=alpha,
                         label=f"{result['load']:.0f}N" if idx % 3 == 0 else "")

        ax6.set_xlabel('Position along rod (m)')
        ax6.set_ylabel('Bending Moment (Nm)')
        ax6.set_title('Bending Moment Distribution')
        ax6.legend(loc='upper right', fontsize=8)
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return anim


def run_complete_analysis():
    """Run complete analysis with visualization"""

    # Parameters
    L = 2.0  # Length (m)
    D = 0.012  # Diameter (m) - 12mm fishing rod
    E = 150e9  # Young's modulus (Pa) - carbon fiber
    nu = 0.3  # Poisson's ratio
    F_max = 50.0  # Maximum load (N)
    n_elements = 6  # Number of elements

    # Create analyzer
    analyzer = SimoAnalyzer(L, D, E, nu, n_elements)

    # Solve
    results = analyzer.solve(F_max, n_steps=12, max_iter=35)

    # Visualize
    anim = analyzer.visualize_all_steps()

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    final = results[-1]
    linear_deflection = F_max * L ** 3 / (3 * E * analyzer.I)
    print(f"Final load: {final['load']:.1f} N")
    print(f"Final tip displacement: {final['displacement']:.4f} m ({final['displacement'] * 100:.1f} cm)")
    print(f"Linear theory deflection: {linear_deflection:.4f} m ({linear_deflection * 100:.1f} cm)")
    print(f"Ratio (nonlinear/linear): {final['displacement'] / linear_deflection:.3f}")

    return analyzer, results


if __name__ == "__main__":
    analyzer, results = run_complete_analysis()