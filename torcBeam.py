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
    """Complete Simo SO(3) beam analyzer"""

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

    def solve_force(self, F_max, n_steps=15, max_iter=40):
        """Solve with incremental force loading at tip (bending)"""
        return self._solve_load(F_max, n_steps, max_iter, load_type='force')

    def solve_bending_moment(self, M_max, n_steps=15, max_iter=40):
        """Solve with incremental bending moment at tip (torque that causes bending)"""
        return self._solve_load(M_max, n_steps, max_iter, load_type='moment')

    def _solve_load(self, load_max, n_steps=15, max_iter=40, load_type='force'):
        """Generic solver for force or bending moment loading"""
        n_dofs = self.n_nodes * 6
        u = np.zeros(n_dofs)

        self.step_results = []

        if load_type == 'force':
            load_name = "Force"
            load_unit = "N"
            dof_index = 1  # Y-direction displacement
            response_name = "displacement"
            response_unit = "m"
            response_scale = 1.0
        else:  # bending moment
            load_name = "Bending Moment"
            load_unit = "Nm"
            dof_index = 5  # Z-axis rotation (bending)
            response_name = "rotation"
            response_unit = "degrees"
            response_scale = 180 / np.pi

        print("\n" + "=" * 70)
        print(f"Simo SO(3) Geometric Exact Beam - {load_name} Loading (Bending)")
        print("=" * 70)
        print(f"L={self.L}m, D={self.D * 1000:.0f}mm, E={self.E / 1e9:.0f}GPa")
        print(f"Elements: {self.n_elements}, Max {load_name.lower()}: {load_max}{load_unit}")
        print("-" * 70)

        for step in range(1, n_steps + 1):
            load_factor = step / n_steps
            load_current = load_max * load_factor

            for it in range(max_iter):
                residual = np.zeros(n_dofs)
                element_forces = []

                for elem_idx, elem in enumerate(self.elements):
                    idx1 = elem_idx
                    idx2 = elem_idx + 1

                    u1 = u[idx1 * 6:idx1 * 6 + 3]
                    theta1 = u[idx1 * 6 + 3:idx1 * 6 + 6]
                    u2 = u[idx2 * 6:idx2 * 6 + 3]
                    theta2 = u[idx2 * 6 + 3:idx2 * 6 + 6]

                    (Fg, Mg1, Mg2, Fl, Ml, R_mid, x1, x2, R1, R2) = \
                        elem.get_forces_and_moments(u1, theta1, u2, theta2)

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

                    residual[idx1 * 6:idx1 * 6 + 3] += Fg
                    residual[idx1 * 6 + 3:idx1 * 6 + 6] += Mg1
                    residual[idx2 * 6:idx2 * 6 + 3] -= Fg
                    residual[idx2 * 6 + 3:idx2 * 6 + 6] += Mg2

                # External load
                F_ext = np.zeros(n_dofs)
                if load_type == 'force':
                    # Vertical force at tip (bending down)
                    F_ext[(self.n_nodes - 1) * 6 + 1] = -load_current
                else:
                    # Bending moment at tip (about Z-axis, causes bending in X-Y plane)
                    F_ext[(self.n_nodes - 1) * 6 + 5] = -load_current  # Negative = clockwise bending down

                tip_response = u[(self.n_nodes - 1) * 6 + dof_index] * response_scale
                R = F_ext - residual

                for d in range(6):
                    R[d] = 0

                norm_res = np.linalg.norm(R)

                if it == 0:
                    print(f"Step {step:2d}/{n_steps}: {load_name}={load_current:6.2f}{load_unit}", end="", flush=True)

                if norm_res < 1e-6:
                    print(f" | converged in {it} iters | tip {response_name}={tip_response:.4f}{response_unit}")

                    self.step_results.append({
                        'step': step,
                        'load': load_current,
                        'load_type': load_type,
                        'response': tip_response,
                        'u': u.copy(),
                        'element_forces': element_forces,
                        'node_positions': self.get_deformed_positions(u)
                    })
                    break

                alpha = 0.01 / (it + 1)
                du = alpha * R
                u = u + du

                if it == max_iter - 1:
                    print(
                        f" | not converged! res={norm_res:.2e} | tip {response_name}={tip_response:.4f}{response_unit}")
                    self.step_results.append({
                        'step': step,
                        'load': load_current,
                        'load_type': load_type,
                        'response': tip_response,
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
        """Create comprehensive visualization"""
        if not self.step_results:
            print("No results to visualize. Run solve() first.")
            return

        load_type = self.step_results[0]['load_type']
        if load_type == 'force':
            load_name = "Force"
            load_unit = "N"
            response_name = "Displacement"
            response_unit = "m"
        else:
            load_name = "Bending Moment"
            load_unit = "Nm"
            response_name = "Rotation"
            response_unit = "deg"

        fig = plt.figure(figsize=(18, 10))

        # Subplot 1: Load-response curve
        ax1 = fig.add_subplot(2, 3, 1)
        loads = [r['load'] for r in self.step_results]
        responses = [r['response'] for r in self.step_results]
        ax1.plot(responses, loads, 'b-o', linewidth=2, markersize=6)
        ax1.set_xlabel(f'Tip {response_name} ({response_unit})')
        ax1.set_ylabel(f'{load_name} ({load_unit})')
        ax1.set_title(f'{load_name}-{response_name} Curve')
        ax1.grid(True, alpha=0.3)

        # Subplot 2: Deformation overlay
        ax2 = fig.add_subplot(2, 3, 2)
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.step_results)))

        for idx, result in enumerate(self.step_results):
            pos = result['node_positions']
            alpha = 0.3 if idx < len(self.step_results) - 1 else 1.0
            linewidth = 1 if idx < len(self.step_results) - 1 else 3
            ax2.plot(pos[:, 0], pos[:, 1], color=colors[idx],
                     linewidth=linewidth, alpha=alpha,
                     label=f"{result['load']:.1f}" if idx % 3 == 0 else "")

        initial_x = self.node_positions[:, 0]
        initial_y = np.zeros_like(initial_x)
        ax2.plot(initial_x, initial_y, 'k--', linewidth=2, label='Initial', alpha=0.5)

        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title(f'Bending Deformation ({load_name} Loading)')
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')

        # Subplot 3: Final deformation with vectors
        ax3 = fig.add_subplot(2, 3, 3)
        final = self.step_results[-1]
        pos = final['node_positions']

        ax3.plot(pos[:, 0], pos[:, 1], 'b-', linewidth=3, label='Deformed')
        ax3.plot(initial_x, initial_y, 'k--', linewidth=1.5, label='Initial', alpha=0.5)
        ax3.scatter(pos[:, 0], pos[:, 1], c='blue', s=50, zorder=5)

        # Draw load arrow at tip
        tip_x = pos[-1, 0]
        tip_y = pos[-1, 1]
        if load_type == 'force':
            ax3.arrow(tip_x, tip_y, 0, -0.15, head_width=0.05, head_length=0.08,
                      fc='darkgreen', ec='darkgreen', linewidth=2)
            ax3.text(tip_x + 0.05, tip_y - 0.1, f'F={final["load"]:.1f}N', fontsize=9, color='darkgreen')
        else:
            # Curved arrow for bending moment
            import matplotlib.patches as patches
            from matplotlib.patches import Arc
            arc = Arc((tip_x, tip_y), 0.2, 0.2, angle=0, theta1=30, theta2=150,
                      linewidth=2, color='purple')
            ax3.add_patch(arc)
            # Arrow head
            ax3.annotate('', xy=(tip_x + 0.08, tip_y + 0.05), xytext=(tip_x + 0.05, tip_y + 0.09),
                         arrowprops=dict(arrowstyle='->', color='purple', lw=2))
            ax3.text(tip_x + 0.08, tip_y + 0.1, f'M={final["load"]:.1f}Nm', fontsize=9, color='purple')

        for elem_idx, elem_force in enumerate(final['element_forces']):
            cx = (elem_force['x1'][0] + elem_force['x2'][0]) / 2
            cy = (elem_force['x1'][1] + elem_force['x2'][1]) / 2

            dx = elem_force['x2'][0] - elem_force['x1'][0]
            dy = elem_force['x2'][1] - elem_force['x1'][1]
            length = np.sqrt(dx ** 2 + dy ** 2)
            if length > 0:
                tangent = np.array([dx, dy]) / length
                normal = np.array([-tangent[1], tangent[0]])
                ax3.arrow(cx, cy, normal[0] * 0.08, normal[1] * 0.08,
                          head_width=0.02, head_length=0.03, fc='red', ec='red', alpha=0.7)

            # Bending moment in element
            moment = elem_force['moment_local'][2]  # Mz - bending moment
            if abs(moment) > 0.1:
                ax3.text(cx + 0.05, cy - 0.08, f'M={moment:.0f}', fontsize=6, color='purple')

            ax3.text(cx - 0.06, cy - 0.06, f'E{elem_idx + 1}',
                     fontsize=7, color='blue',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

        ax3.set_xlabel('X (m)')
        ax3.set_ylabel('Y (m)')
        ax3.set_title(f'Bending Deformation ({load_name}={final["load"]:.1f}{load_unit})')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect('equal')

        # Subplot 4: Animation
        ax4 = fig.add_subplot(2, 3, 4)
        ax4.set_xlim(-0.1, self.L + 0.1)
        max_response = max(abs(r['response']) for r in self.step_results)
        ax4.set_ylim(-max_response * 1.2 - 0.1, 0.2)
        ax4.set_xlabel('X (m)')
        ax4.set_ylabel('Y (m)')
        ax4.set_title(f'Bending Animation')
        ax4.grid(True, alpha=0.3)
        ax4.set_aspect('equal')

        line_initial, = ax4.plot(initial_x, initial_y, 'k--', linewidth=1.5, alpha=0.5)
        line_deformed, = ax4.plot([], [], 'b-', linewidth=2)
        scatter_nodes, = ax4.plot([], [], 'ro', markersize=6)

        def animate(frame_idx):
            result = self.step_results[frame_idx]
            pos = result['node_positions']
            line_deformed.set_data(pos[:, 0], pos[:, 1])
            scatter_nodes.set_data(pos[:, 0], pos[:, 1])
            if load_type == 'force':
                ax4.set_title(f'F={result["load"]:.1f}N, w={result["response"]:.3f}m')
            else:
                ax4.set_title(f'M={result["load"]:.1f}Nm, rotation={result["response"]:.1f}°')
            return [line_deformed, scatter_nodes]

        anim = FuncAnimation(fig, animate, frames=len(self.step_results),
                             interval=500, repeat=True, blit=False)

        # Subplot 5: Bending moment distribution
        ax5 = fig.add_subplot(2, 3, 5)
        for idx, result in enumerate(self.step_results):
            if idx % 3 == 0 or idx == len(self.step_results) - 1:
                moments = []
                positions = []
                for elem_idx, elem_force in enumerate(result['element_forces']):
                    moments.append(elem_force['moment_local'][2])  # Bending moment Mz
                    positions.append(elem_idx * self.L / self.n_elements +
                                     self.L / (2 * self.n_elements))

                alpha = 0.5 if idx < len(self.step_results) - 1 else 1.0
                linewidth = 1 if idx < len(self.step_results) - 1 else 2
                ax5.plot(positions, moments, '-o', linewidth=linewidth, alpha=alpha,
                         label=f"{result['load']:.1f}")

        ax5.set_xlabel('Position along rod (m)')
        ax5.set_ylabel('Bending Moment (Nm)')
        ax5.set_title('Bending Moment Distribution')
        ax5.legend(loc='upper right', fontsize=8)
        ax5.grid(True, alpha=0.3)

        # Subplot 6: Rotation distribution
        ax6 = fig.add_subplot(2, 3, 6)
        for idx, result in enumerate(self.step_results):
            if idx % 3 == 0 or idx == len(self.step_results) - 1:
                rotations = [0]
                positions = [0]
                current_rotation = 0
                for elem_idx, elem_force in enumerate(result['element_forces']):
                    moment = elem_force['moment_local'][2]
                    rotation_inc = moment * (self.L / self.n_elements) / (self.E * self.I)
                    current_rotation += rotation_inc
                    rotations.append(current_rotation * 180 / np.pi)
                    positions.append((elem_idx + 1) * self.L / self.n_elements)

                alpha = 0.5 if idx < len(self.step_results) - 1 else 1.0
                linewidth = 1 if idx < len(self.step_results) - 1 else 2
                ax6.plot(positions, rotations, '-o', linewidth=linewidth, alpha=alpha,
                         label=f"{result['load']:.1f}")

        ax6.set_xlabel('Position along rod (m)')
        ax6.set_ylabel('Rotation Angle (degrees)')
        ax6.set_title('Rotation Distribution')
        ax6.legend(loc='upper right', fontsize=8)
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return anim


def run_bending_moment_analysis():
    """Run bending moment analysis (torque that causes bending)"""
    print("\n" + "=" * 70)
    print("BENDING MOMENT ANALYSIS (Torque causing bending)")
    print("=" * 70)

    L = 2.0
    D = 0.012
    E = 150e9
    nu = 0.3
    M_max = 50.0  # Nm - bending moment at tip
    n_elements = 80

    analyzer = SimoAnalyzer(L, D, E, nu, n_elements)
    results = analyzer.solve_bending_moment(M_max, n_steps=12, max_iter=35)
    anim = analyzer.visualize_all_steps()

    final = results[-1]
    # Theoretical tip rotation for cantilever beam: θ = M*L/(E*I)
    linear_rotation = M_max * L / (E * analyzer.I) * 180 / np.pi
    print(f"\nBending Moment Analysis Summary:")
    print(f"  Applied bending moment: {final['load']:.1f} Nm")
    print(f"  Tip rotation angle: {final['response']:.2f} degrees")
    print(f"  Linear theory rotation: {linear_rotation:.2f} degrees")

    return analyzer, results


def run_force_analysis():
    """Run force loading analysis"""
    print("\n" + "=" * 70)
    print("FORCE LOADING ANALYSIS (Bending)")
    print("=" * 70)

    L = 2.0
    D = 0.012
    E = 150e9
    nu = 0.3
    F_max = 20.0
    n_elements = 8

    analyzer = SimoAnalyzer(L, D, E, nu, n_elements)
    results = analyzer.solve_force(F_max, n_steps=12, max_iter=35)
    anim = analyzer.visualize_all_steps()

    final = results[-1]
    linear_deflection = F_max * L ** 3 / (3 * E * analyzer.I)
    print(f"\nForce Analysis Summary:")
    print(f"  Applied force: {final['load']:.1f} N")
    print(f"  Tip displacement: {final['response']:.4f} m ({final['response'] * 100:.1f} cm)")
    print(f"  Linear theory: {linear_deflection:.4f} m ({linear_deflection * 100:.1f} cm)")

    return analyzer, results


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("SELECT ANALYSIS TYPE")
    print("=" * 70)
    print("1. Force Loading (Vertical Force at Tip)")
    print("2. Bending Moment Loading (Torque at Tip)")

    # Run bending moment analysis (torque that causes bending)
    #print("\nRunning BENDING MOMENT analysis...")
    analyzer, results = run_bending_moment_analysis()

    # To run force analysis instead, uncomment:
    analyzer, results = run_force_analysis()