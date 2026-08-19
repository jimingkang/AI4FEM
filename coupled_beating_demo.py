import argparse
import os
from pathlib import Path

cache_dir = Path(".mplconfig")
cache_dir.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir.resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def build_system(mass: float, support_k: float, coupling_k: float):
    mass_matrix = mass * np.eye(2)
    stiffness_matrix = np.array(
        [
            [support_k + coupling_k, -coupling_k],
            [-coupling_k, support_k + coupling_k],
        ],
        dtype=float,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(stiffness_matrix / mass)
    omegas = np.sqrt(eigenvalues)

    for index in range(eigenvectors.shape[1]):
        eigenvectors[:, index] /= np.linalg.norm(eigenvectors[:, index])
        if eigenvectors[0, index] < 0:
            eigenvectors[:, index] *= -1.0

    return mass_matrix, stiffness_matrix, omegas, eigenvectors


def modal_response(omegas, modes, x0, v0, time_grid):
    modal_x0 = modes.T @ x0
    modal_v0 = modes.T @ v0

    coordinates = np.zeros((len(time_grid), 2), dtype=float)
    velocities = np.zeros((len(time_grid), 2), dtype=float)

    for mode_index, omega in enumerate(omegas):
        qi = (
            modal_x0[mode_index] * np.cos(omega * time_grid)
            + (modal_v0[mode_index] / omega) * np.sin(omega * time_grid)
        )
        qidot = (
            -modal_x0[mode_index] * omega * np.sin(omega * time_grid)
            + modal_v0[mode_index] * np.cos(omega * time_grid)
        )
        coordinates += np.outer(qi, modes[:, mode_index])
        velocities += np.outer(qidot, modes[:, mode_index])

    return coordinates, velocities


def compute_local_energies(mass, support_k, coupling_k, coordinates, velocities):
    spring_gap = coordinates[:, 1] - coordinates[:, 0]
    coupling_share = 0.25 * coupling_k * spring_gap**2
    energy_1 = 0.5 * mass * velocities[:, 0] ** 2 + 0.5 * support_k * coordinates[:, 0] ** 2 + coupling_share
    energy_2 = 0.5 * mass * velocities[:, 1] ** 2 + 0.5 * support_k * coordinates[:, 1] ** 2 + coupling_share
    total_energy = energy_1 + energy_2
    return energy_1, energy_2, total_energy


def save_summary_plot(output_png, time_grid, coordinates, energy_1, energy_2, total_energy, omegas):
    delta_omega = omegas[1] - omegas[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    axes[0].plot(time_grid, coordinates[:, 0], label="x1", linewidth=1.8)
    axes[0].plot(time_grid, coordinates[:, 1], label="x2", linewidth=1.8)
    axes[0].set_ylabel("Displacement")
    axes[0].set_title(
        "Coupled oscillation with mode mixing"
        f"\nω1={omegas[0]:.4f}, ω2={omegas[1]:.4f}, Δω={delta_omega:.4f} rad/s"
    )
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    axes[1].plot(time_grid, energy_1, label="E1", linewidth=1.8)
    axes[1].plot(time_grid, energy_2, label="E2", linewidth=1.8)
    axes[1].plot(time_grid, total_energy, label="E_total", linewidth=1.3, linestyle="--", color="black")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Energy [J]")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_animation(output_gif, time_grid, coordinates, energy_1, energy_2, total_energy, omegas):
    delta_omega = omegas[1] - omegas[0]
    fig = plt.figure(figsize=(11, 7))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15])
    ax_mech = fig.add_subplot(gs[0])
    ax_energy = fig.add_subplot(gs[1])

    wall_left = -1.3
    rest_positions = np.array([0.0, 1.8])
    wall_right = 3.1

    ax_mech.set_xlim(wall_left - 0.2, wall_right + 0.2)
    ax_mech.set_ylim(-0.7, 0.8)
    ax_mech.axis("off")
    ax_mech.set_title(
        "Two-mode beating in a symmetric 2-DOF oscillator"
        f"\nEnergy exchange rate = Δω = {delta_omega:.4f} rad/s"
    )

    ax_energy.set_xlim(time_grid[0], time_grid[-1])
    ax_energy.set_ylim(0.0, 1.08 * np.max(total_energy))
    ax_energy.set_xlabel("Time [s]")
    ax_energy.set_ylabel("Energy [J]")
    ax_energy.grid(True, alpha=0.25)

    ax_mech.plot([wall_left, wall_left], [-0.4, 0.4], color="black", linewidth=3)
    ax_mech.plot([wall_right, wall_right], [-0.4, 0.4], color="black", linewidth=3)
    track = ax_mech.plot([wall_left, wall_right], [0.0, 0.0], color="0.5", linewidth=1.2)[0]
    _ = track

    spring_left, = ax_mech.plot([], [], color="tab:blue", linewidth=2.0)
    spring_mid, = ax_mech.plot([], [], color="tab:blue", linewidth=2.0)
    spring_right, = ax_mech.plot([], [], color="tab:blue", linewidth=2.0)
    mass_1 = plt.Rectangle((0, -0.12), 0.28, 0.24, color="tab:orange")
    mass_2 = plt.Rectangle((0, -0.12), 0.28, 0.24, color="tab:green")
    ax_mech.add_patch(mass_1)
    ax_mech.add_patch(mass_2)
    time_text = ax_mech.text(wall_left, 0.55, "", fontsize=11)
    note_text = ax_mech.text(
        wall_left,
        -0.55,
        "x(t) envelope uses cos(Δω t / 2); energy envelope uses cos(Δω t).",
        fontsize=10,
    )
    _ = note_text

    energy_line_1, = ax_energy.plot([], [], label="E1", linewidth=1.8)
    energy_line_2, = ax_energy.plot([], [], label="E2", linewidth=1.8)
    total_line, = ax_energy.plot([], [], label="E_total", linewidth=1.2, linestyle="--", color="black")
    time_cursor = ax_energy.axvline(time_grid[0], color="0.35", linewidth=1.2)
    ax_energy.legend(loc="upper right")

    def spring_xy(x_start, x_end, turns=8, amplitude=0.07):
        xs = np.linspace(x_start, x_end, 2 * turns + 2)
        ys = np.zeros_like(xs)
        ys[1:-1:2] = amplitude
        ys[2:-1:2] = -amplitude
        return xs, ys

    def update(frame):
        x1 = rest_positions[0] + coordinates[frame, 0]
        x2 = rest_positions[1] + coordinates[frame, 1]

        xs, ys = spring_xy(wall_left, x1 - 0.14)
        spring_left.set_data(xs, ys)
        xs, ys = spring_xy(x1 + 0.14, x2 - 0.14)
        spring_mid.set_data(xs, ys)
        xs, ys = spring_xy(x2 + 0.14, wall_right)
        spring_right.set_data(xs, ys)

        mass_1.set_xy((x1 - 0.14, -0.12))
        mass_2.set_xy((x2 - 0.14, -0.12))

        time_text.set_text(
            f"t = {time_grid[frame]:.2f} s   x1 = {coordinates[frame, 0]:+.3f}   x2 = {coordinates[frame, 1]:+.3f}"
        )

        energy_line_1.set_data(time_grid[: frame + 1], energy_1[: frame + 1])
        energy_line_2.set_data(time_grid[: frame + 1], energy_2[: frame + 1])
        total_line.set_data(time_grid[: frame + 1], total_energy[: frame + 1])
        time_cursor.set_xdata([time_grid[frame], time_grid[frame]])

        return (
            spring_left,
            spring_mid,
            spring_right,
            mass_1,
            mass_2,
            time_text,
            energy_line_1,
            energy_line_2,
            total_line,
            time_cursor,
        )

    frame_step = max(1, len(time_grid) // 240)
    frames = range(0, len(time_grid), frame_step)
    animation = FuncAnimation(fig, update, frames=frames, interval=40, blit=True)
    animation.save(output_gif, writer=PillowWriter(fps=25))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Simulate a symmetric 2-DOF coupled oscillator and show mode beating."
    )
    parser.add_argument("--mass", type=float, default=1.0, help="Mass of each block.")
    parser.add_argument("--support-k", type=float, default=12.0, help="Wall spring stiffness.")
    parser.add_argument("--coupling-k", type=float, default=1.0, help="Coupling spring stiffness.")
    parser.add_argument("--x0-1", type=float, default=0.16, help="Initial displacement of mass 1.")
    parser.add_argument("--x0-2", type=float, default=0.0, help="Initial displacement of mass 2.")
    parser.add_argument("--v0-1", type=float, default=0.0, help="Initial velocity of mass 1.")
    parser.add_argument("--v0-2", type=float, default=0.0, help="Initial velocity of mass 2.")
    parser.add_argument("--periods", type=float, default=4.0, help="How many beat periods to simulate.")
    parser.add_argument("--samples", type=int, default=2400, help="Number of output samples.")
    parser.add_argument("--output-prefix", default="coupled_beating", help="Prefix for output files.")
    parser.add_argument("--skip-gif", action="store_true", help="Save only the static summary plot.")
    args = parser.parse_args()

    _, _, omegas, modes = build_system(args.mass, args.support_k, args.coupling_k)
    delta_omega = omegas[1] - omegas[0]
    beat_period = 2.0 * np.pi / delta_omega
    end_time = args.periods * beat_period
    time_grid = np.linspace(0.0, end_time, args.samples)

    x0 = np.array([args.x0_1, args.x0_2], dtype=float)
    v0 = np.array([args.v0_1, args.v0_2], dtype=float)
    coordinates, velocities = modal_response(omegas, modes, x0, v0, time_grid)
    energy_1, energy_2, total_energy = compute_local_energies(
        args.mass, args.support_k, args.coupling_k, coordinates, velocities
    )

    output_prefix = Path(args.output_prefix)
    output_png = output_prefix.with_suffix(".png")
    output_npz = output_prefix.with_suffix(".npz")
    output_gif = output_prefix.with_suffix(".gif")

    save_summary_plot(output_png, time_grid, coordinates, energy_1, energy_2, total_energy, omegas)
    np.savez(
        output_npz,
        time=time_grid,
        x=coordinates,
        v=velocities,
        e1=energy_1,
        e2=energy_2,
        etotal=total_energy,
        omegas=omegas,
        modes=modes,
        delta_omega=delta_omega,
    )

    if not args.skip_gif:
        save_animation(output_gif, time_grid, coordinates, energy_1, energy_2, total_energy, omegas)

    print("Symmetric 2-DOF coupled oscillator")
    print(f"omega_1 = {omegas[0]:.6f} rad/s")
    print(f"omega_2 = {omegas[1]:.6f} rad/s")
    print(f"delta_omega = omega_2 - omega_1 = {delta_omega:.6f} rad/s")
    print(f"beat_period_energy = 2*pi/delta_omega = {beat_period:.6f} s")
    print(f"mode_1 = {modes[:, 0]}")
    print(f"mode_2 = {modes[:, 1]}")
    print(f"saved_plot = {output_png}")
    print(f"saved_data = {output_npz}")
    if not args.skip_gif:
        print(f"saved_animation = {output_gif}")


if __name__ == "__main__":
    main()
