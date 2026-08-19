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


def normalize_state(state):
    norm = np.linalg.norm(state)
    if norm == 0.0:
        raise ValueError("State vector must not be zero.")
    return state / norm


def initial_state_vector(initial_state, phase_deg):
    phase = np.deg2rad(phase_deg)
    if initial_state == "ground":
        return np.array([1.0 + 0.0j, 0.0 + 0.0j])
    if initial_state == "excited":
        return np.array([0.0 + 0.0j, 1.0 + 0.0j])
    if initial_state == "equal":
        return normalize_state(np.array([1.0 + 0.0j, np.exp(1j * phase)], dtype=complex))
    raise ValueError(f"Unknown initial state: {initial_state}")


def interaction_hamiltonian(time_value, rabi_omega, detuning):
    phase = np.exp(1j * detuning * time_value)
    return 0.5 * np.array(
        [
            [0.0, rabi_omega * phase],
            [rabi_omega * np.conj(phase), 0.0],
        ],
        dtype=complex,
    )


def rk4_schrodinger(initial_state, time_grid, rabi_omega, detuning):
    def derivative(time_value, state):
        hamiltonian = interaction_hamiltonian(time_value, rabi_omega, detuning)
        return -1j * hamiltonian @ state

    states = np.zeros((len(time_grid), 2), dtype=complex)
    states[0] = normalize_state(initial_state)

    for index in range(len(time_grid) - 1):
        dt = time_grid[index + 1] - time_grid[index]
        time_value = time_grid[index]
        state = states[index]
        k1 = derivative(time_value, state)
        k2 = derivative(time_value + 0.5 * dt, state + 0.5 * dt * k1)
        k3 = derivative(time_value + 0.5 * dt, state + 0.5 * dt * k2)
        k4 = derivative(time_value + dt, state + dt * k3)
        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states[index + 1] = normalize_state(next_state)

    return states


def bloch_components(states):
    cg = states[:, 0]
    ce = states[:, 1]
    sx = 2.0 * np.real(np.conj(cg) * ce)
    sy = 2.0 * np.imag(np.conj(cg) * ce)
    sz = np.abs(cg) ** 2 - np.abs(ce) ** 2
    return sx, sy, sz


def save_summary_plot(output_png, time_grid, populations_g, populations_e, sx, sy, sz, omega_0, drive_omega, rabi_omega):
    detuning = drive_omega - omega_0
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.8), sharex=True)

    axes[0].plot(time_grid, populations_g, label="P_ground", linewidth=1.8)
    axes[0].plot(time_grid, populations_e, label="P_excited", linewidth=1.8)
    axes[0].set_ylabel("Population")
    axes[0].set_title(
        "Driven two-level absorption"
        f"\nω0={omega_0:.4f}, ωd={drive_omega:.4f}, Δ={detuning:.4f}, ΩR={rabi_omega:.4f} rad/s"
    )
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    axes[1].plot(time_grid, sx, label="Sx", linewidth=1.8)
    axes[1].plot(time_grid, sy, label="Sy", linewidth=1.8)
    axes[1].plot(time_grid, sz, label="Sz", linewidth=1.8)
    axes[1].set_ylabel("Bloch")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper right")

    axes[2].plot(time_grid, drive_omega * np.ones_like(time_grid), label="drive ωd", linewidth=1.8)
    axes[2].plot(time_grid, omega_0 * np.ones_like(time_grid), label="transition ω0", linewidth=1.8)
    axes[2].plot(time_grid, np.full_like(time_grid, detuning), label="detuning Δ", linewidth=1.8)
    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylabel("Frequency")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_animation(output_gif, time_grid, states, populations_g, populations_e, sx, sy, sz, omega_0, drive_omega, rabi_omega):
    detuning = drive_omega - omega_0
    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.0])
    ax_levels = fig.add_subplot(gs[:, 0])
    ax_pop = fig.add_subplot(gs[0, 1])
    ax_bloch = fig.add_subplot(gs[1, 1])
    ax_amp = fig.add_subplot(gs[2, 1])

    ax_levels.set_xlim(-1.3, 1.3)
    ax_levels.set_ylim(-0.2, 1.25)
    ax_levels.axis("off")
    ax_levels.set_title(
        "Photon absorption between two levels"
        f"\nω0={omega_0:.4f}, ωd={drive_omega:.4f}, Δ={detuning:.4f}, ΩR={rabi_omega:.4f}"
    )
    ground_y = 0.15
    excited_y = 1.0
    ax_levels.plot([-0.8, 0.8], [ground_y, ground_y], color="tab:blue", linewidth=3)
    ax_levels.plot([-0.8, 0.8], [excited_y, excited_y], color="tab:orange", linewidth=3)
    ax_levels.text(-1.05, ground_y, "|g>", va="center", fontsize=12)
    ax_levels.text(-1.05, excited_y, "|e>", va="center", fontsize=12)
    photon_arrow = ax_levels.annotate(
        "",
        xy=(0.0, excited_y - 0.05),
        xytext=(0.0, ground_y + 0.05),
        arrowprops=dict(arrowstyle="->", lw=2.5, color="tab:purple"),
    )
    photon_text = ax_levels.text(0.15, 0.55, "", fontsize=11, color="tab:purple")
    pop_ground_marker = plt.Circle((0.0, ground_y), 0.09, color="tab:blue", alpha=0.9)
    pop_excited_marker = plt.Circle((0.0, excited_y), 0.09, color="tab:orange", alpha=0.9)
    ax_levels.add_patch(pop_ground_marker)
    ax_levels.add_patch(pop_excited_marker)
    amp_text = ax_levels.text(-1.15, 1.12, "", fontsize=11)

    ax_pop.set_xlim(time_grid[0], time_grid[-1])
    ax_pop.set_ylim(0.0, 1.02)
    ax_pop.set_ylabel("Population")
    ax_pop.grid(True, alpha=0.25)
    pop_g_line, = ax_pop.plot([], [], label="P_ground", linewidth=1.8)
    pop_e_line, = ax_pop.plot([], [], label="P_excited", linewidth=1.8)
    pop_cursor = ax_pop.axvline(time_grid[0], color="0.35", linewidth=1.2)
    ax_pop.legend(loc="upper right")

    ax_bloch.set_xlim(time_grid[0], time_grid[-1])
    ax_bloch.set_ylim(-1.05, 1.05)
    ax_bloch.set_ylabel("Bloch")
    ax_bloch.grid(True, alpha=0.25)
    sx_line, = ax_bloch.plot([], [], label="Sx", linewidth=1.8)
    sy_line, = ax_bloch.plot([], [], label="Sy", linewidth=1.8)
    sz_line, = ax_bloch.plot([], [], label="Sz", linewidth=1.8)
    bloch_cursor = ax_bloch.axvline(time_grid[0], color="0.35", linewidth=1.2)
    ax_bloch.legend(loc="upper right")

    ax_amp.set_xlim(time_grid[0], time_grid[-1])
    ax_amp.set_ylim(-1.05, 1.05)
    ax_amp.set_xlabel("Time [s]")
    ax_amp.set_ylabel("Amplitude")
    ax_amp.grid(True, alpha=0.25)
    cg_real_line, = ax_amp.plot([], [], label="Re(cg)", linewidth=1.8)
    ce_real_line, = ax_amp.plot([], [], label="Re(ce)", linewidth=1.8)
    cg_imag_line, = ax_amp.plot([], [], label="Im(cg)", linewidth=1.3, linestyle="--")
    ce_imag_line, = ax_amp.plot([], [], label="Im(ce)", linewidth=1.3, linestyle="--")
    amp_cursor = ax_amp.axvline(time_grid[0], color="0.35", linewidth=1.2)
    ax_amp.legend(loc="upper right")

    def update(frame):
        cg = states[frame, 0]
        ce = states[frame, 1]
        p_g = populations_g[frame]
        p_e = populations_e[frame]
        pulse = 0.6 + 0.4 * np.sin(drive_omega * time_grid[frame]) ** 2
        pop_ground_marker.set_radius(0.05 + 0.12 * p_g)
        pop_excited_marker.set_radius(0.05 + 0.12 * p_e)
        photon_arrow.arrow_patch.set_alpha(pulse)
        photon_text.set_text(f"drive phase = {drive_omega * time_grid[frame]:.2f} rad")
        amp_text.set_text(
            f"t={time_grid[frame]:.2f} s\n|cg|²={p_g:.3f}\n|ce|²={p_e:.3f}\nΔ={detuning:.4f}"
        )

        pop_g_line.set_data(time_grid[: frame + 1], populations_g[: frame + 1])
        pop_e_line.set_data(time_grid[: frame + 1], populations_e[: frame + 1])
        pop_cursor.set_xdata([time_grid[frame], time_grid[frame]])

        sx_line.set_data(time_grid[: frame + 1], sx[: frame + 1])
        sy_line.set_data(time_grid[: frame + 1], sy[: frame + 1])
        sz_line.set_data(time_grid[: frame + 1], sz[: frame + 1])
        bloch_cursor.set_xdata([time_grid[frame], time_grid[frame]])

        cg_real_line.set_data(time_grid[: frame + 1], np.real(states[: frame + 1, 0]))
        ce_real_line.set_data(time_grid[: frame + 1], np.real(states[: frame + 1, 1]))
        cg_imag_line.set_data(time_grid[: frame + 1], np.imag(states[: frame + 1, 0]))
        ce_imag_line.set_data(time_grid[: frame + 1], np.imag(states[: frame + 1, 1]))
        amp_cursor.set_xdata([time_grid[frame], time_grid[frame]])

        return (
            pop_ground_marker,
            pop_excited_marker,
            photon_arrow.arrow_patch,
            photon_text,
            amp_text,
            pop_g_line,
            pop_e_line,
            pop_cursor,
            sx_line,
            sy_line,
            sz_line,
            bloch_cursor,
            cg_real_line,
            ce_real_line,
            cg_imag_line,
            ce_imag_line,
            amp_cursor,
        )

    frame_step = max(1, len(time_grid) // 240)
    frames = range(0, len(time_grid), frame_step)
    animation = FuncAnimation(fig, update, frames=frames, interval=40, blit=True)
    animation.save(output_gif, writer=PillowWriter(fps=25))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Simulate photon absorption in a driven two-level system.")
    parser.add_argument("--omega-0", type=float, default=3.0, help="Transition angular frequency ω0.")
    parser.add_argument("--drive-omega", type=float, default=None, help="Drive angular frequency ωd. Defaults to resonance.")
    parser.add_argument("--detuning", type=float, default=0.0, help="Detuning Δ = ωd - ω0 if --drive-omega is omitted.")
    parser.add_argument("--rabi-omega", type=float, default=0.35, help="Rabi frequency ΩR set by field strength.")
    parser.add_argument("--periods", type=float, default=3.0, help="How many Rabi periods to simulate.")
    parser.add_argument("--samples", type=int, default=2600, help="Number of time samples.")
    parser.add_argument("--initial-state", choices=["ground", "excited", "equal"], default="ground")
    parser.add_argument("--phase-deg", type=float, default=0.0, help="Relative phase for the equal superposition state.")
    parser.add_argument("--output-prefix", default="photon_absorption_transition", help="Prefix for output files.")
    parser.add_argument("--skip-gif", action="store_true", help="Save only the static summary plot.")
    args = parser.parse_args()

    drive_omega = args.omega_0 + args.detuning if args.drive_omega is None else args.drive_omega
    detuning = drive_omega - args.omega_0
    initial_state = initial_state_vector(args.initial_state, args.phase_deg)
    rabi_generalized = np.sqrt(args.rabi_omega**2 + detuning**2)
    rabi_period = 2.0 * np.pi / max(rabi_generalized, 1e-12)
    time_grid = np.linspace(0.0, args.periods * rabi_period, args.samples)

    states = rk4_schrodinger(initial_state, time_grid, args.rabi_omega, detuning)
    populations_g = np.abs(states[:, 0]) ** 2
    populations_e = np.abs(states[:, 1]) ** 2
    sx, sy, sz = bloch_components(states)

    output_prefix = Path(args.output_prefix)
    output_png = output_prefix.with_suffix(".png")
    output_npz = output_prefix.with_suffix(".npz")
    output_gif = output_prefix.with_suffix(".gif")

    save_summary_plot(output_png, time_grid, populations_g, populations_e, sx, sy, sz, args.omega_0, drive_omega, args.rabi_omega)
    np.savez(
        output_npz,
        time=time_grid,
        states=states,
        p_ground=populations_g,
        p_excited=populations_e,
        sx=sx,
        sy=sy,
        sz=sz,
        omega_0=args.omega_0,
        drive_omega=drive_omega,
        detuning=detuning,
        rabi_omega=args.rabi_omega,
        rabi_generalized=rabi_generalized,
    )

    if not args.skip_gif:
        save_animation(output_gif, time_grid, states, populations_g, populations_e, sx, sy, sz, args.omega_0, drive_omega, args.rabi_omega)

    print("Driven two-level photon absorption")
    print(f"omega_0 = {args.omega_0:.6f} rad/s")
    print(f"drive_omega = {drive_omega:.6f} rad/s")
    print(f"detuning = drive_omega - omega_0 = {detuning:.6f} rad/s")
    print(f"rabi_omega = {args.rabi_omega:.6f} rad/s")
    print(f"generalized_rabi_omega = {rabi_generalized:.6f} rad/s")
    print(f"max_excited_population = {np.max(populations_e):.6f}")
    print(f"saved_plot = {output_png}")
    print(f"saved_data = {output_npz}")
    if not args.skip_gif:
        print(f"saved_animation = {output_gif}")


if __name__ == "__main__":
    main()
