import os

import numpy as np

from newqwen_dynamic_plane_stress_xfem_crack_speed import (
    apply_dirichlet,
    assemble_system,
    build_dof_manager,
    build_element_constitutive,
    build_square_mesh,
    classify_enrichment,
    crack_opening_samples,
    element_stress_centroids,
    extend_enriched_dirichlet_bc,
    generate_element_modulus_field,
    plot_results,
    save_state,
    summarize_result,
)


def prepare_matplotlib_env():
    mpl_dir = os.path.join(os.getcwd(), ".mplconfig")
    cache_dir = os.path.join(os.getcwd(), ".cache")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", cache_dir)
    os.environ.setdefault("MPLBACKEND", "Agg")


def edge_quadrature():
    xi = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    w = np.array([1.0, 1.0])
    return xi, w


def build_vessel_dirichlet_bc(nodes, width):
    tol = 1.0e-12
    bc = {}

    left_nodes = []
    right_nodes = []
    for node_id, (x, y) in enumerate(nodes):
        if abs(x) < tol:
            bc[2 * node_id] = 0.0
            left_nodes.append(node_id)
        elif abs(x - width) < tol:
            bc[2 * node_id] = 0.0
            right_nodes.append(node_id)

    if not left_nodes:
        left_nodes = [int(np.argmin(np.abs(nodes[:, 0])))]
    anchor = min(left_nodes, key=lambda idx: nodes[idx, 1])
    bc[2 * anchor + 1] = 0.0
    return bc


def boundary_edges_on_y(nodes, elements, target_y, tol=1.0e-12):
    edges = []
    for elem in elements:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            na = int(elem[a])
            nb = int(elem[b])
            ya = nodes[na, 1]
            yb = nodes[nb, 1]
            if abs(ya - target_y) < tol and abs(yb - target_y) < tol:
                if nodes[na, 0] <= nodes[nb, 0]:
                    edges.append((na, nb))
                else:
                    edges.append((nb, na))
    return sorted(set(edges), key=lambda item: (nodes[item[0], 0], nodes[item[1], 0]))


def interpolate_profile(x, xs, vals):
    return float(np.interp(x, xs, vals))


def assemble_pressure_load(nodes, elements, thickness, height, pressure_x, pressure_vals, dof_manager):
    force = np.zeros(dof_manager["total_dofs"])
    quad_xi, quad_w = edge_quadrature()
    top_edges = boundary_edges_on_y(nodes, elements, height)
    bottom_edges = boundary_edges_on_y(nodes, elements, 0.0)

    for edges, sign in ((top_edges, 1.0), (bottom_edges, -1.0)):
        for n0, n1 in edges:
            p0 = interpolate_profile(nodes[n0, 0], pressure_x, pressure_vals)
            p1 = interpolate_profile(nodes[n1, 0], pressure_x, pressure_vals)
            x0 = nodes[n0]
            x1 = nodes[n1]
            length = np.linalg.norm(x1 - x0)
            if length <= 0.0:
                continue

            edge_force = np.zeros(4)
            jac = 0.5 * length
            for xi, w in zip(quad_xi, quad_w):
                N = np.array([(1.0 - xi) * 0.5, (1.0 + xi) * 0.5])
                p = N[0] * p0 + N[1] * p1
                traction = np.array([0.0, sign * p])
                Nmat = np.array(
                    [
                        [N[0], 0.0, N[1], 0.0],
                        [0.0, N[0], 0.0, N[1]],
                    ]
                )
                edge_force += thickness * w * jac * (Nmat.T @ traction)

            dofs = np.array([2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1], dtype=int)
            force[dofs] += edge_force

    return force


def extract_wall_radius(nodes, u, height, sample_x):
    disp = u[: 2 * len(nodes)].reshape(-1, 2)
    top_mask = np.isclose(nodes[:, 1], height)
    bottom_mask = np.isclose(nodes[:, 1], 0.0)

    top_nodes = np.where(top_mask)[0]
    bottom_nodes = np.where(bottom_mask)[0]
    top_order = np.argsort(nodes[top_nodes, 0])
    bottom_order = np.argsort(nodes[bottom_nodes, 0])
    top_nodes = top_nodes[top_order]
    bottom_nodes = bottom_nodes[bottom_order]

    x_top = nodes[top_nodes, 0]
    x_bottom = nodes[bottom_nodes, 0]
    y_top = nodes[top_nodes, 1] + disp[top_nodes, 1]
    y_bottom = nodes[bottom_nodes, 1] + disp[bottom_nodes, 1]

    top_interp = np.interp(sample_x, x_top, y_top)
    bottom_interp = np.interp(sample_x, x_bottom, y_bottom)
    gap = np.maximum(top_interp - bottom_interp, 0.15 * height)
    return 0.5 * gap


def crack_leak_area(sample_x, crack_points, cod_tip, thickness, leak_scale):
    if len(crack_points) < 2 or cod_tip <= 0.0:
        return np.zeros_like(sample_x)

    tip = crack_points[-1]
    leak_width = max(np.linalg.norm(crack_points[-1] - crack_points[-2]), 1.0e-6)
    sigma = max(0.75 * leak_width, 1.0e-6)
    gaussian = np.exp(-0.5 * ((sample_x - tip[0]) / sigma) ** 2)
    gaussian /= max(np.sum(gaussian), 1.0e-14)
    total_area = leak_scale * thickness * cod_tip
    return total_area * gaussian


def solve_fluid_profile(sample_x, radius, q_in, p_out, mu, rho, p_prev, leak_area, p_ext):
    n = len(sample_x)
    dx = np.diff(sample_x)
    seg_r = 0.5 * (radius[:-1] + radius[1:])
    seg_r = np.maximum(seg_r, 5.0e-4)
    hydraulic_res = 8.0 * mu * dx / (np.pi * seg_r**4)

    leak = np.zeros(n)
    head = np.maximum(p_prev - p_ext, 0.0)
    if np.any(leak_area > 0.0):
        leak = 0.62 * leak_area * np.sqrt(2.0 * head / max(rho, 1.0))

    flow = np.zeros(n)
    flow[0] = q_in
    for i in range(n - 1):
        leak[i] = min(leak[i], 0.95 * flow[i])
        flow[i + 1] = max(flow[i] - leak[i], 0.0)

    pressure = np.zeros(n)
    pressure[-1] = p_out
    for i in range(n - 2, -1, -1):
        q_seg = 0.5 * (flow[i] + flow[i + 1])
        pressure[i] = pressure[i + 1] + hydraulic_res[i] * q_seg

    return pressure, flow, leak


def solve_vessel_wall_step(
    nx,
    ny,
    width,
    height,
    thickness,
    E,
    nu,
    crack_points,
    pressure_x,
    pressure_vals,
    E_elements=None,
):
    nodes, elements, _, _ = build_square_mesh(nx, ny, width, height)
    h_char = min(width / max(nx - 1, 1), height / max(ny - 1, 1))
    tip_radius = float(os.environ.get("VESSEL_TIP_RADIUS", str(2.5 * h_char)))
    grad_step = float(os.environ.get("VESSEL_BRANCH_GRAD_H", str(0.15 * h_char)))

    enrich = classify_enrichment(nodes, elements, crack_points, crack_points[-1, 1], tip_radius)
    dof_manager = build_dof_manager(len(nodes), enrich["split_nodes"], enrich["tip_nodes"])
    if E_elements is None:
        E_elements = generate_element_modulus_field(nodes, elements, E)
    D = build_element_constitutive(E_elements, nu)
    K = assemble_system(nodes, elements, D, thickness, crack_points, crack_points[-1, 1], dof_manager, grad_step)
    f = assemble_pressure_load(nodes, elements, thickness, height, pressure_x, pressure_vals, dof_manager)
    bc = build_vessel_dirichlet_bc(nodes, width)
    bc = extend_enriched_dirichlet_bc(bc, nodes, dof_manager, width, height)
    u, free, fixed = apply_dirichlet(K, f, bc)

    stresses, von_mises, centroids = element_stress_centroids(
        u, nodes, elements, D, crack_points, crack_points[-1, 1], dof_manager, grad_step
    )
    cod = crack_opening_samples(
        u,
        nodes,
        elements,
        crack_points,
        crack_points[-1, 1],
        dof_manager,
        int(os.environ.get("VESSEL_COD_SAMPLES", "31")),
    )
    crack_length = float(np.sum(np.linalg.norm(np.diff(crack_points, axis=0), axis=1)))
    summary = summarize_result(nodes, elements, u, von_mises, free, enrich, cod, crack_length, E, nu)

    return {
        "nodes": nodes,
        "elements": elements,
        "u": u,
        "stresses": stresses,
        "von_mises": von_mises,
        "centroids": centroids,
        "cod": cod,
        "summary": summary,
        "enrich": enrich,
        "crack_tip": crack_points,
        "crack_y": crack_points[-1, 1],
        "E_elements": E_elements,
    }


def vessel_inlet_flow(t, q_mean, q_amp, heart_rate_hz):
    pulse = 1.0 + q_amp * np.sin(2.0 * np.pi * heart_rate_hz * t)
    return max(q_mean * pulse, 0.05 * q_mean)


def advance_crack(crack_points, da, width):
    new_tip = crack_points[-1].copy()
    new_tip[0] = min(new_tip[0] + da, width)
    if new_tip[0] <= crack_points[-1, 0] + 1.0e-10:
        return crack_points, False
    return np.vstack([crack_points, new_tip]), True


def plot_fsi_history(history, out_path):
    import matplotlib.pyplot as plt

    t = np.array([item["time"] for item in history], dtype=float)
    p_in = np.array([item["p_in"] for item in history], dtype=float)
    q_in = np.array([item["q_in"] for item in history], dtype=float)
    leak = np.array([item["q_leak"] for item in history], dtype=float)
    k_i = np.array([item["K_I"] for item in history], dtype=float)
    cod_tip = np.array([item["cod_tip"] for item in history], dtype=float)
    crack_length = np.array([item["crack_length"] for item in history], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    axes[0].plot(t, p_in / 133.322, color="navy", lw=1.8)
    axes[0].set_title("Inlet pressure")
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel("mmHg")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, q_in * 1.0e6, color="darkgreen", lw=1.8, label="inlet")
    axes[1].plot(t, leak * 1.0e6, color="crimson", lw=1.8, label="leak")
    axes[1].set_title("Flow history")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("mL/s")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, k_i, color="purple", lw=1.8, label="K_I")
    axes[2].plot(t, cod_tip * 1.0e3, color="orange", lw=1.8, label="COD tip [mm]")
    axes[2].set_title("Rupture indicators")
    axes[2].set_xlabel("time [s]")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    axes[3].step(t, crack_length * 1.0e3, where="post", color="black", lw=1.8)
    axes[3].set_title("Crack length")
    axes[3].set_xlabel("time [s]")
    axes[3].set_ylabel("mm")
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    print(f"Saved FSI history to {out_path}")


def run_blood_vessel_fsi_rupture():
    prepare_matplotlib_env()

    width = float(os.environ.get("VESSEL_WIDTH", "0.06"))
    height = float(os.environ.get("VESSEL_HEIGHT", "0.008"))
    thickness = float(os.environ.get("VESSEL_THICKNESS", "0.0012"))
    nx = int(os.environ.get("VESSEL_NX", "41"))
    ny = int(os.environ.get("VESSEL_NY", "13"))

    E = float(os.environ.get("VESSEL_E", "8.0e5"))
    nu = float(os.environ.get("VESSEL_NU", "0.45"))
    rho = float(os.environ.get("BLOOD_RHO", "1060.0"))
    mu = float(os.environ.get("BLOOD_MU", "3.5e-3"))
    p_out = float(os.environ.get("VESSEL_P_OUT", str(80.0 * 133.322)))
    p_ext = float(os.environ.get("VESSEL_P_EXT", "0.0"))

    q_mean = float(os.environ.get("BLOOD_Q_MEAN", "1.5e-5"))
    q_amp = float(os.environ.get("BLOOD_Q_AMP", "0.35"))
    heart_rate_hz = float(os.environ.get("BLOOD_HEART_RATE_HZ", "1.2"))

    dt = float(os.environ.get("VESSEL_DT", "0.01"))
    n_steps = int(os.environ.get("VESSEL_STEPS", "24"))
    coupling_iters = int(os.environ.get("VESSEL_COUPLING_ITERS", "3"))
    relax = float(os.environ.get("VESSEL_PRESSURE_RELAX", "0.6"))

    crack_y = float(os.environ.get("VESSEL_CRACK_Y", str(0.72 * height)))
    crack_a0 = float(os.environ.get("VESSEL_CRACK_A0", "0.008"))
    crack_da = float(os.environ.get("VESSEL_CRACK_DA", "0.003"))
    crack_max = float(os.environ.get("VESSEL_CRACK_MAX", str(0.75 * width)))
    k_ic = float(os.environ.get("VESSEL_KIC", "1.03e4"))
    leak_scale = float(os.environ.get("VESSEL_LEAK_SCALE", "0.25"))
    max_growth_events = int(os.environ.get("VESSEL_MAX_GROWTH_EVENTS", "3"))

    crack_points = np.array([[0.0, crack_y], [crack_a0, crack_y]], dtype=float)
    sample_x = np.linspace(0.0, width, nx)
    radius = np.full(nx, 0.5 * height)
    pressure = np.linspace(p_out + 1500.0, p_out, nx)
    history = []
    last_result = None
    e_cache = None
    growth_events = 0

    for step in range(n_steps):
        t = step * dt
        q_in = vessel_inlet_flow(t, q_mean, q_amp, heart_rate_hz)
        iter_pressure = pressure.copy()
        iter_radius = radius.copy()
        leak_area = np.zeros_like(sample_x)

        for _ in range(coupling_iters):
            result = solve_vessel_wall_step(
                nx,
                ny,
                width,
                height,
                thickness,
                E,
                nu,
                crack_points,
                sample_x,
                iter_pressure,
                E_elements=e_cache,
            )
            e_cache = result["E_elements"]
            iter_radius = extract_wall_radius(result["nodes"], result["u"], height, sample_x)
            cod_tip = max(result["summary"]["cod_tip"], 0.0)
            leak_area = crack_leak_area(sample_x, crack_points, cod_tip, thickness, leak_scale)
            new_pressure, flow, leak = solve_fluid_profile(
                sample_x, iter_radius, q_in, p_out, mu, rho, iter_pressure, leak_area, p_ext
            )
            iter_pressure = relax * new_pressure + (1.0 - relax) * iter_pressure
            last_result = result

        pressure = iter_pressure
        radius = iter_radius
        q_leak = float(np.sum(leak))
        crack_length = float(np.sum(np.linalg.norm(np.diff(crack_points, axis=0), axis=1)))
        history.append(
            {
                "step": step,
                "time": t,
                "q_in": q_in,
                "q_leak": q_leak,
                "p_in": float(pressure[0]),
                "p_out": float(pressure[-1]),
                "K_I": float(last_result["summary"]["K_I"]),
                "J": float(last_result["summary"]["J"]),
                "cod_tip": float(last_result["summary"]["cod_tip"]),
                "crack_length": crack_length,
            }
        )

        print(
            f"step={step:03d} t={t:.3f}s "
            f"Qin={q_in * 1.0e6:.3f}mL/s "
            f"Pin={pressure[0] / 133.322:.2f}mmHg "
            f"Pleak={q_leak * 1.0e6:.3f}mL/s "
            f"K_I={last_result['summary']['K_I']:.3e} "
            f"COD_tip={last_result['summary']['cod_tip']:.3e} "
            f"a={crack_length * 1.0e3:.2f}mm",
            flush=True,
        )

        if last_result["summary"]["K_I"] >= k_ic:
            crack_points, advanced = advance_crack(crack_points, crack_da, crack_max)
            if advanced:
                growth_events += 1
                print(
                    f"crack advance triggered at t={t:.3f}s: "
                    f"K_I={last_result['summary']['K_I']:.3e} >= K_IC={k_ic:.3e}",
                    flush=True,
                )
                if growth_events >= max_growth_events:
                    print("crack growth stopped at configured event limit", flush=True)
                    break
            else:
                print("crack growth stopped at geometric limit", flush=True)
                break

    if last_result is None:
        raise RuntimeError("FSI simulation did not produce any step.")

    figure_path = os.environ.get("VESSEL_FIGURE", "blood_vessel_fsi_xfem_rupture.png")
    history_path = os.environ.get("VESSEL_HISTORY_FIGURE", "blood_vessel_fsi_history.png")
    state_path = os.environ.get("VESSEL_STATE", "blood_vessel_fsi_xfem_rupture_state.npz")

    try:
        plot_results(
            last_result["nodes"],
            last_result["elements"],
            last_result["u"],
            last_result["von_mises"],
            last_result["cod"],
            last_result["crack_tip"],
            last_result["crack_y"],
            last_result["enrich"],
            figure_path,
        )
        plot_fsi_history(history, history_path)
    except ModuleNotFoundError as exc:
        print(f"plotting skipped: {exc}", flush=True)
    save_state(
        state_path,
        last_result["nodes"],
        last_result["elements"],
        last_result["u"],
        last_result["stresses"],
        last_result["von_mises"],
        last_result["cod"],
        last_result["enrich"],
        last_result["summary"],
        crack_points=last_result["crack_tip"],
    )

    np.savez_compressed(
        os.environ.get("VESSEL_HISTORY_STATE", "blood_vessel_fsi_history.npz"),
        time=np.asarray([item["time"] for item in history], dtype=float),
        q_in=np.asarray([item["q_in"] for item in history], dtype=float),
        q_leak=np.asarray([item["q_leak"] for item in history], dtype=float),
        p_in=np.asarray([item["p_in"] for item in history], dtype=float),
        p_out=np.asarray([item["p_out"] for item in history], dtype=float),
        k_i=np.asarray([item["K_I"] for item in history], dtype=float),
        j=np.asarray([item["J"] for item in history], dtype=float),
        cod_tip=np.asarray([item["cod_tip"] for item in history], dtype=float),
        crack_length=np.asarray([item["crack_length"] for item in history], dtype=float),
        pressure_profile=pressure,
        radius_profile=radius,
        x_profile=sample_x,
    )

    return {
        "result": last_result,
        "history": history,
        "pressure": pressure,
        "radius": radius,
        "x": sample_x,
    }


if __name__ == "__main__":
    run_blood_vessel_fsi_rupture()
