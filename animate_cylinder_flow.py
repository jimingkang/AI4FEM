import os

import numpy as np


def prepare_matplotlib_env():
    mpl_dir = os.path.join(os.getcwd(), ".mplconfig")
    cache_dir = os.path.join(os.getcwd(), ".cache")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", cache_dir)
    os.environ.setdefault("MPLBACKEND", "Agg")


prepare_matplotlib_env()

import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle


def load_field(path):
    data = np.load(path)
    return {
        "x": data["x"],
        "y": data["y"],
        "u": data["u"],
        "v": data["v"],
        "velmag": data["velocity_magnitude"],
        "cx": float(data["center_x"]),
        "cy": float(data["center_y"]),
        "radius": float(data["radius"]),
        "length": float(data["length"]),
        "height": float(data["height"]),
    }


def bilinear_interpolate(xq, yq, xs, ys, field):
    nx = len(xs)
    ny = len(ys)

    xq = np.asarray(xq)
    yq = np.asarray(yq)

    ix = np.clip(np.searchsorted(xs, xq) - 1, 0, nx - 2)
    iy = np.clip(np.searchsorted(ys, yq) - 1, 0, ny - 2)

    x0 = xs[ix]
    x1 = xs[ix + 1]
    y0 = ys[iy]
    y1 = ys[iy + 1]

    tx = np.divide(xq - x0, x1 - x0, out=np.zeros_like(xq), where=(x1 - x0) != 0.0)
    ty = np.divide(yq - y0, y1 - y0, out=np.zeros_like(yq), where=(y1 - y0) != 0.0)

    f00 = field[iy, ix]
    f10 = field[iy, ix + 1]
    f01 = field[iy + 1, ix]
    f11 = field[iy + 1, ix + 1]

    valid = np.isfinite(f00) & np.isfinite(f10) & np.isfinite(f01) & np.isfinite(f11)
    out = np.zeros_like(xq, dtype=float)
    out[valid] = (
        (1.0 - tx[valid]) * (1.0 - ty[valid]) * f00[valid]
        + tx[valid] * (1.0 - ty[valid]) * f10[valid]
        + (1.0 - tx[valid]) * ty[valid] * f01[valid]
        + tx[valid] * ty[valid] * f11[valid]
    )
    return out, valid


def respawn_particles(xp, yp, length, height, rng, respawn_mask):
    count = int(np.sum(respawn_mask))
    if count == 0:
        return
    xp[respawn_mask] = rng.uniform(0.0, 0.04 * length, size=count)
    yp[respawn_mask] = rng.uniform(0.02 * height, 0.98 * height, size=count)


def animate_flow(npz_path, gif_path):
    field = load_field(npz_path)
    x = field["x"]
    y = field["y"]
    u = field["u"]
    v = field["v"]
    velmag = field["velmag"]
    cx = field["cx"]
    cy = field["cy"]
    radius = field["radius"]
    length = field["length"]
    height = field["height"]

    xs = x[0, :]
    ys = y[:, 0]
    finite_speed = velmag[np.isfinite(velmag)]
    vmax = float(np.nanpercentile(finite_speed, 98.0))

    frames = int(os.environ.get("CYLINDER_ANIM_FRAMES", "120"))
    fps = int(os.environ.get("CYLINDER_ANIM_FPS", "20"))
    n_particles = int(os.environ.get("CYLINDER_ANIM_PARTICLES", "180"))
    dt = float(os.environ.get("CYLINDER_ANIM_DT", "0.015"))
    trail = int(os.environ.get("CYLINDER_ANIM_TRAIL", "12"))
    seed = int(os.environ.get("CYLINDER_ANIM_SEED", "1234"))
    quiver_stride = int(os.environ.get("CYLINDER_ANIM_QUIVER_STRIDE", "8"))

    rng = np.random.default_rng(seed)
    xp = rng.uniform(0.0, 0.04 * length, size=n_particles)
    yp = rng.uniform(0.02 * height, 0.98 * height, size=n_particles)
    history_x = [xp.copy()]
    history_y = [yp.copy()]

    fig, ax = plt.subplots(figsize=(12, 3.2))
    pcm = ax.pcolormesh(x, y, velmag, shading="auto", cmap="viridis", vmin=0.0, vmax=vmax)
    plt.colorbar(pcm, ax=ax, pad=0.02, label="velocity magnitude")

    qx = x[::quiver_stride, ::quiver_stride]
    qy = y[::quiver_stride, ::quiver_stride]
    qu = u[::quiver_stride, ::quiver_stride]
    qv = v[::quiver_stride, ::quiver_stride]
    valid_q = np.isfinite(qu) & np.isfinite(qv)
    ax.quiver(
        qx[valid_q],
        qy[valid_q],
        qu[valid_q],
        qv[valid_q],
        color="white",
        alpha=0.45,
        scale=18.0,
        width=0.002,
    )

    cylinder = Circle((cx, cy), radius, facecolor="white", edgecolor="black", lw=1.2, zorder=5)
    ax.add_patch(cylinder)

    trail_lines = []
    for _ in range(trail):
        line, = ax.plot([], [], color="white", lw=0.8, alpha=0.14, zorder=6)
        trail_lines.append(line)
    particles = ax.scatter(xp, yp, s=12, c="crimson", edgecolors="none", zorder=7)
    title = ax.set_title("Cylinder flow particle advection")

    ax.set_xlim(0.0, length)
    ax.set_ylim(0.0, height)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    def step_particles():
        nonlocal xp, yp
        up, valid_u = bilinear_interpolate(xp, yp, xs, ys, u)
        vp, valid_v = bilinear_interpolate(xp, yp, xs, ys, v)
        valid = valid_u & valid_v

        xp[valid] += dt * up[valid]
        yp[valid] += dt * vp[valid]

        dist2 = (xp - cx) ** 2 + (yp - cy) ** 2
        respawn_mask = (
            (~valid)
            | (xp < 0.0)
            | (xp > length)
            | (yp < 0.0)
            | (yp > height)
            | (dist2 <= radius**2)
        )
        respawn_particles(xp, yp, length, height, rng, respawn_mask)

        history_x.append(xp.copy())
        history_y.append(yp.copy())
        while len(history_x) > trail + 1:
            history_x.pop(0)
            history_y.pop(0)

    def init():
        particles.set_offsets(np.column_stack([xp, yp]))
        for line in trail_lines:
            line.set_data([], [])
        title.set_text("Cylinder flow particle advection")
        return [particles, title, *trail_lines]

    def update(frame):
        step_particles()
        particles.set_offsets(np.column_stack([xp, yp]))

        hist_len = len(history_x)
        for i, line in enumerate(trail_lines):
            if i + 1 < hist_len:
                line.set_data(
                    [history_x[-(i + 2)], history_x[-(i + 1)]],
                    [history_y[-(i + 2)], history_y[-(i + 1)]],
                )
            else:
                line.set_data([], [])

        title.set_text(f"Cylinder flow particle advection | frame {frame + 1}/{frames}")
        return [particles, title, *trail_lines]

    ani = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=frames,
        interval=1000.0 / fps,
        blit=True,
    )
    writer = animation.PillowWriter(fps=fps)
    ani.save(gif_path, writer=writer)
    plt.close(fig)
    print(f"Saved animation to {gif_path}")


if __name__ == "__main__":
    animate_flow(
        os.environ.get("CYLINDER_FIELD_FILE", "deepxde_cylinder_flow.npz"),
        os.environ.get("CYLINDER_ANIM_FILE", "deepxde_cylinder_flow.gif"),
    )
