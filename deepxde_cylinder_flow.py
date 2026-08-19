"""Steady 2D cylinder flow in a channel using DeepXDE.

Geometry:
    channel: [0, L] x [0, H]
    cylinder center: (cx, cy), radius r

Unknowns:
    u(x, y), v(x, y), p(x, y)

This is a forward PINN setup for incompressible steady Navier-Stokes.
"""

import os

os.environ.setdefault("DDE_BACKEND", "pytorch")
_MPL_DIR = os.path.join(os.getcwd(), ".mplconfig")
_CACHE_DIR = os.path.join(os.getcwd(), ".cache")
os.makedirs(_MPL_DIR, exist_ok=True)
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPL_DIR)
os.environ.setdefault("XDG_CACHE_HOME", _CACHE_DIR)

import numpy as np

try:
    import deepxde as dde
except ModuleNotFoundError as exc:
    raise SystemExit(
        "DeepXDE is not installed. Install deepxde and a backend first, "
        "for example: pip install deepxde torch"
    ) from exc


RHO = float(os.environ.get("CYLINDER_RHO", "1.0"))
NU = float(os.environ.get("CYLINDER_NU", "0.001"))
UMEAN = float(os.environ.get("CYLINDER_UMEAN", "1.0"))

LENGTH = float(os.environ.get("CYLINDER_LENGTH", "2.2"))
HEIGHT = float(os.environ.get("CYLINDER_HEIGHT", "0.41"))
CX = float(os.environ.get("CYLINDER_CENTER_X", "0.2"))
CY = float(os.environ.get("CYLINDER_CENTER_Y", "0.2"))
RADIUS = float(os.environ.get("CYLINDER_RADIUS", "0.05"))

NUM_DOMAIN = int(os.environ.get("CYLINDER_NUM_DOMAIN", "30000"))
NUM_BOUNDARY = int(os.environ.get("CYLINDER_NUM_BOUNDARY", "4000"))
NUM_TEST = int(os.environ.get("CYLINDER_NUM_TEST", "8000"))

HIDDEN_LAYERS = int(os.environ.get("CYLINDER_HIDDEN_LAYERS", "6"))
HIDDEN_WIDTH = int(os.environ.get("CYLINDER_HIDDEN_WIDTH", "80"))
ADAM_ITERS = int(os.environ.get("CYLINDER_ADAM_ITERS", "15000"))
ADAM_LR = float(os.environ.get("CYLINDER_ADAM_LR", "1e-3"))
USE_LBFGS = os.environ.get("CYLINDER_USE_LBFGS", "1").lower() in {"1", "true", "yes", "on"}

GRID_NX = int(os.environ.get("CYLINDER_GRID_NX", "241"))
GRID_NY = int(os.environ.get("CYLINDER_GRID_NY", "81"))


def inlet_u(x):
    y = x[:, 1:2]
    return 4.0 * UMEAN * y * (HEIGHT - y) / HEIGHT**2


def inlet_v(x):
    return np.zeros((len(x), 1))


def pde(x, y):
    u = y[:, 0:1]
    v = y[:, 1:2]
    p = y[:, 2:3]

    u_x = dde.grad.jacobian(y, x, i=0, j=0)
    u_y = dde.grad.jacobian(y, x, i=0, j=1)
    v_x = dde.grad.jacobian(y, x, i=1, j=0)
    v_y = dde.grad.jacobian(y, x, i=1, j=1)
    p_x = dde.grad.jacobian(y, x, i=2, j=0)
    p_y = dde.grad.jacobian(y, x, i=2, j=1)

    u_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)
    u_yy = dde.grad.hessian(y, x, component=0, i=1, j=1)
    v_xx = dde.grad.hessian(y, x, component=1, i=0, j=0)
    v_yy = dde.grad.hessian(y, x, component=1, i=1, j=1)

    momentum_x = u * u_x + v * u_y + p_x / RHO - NU * (u_xx + u_yy)
    momentum_y = u * v_x + v * v_y + p_y / RHO - NU * (v_xx + v_yy)
    continuity = u_x + v_y
    return [momentum_x, momentum_y, continuity]


channel = dde.geometry.Rectangle([0.0, 0.0], [LENGTH, HEIGHT])
cylinder = dde.geometry.Disk([CX, CY], RADIUS)
geom = dde.geometry.CSGDifference(channel, cylinder)


def on_inlet(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 0.0)


def on_outlet(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], LENGTH)


def on_wall(x, on_boundary):
    return on_boundary and (dde.utils.isclose(x[1], 0.0) or dde.utils.isclose(x[1], HEIGHT))


def on_cylinder(x, on_boundary):
    if not on_boundary:
        return False
    dx = x[0] - CX
    dy = x[1] - CY
    return dde.utils.isclose(dx * dx + dy * dy, RADIUS**2)


bcs = [
    dde.icbc.DirichletBC(geom, inlet_u, on_inlet, component=0),
    dde.icbc.DirichletBC(geom, inlet_v, on_inlet, component=1),
    dde.icbc.DirichletBC(geom, lambda x: 0.0, on_wall, component=0),
    dde.icbc.DirichletBC(geom, lambda x: 0.0, on_wall, component=1),
    dde.icbc.DirichletBC(geom, lambda x: 0.0, on_cylinder, component=0),
    dde.icbc.DirichletBC(geom, lambda x: 0.0, on_cylinder, component=1),
    dde.icbc.DirichletBC(geom, lambda x: 0.0, on_outlet, component=2),
]

data = dde.data.PDE(
    geom,
    pde,
    bcs,
    num_domain=NUM_DOMAIN,
    num_boundary=NUM_BOUNDARY,
    num_test=NUM_TEST,
)

net = dde.nn.FNN([2] + [HIDDEN_WIDTH] * HIDDEN_LAYERS + [3], "tanh", "Glorot normal")
model = dde.Model(data, net)


def make_prediction_grid():
    xs = np.linspace(0.0, LENGTH, GRID_NX)
    ys = np.linspace(0.0, HEIGHT, GRID_NY)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    rr = (pts[:, 0] - CX) ** 2 + (pts[:, 1] - CY) ** 2
    mask = rr >= RADIUS**2
    return xx, yy, pts, mask


def save_results(model_obj, out_prefix="deepxde_cylinder_flow"):
    xx, yy, pts, mask = make_prediction_grid()
    pred = np.full((len(pts), 3), np.nan, dtype=float)
    pred[mask] = model_obj.predict(pts[mask])

    residual_pred = np.full((len(pts), 3), np.nan, dtype=float)
    residual_raw = model_obj.predict(pts[mask], operator=pde)
    residual_pred[mask] = np.hstack([np.asarray(comp).reshape(-1, 1) for comp in residual_raw])

    velmag = np.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2)
    np.savez_compressed(
        f"{out_prefix}.npz",
        x=xx,
        y=yy,
        u=pred[:, 0].reshape(xx.shape),
        v=pred[:, 1].reshape(xx.shape),
        p=pred[:, 2].reshape(xx.shape),
        velocity_magnitude=velmag.reshape(xx.shape),
        res_mx=residual_pred[:, 0].reshape(xx.shape),
        res_my=residual_pred[:, 1].reshape(xx.shape),
        res_c=residual_pred[:, 2].reshape(xx.shape),
        rho=RHO,
        nu=NU,
        umean=UMEAN,
        length=LENGTH,
        height=HEIGHT,
        center_x=CX,
        center_y=CY,
        radius=RADIUS,
    )
    print(f"Saved prediction grid to {out_prefix}.npz")


def main():
    reynolds = UMEAN * 2.0 * RADIUS / NU
    print(
        f"Cylinder flow setup: L={LENGTH}, H={HEIGHT}, center=({CX}, {CY}), "
        f"R={RADIUS}, Umean={UMEAN}, nu={NU}, Re={reynolds:.3f}"
    )

    model.compile("adam", lr=ADAM_LR)
    losshistory, train_state = model.train(iterations=ADAM_ITERS)

    if USE_LBFGS:
        model.compile("L-BFGS")
        losshistory, train_state = model.train()

    save_results(model)
    try:
        dde.saveplot(losshistory, train_state, issave=True, isplot=False)
    except ModuleNotFoundError as exc:
        print(f"Skipping DeepXDE saveplot: {exc}")


if __name__ == "__main__":
    main()
