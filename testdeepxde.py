import deepxde as dde
import numpy as np

# 1. 几何与边界
geom = dde.geometry.Interval(0, 1)
bc = dde.icbc.DirichletBC(geom, lambda x: 0, lambda _, on_boundary: on_boundary)

# 2. 定义弱形式残差（核心！与传统 FEM 能量泛函推导相同）
def weak_res(x, y, v, dv_dx):
    """
    x: 坐标
    y: 网络输出 u
    v: 测试函数 (DeepXDE 自动生成)
    dv_dx: 测试函数梯度
    示例：-u'' = f  → 弱形式 ∫(u'·v')dx = ∫(f·v)dx
    """
    du_dx = dde.grad.jacobian(y, x)
    f = 1.0  # 右端项
    return du_dx * dv_dx - f * v  # 返回被积函数，DeepXDE 自动数值积分

# 3. 构建弱形式数据集
data = dde.data.WeakPDE(
    geom,
    weak_res,
    bc,
    num_domain=500,      # 积分采样点
    num_boundary=50,
    num_test=100
)

# 4. 网络与训练（与强形式完全一致）
net = dde.maps.FNN([1] + [32]*4 + [1], "tanh", "Glorot uniform")
model = dde.Model(data, net)
model.compile("adam", lr=1e-3)
model.train(epochs=10000)