import numpy as np
from manim import *


class SimoBeamScene(ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=70 * DEGREES, theta=30 * DEGREES)

        # 1. 定义空间轴线参数方程 (以一条受扭转和弯曲的螺旋线模拟当前构型)
        def current_line(s):
            # s 范围 0 到 1
            return np.array([3 * s, 0.5 * np.sin(5 * s), 0.5 * np.cos(5 * s)])

        # 2. 生成变形后的中心轴线
        beam_axis = ParametricFunction(current_line, t_range=[0, 1], color=BLUE_D)

        # 3. 创建刚性标架群 (Director Field)
        triads = VGroup()
        sample_points = np.linspace(0, 1, 10)

        for s in sample_points:
            pos = current_line(s)

            # 计算近似切方向 (用于计算局部旋转)
            tangent = (current_line(s + 0.01) - current_line(s)) / 0.01
            tangent /= np.linalg.norm(tangent)

            # 构造模拟的旋转矩阵 Lambda (包含弯曲与大扭转)
            # 这里简化为让 d3 靠近切向，d1 和 d2 随 s 剧烈自旋
            theta = 10 * s  # 扭转角
            d1 = np.array([0, np.cos(theta), -np.sin(theta)])
            d2 = np.array([0, np.sin(theta), np.cos(theta)])
            d3 = tangent  # 允许存在剪切夹角

            # 在 Manim 中绘制 3D 标架
            triad = VGroup(
                Arrow3D(start=pos, end=pos + 0.4 * d1, color=RED),  # d1 轴
                Arrow3D(start=pos, end=pos + 0.4 * d2, color=GREEN),  # d2 轴
                Arrow3D(start=pos, end=pos + 0.4 * d3, color=BLUE)  # d3 轴
            )
            triads.add(triad)

        # 4. 渲染动画流程
        self.play(Create(beam_axis))
        self.play(FadeIn(triads, lag_ratio=0.1))
        self.wait()