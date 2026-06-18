from manim import *
import numpy as np


# 导入上面的求解器
# from Solver import GeometricallyExactBeamSolver

class RenderSimoSimulation(ThreeDScene):
    def construct(self):
        # 1. 运行非线性有限元求解器
        L = 4.0
        num_elements = 8
        EA, EI, GJ = 1e4, 5e2, 4e2
        solver = GeometricallyExactBeamSolver(L, num_elements, EA, EI, GJ)

        # 施加极大的末端载荷：产生大范围上翘弯曲+复合大扭转 (体现非线性几何精确的优势)
        F_ext = np.array([0.0, 50.0, 80.0, 120.0, 0.0, 0.0])
        iteration_history = solver.solve_static(F_ext)

        # 2. 初始化 3D 摄像机与环境
        self.set_camera_orientation(phi=65 * DEGREES, theta=-40 * DEGREES)
        axes = ThreeDAxes(x_range=[0, 6], y_range=[-3, 3], z_range=[-3, 3])
        self.add(axes)

        # 3. 创建用于动画展示的空间几何梁线段与标架组
        def make_beam_mobject(nodes_x, nodes_theta):
            beam_group = VGroup()
            # 连线
            for i in range(len(nodes_x) - 1):
                beam_group.add(Line3D(start=nodes_x[i], end=nodes_x[i + 1], color=BLUE_D, thickness=0.03))
            # 节点三色标架 (Simo Director Field)
            for i in range(0, len(nodes_x), 2):  # 每隔两个节点显示一个
                pos = nodes_x[i]
                # 计算旋转矩阵的当前朝向
                rot_matrix = R.from_rotvec(nodes_theta[i]).as_matrix()
                triad = VGroup(
                    Arrow3D(start=pos, end=pos + rot_matrix[:, 0] * 0.4, color=RED, thickness=0.02),
                    Arrow3D(start=pos, end=pos + rot_matrix[:, 1] * 0.4, color=GREEN, thickness=0.02),
                    Arrow3D(start=pos, end=pos + rot_matrix[:, 2] * 0.4, color=BLUE, thickness=0.02)
                )
                beam_group.add(triad)
            return beam_group

        # 4. 渲染初始未变形状态
        init_x, init_theta, init_res = iteration_history[0]
        current_beam_mobj = make_beam_mobject(init_x, init_theta)

        # 在屏幕上添加非线性残差实时变化的 2D UI 文本
        residual_text = Tex("Newton-Raphson 迭代步: 0, 残差 $R$: ").to_edge(UP)
        res_val = DecimalNumber(init_res, num_decimal_places=4, color=ORANGE).next_to(residual_text, RIGHT)
        self.add_fixed_in_frame_mobjects(residual_text, res_val)
        residual_text.to_corner(UL).scale(0.7)
        res_val.next_to(residual_text, RIGHT).scale(0.7)

        self.play(Create(current_beam_mobj))
        self.wait(1)

        # 5. 动画核心：遍历有限元求解器每一次迭代的数据，平滑插值演变
        for k in range(1, len(iteration_history)):
            next_x, next_theta, next_res = iteration_history[k]
            next_beam_mobj = make_beam_mobject(next_x, next_theta)

            # 同步更新残差数值与梁几何姿态
            self.play(
                Transform(current_beam_mobj, next_beam_mobj),
                res_val.animate.set_value(next_res),
                run_time=1.2,
                rate_func=linear
            )

            # 更新文本指示迭代步
            new_text = Tex(f"Newton-Raphson 迭代步: {k}, 残差 $R$: ").to_corner(UL).scale(0.7)
            self.add_fixed_in_frame_mobjects(new_text)
            residual_text.match_style(new_text)
            Transform(residual_text, new_text).update(1)
            res_val.next_to(residual_text, RIGHT).scale(0.7)

            self.wait(0.3)

        # 6. 收敛大功告成高亮提示
        success_label = Tex("求解器完全收敛！符合非线性空间力学平衡。").to_edge(DOWN).set_color(GREEN)
        self.add_fixed_in_frame_mobjects(success_label)
        self.play(Write(success_label))
        self.wait(2)
