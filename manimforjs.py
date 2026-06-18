import itertools
import json
import os

from manim import (
    BLACK,
    BLUE,
    DOWN,
    GREEN,
    GREY,
    LEFT,
    ORANGE,
    RIGHT,
    UP,
    WHITE,
    Arrow,
    Create,
    DashedVMobject,
    FadeIn,
    Line,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    VGroup,
    Write,
)


def load_custom_data():
    raw = os.environ.get("ALGORITHM_VISUALIZATION_DATA", "[]")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid ALGORITHM_VISUALIZATION_DATA JSON: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError("ALGORITHM_VISUALIZATION_DATA must be a JSON array.")

    return data


class ArrayVisualization(Scene):
    def construct(self):
        values = load_custom_data()
        self.render_array(values, title="Array Visualization")

    def render_array(self, values, title="Array Visualization", highlights=None):
        highlights = highlights or {}
        title_text = Text(title, font_size=34).to_edge(UP)
        cells = VGroup()

        for index, value in enumerate(values):
            color = highlights.get(index, BLUE)
            box = Square(side_length=0.8, color=color)
            label = Text(str(value), font_size=28, color=WHITE).move_to(box.get_center())
            cell = VGroup(box, label)
            cells.add(cell)

        if len(cells) > 0:
            cells.arrange(buff=0.18).next_to(title_text, DOWN, buff=0.75)
            cells.scale_to_fit_width(min(12.5, max(1.0, cells.width)))
            self.play(Write(title_text), Write(cells))
        else:
            empty = Text("[]", font_size=34).next_to(title_text, DOWN, buff=0.75)
            self.play(Write(title_text), Write(empty))

        self.wait(0.5)


class QuickSortVisualization(ArrayVisualization):
    def construct(self):
        values = load_custom_data()
        if len(values) == 0:
            self.render_array(values, title="Quick Sort Visualization")
            return

        if not all(isinstance(value, (int, float)) for value in values):
            self.render_array(values, title="Quick Sort Input")
            return

        working = list(values)
        title_text = Text("Quick Sort Visualization", font_size=34).to_edge(UP)
        cells = self.create_cells(working)
        cells.next_to(title_text, DOWN, buff=0.75)
        self.play(Write(title_text), Write(cells))
        self.wait(0.2)

        for pivot_index, snapshot in self.quick_sort_snapshots(working):
            next_cells = self.create_cells(
                snapshot,
                {pivot_index: ORANGE, **{index: GREEN for index in range(len(snapshot)) if snapshot[index] == sorted(values)[index]}},
            )
            next_cells.next_to(title_text, DOWN, buff=0.75)
            self.play(cells.animate.become(next_cells), run_time=0.45)

        final_cells = self.create_cells(sorted(values), {index: GREEN for index in range(len(values))})
        final_cells.next_to(title_text, DOWN, buff=0.75)
        self.play(cells.animate.become(final_cells), run_time=0.45)
        self.wait(0.5)

    def create_cells(self, values, highlights=None):
        highlights = highlights or {}
        cells = VGroup()
        for index, value in enumerate(values):
            box = Square(side_length=0.8, color=highlights.get(index, BLUE))
            label = Text(str(value), font_size=28, color=WHITE).move_to(box.get_center())
            cells.add(VGroup(box, label))

        if len(cells) > 0:
            cells.arrange(buff=0.18)
            cells.scale_to_fit_width(min(12.5, max(1.0, cells.width)))
        return cells

    def quick_sort_snapshots(self, values):
        snapshots = []

        def partition(left, right):
            pivot = values[right]
            store = left
            for cursor in range(left, right):
                if values[cursor] <= pivot:
                    values[store], values[cursor] = values[cursor], values[store]
                    snapshots.append((right, list(values)))
                    store += 1
            values[store], values[right] = values[right], values[store]
            snapshots.append((store, list(values)))
            return store

        def sort(left, right):
            if left >= right:
                return
            pivot_index = partition(left, right)
            sort(left, pivot_index - 1)
            sort(pivot_index + 1, right)

        sort(0, len(values) - 1)
        return snapshots


class PermutationTreeVisualization(Scene):
    def construct(self):
        self.camera.background_color = WHITE
        values = self.pick_display_values(load_custom_data())
        if len(values) == 0:
            values = [1, 2, 3]

        choices_label = Text("choices =", font_size=28, color=BLACK, weight="BOLD")
        choices_label.move_to((-5.1, 3.05, 0))
        choices = self.create_state_cells(values, filled_count=len(values), scale=0.78)
        choices.next_to(choices_label, RIGHT, buff=0.25)

        state_label = Text("state =", font_size=28, color=BLACK, weight="BOLD")
        state_label.move_to((-0.85, 3.05, 0))
        state = self.create_state_cells([""] * len(values), filled_count=0, scale=0.78)
        state.next_to(state_label, RIGHT, buff=0.25)

        levels = [
            ("第一轮选择", self.build_level(values, 1)),
            ("第二轮选择", self.build_level(values, 2)),
            ("第三轮选择", self.build_level(values, 3)),
        ]
        y_positions = [1.55, 0.0, -1.55]
        x_positions = [
            [-3.65, 0.35, 4.35],
            [-3.75, -1.95, -0.15, 1.65, 3.45, 5.25],
            [-4.0, -2.15, -0.3, 1.55, 3.4, 5.25],
        ]

        labels = VGroup()
        rows = []
        for (label, states), y, xs in zip(levels, y_positions, x_positions):
            level_label = Text(label, font_size=22, color=BLACK, weight="BOLD")
            level_label.move_to((-5.85, y, 0))
            labels.add(level_label)

            row = VGroup()
            for state_values, x in zip(states, xs):
                filled = len([value for value in state_values if value != ""])
                row.add(self.create_state_cells(state_values, filled_count=filled).move_to((x, y, 0)))
            rows.append(row)

        arrows = VGroup()
        arrows.add(*self.create_fan_arrows(state, rows[0]))
        arrows.add(*self.create_parent_child_arrows(rows[0], rows[1], [0, 0, 1, 1, 2, 2]))
        arrows.add(*self.create_parent_child_arrows(rows[1], rows[2], list(range(6))))

        self.play(FadeIn(choices_label), FadeIn(choices), FadeIn(state_label), FadeIn(state))
        self.wait(0.25)
        self.play(Create(arrows[:3]), FadeIn(labels[0]), FadeIn(rows[0]), run_time=0.8)
        self.wait(0.25)
        self.play(Create(arrows[3:9]), FadeIn(labels[1]), FadeIn(rows[1]), run_time=0.9)
        self.wait(0.25)
        self.play(Create(arrows[9:]), FadeIn(labels[2]), FadeIn(rows[2]), run_time=0.9)
        self.wait(1)

    def pick_display_values(self, values):
        unique_values = []
        for value in values:
            if value not in unique_values:
                unique_values.append(value)
            if len(unique_values) == 3:
                break
        return unique_values

    def build_level(self, values, length):
        states = []
        for permutation in itertools.permutations(values, length):
            state = list(permutation) + [""] * (len(values) - length)
            states.append(state)
        return states[:6]

    def create_state_cells(self, values, filled_count, scale=0.68):
        colors = [BLUE, GREEN, "#6B7FDB"]
        cells = VGroup()
        for index, value in enumerate(values):
            if index < filled_count:
                cell = RoundedRectangle(
                    width=0.56,
                    height=0.56,
                    corner_radius=0.07,
                    stroke_width=0,
                    fill_color=colors[index % len(colors)],
                    fill_opacity=0.95,
                )
                label = Text(str(value), font_size=26, color=WHITE, weight="BOLD")
                label.move_to(cell.get_center())
                cells.add(VGroup(cell, label))
            else:
                cell = RoundedRectangle(
                    width=0.56,
                    height=0.56,
                    corner_radius=0.07,
                    color=GREY,
                    stroke_width=1.6,
                    fill_color=WHITE,
                    fill_opacity=0.25,
                )
                cells.add(DashedVMobject(cell, num_dashes=18))

        cells.arrange(RIGHT, buff=0.04)
        border = RoundedRectangle(
            width=cells.width + 0.13,
            height=cells.height + 0.13,
            corner_radius=0.09,
            color=GREY,
            stroke_width=1.5,
            fill_opacity=0,
        )
        border.move_to(cells.get_center())
        return VGroup(border, cells).scale(scale)

    def create_fan_arrows(self, parent, children):
        arrows = []
        start = parent.get_bottom()
        for child in children:
            arrows.append(
                Arrow(
                    start=start + DOWN * 0.05,
                    end=child.get_top() + UP * 0.05,
                    buff=0.04,
                    color=GREY,
                    stroke_width=2.4,
                    max_tip_length_to_length_ratio=0.035,
                )
            )
        return arrows

    def create_parent_child_arrows(self, parents, children, parent_indices):
        arrows = []
        for child, parent_index in zip(children, parent_indices):
            parent = parents[parent_index]
            arrows.append(
                Arrow(
                    start=parent.get_bottom() + DOWN * 0.05,
                    end=child.get_top() + UP * 0.05,
                    buff=0.04,
                    color=GREY,
                    stroke_width=2.2,
                    max_tip_length_to_length_ratio=0.055,
                )
            )
        return arrows
