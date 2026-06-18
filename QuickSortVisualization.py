# my_algorithm_scene.py
import sys
import json
from manim import *


class QuickSortVisualization(Scene):
    def construct(self):
        # 从命令行参数中接收 Node.js 传来的数据
        # 参数格式：--custom_data='{"data":[3,1,4,2]}'
        custom_data = None
        for arg in sys.argv:
            if arg.startswith('--custom_data'):
                # 解析 JSON 字符串
                custom_data = json.loads(arg.split('=')[1].strip("'"))

        if custom_data and 'data' in custom_data:
            array_data = custom_data['data']
            # 你的动画生成逻辑...
            self.show_array(array_data)

    def show_array(self, arr):
        # 创建动画的逻辑
        # ...
        pass