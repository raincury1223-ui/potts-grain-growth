"""采样时刻与模拟分离，输出频率不改变随机数序列。"""

from collections.abc import Iterator

import numpy as np

from .analysis import Statistics, measure
from .model import Potts


def simulate(model: Potts, steps: int, frame_interval: int) -> Iterator[tuple[np.ndarray, Statistics]]:
    if steps < 0 or frame_interval < 1:
        raise ValueError("steps 须非负，frame-interval 须为正")
    for mcs in range(steps + 1):
        if mcs:
            model.sweep()
        if mcs % frame_interval == 0 or mcs == steps:
            grid = model.snapshot()
            yield grid, measure(grid, mcs)
