"""统计周期点阵上各个四连通晶粒的面积。"""

from dataclasses import dataclass

import numpy as np

from .model import periodic_neighbors


@dataclass(frozen=True)
class Statistics:
    mcs: int
    grain_count: int
    mean_area: float
    max_area: int
    energy: int


def grain_areas(grid: np.ndarray) -> list[int]:
    """每个格点只入栈一次，同取向的不同连通分量分别计数。"""
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1] or not grid.size:
        raise ValueError("晶粒统计需要非空的二维方阵")
    neighbors = periodic_neighbors(len(grid))
    sites = grid.ravel().tolist()
    seen = bytearray(len(sites))
    areas = []
    for start, orientation in enumerate(sites):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = 1
        area = 0
        while stack:
            i = stack.pop()
            area += 1
            for j in neighbors[i]:
                if not seen[j] and sites[j] == orientation:
                    seen[j] = 1
                    stack.append(j)
        areas.append(area)
    return areas


def measure(grid: np.ndarray, mcs: int) -> Statistics:
    areas = grain_areas(grid)
    # 每个格点只数向右、向下的键。np.roll 同时处理两条周期接缝。
    energy = sum(np.count_nonzero(grid != np.roll(grid, -1, axis=a)) for a in (0, 1))
    return Statistics(mcs, len(areas), grid.size / len(areas), max(areas), energy)
