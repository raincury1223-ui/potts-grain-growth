"""四最近邻 Potts 模型，J = k_B = 1。"""

import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def periodic_neighbors(n: int) -> tuple[tuple[int, int, int, int], ...]:
    """按行展平格点，预先算好上下左右四个邻居的下标。"""
    return tuple(
        (((r - 1) % n) * n + c, ((r + 1) % n) * n + c,
         r * n + (c - 1) % n, r * n + (c + 1) % n)
        for r in range(n) for c in range(n)
    )


def delta_energy(old: int, new: int, neighbors: tuple[int, ...]) -> int:
    """只有与中心格点相连的四条键可能改变能量。"""
    return neighbors.count(old) - neighbors.count(new)


@lru_cache(maxsize=16)
def _probabilities(temperature: float) -> tuple[float, ...]:
    """四最近邻只有 1 到 4 四种升能幅度，0 号元素对应等能。"""
    return (1.0,) + tuple(
        math.exp(-delta / temperature) if temperature else 0.0
        for delta in range(1, 5)
    )


def accept(delta: int, temperature: float, draw: float) -> bool:
    """四最近邻 Metropolis 判定，draw 在 [0, 1) 上均匀分布。"""
    return delta <= 0 or draw < _probabilities(temperature)[delta]


class Potts:
    def __init__(self, n: int, q: int, temperature: float, seed: int):
        if n < 2 or q < 2:
            raise ValueError("N 和 q 均须至少为 2")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("T 须为非负有限数")
        if seed < 0:
            raise ValueError("seed 须非负")
        self.n = n
        self.q = q
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self._sites = self.rng.integers(q, size=n * n, dtype=np.int64).tolist()
        self.neighbors = periodic_neighbors(n)

    def snapshot(self) -> np.ndarray:
        return np.array(self._sites, dtype=np.int64).reshape(self.n, self.n)

    def sweep(self) -> None:
        """1 MCS，随机有放回抽点，每次立即写回。"""
        size = self.n ** 2
        # 只批量抽样。后续尝试必须看到之前已经接受的更新。
        indices = self.rng.integers(size, size=size).tolist()
        proposals = self.rng.integers(self.q - 1, size=size).tolist()
        draws = self.rng.random(size).tolist()
        sites = self._sites
        for i, new, draw in zip(indices, proposals, draws):
            old = sites[i]
            # 跳过原取向，正反提议的概率同为 1/(q-1)。
            if new >= old:
                new += 1
            a, b, c, d = self.neighbors[i]
            delta = delta_energy(old, new, (sites[a], sites[b], sites[c], sites[d]))
            if accept(delta, self.temperature, draw):
                sites[i] = new
