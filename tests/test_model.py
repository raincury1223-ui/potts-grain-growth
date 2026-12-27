import math
import unittest
from unittest.mock import patch

import numpy as np

from potts.model import Potts, accept, delta_energy


def energy(grid):
    # 向右、向下各计一次，包括跨接缝的键。
    return sum(np.count_nonzero(grid != np.roll(grid, 1, axis=a)) for a in (0, 1))


class ModelTests(unittest.TestCase):
    def test_zero_temperature_never_increases_energy(self):
        for q in (2, 16):
            model = Potts(12, q, 0, 75)
            previous = energy(model.snapshot())
            for _ in range(40):
                model.sweep()
                current = energy(model.snapshot())
                self.assertLessEqual(current, previous)
                previous = current

    def test_reuse_boltzmann_factors(self):
        with patch("potts.model.math.exp", wraps=math.exp) as exp:
            model = Potts(12, 5, 0.7, 55)
            for _ in range(3):
                model.sweep()
            self.assertLessEqual(exp.call_count, 4)

    def test_delta(self):
        neighbors = (2, 2, 3, 4)
        self.assertEqual(delta_energy(2, 2, neighbors), 0)
        self.assertEqual(delta_energy(2, 3, neighbors), 1)
        self.assertEqual(delta_energy(4, 2, neighbors), -1)

    def test_nonpositive_always_accepted(self):
        for t in (0, 0.5, 10):
            for delta in range(-4, 1):
                self.assertTrue(accept(delta, t, math.nextafter(1, 0)))
        self.assertFalse(accept(1, 0, 0))

    def test_boltzmann_probability(self):
        # 固定随机序列，二项分布计数须落在期望的五个标准差内。
        rng = np.random.default_rng(121)
        n = 100_000
        for delta, t in [(1, 0.5), (2, 0.5), (3, 1.0), (4, 2.5)]:
            with self.subTest(delta=delta, temperature=t):
                p = math.exp(-delta / t)
                hits = sum(accept(delta, t, u) for u in rng.random(n).tolist())
                self.assertLessEqual(abs(hits - n * p), 5 * math.sqrt(n * p * (1 - p)))

    def test_sweep_matches_full_energy_reference(self):
        # 独立重放同一批随机数。每次试翻转重新计算全格点能量。
        for n, q, t in [(2, 3, 0.5), (5, 5, 1.2), (7, 16, 0.0)]:
            model = Potts(n, q, t, 55)
            rng = np.random.default_rng(55)
            g = rng.integers(q, size=(n, n), dtype=np.int64)
            size = n * n
            for _ in range(4):
                indices = rng.integers(size, size=size)
                proposals = rng.integers(q - 1, size=size)
                draws = rng.random(size)
                for index, k, u in zip(indices, proposals, draws):
                    e = energy(g)
                    old = g.flat[index]
                    g.flat[index] = [s for s in range(q) if s != old][k]
                    delta = energy(g) - e
                    if delta > 0 and (t == 0 or u >= math.exp(-delta / t)):
                        g.flat[index] = old
                model.sweep()
                np.testing.assert_array_equal(model.snapshot(), g)

    def test_invalid_parameters(self):
        for args in [(1, 3, 1, 42), (3, 1, 1, 42), (3, 2, -1, 42),
                     (3, 2, math.nan, 42), (3, 2, 1, -1)]:
            with self.assertRaises(ValueError):
                Potts(*args)
