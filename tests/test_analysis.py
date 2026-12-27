import unittest

import numpy as np

from potts.analysis import Statistics, grain_areas, measure


class GrainTests(unittest.TestCase):
    def test_both_seams_and_isolated_center(self):
        g = np.zeros((5, 5), dtype=int)
        g[::4, ::4] = 1
        g[2, 2] = 1
        self.assertEqual(sorted(grain_areas(g)), [1, 4, 20])
        # 四个角在环面上围出 8 条异向键，孤立中心再贡献 4 条。
        self.assertEqual(measure(g, 12), Statistics(12, 3, 25 / 3, 20, 12))

    def test_reject_malformed_grids(self):
        for shape in [(0, 0), (2, 3), (5,), (2, 2, 2)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                grain_areas(np.zeros(shape, dtype=int))

    def test_periodic_energy_extremes(self):
        for n in (2, 4, 6):
            grid = np.indices((n, n)).sum(axis=0) % 2
            self.assertEqual(measure(grid, 0).energy, 2 * n * n)
            self.assertEqual(measure(grid * 0, 0).energy, 0)

    def test_diagonals_do_not_connect(self):
        grid = np.indices((6, 6)).sum(axis=0) % 2
        self.assertEqual(grain_areas(grid), [1] * 36)

    def test_single_crystal(self):
        self.assertEqual(grain_areas(np.zeros((100, 100), dtype=int)), [10000])
