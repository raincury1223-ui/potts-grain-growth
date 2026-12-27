import unittest

import numpy as np

from potts.model import Potts
from potts.simulation import simulate


class ReproducibilityTests(unittest.TestCase):
    def test_same_seed_and_sampling_independence(self):
        def run(interval):
            return list(simulate(Potts(32, 16, 0.5, 42), 23, interval))

        first = run(10)
        self.assertEqual([s.mcs for _, s in first], [0, 10, 20, 23])
        for (a, sa), (b, sb) in zip(first, run(10), strict=True):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(sa, sb)
        np.testing.assert_array_equal(first[-1][0], run(7)[-1][0])

    def test_zero_steps(self):
        frames = list(simulate(Potts(4, 4, 1, 42), 0, 10))
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0][1].mcs, 0)
