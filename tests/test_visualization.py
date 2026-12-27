import unittest

import numpy as np

from potts import visualization


class ColorTests(unittest.TestCase):
    def test_sparse_orientations_have_stable_colors(self):
        # 只出现三个取向时，内存开销应由格点数决定。
        q = 10**9
        grid = np.array([[13, 13], [q - 1, 0]])
        rgb = visualization.orientation_rgb(grid, q)
        self.assertEqual(rgb.shape, (2, 2, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb[0, 0], rgb[0, 1])
        np.testing.assert_array_equal(rgb[::-1], visualization.orientation_rgb(grid[::-1], q))
