"""Check the example data and planar projection without a GPU or network."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from media import H, W, masks, matrix, read_map, tracks, unit, warp
from pin import corners
from render import matte


class PlanarTrack(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[10, 10], [200, 0], [220, 117], [10, 110]], float)

    def test_interpolation_and_hold(self):
        result = corners({"3": self.q + 10, "1": self.q}, 5)
        np.testing.assert_allclose(
            result, [self.q, self.q, self.q + 5, self.q + 10, self.q + 10]
        )

    def test_bad_tracks(self):
        for invalid in (
            [],
            {},
            [self.q[::-1]],
            [self.q[[0, 1, 3, 2]]],
            [self.q * np.nan],
            {"1": self.q},
        ):
            with self.assertRaises(ValueError):
                corners(invalid, 1)

    def test_dense_track(self):
        np.testing.assert_array_equal(corners([self.q.tolist()], 1), [self.q])


class Products(unittest.TestCase):
    def test_projection(self):
        for i in range(1, 6):
            for q in corners(tracks(i), 120):
                u = (q + 0.5) / [W, H]
                np.testing.assert_allclose(warp(u, matrix(u, unit)), unit, atol=2e-5)

    def test_curved_surfaces(self):
        for i in (1, 4):
            for field, shape in (
                ("spin", (120,)),
                ("shear", (120,)),
                ("profile", (120, 6)),
            ):
                values = np.asarray(read_map(i, field))
                self.assertEqual(values.shape, shape)
                self.assertTrue(np.isfinite(values).all())

    def test_silhouettes(self):
        for i in range(1, 6):
            for q, mask in zip(tracks(i), masks(i), strict=True):
                self.assertEqual(mask.shape, (H, W))
                x, y = np.rint(q.mean(axis=0)).astype(int)
                self.assertGreater(np.count_nonzero(mask), 0.1 * W * H)
                # Specular highlights can punch small holes in the raw masks.
                self.assertEqual(matte(mask)[y, x], 255)
                self.assertEqual(mask[0, 0], 0)
