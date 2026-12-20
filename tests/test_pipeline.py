"""Check the example data and planar projection without a GPU or network."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check import surface_slip
from media import H, W, masks, matrix, read_map, tracks, unit, warp
from motion import smooth_motion
from pin import corners
from projection import positions
from register import solve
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


class Motion(unittest.TestCase):
    def test_accelerating_move_has_no_lag(self):
        t = np.arange(120, dtype=float)
        path = np.column_stack([30 + 1.5 * t, 100 - 0.003 * t**2])
        np.testing.assert_allclose(smooth_motion(path), path, atol=1e-7, rtol=0)

    def test_subpixel_jitter(self):
        t = np.arange(120)
        path = 10 + t * 0.4
        result = smooth_motion(path + 0.4 * (-1.0) ** t)
        self.assertLess(np.max(np.abs(result - path)), 0.1)

    def test_shared_motion_rejects_a_moving_highlight(self):
        x, y = np.meshgrid(np.arange(10, 100, 10), np.arange(10, 100, 10))
        points = np.column_stack([x.ravel(), y.ravel()])
        motion = np.array([0.8, -0.3])
        pairs = []
        for n in range(4):
            end = points + (n + 1) * motion
            end[0] += [-5, 7]
            pairs.append((n, n + 1, points + n * motion, end))
        correction = solve(pairs, (100, 100), 5)
        expected = (np.arange(5) - 2)[:, None] * motion
        np.testing.assert_allclose(correction[:, 0] * 100, expected, atol=0.01)

    def test_surface_attachment(self):
        # A smooth trajectory can still drift relative to the actual plate.
        for i in (1, 3, 4, 5):
            with self.subTest(shot=i):
                slip = surface_slip(i)
                self.assertGreater(slip["matches"], 50)
                self.assertLess(slip["median_after_px"], 0.6)
                self.assertLess(slip["median_after_px"], slip["median_before_px"])

    def test_projected_motion(self):
        # Check the final projection across the label, including spin and bend.
        x, y = np.meshgrid([0.25, 0.5, 0.75], [0.2, 0.5, 0.85])
        for i in range(1, 6):
            with self.subTest(shot=i):
                spin = read_map(i, "spin") if i in (1, 4) else np.zeros(120)
                points = np.array(
                    [positions(i, q, spin[n], x, y, n) for n, q in enumerate(tracks(i))]
                )
                travel = np.linalg.norm(points[-1] - points[0], axis=-1)
                self.assertGreater(travel.min(), 10)
                # The tube changes direction faster than the other products.
                jerk = np.linalg.norm(np.diff(points, n=3, axis=0), axis=-1)
                self.assertLess(jerk.max(), 0.15 if i == 4 else 0.01)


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
