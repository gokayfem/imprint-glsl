"""Synthetic calibration checks. No footage or OpenGL context required."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from repair import gold_rules, band_color, fit_rail, measure, preserve_contact, track


class LabelFit(unittest.TestCase):
    def test_rail_ignores_glints(self):
        sag = np.linspace(0, 0.5, 100)
        y = 540 - 32 * sag
        y[::11] += 9
        np.testing.assert_allclose(fit_rail(sag, y), [540, -32], atol=1e-6)

    def test_empty_frame(self):
        with self.assertRaises(ValueError):
            measure(np.zeros((400, 300, 3), dtype="uint8"))

    def test_profile(self):
        y, x = np.mgrid[:600, :500]
        u = (x - 250) / 200
        sag = 1 - np.sqrt(np.maximum(0, 1 - u * u))
        label = (abs(u) < 1) & (y > 40 + 15 * sag) & (y < 520 - 35 * sag)
        frame = np.zeros((600, 500, 3), "uint8")
        frame[label] = [5, 180, 235]
        frame[label & (y < 95)] = [160, 70, 0]
        frame[110:185, 108:392] = [42, 20, 145]
        frame[360:506, 256:434] = [60, 112, 12]
        expected = [250, 250, 200, 40, 520, 15, -35]
        np.testing.assert_allclose(measure(frame), expected, atol=1.5)
        # A bright stripe all the way across separates two blue components.
        frame[label & (abs(y - 51 - 13 * sag) < 1.5)] = [44, 220, 245]
        np.testing.assert_allclose(measure(frame), expected, atol=1.5)


class Registration(unittest.TestCase):
    def test_radius_follows_height_despite_print_wobble(self):
        h = np.arange(400.0, 430.0)
        r = h * 0.41
        r[13] += 8.0
        poses = np.column_stack(
            [h * 0.5, h * 0.51, r, h * 0.1, h * 1.1, h * 0.05, h * -0.12]
        )
        with patch("repair.measure", side_effect=poses):
            fitted = track([None] * len(poses))
        np.testing.assert_allclose(fitted[:, 2], h * 0.41, atol=1e-6)

    def test_adjacent_tracking_preserves_fast_motion(self):
        rng = np.random.default_rng(5)
        ref = rng.integers(0, 256, (480, 400), dtype=np.uint8)
        shifts = np.zeros(19, int)
        shifts[8:11] = [1, -2, 1]
        frames = [np.roll(ref, s, axis=1) for s in shifts]
        result = preserve_contact(frames, np.zeros((len(frames), 6, 2)))
        np.testing.assert_allclose(result[:, 0, 0] * 400, shifts, atol=0.12)
        np.testing.assert_allclose(result[:, 0, 1] * 480, 0.0, atol=0.04)


class BannerCurves(unittest.TestCase):
    def test_two_curved_rules_with_logo_gap(self):
        pose = np.array([250.0, 250.0, 210.0, 20.0, 520.0, 16.0, -39.0])
        y, x = np.mgrid[:120, :500] + 0.5
        u = (x - 250) / 210
        sag = 1 - np.sqrt(np.maximum(0, 1 - u * u))
        top = 31 + 0.9 * u + 14 * sag
        bottom = 64 - 0.8 * u + 8 * sag
        lines = np.exp(-0.5 * ((y - top) / 0.78) ** 2)
        lines += np.exp(-0.5 * ((y - bottom) / 0.78) ** 2) * (np.abs(u) > 0.30)
        fr = np.uint8(np.array([129, 55, 7]) + lines[:, :, None] * [45, 103, 151])
        fit = gold_rules(fr, pose)
        expected = np.array([[31, 0.9, 14, 0], [64, -0.8, 8, 0]])
        for column in (-0.72, -0.43, 0, 0.39, 0.69):
            h = 1 - np.sqrt(1 - column**2)
            basis = np.array([1, column, h, column * h])
            np.testing.assert_allclose(fit @ basis, expected @ basis, atol=0.13)
        blue = band_color(fr, pose, fit)
        np.testing.assert_allclose(blue[0, 250], [7, 55, 129], atol=2)

    def test_no_rule_evidence(self):
        with self.assertRaises(ValueError):
            gold_rules(
                np.zeros((500, 400, 3), "uint8"), [200, 200, 185, 10, 460, 12, -30]
            )
