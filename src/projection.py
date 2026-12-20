"""Forward counterpart of print.glsl for fitting and checking material points."""

from functools import lru_cache

import numpy as np

from media import matrix, read_map, unit, warp

# Coordinates in the unwrapped designs, before the 8x die rasterization.
SIZES = {1: (218, 552), 2: (324, 342), 3: (510, 270), 4: (178, 484), 5: (248, 490)}
TEXTURED = (1, 3, 4, 5)


@lru_cache(None)
def values(i, name):
    return np.asarray(read_map(i, name))


def basis(xy):
    """A low-order displacement field shared by all strokes on the face."""
    x, y = np.moveaxis(2 * xy - 1, -1, 0)
    return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], axis=-1)


def positions(i, q, spin, X, Y, n, *, registered=True):
    """Project normalized die coordinates to pixel centers in the 2x output."""
    if registered and i in TEXTURED:
        # Invert the small, smooth UV correction used by the shader.
        target = np.stack([X, Y], axis=-1)
        xy = target
        coeff = values(i, "registration")[n]
        for _ in range(5):
            xy = target + basis(xy) @ coeff
        X, Y = xy[..., 0], xy[..., 1]
    x, y = X, Y
    if i in (1, 4):
        l0, l1, c0, c1, y0, y1 = values(i, "profile")[n]
        tilt = values(i, "shear")[n]
        target = 2 * X - 1 + spin + tilt * (Y - 0.5)
        z = (Y - y0) / (y1 - y0)
        slope = l0 + z * (l1 - l0)
        arc = c0 + z * (c1 - c0)
        if i == 1:
            # The inverse of asin is exact even beyond one radian of roll.
            x = 0.5 * (1 + np.sin(target))
            y = Y + (x - 0.5) * slope + (1 - np.cos(target)) * arc
        else:
            v = np.clip((Y - 0.02) / 0.96, 0, 1)
            bend = 0.12 + 0.88 * v * v * (3 - 2 * v)
            raw = target.copy()
            for _ in range(8):
                radius = 1.16 - 0.29 * y
                ratio = np.clip(raw / radius, -0.9999, 0.9999)
                angle = np.arcsin(ratio)
                raw -= (raw + bend * (angle * radius - raw) - target) / (
                    1 + bend * (1 / np.sqrt(1 - ratio * ratio) - 1)
                )
                x = 0.5 * (1 + raw)
                y = Y + (x - 0.5) * slope + (1 - np.cos(angle)) * arc
    return (
        warp(np.c_[x.ravel(), y.ravel()], matrix(unit, (q + 0.5) * 2)).reshape(
            *x.shape, 2
        )
        - 0.5
    )
