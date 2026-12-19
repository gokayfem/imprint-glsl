"""Fit the two visible transverse edges in product coordinates for every frame."""

import os

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from media import REV, ROOT, frames, matrix, save_map, tracks, unit


def edge_fit(x, y, rad, prior, flat=False):
    valid = np.isfinite(y)
    x = x[valid]
    y = y[valid]
    sag = 1 - np.sqrt(np.maximum(0.0001, 1 - (x / rad) ** 2))
    X = np.stack([np.ones(len(x)), x, sag if not flat else np.zeros_like(sag)], axis=1)

    # Penalize only poorly supported curvature. Protect against specular outliers.
    def residual(p):
        return np.r_[X @ p - y, (p - prior) * [0.2, 45.0, 0.35]]

    p = least_squares(residual, prior, loss="soft_l1", f_scale=0.5).x
    return p


def locate(src, xx, y0, y1, method):
    f = src[y0 : y1 + 1, xx]
    if method == "dark":
        diff = -f
    elif method == "fall":
        diff = f[:-1] - f[1:]
    else:
        diff = f[1:] - f[:-1]
    idx = diff.argmax(axis=0)
    z = np.arange(len(xx))
    v = diff[idx, z]
    a, b = diff[(idx - 1).clip(0), z], diff[(idx + 1).clip(0, len(diff) - 1), z]
    y = (
        idx
        + 0.5 * (b - a) / np.maximum(0.00001, 2 * v - b - a)
        + y0
        + (0.5 if method != "dark" else 0.0)
    )
    y[(idx <= 0) | (idx >= len(diff) - 1)] = np.nan
    return y


def edges(i, im, q):
    ww, hh = (218, 552) if i == 1 else (178, 484)
    margin = np.array([32, 24])
    crop = cv.warpPerspective(
        im,
        matrix(q, np.array(unit) * [ww, hh] + margin),
        (ww + 64, hh + 48),
        flags=cv.INTER_CUBIC,
    ).astype(float)
    b, g, r = crop.transpose(2, 0, 1)
    mid = 32 + ww // 2
    if i == 1:
        x = np.arange(-84, 85)
        shade = gaussian_filter1d((r - 0.5 * (b + g)), 1.0, axis=1)
        a = locate(shade, mid + x, 27, 50, "rise") - 24
        top = edge_fit(x, a, 91, [8.5, 0.0, 10.5])
        x = np.arange(-99, 100)
        a = locate(shade, mid + x, 540, 561, "fall") - 24
        bottom = edge_fit(x, a, 109, [527.0, 0.0, -5.6])
        # Rims have different radii. Scale their arc by the radius of the printable wall.
        top[2] *= 109 / 91
    else:
        x = np.arange(-96, 97)
        blue = gaussian_filter1d(b, 2.0, axis=1)
        a = locate(blue, mid + x, 40, 55, "dark") - 24
        top = edge_fit(x, a, 111, [23, 0.0, 0.0], True)
        x = np.arange(-68, 69)
        a = locate(blue, mid + x, 497, 520, "rise") - 24
        bottom = edge_fit(x, a, 76, [483, 0.0, 5.2])
    return [*top, *bottom]


def fit(i):
    qs = tracks(i)
    raw = np.array([edges(i, im, qs[n]) for n, im in frames(i)])
    edges_sm = savgol_filter(raw, 31, 2, axis=0)
    print(i, "[center, slope, arc] top then bottom")
    print(np.round(edges_sm[::20], 4), np.round(edges_sm[-1], 4))
    angles = edges_sm[:, [1, 4]]
    arcs = edges_sm[:, [2, 5]]
    y = edges_sm[:, [0, 3]]
    ww, hh = (218, 552) if i == 1 else (178, 484)
    fit = np.c_[angles * ww / hh, arcs / hh, y / hh]
    save_map(i, "profile", fit.round(7).tolist())
    np.savetxt(REV / f"edge{i}.txt", raw)


if __name__ == "__main__":
    os.chdir(ROOT)
    cv.setNumThreads(2)
    for i in (1, 4):
        fit(i)
