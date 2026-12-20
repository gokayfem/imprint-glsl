"""Measure one microprint line per shot on the decoded master, in product space.
No crop from this analysis is used for generation or compositing."""

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from media import NAMES, ROOT, matrix, read_map, tracks, unit, warp
from outline import load_die
from render import context

regions = [
    None,
    [56, 478, 106, 16],
    [102, 236, 120, 17],
    [302, 157, 186, 23],
    [27, 387, 124, 17],
    [45, 410, 158, 18],
]
names = ["", "Lot code", "Volume", "Serial number", "Ingredients", "Origin"]


@lru_cache(None)
def values(i, name):
    return read_map(i, name)


def positions(i, q, spin, X, Y, n):
    x = X.copy()
    y = Y.copy()
    a = 2 * X - 1
    if i in (1, 4):
        l0, l1, c0, c1, y0, y1 = values(i, "profile")[n]
        tilt = values(i, "shear")[n]
        omega = spin + tilt * (Y - 0.5)
        z = (Y - y0) / (y1 - y0)
        target = a + omega
        raw = target.copy()
        for _ in range(8):
            radius = 1.0 if i == 1 else 1.16 - 0.29 * y
            v = np.clip((Y - 0.02) / 0.96, 0, 1)
            bend = 1.0 if i == 1 else 0.12 + 0.88 * v * v * (3.0 - 2.0 * v)
            ratio = np.clip(raw / radius, -0.9999, 0.9999)
            angle = np.arcsin(ratio)
            raw -= (raw + bend * (angle * radius - raw) - target) / (
                1 + bend * (1 / np.sqrt(1 - ratio * ratio) - 1)
            )
            x = 0.5 * (1 + raw)
            y = (
                Y
                + (x - 0.5) * (l0 + z * (l1 - l0))
                + (1.0 - np.cos(angle)) * (c0 + z * (c1 - c0))
            )
    return (
        warp(np.c_[x.ravel(), y.ravel()], matrix(unit, (q + 0.5) * 2)).reshape(
            *x.shape, 2
        )
        - 0.5
    )


def check(i, ctx):
    video = f"films/{NAMES[i]}.mp4"
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=width,height,codec_name,nb_frames,duration,r_frame_rate",
                "-of",
                "json",
                video,
            ]
        )
    )["streams"]
    assert (
        probe[0]["nb_frames"] == "120"
        and probe[0]["r_frame_rate"] == "24/1"
        and float(probe[0]["duration"]) == 5
    )
    assert (
        probe[0]["width"] == 1920
        and probe[0]["height"] == 1440
        and probe[1]["codec_name"] == "aac"
    )
    die = load_die(ctx, i)
    wh = np.array([die.width, die.height]) / 8
    alpha = np.frombuffer(die.read(), np.uint8).reshape(die.height, die.width, 4)[
        :, :, 0
    ]
    x, y, w, h = regions[i]
    ref = cv.resize(
        alpha[8 * y : 8 * (y + h), 8 * x : 8 * (x + w)],
        (2 * w, 2 * h),
        interpolation=cv.INTER_AREA,
    )
    ref = cv.GaussianBlur(ref, (5, 5), 0.6)
    die.release()
    X, Y = np.meshgrid(
        (x + (np.arange(w * 2) + 0.5) / 2) / wh[0],
        (y + (np.arange(h * 2) + 0.5) / 2) / wh[1],
    )
    spin = read_map(i, "spin") if i in (1, 4) else np.zeros(120)
    cap = cv.VideoCapture(video)
    centers = []
    corr = []
    crops = []
    for n, q in enumerate(tracks(i)):
        ok, bgr = cap.read()
        assert ok and bgr.shape == (1440, 1920, 3)
        coord = positions(i, q, spin[n], X, Y, n)
        center = coord[h, w]
        centers.append(center.copy())
        sample = cv.remap(bgr, coord.astype("f"), None, cv.INTER_LINEAR)
        v = cv.cvtColor(sample, cv.COLOR_BGR2GRAY)
        if i in (2, 3, 5):
            v = 255 - v
        score = np.corrcoef(v.ravel(), ref.ravel())[0, 1]
        if not np.isfinite(score):
            raise ValueError(f"Invalid correlation in {video} at frame {n}")
        corr.append(score)
        if n in (0, 30, 60, 90, 119):
            cx, cy = map(int, center)
            cx = np.clip(cx, 270, 1650)
            cy = np.clip(cy, 120, 1320)
            crops.append(bgr[cy - 120 : cy + 120, cx - 270 : cx + 270])
        if n == 60:
            cv.imwrite(f"proofs/{NAMES[i]}.jpg", bgr, [1, 97])
    assert not cap.read()[0]
    cap.release()
    # Use unrounded output pixels to measure abrupt changes in acceleration.
    centers = np.asarray(centers, dtype=float)
    jerk = np.diff(centers, n=3, axis=0)
    stats = {
        "shot": NAMES[i],
        "line": names[i],
        "decoded": len(corr),
        "min_correlation": round(float(min(corr)), 4),
        "median_correlation": round(float(np.median(corr)), 4),
        "weakest_frame": int(np.argmin(corr)),
        "track_rms_jerk_px_per_frame3": round(
            float(np.sqrt(np.mean(np.sum(jerk**2, axis=1)))), 5
        ),
        "streams": probe,
    }
    print(stats)
    normalized = (centers + 0.5) / [1920, 1440]
    return stats, normalized.round(7).tolist(), np.hstack(crops)


if __name__ == "__main__":
    os.chdir(ROOT)
    ctx = context()
    cv.setNumThreads(2)
    Path("proofs").mkdir(exist_ok=True)
    checks, paths, sheets = zip(*(check(i, ctx) for i in range(1, 6)))
    Path("proofs/checks.json").write_text(json.dumps(checks, indent=2))
    Path("proofs/centers.js").write_text("const centers=" + json.dumps(paths) + ";")
    cv.imwrite("proofs/Microprint.png", np.vstack(sheets))
