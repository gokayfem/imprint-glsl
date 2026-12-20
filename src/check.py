"""Measure one microprint line per shot on the decoded master, in product space.
No crop from this analysis is used for generation or compositing."""

import json
import os
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from media import NAMES, ROOT, read_map, tracks
from outline import load_die
from projection import SIZES, TEXTURED, basis, positions, values
from register import rectify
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


def surface_slip(i):
    """Compare blank-plate patches 60 frames apart, beyond the 25-frame fit."""
    stride = 5
    images = rectify(i, stride)
    coeff = values(i, "registration")
    w, h = SIZES[i]
    mask = np.zeros_like(images[0])
    mask[round(0.13 * h) : round(0.9 * h), round(0.16 * w) : round(0.84 * w)] = 255
    errors = []

    def peak(left, center, right):
        return 0.5 * (right - left) / max(1e-6, 2 * center - left - right)

    # Match patches directly, independently of the optical flow used for fitting.
    for a, (first, last) in enumerate(zip(images, images[60 // stride :])):
        points = cv.goodFeaturesToTrack(first, 180, 0.01, 9, mask=mask)
        if points is None:
            continue
        for x, y in points[:, 0].astype(int):
            patch = first[y - 9 : y + 10, x - 9 : x + 10]
            window = last[y - 17 : y + 18, x - 17 : x + 18]
            score = cv.matchTemplate(window, patch, cv.TM_CCOEFF_NORMED)
            _, quality, _, (u, v) = cv.minMaxLoc(score)
            if quality < 0.66 or min(u, v) < 1 or max(u, v) > 15:
                continue
            shift = (
                np.array(
                    [
                        u + peak(*score[v, u - 1 : u + 2]),
                        v + peak(*score[v - 1 : v + 2, u]),
                    ]
                )
                - 8
            )
            start = np.array([x, y]) + 0.5
            n = a * stride
            offset = (
                basis((start + shift) / SIZES[i]) @ coeff[n + 60]
                - basis(start / SIZES[i]) @ coeff[n]
            )
            errors.append(
                [np.linalg.norm(shift), np.linalg.norm(shift - offset * SIZES[i])]
            )
    if not errors:
        raise ValueError(f"No reliable surface checks for {NAMES[i]}")
    base, corrected = np.median(errors, axis=0)
    return {
        "matches": len(errors),
        "frame_gap": 60,
        "median_before_px": round(float(base), 3),
        "median_after_px": round(float(corrected), 3),
    }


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
    if i in TEXTURED:
        stats["unwrapped_surface_slip"] = surface_slip(i)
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
