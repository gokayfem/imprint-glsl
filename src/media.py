import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CACHE = Path(os.getenv("IMPRINT_CACHE", ROOT / "cache"))
REV = CACHE / "review"
REV.mkdir(exist_ok=True, parents=True)
NAMES = ["", "01-Riva", "02-Veil", "03-Relay", "04-Nival", "05-Oru"]
W, H = 960, 720


def frames(i):
    video = cv.VideoCapture(str(ROOT / f"plates/{i}.mp4"))
    n = 0
    while True:
        ok, bgr = video.read()
        if not ok:
            break
        yield n, bgr
        n += 1
    video.release()
    assert n == 120


def warp(X, M):
    return cv.perspectiveTransform(np.float64(X).reshape(-1, 1, 2), M).reshape(-1, 2)


def matrix(a, b):
    return cv.getPerspectiveTransform(np.float32(a), np.float32(b))


unit = [[0, 0], [1, 0], [1, 1], [0, 1]]


def read_map(i, name):
    return json.loads((ROOT / f"maps/{i}-{name}.json").read_text())


def save_map(i, name, data):
    (ROOT / f"maps/{i}-{name}.json").write_text(json.dumps(data))


def tracks(i):
    return np.array(read_map(i, "track"))


def masks(i):
    rle = read_map(i, "sam")["rle"]
    assert len(rle) == 120
    for r in rle:
        vals = np.fromstring(r, dtype=np.int32, sep=" ").reshape(-1, 2)
        pixels = np.zeros(H * W + 1, np.int8)
        np.add.at(pixels, vals[:, 0] - 1, 1)
        np.add.at(pixels, vals[:, 0] + vals[:, 1] - 1, -1)
        yield (np.cumsum(pixels[:-1], dtype=np.uint8).reshape(H, W) * 255)
