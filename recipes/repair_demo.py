"""Create synthetic inputs for testing the label repair pass."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


def plate():
    y, x = np.mgrid[:600, :500]
    u = (x - 250) / 200
    sag = 1 - np.sqrt(np.maximum(0, 1 - u * u))
    label = (abs(u) < 1) & (y > 40 + 15 * sag) & (y < 520 - 35 * sag)
    frame = np.full((600, 500, 3), 30, "uint8")
    frame[label] = (5, 180, 235)
    frame[label & (y < 95 + 8 * sag)] = (160, 70, 0)
    for base, curve in [(51, 13), (82, 7)]:
        frame[label & (abs(u) < 0.92) & (abs(y - base - curve * sag) < 1)] = (
            44,
            220,
            245,
        )
    frame[110:185, 108:392] = (42, 20, 145)
    frame[360:506, 256:434] = (60, 112, 12)
    # Stationary high-contrast features for optical flow.
    for i in range(9):
        cv.circle(frame, (130 + i * 30, 145), 6 + i % 3, (230, 230, 230), 3)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    out.mkdir(parents=True)
    frame = plate()
    writer = cv.VideoWriter(
        str(out / "plate.mp4"), cv.VideoWriter_fourcc(*"mp4v"), 24, (500, 600)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV needs an MPEG-4 encoder for this example")
    try:
        for i in range(24):
            dx = 20 * np.sin(2 * np.pi * i / 24)
            transform = np.float32([[1, 0, dx], [0, 1, 0]])
            writer.write(cv.warpAffine(frame, transform, (500, 600)))
    finally:
        writer.release()

    wrap = np.full((1080, 1920, 3), (5, 180, 235), "uint8")
    wrap[:220] = (160, 70, 0)
    wrap[697:990, 990:1320] = (60, 112, 12)
    tag = np.full((204, 342, 3), (10, 10, 115), "uint8")
    panel = np.full((450, 702, 3), (50, 100, 0), "uint8")
    ends = np.zeros((256, 256, 3), "uint8")
    for image, text, pos, scale in [
        (wrap, "S A M P L E", (767, 130), 2),
        (wrap, "ABC", (890, 625), 2),
        (tag, "XY", (128, 120), 2),
        (panel, "I II III", (180, 251), 4),
    ]:
        cv.putText(image, text, pos, cv.FONT_HERSHEY_SIMPLEX, scale, (245,) * 3, 7)
    cv.circle(ends, (128, 128), 78, (0, 255, 255), 22)
    for name, image in [("wrap", wrap), ("tag", tag), ("panel", panel), ("ends", ends)]:
        if not cv.imwrite(str(out / f"{name}.png"), image):
            raise RuntimeError(f"Could not write {name}.png")


if __name__ == "__main__":
    main()
