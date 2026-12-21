"""Pack two independent sets of banner lettering into an RGB coverage map."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from outline import Die
from render import context


def lettering(left, right):
    die = Die(64, 64)
    die.text(left, 32, 4, 54, 56, font="cond")
    for i, (line, width) in enumerate(zip(right, (48, 60, 36), strict=True)):
        die.text(line, 32, 3 + i * 21, width, 15, font="cond", ch=1)
    ctx = context()
    try:
        texture = die.bake(ctx, scale=4)
        rgba = np.frombuffer(texture.read(), np.uint8).reshape(256, 256, 4)
        texture.release()
        return cv.cvtColor(rgba, cv.COLOR_RGBA2BGR)
    finally:
        ctx.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, help="One short line")
    parser.add_argument("--right", required=True, nargs=3, help="Three short lines")
    parser.add_argument("--out", required=True, type=Path, help="New PNG file")
    args = parser.parse_args()
    if not all(line.strip() for line in [args.left, *args.right]):
        parser.error("Supply nonempty lettering for each line")
    if args.out.suffix.lower() != ".png":
        parser.error("Use a .png output")
    ok, data = cv.imencode(".png", lettering(args.left, args.right))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as file:
        file.write(data.tobytes())


if __name__ == "__main__":
    main()
