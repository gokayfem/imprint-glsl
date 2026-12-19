"""Project transparent artwork onto a planar face with dense or keyed corners."""

import argparse
import json
import subprocess as sp
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import moderngl as gl
import numpy as np

from media import matrix, unit
from render import context, material


def corners(data, count):
    """Interpolate keyed quad coordinates or validate dense tracks."""
    if isinstance(data, dict):
        keys = sorted((int(k), np.asarray(v, float)) for k, v in data.items())
        if not keys or keys[0][0] < 0 or keys[-1][0] >= count:
            raise ValueError("Keyframe outside the clip")
        keyframes = np.array([k for k, _ in keys])
        values = np.array([v for _, v in keys])
        if values.shape[1:] != (4, 2):
            raise ValueError("Expected four [x,y] pairs at each keyframe")
        result = np.array(
            [
                np.interp(np.arange(count), keyframes, col)
                for col in values.reshape(len(keys), 8).T
            ]
        ).T.reshape(-1, 4, 2)
    else:
        result = np.asarray(data, float)
    if result.shape != (count, 4, 2) or not np.isfinite(result).all():
        raise ValueError(f"Expected {count} quads of four finite [x,y] pairs")
    for n, q in enumerate(result.astype("f")):
        if cv.contourArea(q, oriented=True) < 4 or not cv.isContourConvex(q):
            raise ValueError(f"Invalid corner order or degenerate plane at frame {n}")
    return result


def image(path, flag):
    im = cv.imread(str(path), flag)
    if im is None:
        raise ValueError(f"Could not open {path}")
    return im


def field_data(args, w, h):
    """The first two rows hold the reference and current homographies."""
    field = np.full((h, w, 4), 0.5, "f")
    field[:, :, 2] = 1
    if args.normals:
        field[:, :, :3] = (
            cv.resize(image(args.normals, cv.IMREAD_COLOR), (w, h))[:, :, ::-1] / 255.0
        )
    if args.depth:
        field[:, :, 3] = (
            cv.resize(image(args.depth, cv.IMREAD_GRAYSCALE), (w, h)) / 255.0
        )
    return field


def artwork(ctx, path):
    im = image(path, cv.IMREAD_UNCHANGED)
    if im.ndim != 3 or im.shape[2] != 4 or im.dtype != np.uint8:
        raise ValueError("Supply an 8-bit RGBA PNG including an alpha channel")
    im = cv.cvtColor(im, cv.COLOR_BGRA2RGBA)
    im[:, :, :3] = np.rint(im[:, :, :3].astype(float) * im[:, :, 3:] / 255.0)
    tex = ctx.texture((im.shape[1], im.shape[0]), 4, im.tobytes())
    tex.build_mipmaps()
    tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
    tex.anisotropy = min(8.0, ctx.max_anisotropy)
    return tex


def stream(args, stack):
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output path. {args.out} already exists")
    clip = cv.VideoCapture(str(args.video))
    stack.callback(clip.release)
    count, w, h = [
        int(clip.get(k))
        for k in (
            cv.CAP_PROP_FRAME_COUNT,
            cv.CAP_PROP_FRAME_WIDTH,
            cv.CAP_PROP_FRAME_HEIGHT,
        )
    ]
    if not clip.isOpened() or min(w, h) < 16 or count < 1:
        raise ValueError("The input must be a readable video with known frame count")
    fps = Fraction(clip.get(cv.CAP_PROP_FPS)).limit_denominator(1001)
    quads = corners(json.loads(args.track.read_text()), count)
    if args.mask:
        mask = cv.VideoCapture(str(args.mask))
        stack.callback(mask.release)
        if not mask.isOpened() or int(mask.get(cv.CAP_PROP_FRAME_COUNT)) != count:
            raise ValueError("Mask clip must have one frame per input frame")
    ctx = context()
    stack.callback(ctx.release)
    ow, oh = w * args.scale, h * args.scale
    if ow % 2 or oh % 2:
        raise ValueError("Use even dimensions or --scale 2")
    field = field_data(args, w, h)
    source = ctx.texture((w, h), 3)
    obj = ctx.texture((w, h), 1, np.full((h, w), 255, "u1").tobytes())
    normals = ctx.texture((w, h), 4, field.tobytes(), dtype="f4")
    ink = artwork(ctx, args.art)
    target = ctx.simple_framebuffer((ow, oh), components=4)
    target.use()
    program, quad = material(ctx)
    program["iResolution"].value = (ow, oh, 1.0)
    for j, tex in enumerate([source, ink, normals, obj]):
        tex.repeat_x = tex.repeat_y = False
        tex.use(j)
        program[f"iChannel{j}"].value = j
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{ow}x{oh}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-i",
        str(args.video),
        "-map",
        "0:v",
        "-map",
        "1:a:0?",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-c:v",
        "libx264",
        "-crf",
        "13",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as pipe:
        for n, q in enumerate(quads):
            ok, frame = clip.read()
            if not ok:
                raise ValueError(f"Input ended at frame {n}")
            if args.mask:
                ok, m = mask.read()
                if not ok or m.shape[:2] != (h, w):
                    raise ValueError(f"Mask mismatch at {n}")
                obj.write(cv.cvtColor(m, cv.COLOR_BGR2GRAY).tobytes())
            row = min(1, n)
            command = np.zeros((3, 4), dtype="f")
            command[:, :3] = matrix((q + 0.5) / [w, h], unit).T
            command[:, 3] = [0, 6, 0.5]
            normals.write(command.tobytes(), viewport=(0, row, 3, 1))
            source.write(cv.cvtColor(frame, cv.COLOR_BGR2RGB).tobytes())
            program["iFrame"].value = row
            quad.render(vertices=3)
            pipe.stdin.write(target.read(components=3, alignment=1))
    if pipe.returncode:
        raise RuntimeError(f"ffmpeg exited {pipe.returncode}")
    print(f"Wrote {count} frames to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["video", "track", "art", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--mask", type=Path, help="White-on-black video, matching source resolution"
    )
    parser.add_argument(
        "--normals", type=Path, help="Camera-space first-frame normal map"
    )
    parser.add_argument(
        "--depth", type=Path, help="First-frame grayscale depth map, far = white"
    )
    parser.add_argument("--scale", type=int, choices=[1, 2], default=1)
    with ExitStack() as stack:
        stream(parser.parse_args(), stack)
