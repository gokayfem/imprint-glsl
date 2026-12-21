import argparse
import os
import subprocess as sp
import time
from pathlib import Path

import cv2 as cv
import moderngl as gl
import numpy as np

from media import NAMES, REV, ROOT, H, W, frames, masks, matrix, read_map, tracks, unit
from outline import load_die
from projection import TEXTURED


def controls(i):
    def read(k):
        return (
            cv.resize(
                cv.imread(f"maps/{i}-{k}.png"), (W, H), interpolation=cv.INTER_AREA
            )[:, :, ::-1].astype("f")
            / 255.0
        )

    normal = read("normal")
    depth = read("depth")
    # All five front faces occupy the red end of Nano Banana's rainbow ramp.
    # Only relative variation is used. No metric distances are assumed.
    relative = depth[:, :, 0] + depth[:, :, 1] * 0.5
    value = np.dstack([normal, relative])
    value = cv.GaussianBlur(value, (0, 0), 2.0)
    qs = tracks(i)
    x, y = np.rint(qs[0].mean(0)).astype(int)
    center = value[y, x, 3]
    spin = read_map(i, "spin") if i in [1, 4] else [0] * 120
    if i in [1, 4]:
        curve = np.array(read_map(i, "profile"))
        shear = np.array(read_map(i, "shear"))
        value[:120, 3, :] = curve[:, :4]
        value[:120, 4, :2] = curve[:, 4:]
        value[:120, 4, 2] = shear
    # Six pairs of residual UV coefficients in three texels per frame.
    if i in TEXTURED:
        offsets = np.asarray(read_map(i, "registration"))
        value[: len(qs), 5:8, :] = offsets.reshape(len(qs), 3, 4)
    else:
        value[: len(qs), 5:8, :] = 0
    for n, q in enumerate(qs):
        value[n, :3, :3] = matrix((q + 0.5) / [W, H], unit).T
        value[n, :3, 3] = [spin[n], i, center]
    return value


def matte(mask):
    # Fill spurious internal holes made by glints, keep the actual outer contour.
    hulls = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    result = cv.drawContours(np.zeros_like(mask), hulls, -1, 255, -1)
    return cv.GaussianBlur(result, (3, 3), 0.65)


def encoder(i, width, height):
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-i",
        f"plates/{i}.mp4",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:a",
        "copy",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "12",
        "-g",
        "24",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        f"films/{NAMES[i]}.mp4",
    ]
    return sp.Popen(cmd, stdin=sp.PIPE)


def material(ctx, debug=0, *, repair=False):
    shader = ROOT.joinpath("src/print.glsl").read_text()
    entry = "mainImage"
    if repair:
        shader += "\n" + ROOT.joinpath("src/repair.glsl").read_text()
        entry = "repairImage"
    prefix = """#version 330
uniform vec3 iResolution;
uniform int iFrame;
uniform sampler2D iChannel0,iChannel1,iChannel2,iChannel3;
out vec4 screen;
"""
    program = ctx.program(
        vertex_shader=ROOT.joinpath("src/screen.vert").read_text(),
        fragment_shader=prefix
        + f"#define DEBUG_MODE {debug}\n"
        + shader
        + f"\nvoid main(){{ {entry}(screen, gl_FragCoord.xy); }}",
    )
    quad = ctx.vertex_array(program, [])
    return program, quad


def context():
    opts = {"backend": os.environ["GL_BACKEND"]} if os.getenv("GL_BACKEND") else {}
    return gl.create_standalone_context(require=330, **opts)


def run(ctx, i, demo, debug, scale, rebuild=False):
    start = time.time()
    w = W * scale
    h = H * scale
    die = load_die(ctx, i, rebuild)
    field = ctx.texture((W, H), 4, controls(i).tobytes(), dtype="f4")
    source = ctx.texture((W, H), 3)
    matteTex = ctx.texture((W, H), 1)
    out = ctx.texture((w, h), 4)
    fb = ctx.framebuffer([out])
    fb.use()
    program, quad = material(ctx, debug)
    if "iResolution" in program:
        program["iResolution"].value = (w, h, 1)
    for k, tex in enumerate([source, die, field, matteTex]):
        tex.repeat_x = tex.repeat_y = False
        tex.use(k)
        if f"iChannel{k}" in program:
            program[f"iChannel{k}"].value = k
    if not demo:
        pipe = encoder(i, w, h)
    for (n, bgr), mask in zip(frames(i), masks(i)):
        if demo and n not in demo:
            continue
        if "iFrame" in program:
            program["iFrame"].value = n
        source.write(cv.cvtColor(bgr, cv.COLOR_BGR2RGB).tobytes())
        matteTex.write(matte(mask).tobytes())
        quad.render(vertices=3)
        rgb = fb.read(components=3, alignment=1)
        if not demo:
            pipe.stdin.write(rgb)
        else:
            img = cv.cvtColor(
                np.frombuffer(rgb, np.uint8).reshape(h, w, 3), cv.COLOR_RGB2BGR
            )
            cv.imwrite(str(REV / f"look{i}-{n}-{debug}.png"), img)
    if not demo:
        pipe.stdin.close()
        if pipe.wait() != 0:
            raise RuntimeError("Encoding failed")
    for obj in [quad, program, fb, out, source, matteTex, field, die]:
        obj.release()
    print(NAMES[i], round(time.time() - start, 2), "seconds", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--debug", type=int, choices=range(7), default=0)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument(
        "--shots", type=int, choices=range(1, 6), nargs="+", default=range(1, 6)
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild artwork from local fonts instead of the bundled separations",
    )
    args = parser.parse_args()
    Path("films").mkdir(exist_ok=True)
    if not args.frames and (args.debug != 0 or args.scale != 2):
        parser.error("Use --frames when changing --scale or --debug")
    if args.scale < 1 or args.frames and not all(0 <= n < 120 for n in args.frames):
        parser.error("Use a positive scale and frame numbers from 0 to 119")
    cv.setNumThreads(2)
    ctx = context()
    print(ctx.info["GL_RENDERER"], ctx.info["GL_VERSION"], flush=True)
    for i in args.shots:
        run(ctx, i, args.frames, args.debug, args.scale, args.rebuild)
