"""Repair a short shot of a printed cylinder using a calibrated layout."""

import argparse
import json
import subprocess
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

from motion import smooth_motion
from projection import basis
from register import matches, solve
from render import context, material


def read_clip(path, start=0, count=None, crop=None):
    """Read one continuous shot. The whole sequence is used for registration."""
    if start < 0 or (count is not None and count < 4):
        raise ValueError("Use a nonnegative start and at least four frames")
    video = cv.VideoCapture(str(path))
    try:
        rate = video.get(cv.CAP_PROP_FPS)
        if not video.isOpened() or not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"Cannot read frame rate for {path}")
        frames = []
        n = 0
        while count is None or len(frames) < count:
            ok, frame = video.read()
            if not ok:
                if count is not None or n < start:
                    raise ValueError(f"Clip ended at frame {n}")
                break
            n += 1
            if n <= start:
                continue
            if crop is not None:
                x, y, w, h = crop
                if (
                    min(x, y) < 0
                    or min(w, h) < 1
                    or x + w > frame.shape[1]
                    or y + h > frame.shape[0]
                ):
                    raise ValueError("Crop is outside the video")
                frame = frame[y : y + h, x : x + w].copy()
            if frames and frame.shape != frames[0].shape:
                raise ValueError("Frame dimensions changed within the shot")
            frames.append(frame)
        if len(frames) < 4:
            raise ValueError("Registration needs at least four frames")
        return frames, Fraction(rate).limit_denominator(1001)
    finally:
        video.release()


def artwork(path, size=None):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read artwork: {path}")
    if size and image.shape[1::-1] != size:
        raise ValueError(f"Expected {size[0]}x{size[1]} artwork: {path}")
    return cv.cvtColor(image, cv.COLOR_BGR2RGB)


def component(mask):
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    if count < 2:
        raise ValueError("No label component")
    i = 1 + np.argmax(stats[1:, 4])
    return stats[i, :4], labels == i


def fit_rail(sag, y):
    if len(sag) < 8 or np.ptp(sag) < 0.01:
        raise ValueError("Insufficient rim samples")
    # Reject isolated reflections and interruptions at the edge of the label.
    keep = np.ones(len(sag), bool)
    for _ in range(4):
        slope, intercept = np.polyfit(sag[keep], y[keep], 1)
        keep = abs(y - intercept - slope * sag) < 3
        if np.sum(keep) < len(sag) * 0.55:
            raise ValueError("Uncertain rim fit")
    return intercept, slope


def measure(frame):
    b, g, r = cv.split(frame.astype("f"))
    blue_pixels = (b - r > 28) & (b > 61) & (b > g + 7)
    _, blue = component(blue_pixels)
    (gx, gy, gw, gh), _ = component((g - r > 22) & (g > b + 4) & (g > 47))
    (rx, _, rw, _), _ = component((r - g > 42) & (b > g - 9) & (r > 80))
    if abs(rw / 1.418 - gw / 0.89) > 0.09 * gw / 0.89:
        # A highlight can break the logo into two red regions.
        (rx, _, rw, _), _ = component((r - g > 28) & (b > g - 15) & (r > 65))
    radius = 0.70 * gw / 0.89 + 0.30 * rw / 1.418
    center = rx + rw * 0.5
    low_center = gx - radius * 0.028
    if (
        radius < 20
        or abs(low_center - center) > 0.08 * radius
        or abs(rw / 1.418 - gw / 0.89) > 0.09 * radius
    ):
        raise ValueError("Inconsistent panel locations")
    # Subpixel blue leading edge and gold-to-amber trailing edge.
    x = np.arange(frame.shape[1])
    interior = np.abs(x - center) < 0.88 * radius
    # A continuous gold line can split the band. Reconnect it only when
    # a second strip lies just above the dominant blue region.
    gap = max(2, round(radius * 0.03))
    first = blue.argmax(axis=0)
    rows = first - np.arange(1, gap + 2)[:, None]
    above = blue_pixels[rows.clip(0), x].any(axis=0)
    if np.sum(interior & blue.any(axis=0) & above) > radius:
        kernel = np.ones((2 * ((gap + 1) // 2) + 1, 1), "uint8")
        joined = cv.morphologyEx(blue_pixels.astype("uint8"), cv.MORPH_CLOSE, kernel)
        _, blue = component(joined)
        blue &= blue_pixels
    sel = interior & blue.any(axis=0)
    x = x[sel]
    y = np.argmax(blue[:, x], axis=0)
    u = (x - center) / radius
    top, bow = fit_rail(1 - np.sqrt(1 - u * u), y - 0.5)
    x = np.arange(
        max(0, int(low_center - 0.88 * radius)),
        min(len(sel), int(low_center + 0.88 * radius)),
    )
    u = (x - low_center) / radius
    sag = 1 - np.sqrt(1 - u * u)
    expected = np.round(gy + gh + radius * (0.067 - 0.18 * sag)).astype(int)
    j = np.arange(-int(radius * 0.061), int(radius * 0.061))[:, None]
    y = np.clip(expected + j, 1, len(g) - 2)
    edge = (g[y - 1, x] - g[y + 1, x]) + 0.35 * (r[y - 1, x] - r[y + 1, x])
    bottom, drop = fit_rail(sag, y[edge.argmax(axis=0), np.arange(len(x))])
    if bottom <= top or not np.isfinite([top, bottom, bow, drop]).all():
        raise ValueError("Invalid label geometry")
    return center, low_center, radius, top, bottom, bow, drop


def track(frames):
    """Start with a rigid bottle. Register print features in its local coordinates."""
    raw = np.array([measure(frame) for frame in frames])
    height = raw[:, 4] - raw[:, 3]
    # For a zoom on an upright cylinder, a common aspect ratio
    # avoids turning a changing letter or chroma block into a pulse in scale.
    pose = smooth_motion(raw, period=14)
    h = pose[:, 4] - pose[:, 3]
    pose[:, 2] = h * np.median(raw[:, 2] / height)
    pose[:, 1] = pose[:, 0] + h * np.median((raw[:, 1] - raw[:, 0]) / height)
    pose[:, 5:7] = h[:, None] * np.median(raw[:, 5:7] / height[:, None], axis=0)
    return pose


def register_print(frames, poses):
    """Track stable features at multiple intervals in a common front view."""
    width, height = 400, 480
    local = []
    for frame, (cx, _, r, top, bottom, *_) in zip(frames, poses, strict=True):
        sx, sy = 2 * r / width, (bottom - top) / height
        m = np.array([[sx, 0, cx - r + (sx - 1) / 2], [0, sy, top + (sy - 1) / 2]])
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        plate = cv.warpAffine(
            gray,
            m,
            (width, height),
            flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REPLICATE,
        )
        # Suppress moving light while keeping stable printed contours.
        hp = plate.astype("f") - cv.GaussianBlur(plate.astype("f"), (0, 0), 4)
        local.append(np.clip(128 + 1.6 * hp, 0, 255).astype("uint8"))
    size = np.array([width, height])

    def stable_pairs():
        for a, b, x, y in matches(local):
            u, v = (x / size).T
            # Ignore mutable lettering in the lower panel and the tag.
            keep = (
                (v < 0.54)
                | ((u < 0.72) & (v < 0.62))
                | ((u > 0.46) & (u < 0.57))
                | ((v > 0.614) & (v < 0.68))
            )
            if keep.sum() >= 12:
                yield a, b, x[keep], y[keep]

    offsets = smooth_motion(solve(stable_pairs(), size, len(frames)), period=6)
    return preserve_contact(local, offsets)


def preserve_contact(images, offsets):
    """Recover fast rigid movement that a long smoothing window can suppress.

    Compare adjacent views after accounting for the fitted field. Accumulate
    only the missing similarity motion and reject slow optical-flow drift.
    """
    size = np.array(images[0].shape[::-1], float)
    center = size / 2
    motion = [np.zeros((3, 2))]
    for n, (first, last) in enumerate(zip(images, images[1:])):
        # Keep the rigid part of the print. Exclude the cap and hands.
        mask = np.zeros_like(first)
        mask[56:150, 58:342] = 255
        mask[164:245, 135:266] = 255
        mask[208:290, 20:74] = 255
        pts = cv.goodFeaturesToTrack(first, 160, 0.015, 6, mask=mask)
        if pts is None:
            raise ValueError("Missing registration features")
        end, ok, err = cv.calcOpticalFlowPyrLK(
            first, last, pts, None, winSize=(25, 25), maxLevel=2
        )
        good = (ok > 0) & (err < 25)
        x, y = pts[good] + 0.5, end[good] + 0.5
        if len(x) < 10:
            raise ValueError("Insufficient registration features")

        def stable(p, i):
            return p - (basis(p / size) @ offsets[i]) * size

        x, y = stable(x, n), stable(y, n + 1)
        # Robust small-angle fit of translation, scale and roll.
        a, b = (x - center).T
        system = np.zeros((len(x), 2, 4))
        system[:, 0, 0] = system[:, 1, 1] = 1
        system[:, 0, 2], system[:, 0, 3] = a, -b
        system[:, 1, 2], system[:, 1, 3] = b, a
        w = np.ones((len(x), 1))
        for _ in range(4):
            fit = np.linalg.lstsq(
                (system * w[:, :, None]).reshape(-1, 4),
                ((y - x) * w).ravel(),
                rcond=None,
            )[0]
            residual = (system @ fit) - (y - x)
            w = 1 / np.sqrt(1 + np.sum(residual**2, axis=1, keepdims=True) / 0.22**2)
        dx, dy, z, roll = fit
        step = np.array(
            [
                [dx, dy],
                [z * center[0], roll * center[0]],
                [-roll * center[1], z * center[1]],
            ]
        )
        motion.append(motion[-1] + step / size)
    correction = np.array(motion) - smooth_motion(motion, period=12)
    result = offsets.copy()
    result[:, :3] += correction
    return result


def gold_rules(frame, pose):
    """Measure the two thin gold rules independently in original pixel space."""
    cx, _, radius, top, bottom, bow, _ = pose
    h = bottom - top
    px = np.arange(frame.shape[1])
    u = (px + 0.5 - cx) / radius
    sag = 1 - np.sqrt(np.maximum(0.0, 1 - u * u))
    basis = np.stack([np.ones_like(u), u, sag, u * sag], axis=1)
    # Narrow highlights in the luma channel locate the rule even when the
    # blue paper is in shadow. Ignore letters at both ends and the crest.
    y0, y1 = max(0, int(top - 10)), min(frame.shape[0], int(top + 0.18 * h))
    gray = cv.cvtColor(frame[y0:y1], cv.COLOR_BGR2GRAY).astype("f")
    peaks = gray - cv.GaussianBlur(gray, (1, 0), 0, sigmaY=max(1.0, 0.004 * h))
    ys = np.arange(y0, y1)[:, None] + 0.5

    def fit(level, curvature):
        allowed = (u > -0.74) & (u < 0.762)
        if level > 0.05:
            allowed &= abs(u) > 0.31
        pred = top + level * h + (bow - curvature * h) * sag
        search = abs(ys - pred) < 0.013 * h
        rows = np.where(search, peaks, -1.0e3).argmax(axis=0)
        strength = peaks[rows, px]
        valid = allowed & (strength > 9) & (rows > 0) & (rows < len(gray) - 1)
        if valid.sum() < 40:
            raise ValueError("Insufficient gold rule contrast")
        i, j = rows[valid], px[valid]
        left, mid, right = peaks[i - 1, j], peaks[i, j], peaks[i + 1, j]
        dy = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 0.01)
        values = y0 + i + 0.5 + dy.clip(-0.5, 0.5)
        B = basis[valid]
        weights = np.ones(len(values))
        for _ in range(5):
            mat = (B.T * weights) @ B + np.diag([0, 0, 0.01, 0.4])
            coef = np.linalg.solve(mat, (B.T * weights) @ values)
            weights = 1 / (1 + ((values - B @ coef) / 0.55) ** 2)
        return coef

    return np.array([fit(0.022, 0.004), fit(0.088, 0.017)])


def band_color(frame, pose, rules):
    """Recover the blue paper and speculars from the gaps between gold strokes."""
    cx, _, radius = pose[:3]
    u = (np.arange(frame.shape[1]) + 0.5 - cx) / radius
    sag = 1 - np.sqrt(np.maximum(0.0, 1 - u * u))
    a, b = rules @ np.stack([np.ones_like(u), u, sag, u * sag])
    mid = np.linspace(0.12, 0.83, 26)[:, None]
    rows = np.rint(a + mid * (b - a) - 0.5).astype(int).clip(0, len(frame) - 1)
    samples = frame[rows, np.arange(len(u))].astype("f")
    # Gold has higher red and lower blue than the paper at the same x.
    idx = np.argsort(samples[:, :, 2] - 0.6 * samples[:, :, 0], axis=0)[:8]
    color = np.take_along_axis(samples, idx[:, :, None], axis=0).mean(0)
    # Solid strokes can cover every sample. Interpolate the unprinted
    # blue under lettering at either end from nearby gaps.
    clean = (
        (u > -0.955)
        & (u < 0.963)
        & ((u < -0.917) | (u > -0.765))
        & (color[:, 2] < color[:, 0] - 0.15 * 255)
    )
    if clean.any():
        for ch in range(3):
            color[:, ch] = np.interp(u, u[clean], color[clean, ch])
    color = cv.GaussianBlur(color[None, :, :], (0, 1), radius * 0.021)
    return np.rint(color[:, :, ::-1]).astype("uint8")


class Projector:
    def __init__(self, ctx, wrap, tag, panel, ends, debug=0):
        self.ctx = ctx
        self.program, self.triangle = material(ctx, debug, repair=True)
        self.art = []
        for image in (wrap, tag, panel, ends):
            tex = ctx.texture(image.shape[1::-1], 3, image.tobytes())
            tex.build_mipmaps()
            tex.anisotropy = min(8.0, ctx.max_anisotropy)
            self.art.append(tex)

    def project(self, frames, poses, scale, offsets, rule_tracks):
        h, w = frames[0].shape[:2]
        res = w * scale, h * scale
        source = self.ctx.texture((w, h), 3)
        blue = self.ctx.texture((w, 1), 3)
        target = self.ctx.simple_framebuffer(res, components=4)
        target.use()
        for j, tex in enumerate([source, *self.art[:3], blue, self.art[3]]):
            tex.repeat_x = tex.repeat_y = False
            tex.use(j)
            if f"iChannel{j}" in self.program:
                self.program[f"iChannel{j}"].value = j
        if "iResolution" in self.program:
            self.program["iResolution"].value = (*res, 1.0)
        for frame, pose, offset, rules in zip(
            frames, poses, offsets, rule_tracks, strict=True
        ):
            if "rules" in self.program:
                self.program["rules"].write(rules.astype("f").tobytes())
            if "iChannel4" in self.program:
                blue.write(band_color(frame, pose, rules).tobytes())
            self.program["registration"].write(offset.astype("f").tobytes())
            self.program["axisPx"].value = tuple(pose[:3])
            if "railsPx" in self.program:
                self.program["railsPx"].value = tuple(pose[3:])
            source.write(cv.cvtColor(frame, cv.COLOR_BGR2RGB).tobytes())
            self.triangle.render(vertices=3)
            yield np.frombuffer(target.read(components=3, alignment=1), "u1").reshape(
                res[1], res[0], 3
            )
        blue.release()
        source.release()
        target.release()


@contextmanager
def encode(path, w, h, fps):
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
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "13",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        yield process.stdin
    if process.returncode:
        raise RuntimeError(f"Encoding failed: {path}")


def repair(args):
    out = args.out
    if out.suffix.lower() != ".mp4":
        raise ValueError("Choose a new .mp4 output")
    tracks = out.with_suffix(".json")
    if out.exists() or tracks.exists():
        raise FileExistsError(f"Choose unused output paths: {out} and {tracks}")
    images = (
        artwork(args.wrap, (1920, 1080)),
        artwork(args.tag, (342, 204)),
        artwork(args.panel, (702, 450)),
        artwork(args.ends),
    )
    frames, fps = read_clip(args.video, args.start, args.count, args.crop)
    h, w = frames[0].shape[:2]
    poses = track(frames)
    rule_tracks = np.stack(
        [gold_rules(f, p) for f, p in zip(frames, poses, strict=True)]
    )
    # Preserve measured heave. Regularize only the tilt and curvature,
    # which are less certain beyond the ends of the central rules.
    rule_tracks[:, :, 1:] = smooth_motion(rule_tracks[:, :, 1:], period=7)
    offsets = register_print(frames, poses)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = context()
    try:
        projector = Projector(ctx, *images, debug=args.debug)
        with encode(out, 2 * w, 2 * h, fps) as pipe:
            for rgb in projector.project(frames, poses, 2, offsets, rule_tracks):
                pipe.write(rgb.tobytes())
    finally:
        ctx.release()
    with tracks.open("x") as file:
        json.dump(dict(poses=poses.tolist(), registration=offsets.tolist()), file)
    print(f"Wrote {len(frames)} frames to {out} and tracks to {tracks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in [
        ("video", "Constant-frame-rate video of a single shot"),
        ("wrap", "1920x1080 projected artwork"),
        ("tag", "342x204 light-on-red patch"),
        ("panel", "702x450 light-on-green patch"),
        ("ends", "RGB coverage map for left (red) and right (green) banner lettering"),
        ("out", "New .mp4 file for the silent 2x render"),
    ]:
        parser.add_argument("--" + name, type=Path, required=True, help=help_text)
    parser.add_argument(
        "--start", type=int, default=0, help="Zero-based first input frame"
    )
    parser.add_argument(
        "--count", type=int, help="Frames to process (default through end)"
    )
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--debug", type=int, choices=[0, 1, 5, 6], default=0)
    args = parser.parse_args()
    cv.setNumThreads(1)
    repair(args)


if __name__ == "__main__":
    main()
