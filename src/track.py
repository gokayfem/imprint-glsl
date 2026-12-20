"""Product space registration. No drawing occurs here."""

import itertools
import os

import cv2 as cv
import numpy as np
from scipy.interpolate import PchipInterpolator

from media import REV, ROOT, frames, masks, matrix, save_map
from motion import smooth_motion


def component(m):
    c = max(
        cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0],
        key=cv.contourArea,
    )
    return c[:, 0, :].astype(float)


def body(i, im, mask):
    # Fit the two rails, not the principal axis of a tapered silhouette.
    if i == 4:
        hsv = cv.cvtColor(im, cv.COLOR_BGR2HSV)
    xy = component(mask)
    ctr = xy.mean(0)
    v = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    if v[1] < 0:
        v = -v
    for _ in range(4):
        u = np.array([v[1], -v[0]])
        x, y = (xy - ctr) @ u, (xy - ctr) @ v
        top, bottom = np.percentile(y, [1, 99])
        inliers = (y > top + (bottom - top) * 0.15) & (
            y < bottom - (bottom - top) * (0.24 if i == 4 else 0.14)
        )

        def rail(s, x=x, y=y, inliers=inliers):
            k = inliers & (s * x > 0)
            a, b = np.polyfit(y[k], x[k], 1)
            ok = k & (abs(a * y + b - x) < 4)
            return np.polyfit(y[ok], x[ok], 1)

        (a, left), (b, r) = rail(-1), rail(1)
        ctr += u * (left + r) * 0.5
        v += u * (a + b) * 0.5
        v /= np.linalg.norm(v)
    half = (r - left) * 0.5
    if i == 4:
        # Texture covers the blue shoulder through the seam.
        top = np.percentile(y, 3)
        xs, ys = np.meshgrid(
            np.linspace(-half * 0.54, half * 0.54, 50), np.arange(400, 720)
        )
        uv = ctr + u * xs[:, :, None] + v * (top + ys[:, :, None])
        sat = cv.remap(hsv[:, :, 1], uv.astype("f"), None, cv.INTER_LINEAR)
        bottom = top + 400 + np.argmax(np.median(sat, axis=1) < 155)
    return np.array(
        [
            ctr + v * t + u * xx
            for t, xx in [(top, -half), (top, half), (bottom, half), (bottom, -half)]
        ]
    )


def screw(im, guess):
    x, y = np.rint(guess).astype(int)
    roi = im[y - 23 : y + 24, x - 23 : x + 24]
    dark = (roi[:, :, 2] < 105).astype(np.uint8)
    contours = cv.findContours(dark, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    pts = [c for c in contours if 220 < cv.contourArea(c) < 1000]
    if not pts:
        raise ValueError(guess)
    return np.array(cv.fitEllipse(max(pts, key=cv.contourArea))[0]) + [x - 23, y - 23]


def carton(im, m):
    # Inside fold has higher reflectance than the side wall. Separate it from the silhouette.
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(float)
    profile = np.median(g[180:515], axis=0)
    left = 310 + np.argmax(np.diff(profile[310:390])) + 0.5
    right = (
        555 + np.where(profile[555:] < 0.77 * np.median(profile[500:545]))[0][0] - 0.5
    )
    top = np.median(np.argmax(m[:, 385:570], axis=0)) + 6.0
    ys = 719 - np.argmax(m[::-1, 430:570], axis=0)
    a, b = np.polyfit(np.arange(430, 570), ys, 1)
    return [
        [left, top + 1],
        [right, top - 1],
        [right, a * right + b],
        [left + 1.2, a * left + b],
    ]


def bottle(n, im, m):
    # On glass the right bevel moves independently of the outer silhouette.
    keys = [0, 20, 40, 60, 80, 100, 119]

    def interp(val):
        return float(PchipInterpolator(keys, val)(n))

    left = np.median(np.argmax(m[330:531], axis=1))
    r = interp([619, 614, 609, 602, 594, 587, 577])
    # Track physical glass edges, excluding the moving refracted image of
    # the liquid. Keys only bound the search around the right front bevel.
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    row = np.median(gray[321:429], axis=0)
    row = cv.GaussianBlur(row[None], (5, 1), 0.85)[0]
    fall = row[:-1] - row[1:]

    def falling_edge(guess):
        start = round(guess) - 4
        # Keep the second reflection to the right of the bevel out of the fit.
        peak = start + np.argmax(fall[start : start + 7])
        a, b, c = fall[peak - 1 : peak + 2]
        offset = 0.5 * (c - a) / max(2 * b - a - c, 1e-6)
        return peak + 0.5 + np.clip(offset, -0.5, 0.5)

    left = falling_edge(left)
    r = falling_edge(r)
    return [
        [left, 270],
        [r, 273],
        [r + 1, interp([623, 625, 628, 630, 631, 631, 630])],
        [left + 1, interp([604, 604, 604, 603, 602, 601, 599])],
    ]


ROLL_HEIGHT = 540


def roll(fr, q):
    # Residual roll around the long axis is observable in condensation.
    base = np.float32([[0, 0], [220, 0], [220, ROLL_HEIGHT], [0, ROLL_HEIGHT]])
    rect = cv.warpPerspective(fr, matrix(q, base), (220, ROLL_HEIGHT))
    return cv.cvtColor(rect, cv.COLOR_BGR2GRAY)


def residual(samples):
    d = []
    for a, b in itertools.pairwise(samples):
        m = np.zeros_like(a)
        m[62:484, 40:180] = 255
        p = cv.goodFeaturesToTrack(a, 300, 0.006, 7, mask=m, blockSize=5)
        r, ok, err = cv.calcOpticalFlowPyrLK(
            a, b, p, None, winSize=(19, 19), maxLevel=2
        )
        back, ok2, _ = cv.calcOpticalFlowPyrLK(
            b, a, r, None, winSize=(19, 19), maxLevel=2
        )
        valid = (ok * ok2 > 0) & (err < 13) & (np.linalg.norm(p - back, axis=2) < 0.35)
        x0, y0 = p[valid].T
        x1, y1 = r[valid].T
        dx = np.arcsin(np.clip((x1 - 110) / 110, -1, 1)) - np.arcsin((x0 - 110) / 110)
        # Robust local spin estimates in four bands constrain the orientation of the long axis.
        edges = np.linspace(62, 484, 5)
        bands = [
            np.median(dx[(y0 >= a0) & (y0 < a1)])
            for a0, a1 in itertools.pairwise(edges)
        ]
        slope = np.polyfit(
            (edges[:-1] + edges[1:]) / (2 * ROLL_HEIGHT) - 0.5, bands, 1
        )[0]
        d.append([np.median(dx), np.median(y1 - y0), np.nan_to_num(slope)])
    return np.vstack([np.zeros(3), np.cumsum(np.array(d), axis=0)])


if __name__ == "__main__":
    os.chdir(ROOT)
    cv.setNumThreads(2)
    for i in range(1, 6):
        qs = []
        frs = []
        q = np.float64([[183, 324], [660, 146], [757, 400], [277, 580]])
        for (n, im), mask in zip(frames(i), masks(i)):
            if i in (1, 4):
                q = body(i, im, mask)
                frs.append(im)
            elif i == 3:
                q = np.array([screw(im, xy) for xy in q])
            elif i == 2:
                q = bottle(n, im, mask)
            else:
                q = carton(im, mask)
            qs.append(q)
        # The tube swings quickly through its midpoint. Preserve that turn
        # while suppressing quantization of the mask and edge measurements.
        smooth = smooth_motion(qs, period=16 if i == 4 else 30)
        err = np.linalg.norm(smooth - qs, axis=2)
        print(
            i,
            "raw residual median and max",
            np.percentile(err, [50, 100]),
            "max delta",
            np.abs(np.diff(smooth, axis=0)).max(),
        )
        print(smooth[[0, 60, 119]].round(1))
        if i in (1, 4):
            samples = [roll(f, q) for f, q in zip(frs, smooth)]
            r = residual(samples)
            print("flow", r[::10].round(3), r[-1])
            # The droplets also measure motion along the axis. Recover the
            # small vertical shifts that the silhouette alone misses, in
            # input pixels along the rotated product, before fitting the rims.
            axial = smooth_motion(r[:, 1], period=11 if i == 4 else 30)
            axial -= (axial[0] + axial[-1]) / 2
            axis = (smooth[:, 3] - smooth[:, 0]) / ROLL_HEIGHT
            smooth += axial[:, None, None] * axis[:, None, :]
            spin, shear = smooth_motion(r[:, [0, 2]]).T
            shear -= 0.5 * (shear[0] + shear[-1])
            save_map(i, "shear", shear.round(7).tolist())
            save_map(i, "spin", (spin - (spin[0] + spin[-1]) / 2).round(7).tolist())
            np.savetxt(REV / f"{i}-flow.txt", r)
            cv.imwrite(
                str(REV / f"{i}-flow.jpg"), np.hstack(samples[::20] + [samples[-1]])
            )
            del samples, frs
        save_map(i, "track", smooth.round(5).tolist())
