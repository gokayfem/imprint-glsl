"""Bind the print to features on the original, unprinted surface."""

import cv2 as cv
import numpy as np
from scipy import sparse

from media import frames, read_map, save_map, tracks
from motion import smooth_motion
from projection import SIZES, TEXTURED, basis, positions


def rectify(i, stride=1):
    """Remove the coarse pose and curvature so only surface slip remains."""
    w, h = SIZES[i]
    x, y = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    spin = read_map(i, "spin") if i in (1, 4) else np.zeros(120)
    images = []
    for (n, im), q in zip(frames(i), tracks(i), strict=True):
        if n % stride:
            continue
        coords = positions(i, q, spin[n], x, y, n, registered=False)
        raw = cv.remap(im, ((coords - 0.5) * 0.5).astype("f"), None, cv.INTER_CUBIC)
        # Suppress moving illumination, retaining grain and droplet edges.
        gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY).astype("f")
        texture = gray - cv.GaussianBlur(gray, (0, 0), 4.0)
        images.append(np.clip(128 + 6 * texture, 0, 255).astype("uint8"))
    return images


def matches(images):
    h, w = images[0].shape
    mask = np.zeros((h, w), np.uint8)
    mask[int(0.11 * h) : int(0.91 * h), int(0.09 * w) : int(0.91 * w)] = 255
    options = {"winSize": (19, 19), "maxLevel": 2}
    # Short links constrain turns. Longer links prevent local flow errors
    # from accumulating over the shot as features enter and leave view.
    for a, first in enumerate(images):
        p = cv.goodFeaturesToTrack(first, 320, 0.007, 6, mask=mask, blockSize=5)
        if p is None:
            continue
        for step in (3, 13, 25):
            b = a + step
            if b >= len(images):
                continue
            last = images[b]
            r, ok, err = cv.calcOpticalFlowPyrLK(first, last, p, None, **options)
            back, ok2, _ = cv.calcOpticalFlowPyrLK(last, first, r, None, **options)
            valid = (
                (ok * ok2 > 0) & (err < 25) & (np.linalg.norm(p - back, axis=2) < 0.65)
            )
            x = p[valid] + 0.5
            delta = r[valid] - p[valid]
            if len(x) < 12:
                continue
            keep = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) < 2.5
            if keep.sum() >= 12:
                yield a, b, x[keep], (x + delta)[keep]


def solve(pairs, size, count):
    """Make both observations of each feature address the same die coordinate."""
    columns, weights, offsets = [], [], []
    for a, b, x, y in pairs:
        cols = np.r_[6 * a + np.arange(6), 6 * b + np.arange(6)]
        columns.append(np.tile(cols, (len(x), 1)))
        weights.append(np.c_[-basis(x / size), basis(y / size)])
        offsets.append(y - x)
    if not offsets:
        raise ValueError("No reliable surface correspondences")
    delta = np.vstack(offsets)
    system = sparse.csr_matrix(
        (
            np.vstack(weights).ravel(),
            np.vstack(columns).ravel(),
            np.arange(len(delta) + 1) * 12,
        ),
        shape=(len(delta), 6 * count),
    )
    # Pin the middle frame to the designed placement. Favor translation
    # over bending in areas with few visible features.
    prior = np.tile([0.01, 0.12, 0.12, 1.0, 2.0, 2.0], count)
    prior.reshape(count, 6)[count // 2] = 1e5
    accel = sparse.csr_matrix(np.diff(np.eye(count), 2, axis=0))
    reg = sparse.diags(prior) + 10 * sparse.kron(accel.T @ accel, sparse.eye(6))
    # Robustly discount droplets that roll, glints, and reflections.
    confidence = np.ones(len(delta))
    for _ in range(4):
        weighted = system.T.multiply(confidence).tocsr()
        coeff = sparse.linalg.spsolve(weighted @ system + reg, weighted @ delta)
        error = system @ coeff - delta
        confidence = 1 / (1 + np.sum(error**2, axis=1) / 0.45**2)
    return coeff.reshape(count, 6, 2) / size


def register(i):
    images = rectify(i)
    raw = solve(matches(images), SIZES[i], len(images))
    # Keep the quick tube swing. The nearly featureless drive and paper
    # have slower moves, so more frames can inform each correction.
    result = smooth_motion(raw, period={1: 18, 3: 18, 4: 14, 5: 28}[i])
    save_map(i, "registration", result.round(9).tolist())


if __name__ == "__main__":
    cv.setNumThreads(2)
    for shot in TEXTURED:
        register(shot)
