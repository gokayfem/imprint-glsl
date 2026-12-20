"""Offline smoothing for the five continuous, 24 fps product shots."""

import numpy as np


def smooth_motion(samples, period=30):
    """Fit all frames together, penalizing changes in acceleration.

    The third difference leaves constant velocity and acceleration untouched.
    Set the penalty for half gain at the given period in frames. The symmetric
    solve uses both sides of each frame without padding or delaying the motion.
    """
    values = np.asarray(samples, dtype=float)
    n = len(values)
    d3 = np.diff(np.eye(n), n=3, axis=0)
    penalty = (2 * np.sin(np.pi / period)) ** -6
    system = np.eye(n) + penalty * (d3.T @ d3)
    return np.linalg.solve(system, values.reshape(n, -1)).reshape(values.shape)
