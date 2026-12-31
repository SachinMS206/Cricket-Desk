"""A broadcast camera: fixed position, with pan, tilt, roll and zoom changing every frame.

A pose is [pan, tilt, roll, log focal length]. Fitting this physical model is far steadier than
fitting a free homography to each frame.
"""

import numpy as np
from scipy.optimize import least_squares

WIDTH, HEIGHT = 1920, 1080


def rotation(pose):
    pan, tilt, roll = pose[..., 0], pose[..., 1], pose[..., 2]
    cp, sp, ct, st = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt)
    cr, sr = np.cos(roll)[..., None], np.sin(roll)[..., None]
    forward = np.stack([sp * ct, cp * ct, -st], -1)
    right = np.stack([cp, -sp, 0 * pan], -1)
    down = np.cross(forward, right)
    return np.stack([cr * right + sr * down, -sr * right + cr * down, forward], -2)


def project(pose, position, points):
    """World points to pixels."""
    c = np.einsum("...ij,...j->...i", rotation(pose), points - position)
    f = np.exp(pose[..., 3])
    return np.stack([WIDTH / 2 + f * c[..., 0] / c[..., 2], HEIGHT / 2 + f * c[..., 1] / c[..., 2]], -1)


def ray(pose, pixels):
    """Direction in the world that each pixel looks along."""
    f = np.exp(pose[..., 3])
    d = np.stack([(pixels[..., 0] - WIDTH / 2) / f, (pixels[..., 1] - HEIGHT / 2) / f, np.ones(pixels.shape[:-1])], -1)
    return np.einsum("...ji,...j->...i", rotation(pose), d)


def ground(pose, position, pixels, height=0.0):
    """Where the line of sight through a pixel meets a level plane."""
    d = ray(pose, np.asarray(pixels, float))
    return position + d * ((height - position[2]) / d[..., 2])[..., None]


def same(pose, n):
    return np.broadcast_to(pose, (n, 4))


def next_pose(pose, guess, before, after):
    """Pose in the next frame, from points matched between the two. Only rotation and zoom matter."""
    d = ray(same(pose, len(before)), before)
    miss = lambda p: (project(same(p, len(before)), np.zeros(3), d) - after).ravel()
    return least_squares(miss, guess, loss="soft_l1", x_scale=[1e-3, 1e-3, 1e-2, 1e-2], max_nfev=40).x


def follow(pose, frames, matches, reference=None, rng=None, sample=600):
    """Carry a pose along `frames` in order. With `rng`, matches are resampled to show uncertainty."""
    poses = {frames[0]: pose}
    for a, b in zip(frames, frames[1:]):
        x, y = matches[(a, b)] if (a, b) in matches else matches[(b, a)][::-1]
        if rng is not None:
            pick = rng.integers(0, len(x), min(sample, len(x)))
            x, y = x[pick], y[pick]
        guess = poses[a] + (reference[b] - reference[a] if reference else 0)
        poses[b] = next_pose(poses[a], guess, x, y)
    return poses
