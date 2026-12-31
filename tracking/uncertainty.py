"""How sure are we? python tracking/uncertainty.py FRAMES_FOLDER [samples]   (after ball.py)

Solves both cameras hundreds of times, disturbing every measurement by its likely error. Gravity then
weights the solves: a ball in flight must fall at the right rate. The speed gun, a fielder seen by both
cameras and the distance to the rope are left out of the fit, so they stay fair tests.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import clip
from calibrate import solve
from camera import ground, ray
from forecast import AIR, RADIUS

SPEED_GUN = 138.2
SLIP = {96: (377.0, 78.0), 114: (1559.5, 231.0)}  # the slip fielder's feet in each camera


def shot_path(cameras, ball, start):
    """Distance along the ground and height for every sighting. The ball runs straight, so each line
    of sight meets the upright plane through its path at one point."""
    position, poses = cameras["position2"], cameras["poses2"]
    rolling = [ground(poses[i], position, ball[i], RADIUS)[:2] for i in clip.FRAMES if 185 <= i <= 252 and i in ball]
    along = np.mean(rolling[-8:], 0) - start
    along /= np.linalg.norm(along)
    normal = np.array([-along[1], along[0], 0])
    frames = [i for i in clip.FRAMES if clip.SECOND_SHOT[0] <= i <= 255 and i in ball]
    path = []
    for i in frames:
        d = ray(poses[i], ball[i])
        p = position + d * (((np.r_[start, 0] - position) @ normal) / (d @ normal))
        path.append(((p[:2] - start) @ along, p[2]))
    return frames, np.array(path), along, np.linalg.norm(rolling[-1] - np.array([0, 10.06]))


def fall_rate(frames, path):
    out = []
    for a, b in ((114, 128), (131, 144)):
        keep = [k for k, i in enumerate(frames) if a <= i <= b]
        out.append(-2 * np.polyfit([clip.TIME[frames[k]] for k in keep], path[keep, 1], 2)[0])
    return np.mean(out)


def bounce(cameras, ball):
    """Where and when the delivery pitched, from how its line of sight meets the ground before and after."""
    y = lambda i: ground(cameras["poses1"][i], cameras["position1"], ball[i], RADIUS)[1]
    falling, rising = y(95) - y(93), y(97) - y(96)
    part = np.clip((y(96) - rising - y(95)) / (falling - rising), 0, 1)
    return y(95) + falling * part, clip.TIME[95] + 0.04 * part


def delivery_speed(where, when, release_fraction, release_y):
    """Release speed in km/h that covers the distance to the bounce in the time taken, with air drag."""
    seconds = when - (clip.TIME[84] + 0.04 * release_fraction)
    return (np.exp(AIR * (where - release_y)) - 1) / (AIR * seconds) * 3.6


def one(seed):
    rng = np.random.default_rng(seed)
    cameras = solve(MATCHES, LINES, rng, REFERENCE)
    start = np.array(clip.CONTACT_POINT) + rng.normal(0, 0.12, 2)
    frames, path, _, rope = shot_path(cameras, BALL, start)
    where, when = bounce(cameras, BALL)
    speeds = [delivery_speed(where, when, rng.uniform(), rng.normal(1.6, 0.25)) for _ in range(40)]
    slip = [ground(cameras[f"poses{k}"][i], cameras[f"position{k}"], SLIP[i])[:2] for k, i in ((1, 96), (2, 114))]
    return dict(
        fall=fall_rate(frames, path), rope=rope, path=path, speeds=speeds, slip=np.linalg.norm(slip[0] - slip[1])
    )


def weighted(values, w):
    order = np.argsort(values)
    return np.interp([0.05, 0.5, 0.95], np.cumsum(w[order]), np.asarray(values)[order])


def setup(folder):
    global MATCHES, LINES, REFERENCE, BALL
    MATCHES, LINES = pickle.loads((folder / "matches.pkl").read_bytes())
    REFERENCE = pickle.loads((folder / "cameras.pkl").read_bytes())
    BALL = pickle.loads((folder / "ball.pkl").read_bytes())


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with Pool(initializer=setup, initargs=(folder,)) as pool:
        runs = pool.map(one, range(int(sys.argv[2]) if len(sys.argv) > 2 else 400), chunksize=4)
    fall = np.array([r["fall"] for r in runs])
    w = np.exp(-0.5 * ((fall - 9.6) / 0.5) ** 2)
    w /= w.sum()
    show = lambda name, v: print(f"{name}: {v[1]:.2f}  (90% range {v[0]:.2f} to {v[2]:.2f})")
    show("rope to middle of the pitch, m", weighted([r["rope"] for r in runs], w))
    show("bat to rope, m", weighted([r["path"][-1, 0] for r in runs], w))
    show("gap between cameras for the slip fielder, m", weighted([r["slip"] for r in runs], w))
    show("delivery speed, km/h", np.percentile([s for r in runs for s in r["speeds"]], [5, 50, 95]))
    print(f"TV speed gun: {SPEED_GUN} km/h")
