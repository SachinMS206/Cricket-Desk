"""Follow the ball: python tracking/ball.py FRAMES_FOLDER   (after calibrate.py)"""

import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

import clip
from camera import ground, project


def redness(folder, i):
    """How much redder and darker each pixel is than its surroundings."""
    lab = cv2.cvtColor(cv2.imread(f"{folder}/f{i:04d}.jpg"), cv2.COLOR_BGR2LAB).astype(np.float32)
    light, red = lab[..., 0], lab[..., 1]
    score = cv2.GaussianBlur(red, (0, 0), 1.5) - cv2.blur(red, (41, 41))
    dark = cv2.blur(light, (41, 41)) - cv2.GaussianBlur(light, (0, 0), 1.5)
    score = score + 0.15 * np.clip(dark, 0, 60)
    score[985:] = -9
    if i >= 236:  # the pink rope is in view and is brighter than the ball
        score = np.where(cv2.GaussianBlur(light, (0, 0), 1.2) > 112, 0, score)
    return score


def strongest(score, centre, radius):
    x, y = centre
    x0, y0 = max(0, int(x - radius)), max(0, int(y - radius))
    window = score[y0 : int(y + radius) + 1, x0 : int(x + radius) + 1]
    row, col = np.unravel_index(window.argmax(), window.shape)
    row, col = np.clip(row + y0, 5, score.shape[0] - 6), np.clip(col + x0, 5, score.shape[1] - 6)
    patch = score[row - 5 : row + 6, col - 5 : col + 6].clip(0)
    patch = np.where(patch > 0.35 * patch.max(), patch, 0)
    if patch.sum() == 0:
        return np.array([col, row], float), 0.0
    dy, dx = np.mgrid[-5:6, -5:6]
    centre = np.array([col + (patch * dx).sum() / patch.sum(), row + (patch * dy).sum() / patch.sum()])
    return centre, float(score[row, col])


def delivery(folder):
    found, last, step = {}, np.array(clip.BALL_START[85], float), np.zeros(2)
    for i in [f for f in clip.FRAMES if 85 <= f <= 97]:
        score = redness(folder, i)
        at, strength = strongest(score, last + step, 25 if i == 85 else 30)
        if strength < 15:  # it has bounced
            at, strength = strongest(score, last, 75)
        if strength < 9:
            continue
        step = at - last if i > 85 else np.array([15.0, 25.0])
        last = found[i] = at
    return found


def shot(folder, cameras):
    """Predict along the ground, look nearby, and widen the search after a bounce."""
    found, path, last = {}, [], None
    for i in [f for f in clip.FRAMES if f >= clip.SECOND_SHOT[0]]:
        score, pose = redness(folder, i), cameras["poses2"][i]
        if not path:
            guess, radius = np.array(clip.BALL_START[114], float), 20
        else:
            if len(path) == 1:
                here = path[-1] + np.array([-0.7, -0.9])
            else:
                back = min(len(path) - 1, 5)
                gap = i - last - (i - 1 in clip.REPEATS)
                here = path[-1] + (path[-1] - path[-1 - back]) / back * gap
            guess = project(pose, cameras["position2"], np.r_[here, 0.0])
            radius = 40 if len(path) < 4 else 25
        if not (5 < guess[0] < 1915 and 5 < guess[1] < 980):
            break
        at, strength = strongest(score, guess, radius)
        if strength < 12:
            at, strength = strongest(score, guess, 95 if i < 200 else 60)
        if strength < 9:
            continue
        path.append(ground(pose, cameras["position2"], at)[:2])
        found[i], last = at, i
    return found


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    cameras = pickle.loads((folder / "cameras.pkl").read_bytes())
    ball = {**delivery(folder), **shot(folder, cameras)}
    (folder / "ball.pkl").write_bytes(pickle.dumps({i: p for i, p in ball.items() if i <= clip.LAST}))
    print("ball found in", len(ball), "frames")
