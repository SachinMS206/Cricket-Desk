"""Find both cameras from the pitch markings: python tracking/calibrate.py FRAMES_FOLDER"""

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

import clip
from camera import follow, ground, project, same

LOGOS = [(35, 190, 85, 365), (30, 180, 1755, 1855)]


def detect_people(folder):
    from ultralytics import YOLO

    model, out = YOLO("yolo11m.pt"), {}
    for i in range(clip.FIRST_SHOT[0], clip.SECOND_SHOT[1] + 1):
        found = model.predict(f"{folder}/f{i:04d}.jpg", imgsz=1280, conf=0.12, classes=[0], verbose=False)[0]
        out[i] = [[*map(float, b.xyxy[0]), float(b.conf)] for b in found.boxes]
    return out


def match_frames(folder, people):
    """Match grass texture between neighbouring frames, with players and graphics masked out."""
    sift = cv2.SIFT_create(6000, contrastThreshold=0.004, edgeThreshold=20)
    matcher, pairs = cv2.BFMatcher(), {}

    def describe(i):
        gray = cv2.cvtColor(cv2.imread(f"{folder}/f{i:04d}.jpg"), cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        mask[985:] = mask[:8] = 0
        for y0, y1, x0, x1 in LOGOS:
            mask[y0:y1, x0:x1] = 0
        for x0, y0, x1, y1, _ in people[i]:
            mask[max(0, int(y0) - 14) : int(y1) + 14, max(0, int(x0) - 14) : int(x1) + 14] = 0
        gray = cv2.createCLAHE(6, (12, 8)).apply(gray)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        keys, d = sift.detectAndCompute(small, cv2.resize(mask, (960, 540), interpolation=cv2.INTER_NEAREST))
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
        return np.float32([k.pt for k in keys]) * 2 + 0.5, d.astype(np.float32)

    for first, last in (clip.FIRST_SHOT, clip.SECOND_SHOT):
        before = describe(first)
        for i in range(first, last):
            after = describe(i + 1)
            near = matcher.knnMatch(before[1], after[1], k=2)
            good = np.array([(a.queryIdx, a.trainIdx) for a, b in near if a.distance < 0.82 * b.distance])
            p, q = before[0][good[:, 0]], after[0][good[:, 1]]
            _, inlier = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 2.5, maxIters=8000, confidence=0.9999)
            inlier = inlier.ravel() > 0
            pairs[(i, i + 1)] = p[inlier], q[inlier]
            before = after
    return pairs


def crease_lines(folder):
    """Points along the two popping creases in the wide camera, which run far beyond the pitch."""
    image = cv2.imread(f"{folder}/f{clip.SECOND_SHOT[0]:04d}.jpg", 0).astype(np.float32)
    image, out = cv2.GaussianBlur(image, (0, 0), 1.2), []
    far = (range(800, 1480, 60), lambda x: 535 + (x - 700) * 0.0085, 18.90)
    near = (range(560, 1580, 60), lambda x: 913 + (x - 500) * 0.0145, 1.22)
    for columns, guess, y in (far, near):
        for x in columns:
            top = int(guess(x)) - 9
            strip = image[top : top + 19, x - 25 : x + 26].mean(1)
            strip = strip - np.median(strip)
            k = int(strip.argmax())
            if strip[k] > 4 and 0 < k < 18:
                a, b, c = strip[k - 1 : k + 2]
                out.append((x, top + k + 0.5 * (a - c) / (a - 2 * b + c), y))
    return np.array(out)


def solve_first(points):
    pixels, world = (np.array(v, float) for v in zip(*points))
    miss = lambda v: (project(same(v[3:], len(world)), v[:3], world) - pixels).ravel()
    best = None
    for height in (8, 15, 25):
        for distance in (40, 70, 100):
            zoom = np.log(520 / 2.64 * (distance + 18.9))
            start = [0, -distance, height, 0, np.arctan2(height, distance + 10), 0, zoom]
            r = least_squares(miss, start, x_scale=[1, 10, 5, 0.01, 0.01, 0.01, 0.1], max_nfev=500)
            if best is None or r.cost < best.cost:
                best = r
    return best.x[:3], best.x[3:]


def solve_second(points, shared, lines, near, start, rng=None):
    """The wide camera sees only part of the pitch, so zoom and distance can trade off. Two points
    seen by both cameras, and the fact that broadcast cameras stand together, settle it."""
    pixels = np.array([p for p, _ in points + shared], float)
    world = np.array([w for _, w in points + shared], float)
    sigma = np.array([[3, 2]] * len(points) + [[7, 5], [10, 6]], float)
    lines = lines.copy()
    if rng is not None:
        pixels = pixels + rng.normal(size=pixels.shape) * sigma
        near = near + rng.normal(size=3) * [3, 5, 1.5]
        far = lines[:, 2] > 10
        lines[:, 1] += rng.normal(0, 0.8, len(lines)) + np.where(far, rng.normal(), rng.normal())

    def miss(v):
        position, pose = v[:3], v[3:]
        a = (project(same(pose, len(world)), position, world) - pixels) / sigma
        on = ground(same(pose, len(lines)), position, lines[:, :2])
        on[:, 1] = lines[:, 2]
        b = (project(same(pose, len(lines)), position, on) - lines[:, :2])[:, 1] / 2.5
        return np.r_[a.ravel(), b, (position - near) / [3, 5, 1.5]]

    r = least_squares(miss, start, x_scale=[1, 10, 5, 0.01, 0.01, 0.01, 0.1], max_nfev=2000)
    return r.x[:3], r.x[3:]


def solve(matches, lines, rng=None, reference=None):
    """Both cameras. With `rng`, every measurement is disturbed by its likely error first."""
    points = clip.FIRST_POINTS
    if rng is not None:
        points = [(np.add(p, rng.normal(0, 1.5, 2)), w) for p, w in points]
    position1, pose = solve_first(points)
    a, b = clip.FIRST_SHOT
    ref1, ref2 = reference["poses1"] if reference else None, reference["poses2"] if reference else None
    mid = clip.FIRST_REFERENCE
    sample = dict(rng=rng, sample=160)
    poses1 = follow(pose, list(range(mid, a - 1, -1)), matches, ref1, **sample)
    poses1.update(follow(pose, list(range(mid, b + 1)), matches, ref1, **sample))
    shared = []
    for (pixel, wide), error in zip(clip.SHARED, (4, 6)):
        pixel = np.array(pixel, float) + (rng.normal(0, error, 2) if rng is not None else 0)
        shared.append((wide, ground(poses1[b], position1, pixel)))
    start = np.r_[position1, -0.06, 0.13, 0, np.log(18000)]
    if reference:
        start = np.r_[reference["position2"], ref2[clip.SECOND_SHOT[0]]]
    position2, pose = solve_second(clip.SECOND_POINTS, shared, lines, position1, start, rng)
    poses2 = follow(pose, list(range(clip.SECOND_SHOT[0], clip.SECOND_SHOT[1] + 1)), matches, ref2, **sample)
    return dict(position1=position1, poses1=poses1, position2=position2, poses2=poses2)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    saved = folder / "people.json"
    people = {int(k): v for k, v in json.loads(saved.read_text()).items()} if saved.exists() else detect_people(folder)
    saved.write_text(json.dumps(people))
    matches, lines = match_frames(folder, people), crease_lines(folder)
    cameras = solve(matches, lines)
    (folder / "matches.pkl").write_bytes(pickle.dumps((matches, lines)))
    (folder / "cameras.pkl").write_bytes(pickle.dumps(cameras))
    for k in (1, 2):
        x, y, z = cameras[f"position{k}"]
        print(f"camera {k}: {-y:.1f} m behind the bowler's stumps, {z:.1f} m up")
