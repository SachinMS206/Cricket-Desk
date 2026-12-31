"""Live chance that a hit ball reaches the boundary rope, using only sightings up to each moment.

    python tracking/forecast.py              forecast for the tracked shot
    python tracking/forecast.py --calibrate  also test it on 1,000 simulated shots

A particle filter keeps thousands of possible versions of the shot. Each has its own position, speed,
bounce and grass drag. Versions that disagree with the next sighting die out. The forecast is the
share of the survivors that would reach the rope.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

AIR = 0.0069  # air drag on a cricket ball, per metre
RADIUS = 0.036
NOISE_S, NOISE_Z = 0.10, 0.06  # tracking noise in metres
FIRST = 5  # sightings used to start the filter
SHOT = Path(__file__).with_name("shot.json")

S, Z, VS, VZ, ROLLING = range(5)
GRASS, DRAG, GRAVITY, KEEP, BOUNCE = range(5)


def prior(n, rng):
    """What could be true before seeing the shot. Grass drag comes from published turf tests."""
    return np.stack(
        [
            np.exp(rng.normal(np.log(0.8), 0.5, n)),  # grass drag, m/s2 (tests: 0.45 to 1.5)
            AIR + np.exp(rng.normal(np.log(0.004), 0.7, n)),  # drag that grows with speed
            rng.normal(9.6, 0.6, n),  # gravity, blurred by spin lift
            rng.normal(0.75, 0.10, n).clip(0.4, 0.98),  # speed kept on a hard bounce
            rng.normal(0.55, 0.12, n).clip(0.15, 0.85),  # height kept on a bounce
        ],
        1,
    )


def move(x, theta, dt, rng, h=0.01):
    steps = max(1, round(dt / h))
    h = dt / steps
    for _ in range(steps):
        rolling, v = x[:, ROLLING] > 0, x[:, VS]
        slow = np.where(rolling, theta[:, GRASS] + theta[:, DRAG] * v * v, AIR * v * v)
        x[:, S] += v * h
        x[:, VS] = np.maximum(0, v - slow * h * (v > 0))
        air = ~rolling
        x[air, Z] += x[air, VZ] * h
        x[air, VZ] -= theta[air, GRAVITY] * h
        hit = air & (x[:, Z] < RADIUS) & (x[:, VZ] < 0)
        n = hit.sum()
        if n:
            x[hit, Z] = RADIUS
            x[hit, VZ] *= -(theta[hit, BOUNCE] * (1 + rng.normal(0, 0.1, n))).clip(0.05, 0.95)
            glance = np.clip(1 - np.abs(x[hit, VZ]) / 2, 0, 0.8)
            keep = theta[hit, KEEP] + (1 - theta[hit, KEEP]) * glance + rng.normal(0, 0.03, n)
            x[hit, VS] *= keep.clip(0.3, 1)
            settled = hit & (x[:, VZ] < 0.35)
            x[settled, ROLLING], x[settled, VZ] = 1, 0
    return x


def finish(x, theta, rope, rng):
    """For each version: does it reach the rope, how far would it run, and when does it arrive?"""
    x, t = x.copy(), np.zeros(len(x))
    for _ in range(200):
        air = x[:, ROLLING] < 1
        if not air.any():
            break
        x[air] = move(x[air], theta[air], 0.02, rng, 0.02)
        t[air] += 0.02
    a, k, v = theta[:, GRASS], theta[:, DRAG], x[:, VS]
    distance = x[:, S] + np.log1p(k * v * v / a) / (2 * k)
    gap = np.maximum(0, rope - x[:, S])
    v_end = np.sqrt(np.maximum(1e-9, (v * v + a / k) * np.exp(-2 * k * gap) - a / k))
    root = np.sqrt(k / a)
    roll = (np.arctan(v * root) - np.arctan(v_end * root)) / np.sqrt(a * k)
    past = x[:, S] > rope
    arrive = np.where(past, t - (x[:, S] - rope) / np.maximum(v, 0.1), t + roll)
    return distance >= rope, distance, arrive


def refresh(x, theta, rng, keep=0.99):
    """Spread surviving copies out again without widening them overall (Liu and West, 2001).
    Using the full covariance matters: speed and drag must move together. Without this step the
    filter collapsed onto a few versions and called 1% events that happened 21% of the time."""
    for rolling in (False, True):
        i = np.where((x[:, ROLLING] > 0) == rolling)[0]
        if len(i) < 60:
            continue
        columns = [
            x[i, S],
            x[i, VS],
            np.log(theta[i, GRASS]),
            np.log(theta[i, DRAG] - AIR),
            theta[i, KEEP],
            theta[i, BOUNCE],
            theta[i, GRAVITY],
        ]
        if not rolling:
            columns += [x[i, Z], x[i, VZ]]
        z = np.stack(columns, 1)
        mean = z.mean(0)
        spread = np.linalg.cholesky(np.cov(z.T) + 1e-6 * np.eye(z.shape[1]))
        z = mean + keep * (z - mean) + np.sqrt(1 - keep**2) * rng.normal(size=z.shape) @ spread.T
        x[i, S], x[i, VS] = z[:, 0], np.maximum(0.05, z[:, 1])
        theta[i, GRASS], theta[i, DRAG] = np.exp(z[:, 2]), AIR + np.exp(z[:, 3])
        theta[i, KEEP], theta[i, BOUNCE] = z[:, 4].clip(0.4, 0.98), z[:, 5].clip(0.15, 0.85)
        theta[i, GRAVITY] = z[:, 6]
        if not rolling:
            x[i, Z], x[i, VZ] = np.maximum(RADIUS, z[:, 7]), z[:, 8]


def start(times, seen, theta, rng):
    n, t = len(theta), times[:FIRST] - times[FIRST - 1]
    design = np.c_[np.ones(FIRST), t]
    cov = np.linalg.inv(design.T @ design)
    root = np.linalg.cholesky(cov).T
    x = np.zeros((n, 5))
    fit = cov @ design.T @ seen[:FIRST, 0] + rng.normal(size=(n, 2)) @ root * NOISE_S * 1.1
    x[:, S], x[:, VS] = fit[:, 0], np.maximum(2, fit[:, 1])
    level = seen[:FIRST, 1] + 0.5 * theta[:, GRAVITY][:, None] * t**2
    fit = level @ (design @ cov) + rng.normal(size=(n, 2)) @ root * NOISE_Z * 1.1
    x[:, Z], x[:, VZ] = np.maximum(RADIUS, fit[:, 0]), fit[:, 1]
    return x


def track(times, seen, rope, n=20000, seed=0, at=None, keep_particles=0):
    rng = np.random.default_rng(seed)
    theta = prior(n, rng)
    x = start(times, seen, theta, rng)
    out = []
    for j, t in enumerate(times):
        if j >= FIRST:
            x = move(x, theta, t - times[j - 1], rng)
            miss = ((x[:, S] - seen[j, 0]) / NOISE_S) ** 2 + ((x[:, Z] - seen[j, 1]) / NOISE_Z) ** 2
            w = np.exp(-0.5 * (miss - miss.min()))
            pick = np.searchsorted(np.cumsum(w / w.sum()), (np.arange(n) + rng.random()) / n)
            pick = pick.clip(0, n - 1)
            x, theta = x[pick], theta[pick]
            refresh(x, theta, rng)
        if j >= FIRST - 1 and (at is None or j in at):
            reaches, distance, arrive = finish(x, theta, rope, rng)
            row = dict(t=float(t), p=float(reaches.mean()), distance=np.percentile(distance, [5, 50, 95]).tolist())
            if keep_particles:
                row["particles"] = distance[:: n // keep_particles].copy()
            if reaches.sum() > 50:
                row["arrival"] = np.percentile(t + arrive[reaches], [5, 50, 95]).tolist()
            out.append(row)
    return out


def simulated_shot(seed, times, rope):
    rng = np.random.default_rng(10000 + seed)
    theta = prior(1, rng)
    x = np.array([[13.0, 1.4, max(4, rng.normal(24, 6)), rng.normal(0, 2.5), 0.0]])
    seen = []
    for j, t in enumerate(times):
        if j:
            x = move(x, theta, t - times[j - 1], rng)
        seen.append([x[0, S] + rng.normal(0, NOISE_S), max(RADIUS, x[0, Z]) + rng.normal(0, NOISE_Z)])
    reaches, _, _ = finish(x, theta, rope, rng)
    return np.array(seen), bool(reaches[0] or x[0, S] >= rope)


def one_check(args):
    seed, times, rope = args
    moments = [4, 8, 13, 24, 40, 60]
    seen, reached = simulated_shot(seed, times[:61], rope)
    rows = track(times[:61], seen, rope, 4000, seed, at=moments)
    return [(r["p"], reached) for j, r in zip(moments, rows) if seen[j, 0] < rope - 1]


def calibrate(times, rope, shots=1000):
    with Pool() as pool:
        rows = pool.map(one_check, [(s, times, rope) for s in range(shots)])
    p, y = np.array([r for shot in rows for r in shot], float).T
    print(f"Brier score {np.mean((p - y) ** 2):.3f}, always quoting the average {y.var():.3f}")
    for low in np.arange(0, 1, 0.1):
        m = (p >= low) & (p < low + (0.1 if low < 0.85 else 0.2))
        print(f"said {p[m].mean():.2f}  happened {y[m].mean():.2f}  n={m.sum()}")
    return p, y


def load_shot():
    shot = json.loads(SHOT.read_text())
    return np.array(shot["t"]), np.c_[shot["s"], shot["z"]], shot["rope"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    times, seen, rope = load_shot()
    for r in track(times, seen, rope, n=200000)[::6]:
        far = " to ".join(f"{d:.0f}" for d in r["distance"][::2])
        print(f"{r['t']:.2f}s  {r['p']:4.0%} chance of the rope ({rope:.0f} m); would run {far} m")
    if parser.parse_args().calibrate:
        calibrate(times, rope)
