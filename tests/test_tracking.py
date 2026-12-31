"""The camera model and the shot forecast."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tracking"))
import forecast
from camera import ground, project, same


def test_pixel_to_ground_and_back():
    pose, position = np.array([-0.06, 0.13, 0.004, np.log(18000)]), np.array([0.7, -102.0, 14.5])
    points = np.array([[0, 1.22, 0], [-13, 6, 0], [-1.3, 18.9, 0]], float)
    pixels = project(same(pose, 3), position, points)
    assert ground(same(pose, 3), position, pixels) == pytest.approx(points, abs=1e-6)


def test_forecast_of_the_real_shot():
    times, seen, rope = forecast.load_shot()
    rows = forecast.track(times, seen, rope, n=5000)
    p = np.array([r["p"] for r in rows])
    assert 0.35 < p[0] < 0.6 and p.min() < 0.35 and p[-1] > 0.99


def test_forecast_uses_only_the_past():
    times, seen, rope = forecast.load_shot()
    changed = seen.copy()
    changed[30:] += 5
    a, b = (forecast.track(times[:30], s[:30], rope, n=2000)[-1]["p"] for s in (seen, changed))
    c = forecast.track(times, changed, rope, n=2000)[30 - forecast.FIRST]["p"]
    assert a == b == c


def test_a_dead_ball_stays_short():
    x = np.array([[20.0, forecast.RADIUS, 0.5, 0.0, 1.0]])
    reaches, distance, _ = forecast.finish(x, np.array([[1.0, 0.01, 9.8, 0.75, 0.5]]), 70, np.random.default_rng(0))
    assert not reaches[0] and 20 < distance[0] < 21
