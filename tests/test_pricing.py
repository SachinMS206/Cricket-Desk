"""Checks that must hold whatever the data says. They need no download."""

import json
from pathlib import Path

import numpy as np
import pytest

from cricketdesk import evaluate, kernel, marketmaking
from cricketdesk.data import EXTRA, RUNS, WICKET, outcome_code

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def toy():
    """A pitch where every ball has the same odds in every state."""
    odds = np.array([0.05, 0.30, 0.38, 0.06, 0.01, 0.12, 0.05, 0.025, 0.005])
    q2 = np.tile(odds, (kernel.MAX_RUNS, 120, 10, 1))
    q1 = np.tile(odds, (kernel.MAX_RUNS + 1, 120, 10, 1))
    v = kernel.chase_prices(q2)
    return odds, v, kernel.first_innings_prices(q1, v)


def test_match_ends_are_certain(toy):
    _, v, _ = toy
    assert (v[0] == 1).all()  # target reached
    assert (v[2:, 0] == 0).all()  # no balls left
    assert (v[2:, :, 10] == 0).all()  # all out
    assert v[1, 0, 3] == 0.5  # scores level: a super over


def test_price_is_the_average_of_what_happens_next(toy):
    odds, v, u = toy
    for need, left, wickets in ((60, 48, 3), (12, 6, 8), (150, 110, 0)):
        after = [v[max(0, need - RUNS[k]), left - (k < EXTRA), wickets + (k == WICKET)] for k in range(len(RUNS))]
        assert v[need, left, wickets] == pytest.approx(odds @ after, abs=1e-12)
    after = [u[80 + RUNS[k], 60 - (k < EXTRA), 2 + (k == WICKET)] for k in range(len(RUNS))]
    assert u[80, 60, 2] == pytest.approx(odds @ after, abs=1e-12)


def test_chase_agrees_with_simulation(toy):
    odds, v, _ = toy
    rng, wins, trials = np.random.default_rng(0), 0.0, 4000
    for _ in range(trials):
        need, left, wickets = 50, 36, 4
        while need > 0 and left > 0 and wickets < 10:
            k = rng.choice(len(odds), p=odds)
            need, left, wickets = need - RUNS[k], left - (k < EXTRA), wickets + (k == WICKET)
        wins += 1 if need <= 0 else 0.5 if need == 1 else 0
    assert wins / trials == pytest.approx(v[50, 36, 4], abs=0.03)


def test_more_runs_needed_or_fewer_wickets_is_never_better(toy):
    _, v, u = toy
    assert (np.diff(v[1:200], axis=0) <= 1e-12).all()
    assert (np.diff(v[1:200, :, :10], axis=2) <= 1e-12).all()
    assert (np.diff(u[:200, :, :10], axis=0) >= -1e-12).all()


def test_outcomes():
    assert outcome_code(0, True, True) == WICKET
    assert outcome_code(4, True, False) == 5
    assert outcome_code(1, False, False) == EXTRA


def test_explain_adds_up_on_every_published_match():
    count = 0
    for season in (2025, 2026):
        for m in json.loads((ROOT / "docs" / f"m{season}.json").read_text()):
            price, dot, landed = (np.array(v) / 1000 for v in (m["q"], m["z"][1], m["ze"]))
            parts = marketmaking.explain(price, dot, landed, np.array(m["e"]), m["w"])
            assert sum(parts.values()) == pytest.approx(m["w"] - price[0], abs=1e-9)
            count += 1
    assert count == 140


def test_desk_with_no_customers_makes_nothing():
    n = 50
    odds, after = np.full((n, 9), 1 / 9), np.full((n, 9), 0.5)
    nobody = marketmaking.Customers(arrival=0, courtsider=0)
    args = np.full(n, 0.5), odds, after, np.zeros(n, int), 1, np.random.default_rng(0)
    assert marketmaking.run_match(*args, marketmaking.Desk(), nobody) == (0.0, 0, 0)


def test_leaning_quotes_keeps_the_position_smaller():
    n, rng = 240, np.random.default_rng(1)
    price = np.full(n, 0.5)
    odds = np.tile([0.5, 0.5] + [0] * 7, (n, 1))
    after = np.tile([0.45, 0.55] + [0.5] * 7, (n, 1))
    event = rng.integers(0, 2, n)
    peak = lambda desk: np.mean(
        [marketmaking.run_match(price, odds, after, event, 1, np.random.default_rng(s), desk)[2] for s in range(60)]
    )
    assert peak(marketmaking.Desk(lean=0.015)) < peak(marketmaking.Desk())


def test_bootstrap_resamples_matches_not_balls():
    ids, values = np.repeat(np.arange(30), 200), np.repeat(np.random.default_rng(0).normal(size=30), 200)
    mean, low, high = evaluate.match_bootstrap(ids, values)
    assert low < mean < high and high - low > 0.4  # ball-level resampling would give about 0.05
