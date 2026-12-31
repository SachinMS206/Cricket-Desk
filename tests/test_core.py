"""The C++ core, the optimal quotes, the movement test and the rebuilt league data."""

import shutil

import numpy as np
import pandas as pd
import pytest

from cricketdesk import evaluate, kernel, leagues
from cricketdesk.data import EXTRA, RUNS, WICKET

needs_compiler = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
ODDS = np.array([0.05, 0.30, 0.38, 0.06, 0.01, 0.12, 0.05, 0.025, 0.005])


@pytest.fixture(scope="module")
def grids():
    rng = np.random.default_rng(0)
    q1 = rng.dirichlet(ODDS * 60, (kernel.MAX_RUNS + 1, 120, 10))
    q2 = rng.dirichlet(ODDS * 60, (kernel.MAX_RUNS, 120, 10))
    return q1, q2


@needs_compiler
def test_cpp_prices_match_python(grids):
    from cricketdesk import core

    u, v = core.prices(*grids)
    slow = kernel.chase_prices(grids[1])
    assert np.abs(v - slow).max() < 1e-12
    assert np.abs(u - kernel.first_innings_prices(grids[0], slow)).max() < 1e-12


@needs_compiler
def test_best_quotes_lean_against_the_position(grids):
    from cricketdesk import core

    u, v = core.prices(*grids)
    ask, bid = core.quotes(*grids, u, v, 0.002)
    flat, long, short = core.LIMIT, core.LIMIT + 6, core.LIMIT - 6
    states = (0, slice(60, 120), 60, slice(1, 5))
    a, b = ask[states].astype(int), bid[states].astype(int)
    assert (a[..., long] <= a[..., flat]).all() and (a[..., flat] <= a[..., short]).all()
    assert (b[..., long] >= b[..., flat]).all() and (b[..., flat] >= b[..., short]).all()


def test_honest_odds_move_as_much_as_uncertainty_falls():
    rng, rows = np.random.default_rng(1), []
    for i in range(3000):  # a fair coin tossed 20 times; the bet wins on 11 or more, half on 10
        steps = rng.choice([-1, 1], 21).cumsum()
        from scipy.stats import binom

        price = [1 - binom.cdf((20 - k - (steps[k - 1] if k else 0)) / 2, 21 - k, 0.5) for k in range(21)]
        rows += [(i, p, int(steps[-1] > 0)) for p in price]
    d = pd.DataFrame(rows, columns=["id", "honest", "y1"])
    d["timid"] = 0.5 + 0.5 * (d.honest - 0.5)
    assert evaluate.movement_ratio(evaluate.movement(d, "honest"))[0] == pytest.approx(1, abs=0.05)
    assert abs(evaluate.movement_ratio(evaluate.movement(d, "timid"))[0] - 1) > 0.2


def test_surplus_balls_in_an_over_are_the_extras():
    over = pd.DataFrame(dict(match_id="1", innings=1, over=0, runs_batter=[0, 1, 0, 4, 0, 0, 2, 0]))
    over["runs_extras"] = [0, 0, 1, 1, 0, 0, 0, 0]
    assert leagues.mark_legal(over).tolist() == [1, 1, 0, 0, 1, 1, 1, 1]
    six = over.iloc[[0, 1, 2, 5, 6, 7]].reset_index(drop=True)  # six balls, so the extra was a bye
    assert leagues.mark_legal(six).sum() == 6
