"""Reduced-form pricing.

1. Learn the chance of each outcome on a ball, given the match state.
2. Start at the end of the match, where the result is known, and step back one ball at a time.

The result is a price for every state a match can be in, so the effect of any next ball is exact.
"""

import lightgbm as lgb
import numpy as np

from .data import BIG_EXTRA, EXTRA, RUNS, WICKET

MAX_RUNS = 300
K = len(RUNS)
SETTINGS = dict(half_life=3, leaves=15, rounds=250)  # chosen on seasons up to 2024


def features(innings, left, wickets, runs, need):
    powerplay = (left > 84) * 1
    if innings == 1:
        bowled = 120 - left
        rate = np.where(bowled > 5, runs / np.maximum(bowled, 1) * 6, 7.5).clip(0, 18)
        return np.c_[left, wickets, rate, powerplay]
    required = (need / np.maximum(left, 1) * 6).clip(0, 36)
    return np.c_[left, wickets, required, np.minimum(need, 60), powerplay]


def fit_outcomes(balls, innings, last_year, half_life, leaves, rounds):
    """Outcome model for one innings, using seasons up to `last_year`, with recent ones weighted more."""
    d = balls[(balls.inn == innings) & (balls.year <= last_year) & (balls.left > 0)]
    x = features(innings, d.left.values, d.wk.values, d.runs.values, d.need.values)
    weight = 0.5 ** ((last_year - d.year.values) / half_life)
    params = dict(
        objective="multiclass",
        num_class=K,
        learning_rate=0.05,
        num_leaves=leaves,
        min_data_in_leaf=800,
        lambda_l2=20,
        bagging_fraction=0.7,
        bagging_freq=1,
        feature_fraction=1,
        verbose=-1,
        num_threads=2,
        seed=0,
    )
    return lgb.train(params, lgb.Dataset(x, d.ev.values, weight=weight), rounds)


def outcome_grid(model, innings):
    """Outcome probabilities for every state: [runs or runs needed, balls left - 1, wickets, outcome]."""
    first = np.arange(MAX_RUNS + 1) if innings == 1 else np.arange(1, MAX_RUNS + 1)
    r, left, w = np.meshgrid(first, np.arange(1, 121), np.arange(10), indexing="ij")
    r, left, w = r.ravel(), left.ravel(), w.ravel()
    x = features(1, left, w, r, 0) if innings == 1 else features(2, left, w, 0, r)
    return model.predict(x).reshape(len(first), 120, 10, K)


def chase_prices(q):
    """V[needed, balls left, wickets down] = chance the chasing side wins."""
    v = np.zeros((MAX_RUNS + 1, 121, 11))
    v[0] = 1
    v[1, 0, :] = v[1, :, 10] = 0.5  # one short is a tie, settled by a super over
    for left in range(1, 121):
        for need in range(1, MAX_RUNS + 1):
            p = q[need - 1, left - 1]
            value = p[:, WICKET] * v[need, left - 1, 1:]
            for k in range(1, EXTRA):
                value = value + p[:, k] * v[max(0, need - RUNS[k]), left - 1, :10]
            value = value + p[:, EXTRA] * v[need - 1, left, :10]
            value = value + p[:, BIG_EXTRA] * v[max(0, need - 5), left, :10]
            v[need, left, :10] = value
    return v


def first_innings_prices(q, v):
    """U[runs, balls left, wickets down] = chance the side batting first wins."""
    size = MAX_RUNS + 8
    u = np.zeros((size, 121, 11))
    settle = np.array([1 - v[min(r + 1, MAX_RUNS), 120, 0] for r in range(size)])
    u[:, 0, :] = u[:, :, 10] = settle[:, None]
    u[MAX_RUNS + 1 :] = 1
    for left in range(1, 121):
        for runs in range(MAX_RUNS, -1, -1):
            p = q[runs, left - 1]
            value = p[:, WICKET] * u[runs, left - 1, 1:]
            for k in range(1, EXTRA):
                value = value + p[:, k] * u[runs + RUNS[k], left - 1, :10]
            value = value + p[:, EXTRA] * u[runs + 1, left, :10]
            value = value + p[:, BIG_EXTRA] * u[runs + 5, left, :10]
            u[runs, left, :10] = value
    return u


class Engine:
    """Everything needed to price one season, learned only from the seasons before it."""

    def __init__(self, balls, season, settings=None):
        s = settings or SETTINGS
        self.season = season
        self.q1 = outcome_grid(fit_outcomes(balls, 1, season - 1, **s), 1)
        self.q2 = outcome_grid(fit_outcomes(balls, 2, season - 1, **s), 2)
        self.v = chase_prices(self.q2)
        self.u = first_innings_prices(self.q1, self.v)

    def price(self, d):
        first = d.inn.values == 1
        u = self.u[d.runs.clip(0, MAX_RUNS), d.left, d.wk.clip(0, 10)]
        v = self.v[d.need.clip(0, MAX_RUNS), d.left, d.wk.clip(0, 10)]
        return np.where(first, u, 1 - v)

    def outcomes(self, d):
        """Chance of each outcome on this ball."""
        left, wk = d.left.values - 1, d.wk.values.clip(0, 9)
        q1 = self.q1[d.runs.values.clip(0, MAX_RUNS), left, wk]
        q2 = self.q2[d.need.values.clip(1, MAX_RUNS) - 1, left, wk]
        return np.where((d.inn.values == 1)[:, None], q1, q2)

    def after(self, d):
        """Price after each possible outcome of this ball."""
        first, left, wk = d.inn.values == 1, d.left.values, d.wk.values.clip(0, 9)
        runs, need = d.runs.values.clip(0, MAX_RUNS), d.need.values.clip(1, MAX_RUNS)
        out = np.empty((len(d), K))
        for k in range(K):
            l2, w2 = left - (k < EXTRA), wk + (k == WICKET)
            u = self.u[np.minimum(runs + RUNS[k], MAX_RUNS + 7), l2, w2]
            v = self.v[np.maximum(need - RUNS[k], 0), l2, w2]
            out[:, k] = np.where(first, u, 1 - v)
        return out
