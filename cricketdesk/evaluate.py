"""Scoring, benchmarks and confidence ranges. Balls in one match share a result, so every range
is built by resampling whole matches, never single balls."""

import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(p):
    p = np.clip(p, 0.002, 0.998)
    return np.log(p / (1 - p))


def fraction_left(d):
    return (d.left.values + np.where(d.inn.values == 1, 120, 0)) / 240


def recalibrate(past, now):
    """Correct over-confidence using earlier seasons' forecasts, themselves made without look-ahead."""
    x = lambda d: np.stack([logit(d.raw.values), logit(d.raw.values) * fraction_left(d)], 1)
    model = LogisticRegression(C=0.02, fit_intercept=False, max_iter=500).fit(x(past), past.y1)
    return model.predict_proba(x(now))[:, 1]


def benchmark(past, now):
    """The simple model most people would build: one logistic regression per innings."""
    out = np.empty(len(now))
    for innings in (1, 2):

        def x(d):
            if innings == 1:
                extra = [d.runs / 100, d.runs * d.left / 12000]
            else:
                extra = [(d.need / np.maximum(d.left, 1)).clip(0, 6), d.need / 100]
            return np.c_[d.left / 120, d.wk / 10, extra[0], extra[1], (d.left / 120) ** 2]

        a, b = past[past.inn == innings], now[now.inn == innings]
        model = LogisticRegression(C=1, max_iter=1000).fit(x(a), a.y1)
        out[(now.inn == innings).values] = model.predict_proba(x(b))[:, 1]
    return out


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def match_bootstrap(match_ids, values, n=4000, seed=0, level=95):
    """Mean of `values` per ball, with a range from resampling matches."""
    ids, index = np.unique(np.asarray(match_ids), return_inverse=True)
    total, size = np.bincount(index, values), np.bincount(index)
    pick = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    draws = total[pick].sum(1) / size[pick].sum(1)
    tail = (100 - level) / 2
    return [float(v) for v in (np.mean(values), *np.percentile(draws, [tail, 100 - tail]))]


def calibration(d, column, bins=10):
    """For each band of forecasts: average forecast, how often it happened, 90% range, balls."""
    band = np.minimum((d[column].values * bins).astype(int), bins - 1)
    rows = []
    for k in range(bins):
        g = d[band == k]
        if len(g):
            hit, low, high = match_bootstrap(g.id, g.y1.values, seed=1, level=90)
            rows.append([float(g[column].mean()), hit, low, high, len(g)])
    return rows


def wicket_clustering(d, hazard):
    """Actual wickets over expected wickets, by balls since the last one fell."""
    rows = []
    for low, high in ((0, 3), (3, 6), (6, 12), (12, 24), (24, 200)):
        keep = ((d.since >= low) & (d.since < high) & (d.wk > 0)).values
        actual, expected = d.out.values[keep].sum(), hazard[keep].sum()
        rows.append([low, high, float(actual / expected), float(np.sqrt(actual) / expected), int(keep.sum())])
    return rows


def movement(d, column):
    """Augenblick and Rabin (2021): honest odds move, on average, exactly as much as uncertainty falls.
    Returns, per match, the sum of squared moves and the uncertainty resolved, both on a 0 to 1 scale."""
    rows = []
    for _, g in d.groupby("id", sort=False):
        path = np.r_[g[column].values, float(g.y1.iloc[0])]
        rows.append((np.sum(np.diff(path) ** 2), path[0] * (1 - path[0])))
    return np.array(rows)


def movement_ratio(rows, n=4000, seed=0):
    """Movement over uncertainty resolved, with a 95% range from resampling matches. 1 is honest."""
    pick = np.random.default_rng(seed).integers(0, len(rows), (n, len(rows)))
    draws = rows[pick].sum(1)
    total = rows.sum(0)
    return [float(total[0] / total[1]), *np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5]).tolist()]
