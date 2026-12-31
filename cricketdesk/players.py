"""Batter and bowler ratings built only from balls bowled before the match being priced."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from .data import EXTRA, RUNS, WICKET

DECAY = 0.9  # how much of last season's evidence is kept
SHRINK_RUNS, SHRINK_WICKETS = 60, 200  # balls of evidence before a rating is half trusted
NEWCOMER = 30


def situational_norm(balls):
    """Average runs and wickets for this over, innings and wickets down, from the two seasons before."""
    b = balls.assign(over=(120 - balls.left) // 6, down=balls.wk.clip(0, 7) // 2)
    keys = ["inn", "over", "down"]
    runs, wickets = pd.Series(0.0, b.index), pd.Series(0.0, b.index)
    for year in sorted(b.year.unique()):
        past = b[(b.year < year) & (b.year >= year - 2)]
        if past.empty:
            past = b[b.year == year]  # first season only; it is never scored
        g = past.groupby(keys).agg(r=("tot", "sum"), w=("out", "sum"), n=("tot", "size"))
        now = b.year == year
        index = pd.MultiIndex.from_frame(b.loc[now, keys])
        mean_r, mean_w = past.tot.mean(), past.out.mean()
        g["r"], g["w"] = (g.r + 20 * mean_r) / (g.n + 20), (g.w + 20 * mean_w) / (g.n + 20)
        runs[now] = g.r.reindex(index).fillna(mean_r).values
        wickets[now] = g.w.reindex(index).fillna(mean_w).values
    return runs, wickets


def ratings(balls, matches):
    """Per ball: striker and bowler ratings as they stood before the match began."""
    runs, wickets = situational_norm(balls)
    extra_runs, extra_wickets = balls.tot - runs, balls.out - wickets
    bat, bowl, parts, season = {}, {}, [], None
    groups = balls.groupby("id").groups
    empty = np.zeros(3)
    for match in matches[matches.clean].itertuples():
        if match.year != season:
            for book in (bat, bowl):
                for name in book:
                    book[name] = book[name] * DECAY
            season = match.year
        rows = groups[match.id]
        g = balls.loc[rows]
        columns = {}
        for prefix, book, names in (("b", bat, g.batter), ("w", bowl, g.bowler)):
            seen = np.array([book.get(n, empty) for n in names])
            columns[prefix + "_balls"] = seen[:, 0]
            columns[prefix + "_runs"] = seen[:, 1] / (seen[:, 0] + SHRINK_RUNS)
            columns[prefix + "_wkts"] = seen[:, 2] / (seen[:, 0] + SHRINK_WICKETS)
        parts.append(pd.DataFrame(columns, index=rows))
        for book, names in ((bat, g.batter), (bowl, g.bowler)):
            for name, r, w in zip(names, extra_runs[rows], extra_wickets[rows]):
                book[name] = book.get(name, empty) + (1, r, w)
    return pd.concat(parts).sort_index()


class NextBall:
    """Adjusts the engine's next-ball odds for who is batting and bowling."""

    def fit(self, d, q):
        q = q / q.sum(1, keepdims=True)
        self.wicket = LogisticRegression(C=1).fit(self._x(d, q), d.out)
        event = d.ev.values
        kept = event != WICKET

        def loss(theta):
            p = self._tilt(d, q, theta)[kept, event[kept]].clip(1e-5)
            return -np.log(p).mean() + 0.0005 * np.square(theta).sum()

        options = dict(maxiter=120, xatol=0.01, fatol=1e-6)
        self.theta = minimize(loss, [1.0, 1.0], method="Nelder-Mead", options=options).x
        return self

    def predict(self, d, q):
        q = q / q.sum(1, keepdims=True)
        p = self._tilt(d, q, self.theta)
        hazard = self.wicket.predict_proba(self._x(d, q))[:, 1]
        p[:, 1:] *= ((1 - hazard) / (1 - q[:, WICKET]))[:, None]
        p[:, WICKET] = hazard
        return p

    @staticmethod
    def _x(d, q):
        h = q[:, WICKET]
        return np.stack(
            [
                np.log(h / (1 - h)),
                d.b_wkts * 20,
                (d.b_balls < NEWCOMER) * 1.0,
                np.log1p(d.b_balls) / 5,
                d.w_wkts * 20,
                np.log1p(d.w_balls) / 5,
            ],
            1,
        )

    @staticmethod
    def _tilt(d, q, theta):
        """Shift weight towards bigger or smaller scoring shots, leaving the wicket chance alone."""
        strength = theta[0] * d.b_runs.values + theta[1] * d.w_runs.values
        value = np.array(RUNS[1:EXTRA]) / 6
        p = q.copy()
        p[:, 1:EXTRA] *= np.exp(strength[:, None] * value)
        p[:, 1:] *= (q[:, 1:].sum(1) / p[:, 1:].sum(1))[:, None]
        return p
