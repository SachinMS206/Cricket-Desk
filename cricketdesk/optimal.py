"""Compare the best possible quotes, found by dynamic programming, with simple rules.

Every desk meets the same matches and the same simulated customers. The customers behave exactly as
the optimiser assumes, except that two can arrive on one ball, so this is close to its best case.
"""

import numpy as np

from . import core
from .marketmaking import Customers, Desk

Q = core.LIMIT


def policy_rows(d, tables):
    """Half-spreads for every ball of `d`, in points: [ball, position], for the ask and the bid."""
    side = (d.inn.values == 2).astype(int)
    level = np.where(side == 0, d.runs.values, d.need.values).clip(0, 300)
    where = side, level, d.left.values - 1, d.wk.values.clip(0, 9)
    return tuple(t[where] * core.STEP for t in tables)


def rule_rows(mid, odds, after, desk):
    """The same table for a fixed width, a lean against the position, or both."""
    move = np.abs(after - mid[:, None])
    half = desk.half_spread + desk.jump_width * (odds * move).sum(1)
    shift = desk.lean * (odds * move**2).sum(1)[:, None] * np.arange(-Q, Q + 1)
    return half[:, None] - shift, half[:, None] + shift


def run(starts, mid, after, event, won, ask, bid, repeats, customers=Customers(), seed=0):
    """Profit of every match, [repeat, match]. All repeats of a match are played side by side."""
    out = np.empty((repeats, len(starts) - 1))
    peak = np.empty_like(out)
    for m, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        rng = np.random.default_rng([seed, m])
        n = b - a
        turn_up, view = rng.random((n, 2, repeats)), rng.normal(size=(n, repeats)) * customers.disagreement
        position, cash = np.zeros(repeats, int), np.zeros(repeats)
        high = np.zeros(repeats)
        for i in range(n):
            t = a + i
            known = after[t, event[t]] - mid[t]
            up, down = ask[t, position + Q], bid[t, position + Q]
            for value, here in ((view[i], turn_up[i, 0] < customers.arrival), (known, turn_up[i, 1] < customers.courtsider)):
                sell = here & (value > up) & (position > -Q)
                buy = here & (value < -down) & (position < Q)
                cash += sell * (mid[t] + up) - buy * (mid[t] - down)
                position += buy.astype(int) - sell
            high = np.maximum(high, np.abs(position))
        out[:, m], peak[:, m] = cash + position * 100 * won[a], high
    return out, peak


def frontier(d, odds, after, tables_by_risk, repeats=20, customers=Customers()):
    """Average profit and swing for each desk. `after` is the raw price after each outcome, 0 to 1."""
    mid, after = d.true_raw.values * 100, after * 100
    ids, event, won = d.id.values, d.ev.values, d.y1.values
    starts = np.r_[np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]), len(d)]
    play = lambda ask, bid: run(starts, mid, after, event, won, ask, bid, repeats, customers)
    results = {("best", risk): play(*policy_rows(d, t)) for risk, t in tables_by_risk.items()}
    for half in (1.0, 1.5, 2.0, 2.5, 3.0):
        for lean in (0, 0.015, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3):
            for width in (0, 0.25):
                desk = Desk(half, lean, width)
                results["rule", half, lean, width] = play(*rule_rows(mid, odds, after, desk))
    return results
