"""A market maker quoting a contract that pays 100 if the side batting first wins.

Matches, states and settlements are real. The customers are simulated, so the income is not
evidence of an edge. What the simulation can show is how much risk each control removes.
"""

from dataclasses import dataclass

import numpy as np

from .evaluate import logit


@dataclass
class Desk:
    half_spread: float = 1.5  # points either side of fair value
    lean: float = 0.0  # how hard quotes shift against the desk's own position
    jump_width: float = 0.0  # extra width per point of expected one-ball move
    limit: int = 60  # largest position, in lots


@dataclass
class Customers:
    arrival: float = 0.6  # chance per ball that an ordinary customer turns up
    disagreement: float = 2.5  # spread of their view around fair value, in points
    courtsider: float = 0.08  # chance per ball of a customer who already knows the result of it


def shifted(raw_now, price_now, raw_after):
    """Carry the recalibration of the current price across to the prices after each outcome."""
    shift = (logit(price_now) - logit(raw_now))[:, None]
    after = 1 / (1 + np.exp(-(logit(raw_after) + shift)))
    return np.where(raw_after <= 0, 0, np.where(raw_after >= 1, 1, after))


def run_match(price, odds, after, event, won, rng, desk, customers=Customers()):
    """Quote every ball of one match and settle at the end. Returns (profit, trades, peak position)."""
    mid, after = price * 100, after * 100
    move = np.abs(after - mid[:, None])
    expected_move = (odds * move).sum(1)
    variance = (odds * move**2).sum(1)
    chance, view = rng.random((len(mid), 4)), rng.normal(size=len(mid))
    position = trades = peak = 0
    cash = 0.0
    for i in range(len(mid)):
        half = desk.half_spread + desk.jump_width * expected_move[i]
        centre = mid[i] - desk.lean * position * variance[i]
        bid, ask = centre - half, centre + half
        if chance[i, 0] < customers.arrival:
            value = mid[i] + customers.disagreement * view[i]
            if value > ask and position > -desk.limit:
                position, cash, trades = position - 1, cash + min(ask, 100), trades + 1
            elif value < bid and position < desk.limit:
                position, cash, trades = position + 1, cash - max(bid, 0), trades + 1
        if chance[i, 1] < customers.courtsider:
            known = after[i, event[i]]
            if known > ask and position > -desk.limit:
                position, cash, trades = position - 1, cash + ask, trades + 1
            elif known < bid and position < desk.limit:
                position, cash, trades = position + 1, cash - bid, trades + 1
        peak = max(peak, abs(position))
    return cash + position * 100 * won, trades, peak


def summary(results, runs_per_match):
    profit = np.array([r[0] for r in results])
    by_match = profit.reshape(-1, runs_per_match).mean(1)
    return dict(
        mean=float(profit.mean()),
        standard_error=float(by_match.std() / np.sqrt(len(by_match))),
        swing=float(profit.std()),
        worst=float(profit.min()),
        worst_5pct=float(np.percentile(profit, 5)),
        peak_position=float(np.mean([r[2] for r in results])),
        trades=float(np.mean([r[1] for r in results])),
        histogram=np.histogram(profit, np.arange(-1500, 1501, 100))[0].tolist(),
    )


def explain(price, dot_price, landed_price, event, won):
    """Split the whole move of one lot into wickets, runs, balls used and model reprice.
    The four parts add up exactly to settlement minus the opening price."""
    nxt = np.r_[price[1:], float(won)]
    legal, wicket = event < 7, event == 0
    return dict(
        wickets=float((landed_price - dot_price)[wicket].sum()),
        runs=float((landed_price - np.where(legal, dot_price, price))[~wicket].sum()),
        balls_used=float((dot_price - price)[legal].sum()),
        model_reprice=float((nxt - landed_price).sum()),
    )
