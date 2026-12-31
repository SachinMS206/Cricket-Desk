"""Try to break the headline results: python scripts/robustness.py   (after run_all.py, about 5 minutes)

1. Which risk control does the work?
2. Does the result survive different customers, including far more informed ones?
3. How many matches would it take to detect an edge over the simple model?
4. If the simple model were the market, would trading against it have made money?
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cricketdesk import evaluate, marketmaking
from cricketdesk.marketmaking import Customers, Desk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_all import CHOICES, TEST  # noqa: E402

REPEATS = 10


def seasons():
    out = {y: pickle.loads((ROOT / "cache" / f"{y}.pkl").read_bytes()) for y in range(2017, 2027)}
    for year in range(2021, 2027):
        past = pd.concat([out[y][0] for y in range(2017, year)])
        out[year][0]["price"] = evaluate.recalibrate(past, out[year][0])
    return out


def simulate(data, years, desk, customers):
    results = []
    for year in years:
        d, odds, raw_after = data[year]
        after = marketmaking.shifted(d.true_raw.values, d.price.values, raw_after)
        ids = d.id.values
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        for a, b in zip(starts, np.r_[starts[1:], len(d)]):
            args = d.price.values[a:b], odds[a:b], after[a:b], d.ev.values[a:b], d.y1.values[a]
            for r in range(REPEATS):
                rng = np.random.default_rng([int(ids[a]), r])
                results.append(marketmaking.run_match(*args, rng, desk, customers))
    s = marketmaking.summary(results, REPEATS)
    return {k: s[k] for k in ("mean", "swing", "worst", "peak_position")}


def matches_needed(d, edge):
    """Matches for an 80% chance of detecting a Brier gap of `edge` at the usual 5% level."""
    gap = (d.price - d.y1) ** 2 - (d.benchmark - d.y1) ** 2
    per_match = gap.groupby(d.id).mean()
    return int(np.ceil(((1.96 + 0.84) * per_match.std() / edge) ** 2))


def trade_the_gap(d, threshold, cost=1.0):
    """Once an over, trade one lot against the simple model if the two prices differ by enough.
    Pays `cost` points each time and holds to settlement."""
    over = d[(d.left % 6 == 0) & (d.legal == 1)].drop_duplicates(["id", "inn", "left"])
    gap = (over.price - over.benchmark) * 100
    side = np.sign(gap) * (gap.abs() > threshold)
    profit = side * (over.y1 * 100 - over.benchmark * 100) - side.abs() * cost
    per_match = profit.groupby(over.id).sum()
    draws = np.random.default_rng(0).choice(per_match.values, (4000, len(per_match))).mean(1)
    return dict(
        threshold=threshold,
        trades=int(side.abs().sum()),
        profit_per_match=float(per_match.mean()),
        low=float(np.percentile(draws, 2.5)),
        high=float(np.percentile(draws, 97.5)),
    )


def main():
    data = seasons()
    chosen = Desk(**json.loads((ROOT / "results" / "results.json").read_text())["desk"]["settings"])
    fixed = Desk(chosen.half_spread)
    versions = {
        "fixed quotes": fixed,
        "lean only": Desk(chosen.half_spread, chosen.lean),
        "width only": Desk(chosen.half_spread, 0, chosen.jump_width),
        "both": chosen,
    }
    out = dict(ablation={k: simulate(data, TEST, v, Customers()) for k, v in versions.items()})
    for k, v in out["ablation"].items():
        print(f"{k:13}", {a: round(b, 1) for a, b in v.items()})
    out["customers"] = []
    for arrival in (0.3, 0.6, 0.9):
        for courtsider in (0.0, 0.08, 0.2):
            c = Customers(arrival=arrival, courtsider=courtsider)
            a, b = simulate(data, TEST, fixed, c), simulate(data, TEST, chosen, c)
            row = dict(
                arrival=arrival, courtsider=courtsider, cut=1 - b["swing"] / a["swing"], fixed=a["mean"], both=b["mean"]
            )
            out["customers"].append(row)
            print({k: round(v, 2) for k, v in row.items()})
    window = {y: data[y][0] for y in range(2017, 2027)}
    for year in range(2021, 2027):  # benchmark trained on the six seasons before
        past = pd.concat([window[y] for y in range(max(2017, year - 6), year)])
        window[year]["benchmark"] = evaluate.benchmark(past, window[year])
    choice = pd.concat([window[y] for y in (2021, *CHOICES)])
    test = pd.concat([window[y] for y in TEST])
    out["matches_needed"] = {str(e): matches_needed(choice, e) for e in (0.001, 0.002, 0.005)}
    print("matches needed", out["matches_needed"])
    tried = [trade_the_gap(choice, t) for t in (2, 4, 6, 8, 10)]
    best = max(tried, key=lambda r: r["profit_per_match"])["threshold"]
    out["trade_the_gap"] = dict(choice=tried, test=trade_the_gap(test, best))
    for r in tried + [out["trade_the_gap"]["test"]]:
        print({k: round(v, 1) for k, v in r.items()})
    (ROOT / "results" / "robustness.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
