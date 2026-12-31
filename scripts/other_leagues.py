"""Test the IPL engine, unchanged, on other leagues: python scripts/other_leagues.py   (after run_all.py)

The rules were written down first, in PROTOCOL.md. Nothing here is fitted to these leagues.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from cricketdesk import data, evaluate, kernel, leagues

ROOT = Path(__file__).resolve().parent.parent
PRICES = ("raw", "price", "benchmark")


def engine_for(year):
    engine = kernel.Engine.__new__(kernel.Engine)
    grid = np.load(ROOT / "cache" / f"grid{year}.npz")
    engine.q1, engine.q2, engine.u, engine.v = (grid[k] for k in ("q1", "q2", "u", "v"))
    return engine


def add_prices(d, year, engine, seasons, ipl):
    d = d.copy()
    d["raw"] = np.clip(engine.price(d), 0.002, 0.998)
    d["wicket_chance"] = engine.outcomes(d)[:, 0]
    d["price"] = evaluate.recalibrate(pd.concat([seasons[y] for y in range(2017, year)]), d)
    d["benchmark"] = evaluate.benchmark(ipl[(ipl.year < year) & (ipl.year >= year - 6) & (ipl.left > 0)], d)
    return d


def report(d):
    error = lambda c: (d[c].values - d.y1.values) ** 2
    return dict(
        matches=int(d.id.nunique()),
        balls=len(d),
        brier={c: float(error(c).mean()) for c in PRICES},
        engine_minus_benchmark=evaluate.match_bootstrap(d.id, error("price") - error("benchmark")),
        raw_minus_corrected=evaluate.match_bootstrap(d.id, error("raw") - error("price")),
        movement={c: evaluate.movement_ratio(evaluate.movement(d, c)) for c in PRICES},
    )


def main():
    ipl, _ = data.load(data.download(ROOT / "raw" / "ipl"))
    table = leagues.download(ROOT / "raw" / "leagues")
    seasons = {y: pickle.loads((ROOT / "cache" / f"{y}.pkl").read_bytes())[0] for y in range(2017, 2027)}
    other = leagues.load(table)
    new, old = [], []
    for year in range(2019, 2027):
        engine = engine_for(year)
        new.append(add_prices(other[other.year == year], year, engine, seasons, ipl))
        old.append(add_prices(seasons[year], year, engine, seasons, ipl))
    new, old = pd.concat(new), pd.concat(old)
    out = dict(
        rebuilt_states=leagues.check(table, ipl),
        all=report(new),
        by_league={k: report(g) for k, g in new.groupby("competition")},
        ipl=report(old),
        ipl_test=report(old[old.year >= 2025]),
        calibration=evaluate.calibration(new, "price"),
        clustering=evaluate.wicket_clustering(new, new.wicket_chance.values),
    )
    (ROOT / "results" / "other_leagues.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("rebuilt_states", "all")}, indent=1, default=float))


if __name__ == "__main__":
    main()
