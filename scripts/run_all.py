"""Rebuild every pricing result: python scripts/run_all.py   (about 12 minutes on two cores)

Seasons 2017-2024 were used for every choice. 2025 and 2026 are the test seasons.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from cricketdesk import data, evaluate, kernel, marketmaking, players

ROOT = Path(__file__).resolve().parent.parent
CHOICES, TEST = (2022, 2023, 2024), (2025, 2026)


def price_seasons(balls, matches, cache):
    """Walk forward: each season is priced by an engine that has only seen earlier seasons."""
    rated = balls.join(players.ratings(balls, matches))
    seasons = {}
    for year in range(2017, 2027):
        saved = cache / f"{year}.pkl"
        if saved.exists():
            seasons[year] = pickle.loads(saved.read_bytes())
            continue
        engine = kernel.Engine(balls, year)
        d = rated[(rated.year == year) & (rated.left > 0)].copy()
        if year >= 2019:  # every state's odds and price, used by the other scripts
            grids = dict(q1=engine.q1.astype("f4"), q2=engine.q2.astype("f4"), u=engine.u, v=engine.v)
            np.savez(cache / f"grid{year}.npz", **grids)
        d["raw"] = np.clip(engine.price(d), 0.002, 0.998)
        d["true_raw"] = engine.price(d)
        seasons[year] = (d, engine.outcomes(d), engine.after(d))
        saved.write_bytes(pickle.dumps(seasons[year]))
        print("priced", year, flush=True)
    for year in range(2021, 2027):
        d, odds, after = seasons[year]
        past = pd.concat([seasons[y][0] for y in range(2017, year)])
        d["price"] = evaluate.recalibrate(past, d)
        window = balls[(balls.year < year) & (balls.year >= year - 6) & (balls.left > 0)]
        d["benchmark"] = evaluate.benchmark(window, d)
    return seasons


def next_ball(seasons, years):
    """Player-aware odds, and how much better they are than the engine's own, per match."""
    rows, odds_by_year = [], {}
    for year in years:
        past = [seasons[y] for y in range(2018, year)]
        model = players.NextBall().fit(pd.concat([p[0] for p in past]), np.vstack([p[1] for p in past]))
        d, odds, _ = seasons[year]
        plain, better = odds / odds.sum(1, keepdims=True), model.predict(d, odds)
        odds_by_year[year] = better
        i, e = np.arange(len(d)), d.ev.values
        gain = np.log(better[i, e].clip(1e-5) / plain[i, e].clip(1e-5))
        rows.append(pd.DataFrame(dict(id=d.id.values, gain=gain, h=better[:, 0], h0=plain[:, 0], out=d.out.values)))
    a = pd.concat(rows)
    group = pd.qcut(a.h / a.h0, 5, labels=False)
    fifths = [[g.h.sum() / g.h0.sum(), g.out.sum() / g.h0.sum()] for _, g in a.groupby(group)]
    return odds_by_year, evaluate.match_bootstrap(a.id, a.gain.values), np.array(fifths).tolist()


def simulate(seasons, years, desk, repeats):
    results = []
    for year in years:
        d, odds, raw_after = seasons[year]
        after = marketmaking.shifted(d.true_raw.values, d.price.values, raw_after)
        ids = d.id.values
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        for a, b in zip(starts, np.r_[starts[1:], len(d)]):
            args = d.price.values[a:b], odds[a:b], after[a:b], d.ev.values[a:b], d.y1.values[a]
            for r in range(repeats):
                rng = np.random.default_rng([int(ids[a]), r])
                results.append(marketmaking.run_match(*args, rng, desk))
    return marketmaking.summary(results, repeats)


def choose_desk(seasons):
    best = None
    for half in (0.5, 1, 1.5):
        for lean in (0, 0.002, 0.006, 0.015):
            for width in (0, 0.25, 0.5):
                desk = marketmaking.Desk(half, lean, width)
                s = simulate(seasons, CHOICES, desk, 4)
                score = s["mean"] - 0.5 * s["swing"]
                if best is None or score > best[0]:
                    best = score, desk
    return best[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "raw"))
    args = parser.parse_args()
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    balls, matches = data.load(data.download(args.data))
    print(len(matches), "matches,", int(matches.clean.sum()), "clean,", len(balls), "balls")
    seasons = price_seasons(balls, matches, cache)
    test = pd.concat([seasons[y][0] for y in TEST])
    y = test.y1.values
    error = lambda c: (test[c].values - y) ** 2
    odds, gain, fifths = next_ball(seasons, TEST)
    _, gain_choice, _ = next_ball(seasons, (2021, 2022, 2023, 2024))
    hazard = lambda years: np.concatenate([seasons[k][1][:, 0] for k in years])
    earlier = range(2017, 2025)
    desk = choose_desk(seasons)
    plain = marketmaking.Desk(desk.half_spread)
    results = dict(
        matches=int(test.id.nunique()),
        balls=len(test),
        brier=dict(engine=evaluate.brier(test.price, y), benchmark=evaluate.brier(test.benchmark, y), coin=0.25),
        engine_minus_benchmark=evaluate.match_bootstrap(test.id, error("price") - error("benchmark")),
        calibration=evaluate.calibration(test, "price"),
        first_side_win_rate={k: float(seasons[k][0].groupby("id").y1.first().mean()) for k in TEST},
        clustering=dict(
            test=evaluate.wicket_clustering(test, hazard(TEST)),
            earlier=evaluate.wicket_clustering(pd.concat([seasons[k][0] for k in earlier]), hazard(earlier)),
        ),
        player_gain=dict(test=gain, earlier=gain_choice, wicket_fifths=fifths),
        desk=dict(
            settings=vars(desk),
            fixed=simulate(seasons, TEST, plain, 20),
            controlled=simulate(seasons, TEST, desk, 20),
        ),
    )
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(results, indent=1))
    with open(cache / "test.pkl", "wb") as f:
        pickle.dump(dict(seasons={k: seasons[k] for k in TEST}, odds=odds, matches=matches), f)
    print(json.dumps({k: results[k] for k in ("brier", "engine_minus_benchmark", "player_gain")}, indent=1))
    print({k: round(results["desk"][k]["swing"], 1) for k in ("fixed", "controlled")}, desk)


if __name__ == "__main__":
    main()
