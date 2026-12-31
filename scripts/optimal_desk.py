"""Best possible quotes against simple rules: python scripts/optimal_desk.py   (about 15 minutes, after run_all.py)"""

import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cricketdesk import core, optimal
from cricketdesk.marketmaking import Customers

ROOT = Path(__file__).resolve().parent.parent
RISKS = (0.0003, 0.001, 0.002, 0.004, 0.008, 0.015)
CROWDS = {
    "as assumed": Customers(),
    "keener views": Customers(0.6, 4.0, 0.08),
    "calmer views": Customers(0.6, 1.6, 0.08),
    "more insiders": Customers(0.6, 2.5, 0.20),
    "half the flow": Customers(0.3, 2.5, 0.08),
}  # the optimiser always believes "as assumed"


def one(job):
    season, crowd = job
    d, odds, after = pickle.loads((ROOT / "cache" / f"{season}.pkl").read_bytes())
    tables = pickle.loads((ROOT / "cache" / f"quotes{season}.pkl").read_bytes())
    repeats = 12 if crowd == "as assumed" else 6
    return job, optimal.frontier(d, odds, after, tables, repeats, CROWDS[crowd])


def compare(results):
    """Set each optimal desk against the best rules at the same swing. Where two rules straddle it,
    blend them, which slightly flatters the rules."""
    rules = sorted(((v.std(), v.mean(), k, v) for k, v in results.items() if k[0] == "rule"), key=lambda r: r[0])
    edge = []
    for r in rules:  # keep only rules that nothing calmer beats
        if not edge or r[1] > edge[-1][1]:
            edge.append(r)
    rows = []
    for risk in RISKS:
        best = results["best", risk]
        swing = best.std()
        row = dict(risk=risk, income=best.mean(), swing=swing, rule_income=None)
        if edge[0][0] <= swing <= edge[-1][0]:
            k = next(k for k in range(1, len(edge)) if edge[k][0] >= swing)
            low, high = edge[k - 1], edge[k]
            w = (swing - low[0]) / (high[0] - low[0])
            rule = (1 - w) * low[3].mean(0) + w * high[3].mean(0)
            gap = best.mean(0) - rule
            draws = gap[np.random.default_rng(0).integers(0, len(gap), (4000, len(gap)))].mean(1)
            row |= dict(rule_income=rule.mean(), rules=[low[2][1:], high[2][1:]])
            row |= dict(gain=[gap.mean(), *np.percentile(draws, [2.5, 97.5])])
        rows.append(row)
    return dict(rows=rows, edge=[[r[0], r[1], *r[2][1:]] for r in edge], rules=[[r[0], r[1], r[2][2]] for r in rules])


def main():
    for season in (2025, 2026):
        g = np.load(ROOT / "cache" / f"grid{season}.npz")
        tables = {r: core.quotes(g["q1"], g["q2"], g["u"], g["v"], r) for r in RISKS}
        (ROOT / "cache" / f"quotes{season}.pkl").write_bytes(pickle.dumps(tables))
    with Pool() as pool:
        runs = dict(pool.map(one, [(s, c) for c in CROWDS for s in (2025, 2026)], chunksize=1))
    out = {}
    for crowd in CROWDS:
        a, b = runs[2025, crowd], runs[2026, crowd]
        out[crowd] = compare({k: np.hstack([a[k][0], b[k][0]]) for k in a})
    (ROOT / "results" / "optimal_desk.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
