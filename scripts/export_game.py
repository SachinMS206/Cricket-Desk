"""Write the matches used by the market-making game: python scripts/export_game.py   (after run_all.py)"""

import json
import pickle
from pathlib import Path

import numpy as np

from cricketdesk import core, optimal
from cricketdesk.data import current_name

ROOT = Path(__file__).resolve().parent.parent
RISK, EACH, REACH = 0.001, 12, 10  # optimiser's risk setting, matches per season, positions kept


def main():
    saved = pickle.loads((ROOT / "cache" / "test.pkl").read_bytes())
    matches, out = saved["matches"].set_index("id"), []
    for season, (d, odds, after) in saved["seasons"].items():
        grid = np.load(ROOT / "cache" / f"grid{season}.npz")
        tables = core.quotes(grid["q1"], grid["q2"], grid["u"], grid["v"], RISK)
        chosen = np.random.default_rng(season).choice(d.id.unique(), EACH, replace=False)
        for match_id in chosen:
            k = np.flatnonzero(d.id.values == match_id)
            x, m = d.iloc[k], matches.loc[match_id]
            mid, z = x.true_raw.values * 100, after[k] * 100
            move = np.abs(z - mid[:, None])
            ask, bid = optimal.policy_rows(x, tables)
            keep = slice(core.LIMIT - REACH, core.LIMIT + REACH + 1)
            tenth = lambda v: np.rint(np.asarray(v) * 10).astype(int).tolist()
            steps = lambda v: np.rint(v[:, keep] / core.STEP).astype(int).tolist()
            out.append(
                dict(
                    a=current_name(m.bat1), b=current_name(m.bat2), d=m.date, w=int(x.y1.iloc[0]),
                    n1=int((x.inn == 1).sum()), q=tenth(mid), z=tenth(z[np.arange(len(k)), x.ev.values]),
                    s=tenth((odds[k] * move**2).sum(1)), m=tenth((odds[k] * move).sum(1)),
                    e=x.ev.tolist(), r=x.runs.tolist(), t=x.tot.tolist(), k=x.wk.tolist(), l=x.left.tolist(),
                    ask=steps(ask), bid=steps(bid),
                )
            )  # fmt: skip
    (ROOT / "docs" / "game.json").write_text(json.dumps(out, separators=(",", ":")))
    print(len(out), "matches")


if __name__ == "__main__":
    main()
