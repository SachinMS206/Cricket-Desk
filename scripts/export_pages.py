"""Write the match files used by the web page: python scripts/export_pages.py   (after run_all.py)"""

import json
import pickle
from pathlib import Path

import numpy as np

from cricketdesk.data import current_name
from cricketdesk.marketmaking import shifted

ROOT = Path(__file__).resolve().parent.parent
SHOWN = [0, 1, 2, 3, 5, 6]  # wicket, dot, 1, 2, 4, 6


def milli(values):
    return np.rint(np.asarray(values) * 1000).astype(int).tolist()


def main():
    saved = pickle.loads((ROOT / "cache" / "test.pkl").read_bytes())
    matches = saved["matches"].set_index("id")
    names = json.loads((ROOT / "docs" / "names.json").read_text())
    place = {n: i for i, n in enumerate(names)}
    for season, (d, plain, raw_after) in saved["seasons"].items():
        odds = saved["odds"][season]
        after = shifted(d.true_raw.values, d.price.values, raw_after)
        usual = plain[:, 0] / plain.sum(1)
        out = []
        for match_id in d.id.unique():
            k = np.flatnonzero(d.id.values == match_id)
            x, m = d.iloc[k], matches.loc[match_id]
            out.append(
                dict(
                    i=int(match_id),
                    d=m.date,
                    a=current_name(m.bat1),
                    b=current_name(m.bat2),
                    v=m.venue,
                    s=m.stage,
                    w=int(x.y1.iloc[0]),
                    tie=bool(m.tie),
                    n1=int((x.inn == 1).sum()),
                    q=milli(x.price),
                    z=[milli(after[k, c]) for c in SHOWN],
                    p=[milli(odds[k, c]) for c in SHOWN],
                    e=x.ev.tolist(),
                    ze=milli(after[k, x.ev.values]),
                    r=x.runs.tolist(),
                    k=x.wk.tolist(),
                    l=x.left.tolist(),
                    t=x.tot.tolist(),
                    h=milli(odds[k, 0]),
                    g=np.rint(odds[k, 0] / usual[k] * 100).astype(int).tolist(),
                    bt=[place[n] for n in x.batter],
                    bw=[place[n] for n in x.bowler],
                )
            )
        (ROOT / "docs" / f"m{season}.json").write_text(json.dumps(out, separators=(",", ":")))
        print(season, len(out), "matches")


if __name__ == "__main__":
    main()
