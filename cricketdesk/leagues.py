"""Other T20 leagues, from a public table of Cricsheet deliveries (CC BY-SA 4.0).

The table does not say which balls were wides or no-balls, or who won. Both are worked out here, and
`check` compares the result with IPL matches whose full files are available.
"""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .data import EXTRA, RUNS, WICKET, outcome_code

SOURCE = "https://github.com/himmatsgrewal/pitchnama"
FULL_MEMBERS = {
    "Afghanistan", "Australia", "Bangladesh", "England", "India", "Ireland",
    "New Zealand", "Pakistan", "South Africa", "Sri Lanka", "West Indies", "Zimbabwe",
}  # fmt: skip


def download(folder):
    folder = Path(folder)
    if not folder.exists():
        subprocess.run(["git", "clone", "--depth", "1", SOURCE, str(folder)], check=True)
    return folder / "data" / "deliveries.parquet"


def mark_legal(d):
    """1 for a ball that counts. A full over has six, so any surplus must be wides or no-balls."""
    extras, bat = d.runs_extras.values, d.runs_batter.values
    legal = np.ones(len(d), int)
    legal[(extras > 0) & (bat > 0)] = 0  # runs off the bat plus an extra can only be a no-ball
    maybe = (extras > 0) & (bat == 0)
    for rows in d.groupby(["match_id", "innings", "over"], sort=False).indices.values():
        rows = np.sort(rows)
        surplus = len(rows) - 6 - (legal[rows] == 0).sum()
        unsure = rows[maybe[rows]]
        if surplus > 0 or len(rows) < 6:
            # most single extras are wides, so in an unfinished over treat them all as wides
            legal[unsure if len(rows) < 6 else unsure[:surplus]] = 0
    return legal


def winner_is_first(m):
    """1, 0, or None when rain, a shortened match or a missing result makes it unclear."""
    total = m.groupby("innings").runs_total.sum()
    if 2 not in total.index:
        return None
    first, second = total[1], total[2]
    balls, outs = m.groupby("innings").legal.sum(), m.groupby("innings").out.sum()
    finished = lambda k: balls[k] >= 119 or outs[k] >= 10  # allow for one miscounted ball
    if not finished(1):
        return None
    if second > first:
        return 0
    if not finished(2):
        return None
    if second < first:
        return 1
    if 4 in total.index and total[3] != total[4]:
        return int(total[4] > total[3])  # the side batting second goes first in a super over
    return None


def load(path, competitions=("bbl", "psl", "cpl", "t20i"), first_year=2019):
    d = pd.read_parquet(path)
    d = d[d.competition.isin(competitions) & (d.date >= f"{first_year}-01-01")].copy()
    d = d[(d.competition != "t20i") | (d.team_a.isin(FULL_MEMBERS) & d.team_b.isin(FULL_MEMBERS))]
    d = d.reset_index(drop=True)
    d["legal"], d["out"] = mark_legal(d), d.batter_out.astype(int)
    result = {k: winner_is_first(m) for k, m in d.groupby("match_id", sort=False)}
    d["y1"] = d.match_id.map(result)
    d = d[d.y1.notna() & (d.innings <= 2)].copy()
    by = d.groupby(["match_id", "innings"], sort=False)
    d["left"] = 120 - (by.legal.cumsum() - d.legal)
    d["runs"] = by.runs_total.cumsum() - d.runs_total
    d["wk"] = by.out.cumsum() - d.out
    target = d[d.innings == 1].groupby("match_id").runs_total.sum() + 1
    d["need"] = np.where(d.innings == 2, d.match_id.map(target) - d.runs, 0)
    fell = by.out.cumsum() - d.out
    d["since"] = d.groupby([d.match_id, d.innings, fell], sort=False).legal.cumsum() - d.legal
    code = [outcome_code(t, a, w) for t, a, w in zip(d.runs_total, d.legal, d.out)]
    d = d.assign(ev=code, inn=d.innings, tot=d.runs_total, id=d.match_id.astype(int), year=d.date.str[:4].astype(int))
    keep = ["id", "competition", "date", "year", "inn", "left", "runs", "wk", "need", "since"]
    d = d[keep + ["tot", "legal", "out", "batter", "bowler", "ev", "y1"]].astype({"y1": int})
    return d[(d.left > 0) & (d.wk < 10) & ((d.inn == 1) | (d.need > 0))].reset_index(drop=True)


def check(path, ipl_balls, first_year=2019):
    """Share of IPL balls whose rebuilt state and result match the full Cricsheet files."""
    mine = load(path, ("ipl",), first_year)
    true = ipl_balls[(ipl_balls.year >= first_year) & (ipl_balls.left > 0)]
    shared = sorted(set(mine.id) & set(true.id))
    same, total, off = 0, 0, []
    key = lambda d, i, k: d[(d.id == i) & (d.inn == k)]
    wrong_result = 0
    for i in shared:
        a, b = mine[mine.id == i], true[true.id == i]
        wrong_result += a.y1.iloc[0] != b.y1.iloc[0]
        for k in (1, 2):
            x, y = a[a.inn == k], b[b.inn == k]
            n = min(len(x), len(y))
            total += max(len(x), len(y))
            gap = np.abs(x.left.values[:n] - y.left.values[:n])
            off += gap.tolist()
            agree = (gap == 0) & (x.runs.values[:n] == y.runs.values[:n]) & (x.wk.values[:n] == y.wk.values[:n])
            same += agree.sum()
    return dict(
        matches=len(shared), full_file_matches=int(true.id.nunique()), rebuilt=int(mine.id.nunique()),
        same_state=same / total, off_by_more_than_one=float(np.mean(np.array(off) > 1)), wrong_result=int(wrong_result),
    )  # fmt: skip
