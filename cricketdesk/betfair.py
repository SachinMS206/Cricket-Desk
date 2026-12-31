"""Score the engine against real Betfair Exchange prices.

    python -m cricketdesk.betfair FOLDER

FOLDER holds historical data files (Basic tier is enough) for cricket Match Odds, as downloaded
from historicdata.betfair.com. No prices ship with this project: the data belongs to Betfair.

Cricsheet has no clock times, so balls are matched to minutes. The price before play and the price
at the innings break need no guess about pace. The ball-by-ball comparison does, so it is approximate.
"""

import bz2
import gzip
import json
import os
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import current_name
from .evaluate import match_bootstrap

CRICKET = "4"


def read_files(folder):
    for path, _, names in os.walk(folder):
        for name in names:
            full = os.path.join(path, name)
            if name.endswith(".tar"):
                with tarfile.open(full) as archive:
                    for member in archive:
                        if member.isfile():
                            yield member.name, archive.extractfile(member).read()
            else:
                yield full, Path(full).read_bytes()


def decode(name, raw):
    if name.endswith(".bz2"):
        raw = bz2.decompress(raw)
    elif name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return raw.decode("utf8", "ignore")


def parse(text):
    """Return (market definition, {runner id: name}, [(minute, in play, {id: last price})], winner id)."""
    definition, names, last, rows, winner = None, {}, {}, [], None
    for line in text.splitlines():
        if not line.strip():
            continue
        message = json.loads(line)
        for change in message.get("mc", []):
            if "marketDefinition" in change:
                definition = change["marketDefinition"]
                for runner in definition["runners"]:
                    names[runner["id"]] = runner.get("name", str(runner["id"]))
                    if runner["status"] == "WINNER":
                        winner = runner["id"]
            for runner in change.get("rc", []):
                if runner.get("ltp"):
                    last[runner["id"]] = runner["ltp"]
        if definition:
            rows.append((message["pt"] / 60000, bool(definition.get("inPlay")), dict(last)))
    return definition, names, rows, winner


def implied(prices, a, b):
    """Chance of `a`, with the small overround split in proportion."""
    if a not in prices or b not in prices:
        return np.nan
    x, y = 1 / prices[a], 1 / prices[b]
    return x / (x + y)


def innings_break(minutes, chance, earliest=75, latest=150, length=8):
    """The quietest stretch in the window where the break between innings can fall."""
    start = minutes[0]
    offsets = np.arange(earliest, latest - length)
    movement = []
    for m in offsets:
        window = np.interp(start + m + np.arange(length + 1), minutes, chance)
        movement.append(np.abs(np.diff(window)).sum())
    first = start + offsets[int(np.argmin(movement))]
    return first, first + length


def align(rows, a, b, first_innings_balls, balls):
    """Market chance at the start, at the innings break, and (approximately) at every ball."""
    s = pd.DataFrame([(t, live, implied(p, a, b)) for t, live, p in rows], columns=["t", "live", "p"]).dropna()
    live = s[s.live]
    if not len(live):
        return None
    s = s[s.t <= live.t.iloc[-1]]  # after the result the market is flagged as not in play again
    before = s[s.t < live.t.iloc[0]]
    if before.empty or len(live) < 40:
        return None
    b0, b1 = innings_break(live.t.values, live.p.values)
    second = balls - first_innings_balls
    clock = np.r_[
        np.linspace(live.t.iloc[0], b0, first_innings_balls),
        np.linspace(b1, live.t.iloc[-1] - 1, second),
    ]
    at = lambda t: np.interp(t, s.t, s.p)
    return before.p.iloc[-1], float(at((b0 + b1) / 2)), at(clock)


def compare(folder, priced, matches):
    out, read = [], 0
    for name, raw in read_files(folder):
        try:
            definition, names, rows, _ = parse(decode(name, raw))
        except (ValueError, KeyError, OSError, EOFError):
            continue
        if not definition or definition.get("eventTypeId") != CRICKET:
            continue
        if definition.get("marketType") != "MATCH_ODDS":
            continue
        read += 1
        ids = {current_name(v): k for k, v in names.items()}
        m = matches[
            (matches.date == definition["marketTime"][:10])
            & matches.bat1.map(current_name).isin(ids)
            & matches.bat2.map(current_name).isin(ids)
        ]
        if len(m) != 1 or m.id.iloc[0] not in priced.groups:
            continue
        m = m.iloc[0]
        x = priced.get_group(m.id)
        n1 = int((x.inn == 1).sum())
        found = align(rows, ids[current_name(m.bat1)], ids[current_name(m.bat2)], n1, len(x))
        if found is None:
            continue
        won = int(x.y1.iloc[0])
        out.append((m.id, "start", x.price.iloc[0], found[0], won))
        out.append((m.id, "break", x.price.iloc[n1], found[1], won))
        out += [(m.id, "ball", e, p, won) for e, p in zip(x.price, found[2])]
    o = pd.DataFrame(out, columns=["id", "point", "engine", "market", "won"])
    print(f"{read} cricket match-odds markets read, {o.id.nunique()} matched to test matches")
    for point, g in o.groupby("point"):
        e, p = (g.engine - g.won) ** 2, (g.market - g.won) ** 2
        gap, low, high = match_bootstrap(g.id, (e - p).values)
        print(f"{point:6} engine {e.mean():.4f}  market {p.mean():.4f}  gap {gap:+.4f} [{low:+.4f}, {high:+.4f}]")
    return o


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    saved = pickle.loads((root / "cache" / "test.pkl").read_bytes())
    test = pd.concat([s[0] for s in saved["seasons"].values()])
    compare(sys.argv[1], test.groupby("id"), saved["matches"]).to_csv(root / "results" / "market.csv", index=False)
