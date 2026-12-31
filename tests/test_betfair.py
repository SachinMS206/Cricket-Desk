"""The importer, on small files in Betfair's historical format built from known prices."""

import bz2
import json

import numpy as np

from cricketdesk import betfair


def market(path, chance, clock):
    def definition(live, status="ACTIVE"):
        runners = [
            dict(id=1, name="A", status=status),
            dict(id=2, name="B", status="LOSER" if status != "ACTIVE" else status),
        ]
        return dict(
            eventTypeId="4",
            marketType="MATCH_ODDS",
            marketTime="2025-05-03T14:00:00.000Z",
            inPlay=live,
            runners=runners,
        )

    trades = lambda p: [dict(id=1, ltp=round(1 / p, 4)), dict(id=2, ltp=round(1 / (1 - p), 4))]
    lines = [dict(pt=(clock[0] - 5) * 6e4, mc=[dict(marketDefinition=definition(False), rc=trades(chance[0]))])]
    lines.append(dict(pt=clock[0] * 6e4, mc=[dict(marketDefinition=definition(True))]))
    for t in np.arange(clock[0], clock[-1]):
        lines.append(dict(pt=t * 6e4, mc=[dict(rc=trades(np.interp(t, clock, chance)))]))
    lines.append(
        dict(pt=(clock[-1] + 2) * 6e4, mc=[dict(marketDefinition=definition(False, "WINNER"), rc=trades(0.99))])
    )
    path.write_bytes(bz2.compress("\n".join(map(json.dumps, lines)).encode()))


def test_known_prices_come_back(tmp_path):
    rng = np.random.default_rng(3)
    first, balls = 124, 246
    clock = np.r_[np.linspace(0, 104, first), np.linspace(119, 220, balls - first)] + 29_000_000
    chance = np.clip(0.5 + np.cumsum(rng.normal(0, 0.02, balls)), 0.05, 0.95)
    market(tmp_path / "1.bz2", chance, clock)
    ((name, raw),) = betfair.read_files(tmp_path)
    definition, names, rows, winner = betfair.parse(betfair.decode(name, raw))
    assert names == {1: "A", 2: "B"} and winner == 1 and definition["eventTypeId"] == betfair.CRICKET
    start, interval, path = betfair.align(rows, 1, 2, first, balls)
    assert abs(start - chance[0]) < 1e-3  # not the 99% traded after the result
    assert abs(interval - chance[first]) < 0.03
    assert np.abs(path - chance).mean() < 0.03
