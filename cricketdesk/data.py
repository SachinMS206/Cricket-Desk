"""Turn Cricsheet JSON into one row per delivery, with the match state just before the ball."""

import json
import re
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

SOURCE = "https://github.com/ritesh-ojha/IPL-DATASET"
RENAMED = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# What a delivery can do. The last two are extras that do not use up a ball.
OUTCOMES = ["wicket", "0", "1", "2", "3", "4", "6", "extra", "extra+4"]
RUNS = [0, 0, 1, 2, 3, 4, 6, 1, 5]
WICKET, EXTRA, BIG_EXTRA = 0, 7, 8


def current_name(team):
    return RENAMED.get(team, team)


def download(folder):
    """Fetch a public copy of the Cricsheet IPL archive (Open Data Commons Attribution License)."""
    folder = Path(folder)
    if not folder.exists():
        subprocess.run(["git", "clone", "--depth", "1", SOURCE, str(folder)], check=True)
    return folder / "zip" / "ipl_json.zip"


def outcome_code(total, legal, wicket):
    if wicket:
        return WICKET
    if not legal:
        return EXTRA if total < 4 else BIG_EXTRA
    return {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 5}.get(total, 6)


def load(zip_path):
    """Return (balls, matches). Rain-shortened and unfinished matches are kept in `matches` but
    marked not clean, and their balls are left out."""
    rows, matches = [], []
    archive = zipfile.ZipFile(zip_path)
    for name in archive.namelist():
        if not re.fullmatch(r"\d+\.json", name):
            continue
        match = json.loads(archive.read(name))
        info, match_id = match["info"], int(name[:-5])
        result = info["outcome"]
        winner = result.get("winner") or result.get("eliminator")
        innings = [i for i in match["innings"] if not i.get("super_over")]
        target = innings[1].get("target", {}) if len(innings) > 1 else {}
        clean = (
            winner is not None
            and result.get("method") is None
            and len(innings) == 2
            and target.get("overs", 20) == 20
            and info["overs"] == 20
        )
        first = innings[0]["team"]
        second = next(t for t in info["teams"] if t != first)
        matches.append(
            dict(
                id=match_id,
                date=info["dates"][0],
                year=int(info["dates"][0][:4]),
                bat1=first,
                bat2=second,
                winner=winner,
                tie=result.get("result") == "tie",
                venue=info["venue"].split(",")[0],
                stage=info["event"].get("stage") or "",
                clean=clean,
            )
        )
        if clean:
            rows += _innings_rows(match_id, innings, int(winner == first))
    balls = pd.DataFrame(rows)
    matches = pd.DataFrame(matches).sort_values(["date", "id"]).reset_index(drop=True)
    return balls.merge(matches[["id", "year"]], on="id"), matches


def _innings_rows(match_id, innings, first_side_won):
    rows, first_total = [], None
    for number, side in enumerate(innings, start=1):
        runs = wickets = since_wicket = 0
        left = 120
        for over in side["overs"]:
            for ball in over["deliveries"]:
                extras = ball.get("extras", {})
                legal = not ("wides" in extras or "noballs" in extras)
                outs = [w for w in ball.get("wickets", []) if w["kind"] != "retired hurt"]
                total = ball["runs"]["total"]
                rows.append(
                    dict(
                        id=match_id,
                        inn=number,
                        left=left,
                        runs=runs,
                        wk=wickets,
                        need=first_total + 1 - runs if number == 2 else 0,
                        since=since_wicket,
                        tot=total,
                        legal=int(legal),
                        out=int(bool(outs)),
                        batter=ball["batter"],
                        bowler=ball["bowler"],
                        ev=outcome_code(total, legal, bool(outs)),
                        y1=first_side_won,
                    )
                )
                runs += total
                wickets += len(outs)
                left -= legal
                since_wicket = 0 if outs else since_wicket + legal
        if number == 1:
            first_total = runs
    return rows
