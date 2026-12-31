"""Draw the README charts from results.json: python scripts/charts.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GREEN, PINK, GREY, INK = "#2f6b51", "#b3185f", "#8aa396", "#10291d"
plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 14,
        "figure.facecolor": "white",
    }
)


def main():
    r = json.loads((ROOT / "results" / "results.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    c = np.array(r["calibration"])
    ax[0].plot([0, 1], [0, 1], color=GREY, lw=1.5, ls="--")
    ax[0].vlines(c[:, 0], c[:, 2], c[:, 3], color=PINK, alpha=0.35, lw=5)
    ax[0].plot(c[:, 0], c[:, 1], "o", color=PINK, ms=8)
    ax[0].set(title="Too keen on the side batting first", xlabel="what the model said", ylabel="how often they won")
    for axis in (ax[0].xaxis, ax[0].yaxis):
        axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    names = ["0-2", "3-5", "6-11", "12-23", "24+"]
    for key, label, colour, dx in (
        ("earlier", "2017 to 2024", GREEN, -0.1),
        ("test", "2025 and 2026, unseen", PINK, 0.1),
    ):
        w = np.array(r["clustering"][key])
        ax[1].errorbar(
            np.arange(5) + dx, w[:, 2] - 1, 1.96 * w[:, 3], fmt="o", color=colour, label=label, ms=8, lw=3, alpha=0.85
        )
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].set(
        title="Wickets don't come in clusters", xlabel="balls since the last wicket", ylabel="wickets, against expected"
    )
    ax[1].set_xticks(range(5), names)
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[1].legend(frameon=False, loc="lower right")
    edges = np.arange(-1500, 1501, 100)
    for key, label, colour in (("fixed", "fixed quotes", GREY), ("controlled", "with risk controls", PINK)):
        h = np.array(r["desk"][key]["histogram"])
        ax[2].stairs(h / h.sum(), edges, fill=True, color=colour, alpha=0.75, label=label)
    ax[2].set(
        title="Risk controls cut the swings by 76%",
        xlabel="desk profit per match (simulated customers), £",
        xlim=(-1000, 1100),
    )
    ax[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[2].legend(frameon=False)
    fig.savefig(ROOT / "charts" / "results.png", dpi=130)


def robustness():
    r = json.loads((ROOT / "results" / "robustness.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    names, swing = list(r["ablation"]), [v["swing"] for v in r["ablation"].values()]
    bars = ax[0].barh(names[::-1], swing[::-1], color=[PINK, GREY, PINK, GREY], height=0.6)
    ax[0].bar_label(bars, fmt="£%.0f", padding=5)
    ax[0].set(title="Leaning does nearly all the work", xlabel="swing in profit per match, £", xlim=(0, 470))
    arrivals, seen = [sorted({c[k] for c in r["customers"]}) for k in ("arrival", "courtsider")]
    grid = np.array([c["cut"] for c in r["customers"]]).reshape(len(arrivals), len(seen))
    ax[1].imshow(
        grid,
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list("p", ["#f6dbe7", PINK]),
        vmin=0.55,
        vmax=0.85,
        aspect="auto",
    )
    for (i, j), v in np.ndenumerate(grid):
        ax[1].text(
            j,
            i,
            f"{v:.0%}",
            ha="center",
            va="center",
            fontsize=17,
            fontweight="bold",
            color="white" if v > 0.7 else INK,
        )
    ax[1].set_xticks(range(len(seen)), [f"{v:.0%}" for v in seen])
    ax[1].set_yticks(range(len(arrivals)), [f"{v:.0%}" for v in arrivals])
    ax[1].spines[:].set_visible(False)
    ax[1].tick_params(length=0)
    ax[1].set(
        title="The cut survives other customers",
        xlabel="balls with a customer who already knows the result",
        ylabel="balls with an ordinary customer",
    )
    known = {float(k): v for k, v in r["matches_needed"].items()}
    scale = np.mean([v * k**2 for k, v in known.items()])
    gap = np.linspace(0.001, 0.008, 200)
    ax[2].plot(gap, scale / gap**2, color=GREEN, lw=3)
    ax[2].axhline(140, color=PINK, lw=2)
    ax[2].text(0.0011, 132, "140 test matches", color=PINK, ha="left", va="top", fontweight="bold")
    ax[2].set(
        title="A small edge needs far more matches",
        xlabel="true gap in Brier score",
        ylabel="matches needed",
        yscale="log",
        yticks=[100, 300, 1000, 3000],
    )
    ax[2].yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.savefig(ROOT / "charts" / "robustness.png", dpi=130)



def leagues():
    r = json.loads((ROOT / "results" / "other_leagues.json").read_text())
    o = json.loads((ROOT / "results" / "optimal_desk.json").read_text())["as assumed"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    rows = [("All four", r["all"])]
    for key, name in (("bbl", "Big Bash"), ("psl", "PSL"), ("cpl", "CPL"), ("t20i", "T20 internationals")):
        rows.append((name, r["by_league"][key]))
    for y, (name, v) in enumerate(rows[::-1]):
        mid, low, high = v["engine_minus_benchmark"]
        ax[0].plot([low, high], [y, y], color=PINK if y == 4 else GREEN, lw=5, alpha=0.4)
        ax[0].plot(mid, y, "o", color=PINK if y == 4 else GREEN, ms=9)
    ax[0].axvline(0, color=INK, lw=1)
    ax[0].set_yticks(range(5), [f"{n}\n{v['matches']:,} matches" for n, v in rows[::-1]])
    ax[0].set(title="Still a tie, on 1,315 new matches", xlabel="engine's error minus benchmark's (left is better)")
    ax[0].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.005))
    names = {"raw": "engine", "price": "engine,\ncorrected", "benchmark": "simple\nmodel"}
    for dx, key, label, colour in ((-0.1, "ipl", "IPL", GREEN), (0.1, "all", "other leagues", PINK)):
        m = np.array([r[key]["movement"][k] for k in names])
        ax[1].vlines(np.arange(3) + dx, m[:, 1], m[:, 2], color=colour, lw=5, alpha=0.4)
        ax[1].plot(np.arange(3) + dx, m[:, 0], "o", color=colour, ms=9, label=label)
    ax[1].axhline(1, color=INK, lw=1)
    ax[1].set_xticks(range(3), names.values())
    ax[1].set(title="Do prices move the right amount?", ylabel="movement (1 is honest)", ylim=(0.4, 1.15))
    ax[1].legend(frameon=False, loc="lower left")
    best, edge = np.array([[v["swing"], v["income"]] for v in o["rows"]]), np.array([e[:2] for e in o["edge"]])
    cloud = np.array([c[:2] for c in o["rules"]])
    ax[2].plot(cloud[:, 0], cloud[:, 1], "o", color=GREY, alpha=0.45, ms=6, label="simple rules")
    ax[2].plot(edge[:, 0], edge[:, 1], color=GREEN, lw=2.5, label="best of the rules")
    ax[2].plot(best[:, 0], best[:, 1], "o-", color=PINK, lw=2.5, ms=8, label="solved")
    ax[2].set(title="More income for the same risk", xlim=(35, 140), ylim=(60, 110))
    ax[2].set(xlabel="swing in profit per match, £", ylabel="average profit per match, £")
    ax[2].legend(frameon=False, loc="lower right")
    fig.savefig(ROOT / "charts" / "leagues.png", dpi=130)


if __name__ == "__main__":
    main()
    robustness()
    leagues()
