"""Film the models running: python scripts/simulations.py   (after run_all.py)

1. Play a real chase to the end thousands of times and compare with the engine's price.
2. Put two desks through one match with the same customers.
3. Run both desks through every test match.
4. Fire simulated shots at the particle filter and check its odds.
"""
import pickle
from multiprocessing import Pool

import numpy as np
from videos import BLUE, DEEP, INK, LINE, MATCH, PINK, ROOT, SOFT, STRAW, Scene, ease, encode, play

import forecast
from cricketdesk import marketmaking
from cricketdesk.data import EXTRA, RUNS, WICKET

BALL = 200  # where the chase is picked up
GREY = (120, 148, 133)


def money(v):
    return f"{'-' if v < -0.5 else ''}£{abs(v):,.0f}"


# ---------------------------------------------------------------- 1. Monte Carlo
def simulate_chase(q2, need, left, wickets, n, seed=0):
    """Play the rest of the chase `n` times. Returns runs needed after each ball, and who won."""
    rng = np.random.default_rng(seed)
    need, balls, down = np.full(n, need), np.full(n, left), np.full(n, wickets)
    paths = np.full((n, left + 1), -1)
    paths[:, 0] = need
    live = np.ones(n, bool)
    runs = np.array(RUNS)
    while live.any():
        i = np.flatnonzero(live)
        odds = q2[need[i] - 1, balls[i] - 1, down[i]]
        k = (rng.random(len(i))[:, None] > np.cumsum(odds / odds.sum(1, keepdims=True), 1)).sum(1).clip(0, 8)
        need[i] = np.maximum(0, need[i] - runs[k])
        balls[i] -= k < EXTRA
        down[i] += k == WICKET
        paths[i, left - balls[i]] = need[i]
        live = (need > 0) & (balls > 0) & (down < 10)
    return paths, np.where(need == 0, 1.0, np.where(need == 1, 0.5, 0.0))


def scene_monte_carlo(data, u):
    paths, won, b, engine = data["paths"], data["won"], data["state"], data["engine"]
    s = Scene("1. Play the chase out, 5,000 times", "Each line is one possible finish, ball by ball, drawn from the model's odds.")
    n = max(1, int(len(won) * ease(u / 0.85) ** 2.2))
    x0, x1, y0, y1 = 110, 1016, 420, 960
    top = b["need"] * 1.05
    px, py = lambda ball: x0 + (x1 - x0) * ball / b["left"], lambda need: y1 - (y1 - y0) * need / top
    s.text(x0, 372, f"CSK need {b['need']} from {b['left']}, {b['wk']} wickets down", "label", INK)
    for v in (0, 20, 40, 60, 80):
        s.d.line([(x0, py(v)), (x1, py(v))], fill=LINE, width=2)
        s.text(x0 - 14, py(v), str(v), "small", SOFT, "rm")
    first = max(0, n - 260)
    for j in range(first, n):
        steps = np.flatnonzero(paths[j] >= 0)
        fresh = (j - first) / max(1, n - first)
        colour = PINK if won[j] == 1 else GREY
        colour = tuple(int(d + (c - d) * (0.25 + 0.75 * fresh)) for c, d in zip(colour, DEEP))
        s.d.line([(px(k), py(paths[j, k])) for k in steps], fill=colour, width=2)
    s.text(x0, y1 + 14, "Balls bowled from here", "small", SOFT)
    s.text(x1, y1 + 14, "pink: chase won", "small", PINK, "ra")
    share = won[:n].mean()
    s.text(64, 1010, f"{share:.1%}", "big", INK)
    s.text(64, 1144, f"won in {n:,} simulated finishes", "body", SOFT)
    s.text(690, 1040, f"{engine:.1%}", "title", STRAW)
    s.text(690, 1110, "engine's exact price", "body", SOFT)
    gx0, gx1, gy = 64, 1016, 1262
    s.d.line([(gx0, gy), (gx1, gy)], fill=STRAW, width=3)
    ks = np.unique(np.linspace(1, n, 300).astype(int))
    running = np.cumsum(won)[ks - 1] / ks
    line = [(gx0 + (gx1 - gx0) * k / len(won), gy - np.clip((r - engine) * 600, -46, 46)) for k, r in zip(ks, running)]
    if len(line) > 1:
        s.d.line(line, fill=INK, width=4, joint="curve")
    s.text(gx0, 1316, "Simulated share settling on the exact price", "small", SOFT, "lm")
    return s.image


# ---------------------------------------------------------------- 2. two desks, one match
def desk_log(price, odds, after, event, won, rng, desk, customers=marketmaking.Customers()):
    """The same steps as marketmaking.run_match, keeping the position and value after every ball."""
    mid, z = price * 100, after * 100
    move = np.abs(z - mid[:, None])
    expected, variance = (odds * move).sum(1), (odds * move**2).sum(1)
    chance, view = rng.random((len(mid), 4)), rng.normal(size=len(mid))
    position, cash, rows = 0, 0.0, []
    for i in range(len(mid)):
        half = desk.half_spread + desk.jump_width * expected[i]
        centre = mid[i] - desk.lean * position * variance[i]
        bid, ask = centre - half, centre + half
        values = []
        if chance[i, 0] < customers.arrival:
            values.append((mid[i] + customers.disagreement * view[i], min(ask, 100), max(bid, 0)))
        if chance[i, 1] < customers.courtsider:
            values.append((z[i, event[i]], ask, bid))
        for value, pay, receive in values:
            if value > ask and position > -desk.limit:
                position, cash = position - 1, cash + pay
            elif value < bid and position < desk.limit:
                position, cash = position + 1, cash - receive
        rows.append((position, cash + position * mid[i]))
    rows.append((0, cash + position * 100 * won))
    return np.array(rows)


def scene_two_desks(data, u):
    d, logs, seed_note = data["match"], data["logs"], data["note"]
    s = Scene("2. Two desks, the same customers", "One quotes a fixed width. The other leans its prices against whatever it is holding.")
    n = len(d)
    i = min(n, int(n * ease(u / 0.9)))
    x0, x1 = 110, 1016
    px = lambda k: x0 + (x1 - x0) * k / n
    price = np.r_[d.price.values * 100, 100.0 * d.y1[0]]
    s.text(x0, 356, "Price of an RCB win", "label", SOFT)
    y0, y1 = 400, 570
    for v in (0, 50, 100):
        y = y1 - (y1 - y0) * v / 100
        s.d.line([(x0, y), (x1, y)], fill=LINE, width=2)
        s.text(x0 - 14, y, str(v), "small", SOFT, "rm")
    if i > 1:
        s.d.line([(px(k), y1 - (y1 - y0) * price[k] / 100) for k in range(i + 1)], fill=INK, width=4, joint="curve")
    peak = max(np.abs(log[:, 0]).max() for log in logs)
    most = max(np.abs(log[:, 1]).max() for log in logs)
    for title, column, centre, tall, limit in (("Position, in lots", 0, 720, 82, peak), ("Profit or loss", 1, 960, 92, most)):
        s.text(x0, centre - tall - 40, title, "label", SOFT)
        s.d.line([(x0, centre), (x1, centre)], fill=LINE, width=2)
        for log, colour in zip(logs, (BLUE, PINK)):
            if i > 1:
                points = [(px(k), centre - tall * log[k, column] / limit) for k in range(i + 1)]
                s.d.line(points, fill=colour, width=5, joint="curve")
    for x, name, log, colour in ((64, "Fixed width", logs[0], BLUE), (560, "Leaning", logs[1], PINK)):
        s.text(x, 1100, name, "label", colour)
        s.text(x, 1140, money(log[i, 1]), "title", INK)
        s.text(x, 1216, f"largest position {int(np.abs(log[: i + 1, 0]).max())} lots", "body", SOFT)
    s.text(64, 1302, seed_note, "small", SOFT)
    return s.image


# ---------------------------------------------------------------- 3. every test match
def scene_all_matches(data, u):
    profit = data["profit"]
    s = Scene("3. Run every test match", "One dot per match: the profit or loss of each desk, with the same customers for both.")
    total = len(profit)
    shown = max(1, int(total * ease(u / 0.82)))
    x0, x1, reach = 64, 1016, 1000
    px = lambda v: x0 + (x1 - x0) * (np.clip(v, -reach, reach) + reach) / (2 * reach)
    for row, (name, colour, base) in enumerate((("Fixed width", BLUE, 700), ("Leaning", PINK, 1090))):
        s.text(x0, base - 330, name, "mid", colour)
        s.d.line([(x0, base + 12), (x1, base + 12)], fill=LINE, width=2)
        s.d.line([(px(0), base - 300), (px(0), base + 12)], fill=LINE, width=2)
        heights = {}
        for v in profit[:shown, row]:
            slot = int(np.floor(np.clip(v, -reach, reach - 1) / 50))
            level = heights.get(slot, 0)
            heights[slot] = level + 1
            x, y = px(slot * 50 + 25), base - level * 11
            s.d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=colour)
        spread = profit[:shown, row].std() if shown > 2 else 0
        s.text(x1, base - 330, money(spread), "mid", INK, "ra")
        s.text(x1, base - 274, "swing so far", "small", SOFT, "ra")
    for v in (-1000, -500, 0, 500, 1000):
        s.text(min(max(px(v), 110), 960), 1116, money(v) + ("+" if v == 1000 else ""), "small", SOFT, "ma")
    s.text(64, 1190, f"{shown} of {total} matches", "body", INK)
    s.text(64, 1240, "One run of customers per match. Over 20 runs the cut averages 76%.", "small", SOFT)
    s.text(64, 1302, "Real matches and results. Simulated customers.", "small", SOFT)
    return s.image


# ---------------------------------------------------------------- 4. testing the particle filter
def scene_filter_test(data, u):
    checks = data["checks"]
    s = Scene("4. Test the shot model on 1,000 shots", "Each simulated shot has its own speed, bounce and grass. Dots on the line mean the odds were honest.")
    shots = max(1, int(len(checks) * ease(u / 0.85) ** 1.6))
    rows = np.array([r for shot in checks[:shots] for r in shot], float)
    x0, y0, size = 150, 400, 640
    at = lambda a, b: (x0 + a * size, y0 + size - b * size)
    for v in (0, 0.5, 1):
        s.d.line([at(0, v), at(1, v)], fill=LINE, width=2)
        s.text(x0 - 14, at(0, v)[1], f"{v:.0%}", "small", SOFT, "rm")
        s.text(at(v, 0)[0], y0 + size + 14, f"{v:.0%}", "small", SOFT, "ma")
    s.d.line([at(0, 0), at(1, 1)], fill=SOFT, width=3)
    band = np.minimum((rows[:, 0] * 10).astype(int), 9)
    for k in range(10):
        hit = rows[band == k]
        if len(hit):
            x, y = at(hit[:, 0].mean(), hit[:, 1].mean())
            r = 7 + np.sqrt(len(hit)) / 3
            s.d.ellipse([x - r, y - r, x + r, y + r], fill=PINK)
    s.text(x0 + 14, y0 + 10, "how often it reached the rope", "small", SOFT)
    s.text(x0 + size / 2, y0 + size + 54, "what the model said", "small", SOFT, "ma")
    s.text(64, 1160, f"{shots:,}", "title", INK)
    s.text(64, 1232, "simulated shots", "body", SOFT)
    error = np.mean((rows[:, 0] - rows[:, 1]) ** 2)
    s.text(400, 1160, f"{error:.3f}", "title", INK)
    s.text(400, 1232, "forecast error", "body", SOFT)
    s.text(720, 1160, f"{rows[:, 1].var():.3f}", "title", SOFT)
    s.text(720, 1232, "if always average", "body", SOFT)
    return s.image


def prepare():
    saved = pickle.loads((ROOT / "cache" / "test.pkl").read_bytes())
    grid = np.load(ROOT / "cache" / "grid2025.npz")
    fixed, leaning = marketmaking.Desk(1.5), marketmaking.Desk(1.5, 0.015, 0.25)
    profit = []
    for season, (d, odds, raw_after) in saved["seasons"].items():
        after = marketmaking.shifted(d.true_raw.values, d.price.values, raw_after)
        for match_id in d.id.unique():
            k = np.flatnonzero(d.id.values == match_id)
            args = d.price.values[k], odds[k], after[k], d.ev.values[k], d.y1.values[k[0]]
            pair = [marketmaking.run_match(*args, np.random.default_rng([int(match_id), 0]), x)[0] for x in (fixed, leaning)]
            profit.append(pair)
            if match_id == MATCH:
                match = d.iloc[k].reset_index(drop=True)
                logs = [desk_log(*args, np.random.default_rng([MATCH, 0]), x) for x in (fixed, leaning)]
                assert np.allclose([log[-1, 1] for log in logs], pair)  # same steps as the tested code
    b = match.iloc[BALL]
    state = dict(need=int(b.need), left=int(b.left), wk=int(b.wk))
    paths, won = simulate_chase(grid["q2"], state["need"], state["left"], state["wk"], 5000)
    engine = float(grid["v"][state["need"], state["left"], state["wk"]])
    print(f"simulated {won.mean():.4f}, exact {engine:.4f}, sampling error {won.std() / np.sqrt(len(won)):.4f}")
    times, _, rope = forecast.load_shot()
    with Pool() as pool:
        checks = pool.map(forecast.one_check, [(i, times, rope) for i in range(1000)])
    print("one run per match, swing:", np.array(profit).std(0).round(0))
    note = "RCB v CSK, 3 May 2025. Real match, simulated customers."
    return [
        (scene_monte_carlo, dict(paths=paths, won=won, state=state, engine=engine), 12),
        (scene_two_desks, dict(match=match, logs=logs, note=note), 13),
        (scene_all_matches, dict(profit=np.array(profit)), 10),
        (scene_filter_test, dict(checks=checks), 10),
    ]


if __name__ == "__main__":
    encode(play(prepare()), ROOT / "media" / "models-running.mp4")
