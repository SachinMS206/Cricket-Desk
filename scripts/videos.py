"""Draw the explainer videos from the saved results: python scripts/videos.py [desk|shot]

Everything on screen is model output. No broadcast footage is used.
"""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tracking"))
W, H, FPS = 1080, 1350, 30
DEEP, FIELD, LINE = (11, 50, 35), (17, 70, 50), (47, 107, 81)
INK, SOFT, PINK, STRAW, BLUE = (246, 248, 241), (185, 208, 192), (255, 95, 174), (243, 223, 174), (143, 211, 255)
MATCH = 1473489  # RCB v CSK, 3 May 2025, won by two runs


def font(size, weight="Bold"):
    for folder in ("/usr/share/fonts/opentype/inter/Inter-%s.otf", "Inter-%s.otf"):
        try:
            return ImageFont.truetype(folder % weight, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


F = {
    n: font(s, w)
    for n, s, w in [
        ("title", 58, "Bold"),
        ("big", 116, "Bold"),
        ("mid", 46, "Bold"),
        ("body", 32, "Medium"),
        ("label", 26, "SemiBold"),
        ("small", 24, "Medium"),
    ]
}


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def mix(a, b, u):
    return tuple(int(p + (q - p) * u) for p, q in zip(a, b))


class Scene:
    """A blank frame with a headline, plus helpers for text and charts."""

    def __init__(self, title, note=""):
        self.image = Image.new("RGB", (W, H), DEEP)
        self.d = ImageDraw.Draw(self.image)
        y = self.wrap(title, 64, 60, F["title"], INK, 68)
        if note:
            self.wrap(note, 64, y + 14, F["body"], SOFT, 42)

    def wrap(self, text, x, y, f, colour, step, width=W - 128):
        line = ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if self.d.textlength(trial, font=f) > width:
                self.d.text((x, y), line, font=f, fill=colour)
                y, line = y + step, word
            else:
                line = trial
        self.d.text((x, y), line, font=f, fill=colour)
        return y + step

    def text(self, x, y, s, f="label", colour=INK, anchor="la"):
        self.d.text((x, y), s, font=F[f], fill=colour, anchor=anchor)


def encode(frames, path):
    part = path.with_suffix(".part.mp4")
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(part),
    ]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    n = 0
    for im in frames:
        pipe.stdin.write(im.tobytes())
        n += 1
    pipe.stdin.close()
    if pipe.wait() == 0:
        part.rename(path)
    print(path.name, round(n / FPS, 1), "seconds")


# ---------------------------------------------------------------- how the desk works
def load_desk():
    saved = pickle.loads((ROOT / "cache" / "test.pkl").read_bytes())
    d, _, raw_after = saved["seasons"][2025]
    keep = (d.id == MATCH).values
    from cricketdesk.marketmaking import shifted

    after = shifted(d.true_raw.values, d.price.values, raw_after)
    grid = np.load(ROOT / "cache" / "grid2025.npz")["v"]
    results = json.loads((ROOT / "results" / "results.json").read_text())
    return d[keep].reset_index(drop=True), saved["odds"][2025][keep], after[keep], grid, results


NAMES = [("Wicket", 0), ("Dot", 1), ("1 run", 2), ("2 runs", 3), ("Four", 5), ("Six", 6)]


def scene_learn(data, u):
    d, odds, _, _, _ = data
    s = Scene(
        "1. Learn what a ball can do",
        "Trained on earlier seasons only. The odds change with the score, the wickets and who is playing.",
    )
    stops = [6, 60, 112, 170, 215, 240]
    at = u * (len(stops) - 1)
    k = min(int(at), len(stops) - 2)
    blend = ease((at - k - 0.45) / 0.55)
    i = stops[k] if blend < 0.5 else stops[k + 1]
    now = odds[stops[k]] * (1 - blend) + odds[stops[k + 1]] * blend
    b = d.iloc[i]
    side = "RCB" if b.inn == 1 else "CSK"
    bowled = 120 - b.left
    s.text(64, 356, f"{side} {b.runs}-{b.wk}", "mid")
    s.text(64, 418, f"{bowled // 6}.{bowled % 6} overs, {b.bowler} to {b.batter}", "body", SOFT)
    for row, (name, code) in enumerate(NAMES):
        y = 530 + row * 118
        s.text(64, y + 32, name, "body", INK, "lm")
        s.d.rounded_rectangle([230, y, 230 + 8 + now[code] * 1250, y + 64], 8, fill=PINK if code == 0 else SOFT)
        s.text(256 + now[code] * 1250, y + 32, f"{now[code]:.0%}", "body", INK, "lm")
    return s.image


def colour_map(v):
    low, middle, high = np.array(FIELD), np.array(STRAW), np.array(PINK)
    v = v[..., None]
    return np.where(v < 0.5, low + (middle - low) * v * 2, middle + (high - middle) * (v - 0.5) * 2).astype(np.uint8)


def scene_backwards(data, u):
    d, _, _, grid, _ = data
    s = Scene(
        "2. Work backwards from the end",
        "After the last ball the result is known. Step back one ball at a time and every state gets a price.",
    )
    x0, y0, w, h, needs = 150, 390, 860, 720, 200
    shown = int(round(120 * ease(u / 0.72)))
    block = grid[1 : needs + 1, 1:121, 3][::-1, ::-1]  # needs 200..1 down the side, 120..1 balls left across
    picture = colour_map(block)
    picture[:, : 120 - shown] = FIELD
    s.image.paste(Image.fromarray(picture).resize((w, h), Image.NEAREST), (x0, y0))
    if 0 < shown < 120:
        edge = x0 + w * (120 - shown) / 120
        s.d.line([(edge, y0), (edge, y0 + h)], fill=INK, width=4)
    for need in (200, 150, 100, 50):
        s.text(x0 - 14, y0 + h * (needs - need) / needs, str(need), "small", SOFT, "rm")
    s.text(x0, y0 - 14, "Runs needed", "small", SOFT, "ls")
    for left in (120, 90, 60, 30, 0):
        s.text(x0 + w * (120 - left) / 120, y0 + h + 14, str(left), "small", SOFT, "ma")
    s.text(x0 + w / 2, y0 + h + 52, "Balls left, with three wickets down", "small", SOFT, "ma")
    if u > 0.76:
        path = d[(d.inn == 2) & (d.need <= needs)]
        points = [(x0 + w * (120 - b.left) / 120, y0 + h * (needs - b.need) / needs) for b in path.itertuples()]
        points = points[: max(2, int(len(points) * ease((u - 0.76) / 0.18)))]
        s.d.line(points, fill=DEEP, width=11, joint="curve")
        s.d.line(points, fill=INK, width=6, joint="curve")
    y = 1230
    for i in range(400):
        s.d.line([(340 + i, y), (340 + i, y + 22)], fill=tuple(int(c) for c in colour_map(np.array(i / 400))))
    s.text(326, y + 11, "chase fails", "small", SOFT, "rm")
    s.text(754, y + 11, "chase wins", "small", SOFT, "lm")
    if u > 0.8:
        s.text(W / 2, 1290, "White line: the real chase, RCB v CSK, 3 May 2025", "small", INK, "mm")
    return s.image


def book(data):
    """One simulated run of the desk through the match, keeping every quote for the chart."""
    from cricketdesk.marketmaking import Customers, Desk

    d, _, after, _, results = data
    desk = Desk(**results["desk"]["settings"])
    engine_odds = data[1]
    mid, z = d.price.values * 100, after * 100
    move = np.abs(z - mid[:, None])
    e, var = (engine_odds * move).sum(1), (engine_odds * move**2).sum(1)
    rng, c = np.random.default_rng(4), Customers()
    position, cash, rows = 0, 0.0, []
    for i in range(len(d)):
        half = desk.half_spread + desk.jump_width * e[i]
        centre = mid[i] - desk.lean * position * var[i]
        bid, ask, side = centre - half, centre + half, 0
        if rng.random() < c.arrival:
            value = mid[i] + c.disagreement * rng.normal()
            side = -1 if value > ask else 1 if value < bid else 0
        elif rng.random() < c.courtsider:
            known = z[i, d.ev[i]]
            side = -1 if known > ask else 1 if known < bid else 0
        cash += ask if side < 0 else -bid if side > 0 else 0
        position += side
        rows.append((mid[i], bid, ask, side, position, cash + position * mid[i]))
    rows.append((100.0 * d.y1[0], np.nan, np.nan, 0, 0, cash + position * 100 * d.y1[0]))
    return np.array(rows)


def scene_trade(data, log, u):
    d, *_ = data
    s = Scene(
        "3. Quote both sides",
        "The band is the desk's buy and sell price. It widens when a wicket would hurt and leans against its position.",
    )
    n = len(d)
    i = min(n, int(ease(u / 0.93) * n)) if u < 0.93 else n
    x0, x1, y0, y1 = 100, 960, 400, 850
    px, py = lambda k: x0 + (x1 - x0) * k / n, lambda v: y1 - (y1 - y0) * v / 100
    for v in (0, 50, 100):
        s.d.line([(x0, py(v)), (x1, py(v))], fill=LINE, width=2)
        s.text(x0 - 14, py(v), str(v), "small", SOFT, "rm")
    m = min(i, n - 1) + 1
    top = [(px(k), py(min(100, log[k, 2]))) for k in range(m)]
    low = [(px(k), py(max(0, log[k, 1]))) for k in range(m)]
    if m > 2:
        s.d.polygon(top + low[::-1], fill=(38, 96, 71))
        s.d.line([(px(k), py(log[k, 0])) for k in range(min(i, n) + 1)], fill=INK, width=5, joint="curve")
    for k in np.flatnonzero(d.ev.values[:i] == 0):
        x, y = px(k + 1), py(log[k + 1, 0])
        s.d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=PINK, outline=DEEP, width=3)
    x, y = px(i), py(log[i, 0])
    s.d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=INK)
    s.text(min(x + 22, 975), y, f"{log[i, 0]:.0f}", "mid", INK, "lm")
    s.text(px((d.inn == 1).sum() / 2), y1 + 16, "RCB bat", "small", SOFT, "ma")
    s.text(px((d.inn == 1).sum() + (d.inn == 2).sum() / 2), y1 + 16, "CSK chase", "small", SOFT, "ma")
    b = d.iloc[min(i, n - 1)]
    label = (
        "RCB win by 2 runs"
        if i == n
        else f"{'RCB' if b.inn == 1 else 'CSK'} {b.runs}-{b.wk}, {(120 - b.left) // 6}.{(120 - b.left) % 6} overs"
    )
    s.text(x0, y0 - 24, label, "label", INK, "ls")
    s.text(x1, y0 - 24, "pays 100 if RCB win", "small", SOFT, "rs")
    base, scale = 1040, 9
    s.text(x0, 930, "Desk position, in lots", "label", SOFT)
    s.d.line([(x0, base), (x1, base)], fill=LINE, width=2)
    for k in range(min(i, n)):
        v = log[k, 4]
        if v:
            s.d.line([(px(k), base), (px(k), base - v * scale)], fill=STRAW if v > 0 else BLUE, width=4)
    s.text(x0, 1150, "Desk profit or loss", "label", SOFT)
    pnl = log[i, 5]
    s.text(x0, 1190, f"{'-' if pnl < 0 else ''}£{abs(pnl):.0f}", "title", INK)
    s.text(420, 1150, "Trades", "label", SOFT)
    s.text(420, 1190, str(int(np.abs(log[: i + 1, 3]).sum())), "title", INK)
    s.text(x0, 1290, "Real match. Simulated customers.", "small", SOFT)
    return s.image


def scene_test(data, u):
    r = data[4]
    s = Scene("4. Test it on seasons it never saw", f"{r['matches']} matches, {r['balls']:,} balls, scored once.")
    x0, y0, size = 150, 330, 560
    at = lambda px, py: (x0 + px * size, y0 + size - py * size)
    for v in (0, 0.5, 1):
        s.d.line([at(0, v), at(1, v)], fill=LINE, width=2)
        s.text(x0 - 14, at(0, v)[1], f"{v:.0%}", "small", SOFT, "rm")
        s.text(at(v, 0)[0], y0 + size + 14, f"{v:.0%}", "small", SOFT, "ma")
    s.d.line([at(0, 0), at(1, 1)], fill=SOFT, width=3)
    shown = int(np.ceil(len(r["calibration"]) * ease(u / 0.35)))
    for said, won, lo, hi, _ in r["calibration"][:shown]:
        s.d.line([at(said, lo), at(said, hi)], fill=(150, 80, 115), width=7)
        x, y = at(said, won)
        s.d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=PINK)
    s.text(x0 + size / 2, y0 + size + 54, "what the model said", "small", SOFT, "ma")
    s.text(x0 + 14, y0 + 10, "how often they won", "small", SOFT)
    if u > 0.3:
        s.text(750, 420, "Below the line:", "label", INK)
        for k, line in enumerate(("too keen on the", "side batting first")):
            s.text(750, 456 + 34 * k, line, "small", SOFT)
    if u > 0.42:
        s.text(64, 1000, "Forecast error, lower is better", "label", SOFT)
        for k, (name, key) in enumerate(
            (("This engine", "engine"), ("Simple model", "benchmark"), ("Coin toss", "coin"))
        ):
            v, y = r["brier"][key] * ease((u - 0.42 - 0.03 * k) / 0.12), 1056 + 62 * k
            s.text(64, y + 20, name, "label", INK, "lm")
            s.d.rounded_rectangle([290, y, 294 + v * 2300, y + 40], 6, fill=PINK if k == 0 else SOFT)
            s.text(314 + v * 2300, y + 20, f"{r['brier'][key]:.3f}", "label", INK, "lm")
    if u > 0.66:
        s.text(64, 1270, "No edge on accuracy. The value is in the risk control.", "body", INK)
    return s.image


def scene_risk(data, u):
    r = data[4]["desk"]
    s = Scene(
        "5. Risk control is where it pays",
        "Profit per match across every test match, with fixed quotes and then with the desk's controls switched on.",
    )
    x0, x1, base, tall = 64, 1016, 1010, 520
    fixed, managed = np.array(r["fixed"]["histogram"][5:26]), np.array(r["controlled"]["histogram"][5:26])
    blend = ease((u - 0.3) / 0.3)
    now = fixed * (1 - blend) + managed * blend
    step = (x1 - x0) / len(now)
    for k, v in enumerate(now):
        height = tall * v / managed.max()
        s.d.rectangle([x0 + k * step + 2, base - height, x0 + (k + 1) * step - 2, base], fill=mix(SOFT, PINK, blend))
    zero = x0 + 10 * step
    s.d.line([(zero, 440), (zero, base)], fill=INK, width=3)
    for k, name in ((0, "-£1,000"), (5, "-£500"), (10, "£0"), (15, "£500"), (20, "£1,000")):
        s.text(min(max(x0 + k * step, 110), 970), base + 16, name, "small", SOFT, "ma")
    s.text(64, 440, "With risk controls" if blend > 0.5 else "Fixed quotes", "mid", PINK if blend > 0.5 else INK)
    if u > 0.62:
        cut = 1 - r["controlled"]["swing"] / r["fixed"]["swing"]
        cuts = [c["cut"] for c in json.loads((ROOT / "results" / "robustness.json").read_text())["customers"]]
        s.text(64, 1100, f"{cut:.0%}", "big", INK)
        s.text(64, 1232, "smaller swings", "body", SOFT)
        s.text(420, 1118, f"{min(cuts):.0%} to {max(cuts):.0%}", "title", INK)
        s.text(420, 1190, "across nine kinds of customer,", "body", SOFT)
        s.text(420, 1232, "with little change in income", "body", SOFT)
    s.text(64, 1300, "Real matches and results. Simulated customers.", "small", SOFT)
    return s.image


def desk_video():
    data = load_desk()
    log = book(data)
    scenes = [
        (scene_learn, 7.5),
        (scene_backwards, 9),
        (lambda a, u: scene_trade(a, log, u), 14),
        (scene_test, 9),
        (scene_risk, 8),
    ]
    return [(f, data, t) for f, t in scenes]


# ---------------------------------------------------------------- how one shot is forecast
def shot_scenes():
    import forecast

    times, seen, rope = forecast.load_shot()
    rows = forecast.track(times, seen, rope, n=200000, keep_particles=2500)
    replay = json.loads(forecast.SHOT.read_text())["replay"]
    data = dict(rows=rows, rope=rope, replay=replay, times=times, seen=seen)
    return [(scene_shot, data, 16)]


def scene_shot(data, u):
    rows, rope, replay, seen = data["rows"], data["rope"], data["replay"], data["seen"]
    end = rows[-1]["t"]
    t = rows[0]["t"] + (end - rows[0]["t"]) * min(1, ease(u / 0.86) * 0.999 + 0.0005) ** 1.35
    k = int(np.searchsorted([r["t"] for r in rows], t, side="right")) - 1
    row = rows[max(0, k)]
    done = t >= end - 0.02
    s = Scene(
        "Will the ball reach the rope?",
        "The model runs thousands of possible futures and drops the ones that stop matching the ball.",
    )
    p = 1.0 if done else min(0.99, row["p"])
    s.text(64, 330, f"{p:.0%}", "big", INK if p >= 0.5 else STRAW)
    s.text(64, 462, "it got there" if done else "chance it gets there", "body", SOFT)
    s.text(560, 356, f"{np.interp(t, data['times'], seen[:, 0]):.0f} m", "mid", INK)
    s.text(560, 414, "from the bat", "body", SOFT)
    s.text(796, 356, f"{t:.1f} s", "mid", INK)
    s.text(796, 414, "since contact", "body", SOFT)
    x0, x1, far = 64, 1016, 130
    px = lambda m: x0 + (x1 - x0) * min(m, far) / far
    base = 960
    counts, edges = np.histogram(np.minimum(row["particles"], far - 0.01), np.arange(0, far + 2, 2))
    top = max(counts.max(), 120)
    for c, a in zip(counts, edges):
        if c:
            y = base - 380 * c / top
            s.d.rectangle([px(a) + 1, y, px(a + 2) - 1, base], fill=PINK if a + 1 >= rope else SOFT)
    s.d.line([(x0, base), (x1, base)], fill=LINE, width=3)
    s.d.line([(px(rope), 540), (px(rope), 1110)], fill=INK, width=4)
    s.text(px(rope) + 14, 540, "rope", "label", INK)
    s.text(x0, 540, "Where each future ends up", "label", SOFT)
    for m in (0, 25, 50, 100, 125):
        s.text(px(m), base + 14, f"{m} m" + "+" * (m == 125), "small", SOFT, "ma" if m else "la")
    ground = 1110
    s.d.line([(x0, ground), (x1, ground)], fill=LINE, width=3)
    keep = data["times"] <= t
    trail = [(px(a), ground - b * 60) for a, b in seen[keep]]
    if len(trail) > 1:
        s.d.line(trail, fill=PINK, width=5, joint="curve")
    x, y = px(np.interp(t, data["times"], seen[:, 0])), ground - 60 * np.interp(t, data["times"], seen[:, 1])
    s.d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=(226, 52, 60), outline=INK, width=3)
    s.text(x0, ground + 12, "The ball, side on. Height is stretched.", "small", SOFT)
    gx0, gx1, gy0, gy1 = 64, 1016, 1180, 1300
    s.d.line([(gx0, gy1), (gx1, gy1)], fill=LINE, width=2)
    line = [(gx0 + (gx1 - gx0) * r["t"] / end, gy1 - (gy1 - gy0) * r["p"]) for r in rows[: k + 1]]
    if len(line) > 1:
        s.d.line(line, fill=INK, width=5, joint="curve")
    s.text(gx0, gy0, "Chance over time", "small", SOFT)
    return s.image


def play(scenes, fade=0.35):
    """Yield frames, with a short dissolve between scenes."""
    previous = None
    for f, data, seconds in scenes:
        n = int(seconds * FPS)
        for k in range(n):
            im = f(data, k / (n - 1))
            if previous is not None and k < fade * FPS:
                im = Image.blend(previous, im, (k + 1) / (fade * FPS + 1))
            yield im
        previous = im


if __name__ == "__main__":
    (ROOT / "media").mkdir(exist_ok=True)
    wanted = sys.argv[1:] or ["desk", "shot"]
    if "desk" in wanted:
        encode(play(desk_video()), ROOT / "media" / "how-the-desk-works.mp4")
    if "shot" in wanted:
        encode(play(shot_scenes()), ROOT / "media" / "how-one-shot-is-priced.mp4")
