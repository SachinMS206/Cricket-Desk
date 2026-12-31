"""Split a long match video into shots and pick out the ones filmed from behind the bowler, where a delivery starts.

Usage: python scan.py match.mp4 out_folder [yolo11s.pt]
Writes shots.csv (every shot), deliveries.csv (candidate deliveries) and contact.jpg for checking by eye.
"""

import sys, os, csv, cv2, numpy as np


def hist(f):
    h = cv2.calcHist(
        [cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256]
    )
    return cv2.normalize(h, h)


def shots(path, cut=0.42, minlen=0.6):
    c = cv2.VideoCapture(path)
    fps = c.get(5) or 25
    out = []
    p = None
    s = 0
    i = 0
    dup = 0
    last = None
    buf = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.int16)
        if last is not None and np.abs(g - last).mean() < 0.35:
            dup += 1
        last = g
        h = hist(f)
        if p is not None and cv2.compareHist(p, h, cv2.HISTCMP_BHATTACHARYYA) > cut and (i - s) / fps >= minlen:
            out.append((s, i, dup))
            s = i
            dup = 0
        p = h
        i += 1
    out.append((s, i, dup))
    return [(a, b, d) for a, b, d in out if (b - a) / fps >= minlen], fps


def pitch_share(f):
    """share of the central strip that is dry-pitch coloured, with grass on both sides"""
    h = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2HSV)
    tan = (h[..., 0] > 8) & (h[..., 0] < 33) & (h[..., 1] > 25) & (h[..., 1] < 150) & (h[..., 2] > 105)
    gr = (h[..., 0] >= 33) & (h[..., 0] < 90) & (h[..., 1] > 35)
    return tan[70:150, 120:200].mean(), min(gr[60:150, 30:80].mean(), gr[60:150, 240:290].mean())


def main(path, out, weights="yolo11s.pt"):
    from ultralytics import YOLO

    os.makedirs(out, exist_ok=True)
    m = YOLO(weights)
    S, fps = shots(path)
    c = cv2.VideoCapture(path)
    rows = []
    th = []
    for k, (a, b, d) in enumerate(S):
        best = (-1,)
        for u in (0.08, 0.3, 0.55):
            i = int(a + (b - a) * u)
            c.set(1, i)
            ok, f = c.read()
            if not ok:
                continue
            H, W = f.shape[:2]
            bx = [
                x
                for x in m.predict(f, imgsz=960, conf=0.3, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()
                if 0.08 * H < x[3] - x[1] < 0.62 * H
            ]
            t, g = pitch_share(f)
            mid = [x for x in bx if 0.2 * W < (x[0] + x[2]) / 2 < 0.8 * W]
            ys = [(x[1] + x[3]) / 2 / H for x in mid]
            far = any(y < 0.48 for y in ys)
            near = any(y > 0.5 for y in ys)
            sc = (len(mid) >= 3) * 1 + (far and near) * 1 + (t > 0.3) * 1 + (g > 0.3) * 1
            if sc > best[0]:
                best = (sc, i, f, len(mid), t, g)
        yes = best[0] >= 4
        rows.append(
            dict(
                shot=k,
                start_s=round(a / fps, 2),
                end_s=round(b / fps, 2),
                delivery=int(yes),
                people=best[3],
                pitch=round(float(best[4]), 2),
                grass=round(float(best[5]), 2),
                repeated_frames=d,
            )
        )
        im = cv2.resize(best[2], (384, 216))
        cv2.rectangle(im, (0, 0), (383, 215), (80, 230, 120) if yes else (90, 90, 90), 6)
        cv2.putText(im, f"{k}", (12, 34), 0, 1, (255, 255, 255), 2)
        th.append(im)
    for n, r in (("shots", rows), ("deliveries", [x for x in rows if x["delivery"]])):
        with open(f"{out}/{n}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows(r)
    while len(th) % 5:
        th.append(th[0] * 0)
    cv2.imwrite(f"{out}/contact.jpg", np.vstack([np.hstack(th[i : i + 5]) for i in range(0, len(th), 5)]))
    print(len(rows), "shots,", sum(x["delivery"] for x in rows), "deliveries from", round(S[-1][1] / fps), "seconds")
    return rows


if __name__ == "__main__":
    main(*sys.argv[1:4])
