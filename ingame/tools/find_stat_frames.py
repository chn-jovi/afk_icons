"""Find the hero-icon frames in a stat-screen screenshot ("データ統計") and cut out the icons.
Usage: python3 tools/find_stat_frames.py screenshot.png --id img8880 [--date 2026-12-17] [--margin 6] [--min 60 --max 120] [--names]
Method: the template is the mean roster frame (all raw roster icons, frame box -> 200x200, grayscale) turned into an edge map; the screenshot's edge map is
matched at sizes min..max (step 2) with normalised cross-correlation; local maxima are grouped (same size +-3 px, same x +-5 px); table cells and other rounded
boxes also match the edges, so the group with the highest mean grayscale NCC against the mean roster frame is the icon column (real frames 0.67-0.83, others <= 0.27),
and the column is then scanned at sizes s+-2 to pick up rows the edge step missed. Each icon is cut as frame box + margin and saved to
stat/raw/<date>/<id>_r<N>.png; manifest.json gets one entry per icon. The screenshot itself is NOT stored (it shows nicknames).
--names adds a name_guess (recognize.read_framed)."""
import argparse, csv, glob, json, os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import recognize as R
import frame_align as FA


def roster_template():
    acc = []
    for f in sorted(glob.glob(os.path.join(HERE, "raw/2026-12-16/*/*.png"))):
        im = cv2.imread(f); R.FRAMED = False; x, y, s = [int(round(v)) for v in R._geom(im)]
        acc.append(cv2.resize(cv2.cvtColor(im[max(y, 0):y + s, max(x, 0):x + s], cv2.COLOR_BGR2GRAY), (200, 200), interpolation=cv2.INTER_AREA).astype(np.float32))
    return np.mean(acc, 0)


def edges(g):
    g = cv2.GaussianBlur(g, (0, 0), 1.0); return cv2.GaussianBlur(cv2.Canny(g.astype(np.uint8), 40, 120).astype(np.float32), (0, 0), 1.2)


def _local_std(E, s):
    """Edge-map standard deviation inside every s x s window (aligned with matchTemplate's output); flat windows give meaningless correlations."""
    m = cv2.boxFilter(E, -1, (s, s), normalize=True, borderType=cv2.BORDER_CONSTANT); q = cv2.boxFilter(E * E, -1, (s, s), normalize=True, borderType=cv2.BORDER_CONSTANT)
    sd = np.sqrt(np.maximum(q - m * m, 0)); h, w = E.shape; return sd[s // 2:s // 2 + h - s + 1, s // 2:s // 2 + w - s + 1]


def detect(im, smin=60, smax=120, step=2):
    E = edges(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)); T = roster_template(); cands = []
    for s in range(smin, smax + 1, step):
        t = edges(cv2.resize(T, (s, s), interpolation=cv2.INTER_AREA))
        r = cv2.matchTemplate(E, t, cv2.TM_CCOEFF_NORMED); r = np.where(np.isfinite(r) & (_local_std(E, s) > 6.0), r, -1.0)
        thr = max(0.35, 0.6 * r.max()); m = (r >= thr) & (r == cv2.dilate(r, np.ones((9, 9))))
        for yy, xx in zip(*np.where(m)): cands.append((float(r[yy, xx]), int(xx), int(yy), s))
    cands.sort(reverse=True); keep = []
    for c in cands:   # non-maximum suppression across sizes
        if all(abs(c[1] - k[1]) > 0.4 * k[3] or abs(c[2] - k[2]) > 0.4 * k[3] for k in keep): keep.append(c)
    return keep, E, T


def gray_ncc(g, T, x, y, s, pad=2):
    """Best grayscale NCC of the mean roster frame (size s) near (x, y): separates real icon frames (0.67-0.83) from table cells etc. (<= 0.27)."""
    t = cv2.resize(T, (s, s), interpolation=cv2.INTER_AREA); win = g[max(y - pad, 0):y + s + pad, max(x - pad, 0):x + s + pad]
    if win.shape[0] < s or win.shape[1] < s: return -1.0
    return float(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED).max())


def column(im, keep, T):
    """Edge-match candidates -> groups (same size +-3, same x +-5) -> the group with the highest mean grayscale NCC is the icon column;
    then the whole column is scanned (sizes s+-2) so that rows missed by the edge step are found. Returns [(ncc, x, y, size)] sorted by y."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32); groups = []
    for c in keep:
        for gr in groups:
            if abs(c[3] - gr[0][3]) <= 3 and abs(c[1] - gr[0][1]) <= 5: gr.append(c); break
        else: groups.append([c])
    scored = [(np.mean([gray_ncc(g, T, c[1], c[2], c[3]) for c in gr]), gr) for gr in groups]
    m, gr = max(scored, key=lambda t: t[0])
    if m < 0.4: raise SystemExit("no icon column found (best grayscale NCC %.2f)" % m)
    s0 = int(round(np.median([c[3] for c in gr]))); x0 = int(round(np.median([c[1] for c in gr]))); res = []
    for s in range(s0 - 2, s0 + 3):
        t = cv2.resize(T, (s, s), interpolation=cv2.INTER_AREA); xa = max(x0 - 6, 0); r = cv2.matchTemplate(g[:, xa:x0 + s + 6], t, cv2.TM_CCOEFF_NORMED)
        m2 = (r >= max(0.5, 0.7 * m)) & (r == cv2.dilate(r, np.ones((int(0.6 * s), 3))))
        res += [(float(r[yy, xx]), xa + int(xx), int(yy), s) for yy, xx in zip(*np.where(m2))]
    res.sort(reverse=True); out = []
    for c in res:
        if all(abs(c[2] - k[2]) > 0.8 * k[3] for k in out): out.append(c)
    return sorted(out, key=lambda c: c[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--id", required=True); ap.add_argument("--date", default="2026-12-17")
    ap.add_argument("--margin", type=int, default=6); ap.add_argument("--min", type=int, default=60); ap.add_argument("--max", type=int, default=120)
    ap.add_argument("--names", action="store_true"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    im = cv2.imread(a.image); H, W = im.shape[:2]; keep, E, T = detect(im, a.min, a.max)
    col = column(im, keep, T)
    # use the group's median size / x for all rows (one column of equal icons)
    s = int(round(np.median([c[3] for c in col]))); x = int(round(np.median([c[1] for c in col])))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)   # sub-pixel alignment: shared x and size, y per row (tools/frame_align.py)
    fx, fs, fys, fn = FA.refine_rows([g] * len(col), [(x, c[2], s) for c in col])
    print("sub-pixel frame: x %.2f size %.2f  y %s  mean NCC %.3f" % (fx, fs, " ".join("%.2f" % v for v in fys), fn))
    out = os.path.join(HERE, "stat/raw", a.date); mf = os.path.join(out, "manifest.json")
    man = json.load(open(mf)) if os.path.exists(mf) else []
    if not a.dry: os.makedirs(out, exist_ok=True)
    for r, (c, fy) in enumerate(zip(col, fys), 1):
        xi, yi = int(round(fx)), int(round(fy)); box = [max(xi - a.margin, 0), max(yi - a.margin, 0), min(xi + int(round(fs)) + a.margin, W), min(yi + int(round(fs)) + a.margin, H)]
        f = "%s_r%d.png" % (a.id, r); e = dict(file=f, source=a.id, row=r, screen_size=[W, H], frame_box=[round(float(fx), 2), round(float(fy), 2), round(float(fs), 2)], margin=a.margin, crop_box=box, ncc=round(c[0], 3), confirmed=False)
        if a.names: e["name_guess"] = R.read_stat(im, fx, fy, fs)["name"]
        print(f, e["frame_box"], "ncc %.3f" % c[0], e.get("name_guess", ""))
        if not a.dry:
            cv2.imwrite(os.path.join(out, f), im[box[1]:box[3], box[0]:box[2]]); man = [m for m in man if m["file"] != f] + [e]
    if not a.dry: json.dump(man, open(mf, "w"), indent=1, ensure_ascii=False)
