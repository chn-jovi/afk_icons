"""Rebuild si_diamond.npz: the SI10-vs-SI20 step (diamond of the ornament under the faction emblem).
Usage: python3 tools/build_si_diamond.py labels/2026-12-16.csv   (run from ingame/)

Diamond = symmetric straight-line rhombus in frame-relative coordinates (DIAMOND below), on the frame box
resized to 400x400 grayscale. Training set: Ascended icons with SI 10/20 and FI 0/3 (FI changes the pixels
next to the ornament, so FI is kept balanced and FI 9 is only used as a check).
  weight(pixel) = min(d_FI0, d_FI3) ** P   d = (mean SI20 - mean SI10) / pooled within-cell sd, per FI group
  score = logit( sum(w * exp(-0.5*((gray-mu)/sd)^2)) / sum(w) ),  mu/sd per pixel from SI20, sd floored at SD_FLOOR
  The SI20 scores (leave-one-out) are ~normal: pass = 0.1% point, cut = 0.01% point of that normal.
Outside the diamond: usual ring-region feature (si_feature, emblem disc and diamond masked out), 400 best
SI10/SI20 Fisher pixels, nearest centre; score = dist(SI10 centre) - dist(SI20 centre), > 0 -> SI20.
Used only when the diamond score is in the warning band (cut <= score < pass)."""
import csv, sys, os
import cv2, numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import recognize as R

DIAMOND = (0.18194744, 0.28668797, 0.34993496, 0.41475614, 0.03846268)  # cx, top, widest y, bottom, half width
N = 400
P = 3
SD_FLOOR = 12.0
K_OUT = 400
CFG = R.CFG
X0, X1, Y0, Y1 = CFG["si_region"]
W = 128
H = int(round(W * (Y1 - Y0) / (X1 - X0)))


def diamond_mask():
    cx, yt, ym, yb, hw = DIAMOND
    pts = np.array([[cx, yt], [cx + hw, ym], [cx, yb], [cx - hw, ym]]) * N
    m = np.zeros((N, N), np.uint8)
    cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    return m > 0


def outside_valid(disc):
    cx, yt, ym, yb, hw = DIAMOND
    poly = np.array([[cx, yt], [cx + hw, ym], [cx, yb], [cx - hw, ym]])
    pu = np.c_[(poly[:, 0] - X0) / (X1 - X0) * W, (poly[:, 1] - Y0) / (Y1 - Y0) * H]
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(pu * 16).astype(np.int32)], 1, shift=4)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
    return (disc & ~m).ravel()


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cells_weights(X, S, FI, tr, p=P):
    cells = {(s, f): (S == s) & (FI == f) & tr for s in (0, 1) for f in (0, 3)}
    mus = {k: X[m].mean(0) for k, m in cells.items()}
    sp2 = 0; df = 0
    for k, m in cells.items():
        if m.sum() >= 2:
            sp2 = sp2 + X[m].var(0, ddof=1) * (m.sum() - 1); df += m.sum() - 1
    sp = np.sqrt(sp2 / df + 1)
    d = np.minimum((mus[(1, 0)] - mus[(0, 0)]) / sp, (mus[(1, 3)] - mus[(0, 3)]) / sp)
    return np.maximum(d, 0) ** p


def main(csv_path):
    rh = diamond_mask()
    disc = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "si_stages.npz"))["mask"]
    vout = outside_valid(disc)
    Xd, Fo, S, FI, names = [], [], [], [], []
    for r in csv.DictReader(open(csv_path)):
        if r["si"] not in ("10", "20") or not r["ascension"].startswith("Ascended"): continue
        im = cv2.imread(os.path.join("raw", os.path.basename(csv_path)[:-4], r["account"], r["file"]))
        x, y, s = R.locate(im)
        Xd.append(R.diamond_feature(im, rh)); Fo.append(R.si_feature(im, x, y, s, disc))
        S.append(r["si"] == "20"); FI.append(int(r["fi"])); names.append(r["name"])
    Xd = np.array(Xd); Fo = np.array(Fo); S = np.array(S); FI = np.array(FI); n = len(S)
    use = FI != 9
    print("SI10", int((~S).sum()), "SI20", int(S.sum()), "(FI0/3 for the diamond weights:", int(use.sum()), ")")

    # leave-one-out SI20 scores -> thresholds
    L = np.zeros(n)
    for i in np.where(use)[0]:
        tr = use & (np.arange(n) != i)
        a = Xd[tr & S]; mu = a.mean(0); sd = np.maximum(a.std(0), SD_FLOOR); w = cells_weights(Xd, S, FI, tr)
        L[i] = logit((w * np.exp(-0.5 * ((Xd[i] - mu) / sd) ** 2)).sum() / w.sum())
    a = L[S & use]; m, s = a.mean(), a.std(ddof=1)
    pas = float(m + stats.norm.ppf(1e-3) * s); cut = float(m + stats.norm.ppf(1e-4) * s)
    print("SI20 (LOO) logit mean %.2f sd %.2f  -> pass(0.1%%) %.2f  cut(0.01%%) %.2f" % (m, s, pas, cut))

    # final diamond model on all FI0/3 icons
    a = Xd[S & use]; mu = a.mean(0); sd = np.maximum(a.std(0), SD_FLOOR); w = cells_weights(Xd, S, FI, use)

    # outside model on all SI10/SI20 icons
    a10 = Fo[~S]; a20 = Fo[S]; g = Fo.mean(0); m10 = a10.mean(0); m20 = a20.mean(0)
    b = ((m10 - g) ** 2 * len(a10) + (m20 - g) ** 2 * len(a20)) / n
    ww = (((a10 - m10) ** 2).sum(0) + ((a20 - m20) ** 2).sum(0)) / n + 1e-2
    f = np.where(vout, b / ww, 0); idx = np.argsort(f)[::-1][:K_OUT]

    out = dict(mask=rh, w=w.astype(np.float32), mu=mu.astype(np.float32), sd=sd.astype(np.float32),
               pass_=np.float32(pas), cut=np.float32(cut), out_idx=idx, out_c10=m10[idx].astype(np.float32), out_c20=m20[idx].astype(np.float32))
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "si_diamond.npz"), **out)
    print("saved", {k: np.shape(v) for k, v in out.items()}, "effective pixels %.0f" % (w.sum() ** 2 / (w ** 2).sum()))


if __name__ == "__main__":
    main(sys.argv[1])
