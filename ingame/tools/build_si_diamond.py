"""SI10-vs-SI20 step (diamond of the ornament under the faction emblem) for every profile of profiles.json -> si_diamond.npz.
Diamond = symmetric rhombus in frame-relative coordinates (DIAMOND), frame box -> 400x400 grayscale. Data: tools/dataset.py variants of the Ascended icons with SI 10/20.
  weight(pixel) = min(d_FI0, d_FI3) ** P   d = (mean SI20 - mean SI10) / pooled within-cell sd, per FI group (FI 9 icons are not used for the weights)
  score = logit( sum(w * exp(-0.5*((gray-mu)/sd)^2)) / sum(w) ),  mu/sd per pixel from SI20, sd floored at SD_FLOOR
Cut-offs: 5 folds by hero (a hero is never in its own model); the held-out SI20 scores are ~normal: pass = 0.1 % point, cut = 0.01 % point.
Outside the diamond: ring-region feature (si_feature, emblem disc and diamond masked out), K_OUT best SI10/SI20 Fisher pixels, nearest centre; used only in the warning band.
Usage: python3 tools/build_si_diamond.py [k=8] [seed=0]"""
import sys, os
import cv2, numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
R = D.R; HERE = D.HERE; CFG = R.CFG
DIAMOND = (0.18194744, 0.28668797, 0.34993496, 0.41475614, 0.03846268)  # cx, top, widest y, bottom, half width
N = 400; P = 3; SD_FLOOR = 12.0; K_OUT = 400
X0, X1, Y0, Y1 = CFG["si_region"]; W = 128; H = int(round(W * (Y1 - Y0) / (X1 - X0)))


def diamond_mask():
    cx, yt, ym, yb, hw = DIAMOND; pts = np.array([[cx, yt], [cx + hw, ym], [cx, yb], [cx - hw, ym]]) * N
    m = np.zeros((N, N), np.uint8); cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 1, shift=4); return m > 0


def outside_valid(disc):
    cx, yt, ym, yb, hw = DIAMOND; poly = np.array([[cx, yt], [cx + hw, ym], [cx, yb], [cx - hw, ym]])
    pu = np.c_[(poly[:, 0] - X0) / (X1 - X0) * W, (poly[:, 1] - Y0) / (Y1 - Y0) * H]
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(pu * 16).astype(np.int32)], 1, shift=4)
    return (disc & ~(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0)).ravel()


def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def cells_weights(X, S, FI, tr):
    cells = {(s, f): (S == s) & (FI == f) & tr for s in (0, 1) for f in (0, 3)}; mus = {k: X[m].mean(0) for k, m in cells.items()}; sp2 = 0; df = 0
    for k, m in cells.items():
        if m.sum() >= 2: sp2 = sp2 + X[m].var(0, ddof=1) * (m.sum() - 1); df += m.sum() - 1
    sp = np.sqrt(sp2 / df + 1); d = np.minimum((mus[(1, 0)] - mus[(0, 0)]) / sp, (mus[(1, 3)] - mus[(0, 3)]) / sp); return np.maximum(d, 0) ** P


def main(k=8, seed=0):
    rh = diamond_mask(); disc = np.load(os.path.join(HERE, "si_stages.npz"))["mask"]; vout = outside_valid(disc); out = {"mask": rh}
    S_ = [s for s in D.roster() if s["row"]["si"] in ("10", "20") and s["row"]["ascension"].startswith("Ascended")]
    for prof in D.PROFILES:
        Xd, Fo, S, FI, hero = [], [], [], [], []; R.FRAMED = True
        for smp, c, j in D.variants(prof, k=k, seed=seed, samples=S_):
            Xd.append(R.diamond_feature(c, rh)); Fo.append(R.si_feature(c, 0, 0, 164, disc)); S.append(smp["row"]["si"] == "20"); FI.append(int(smp["row"]["fi"])); hero.append(smp["row"]["name"])
        R.FRAMED = False; Xd = np.array(Xd); Fo = np.array(Fo); S = np.array(S); FI = np.array(FI); n = len(S); use = FI != 9
        names = sorted(set(hero)); fold = np.array([names.index(h) % 5 for h in hero]); L = np.full(n, np.nan)
        for f in range(5):
            tr = use & (fold != f); a = Xd[tr & S]; mu = a.mean(0); sd = np.maximum(a.std(0), SD_FLOOR); w = cells_weights(Xd, S, FI, tr)
            for i in np.where((fold == f) & use)[0]: L[i] = logit((w * np.exp(-0.5 * ((Xd[i] - mu) / sd) ** 2)).sum() / w.sum())
        a = L[S & use]; m, s = a.mean(), a.std(ddof=1); pas = float(m + stats.norm.ppf(1e-3) * s); cut = float(m + stats.norm.ppf(1e-4) * s)
        print("%s: SI10 %d SI20 %d variants; held-out SI20 logit mean %.2f sd %.2f (shapiro p %.2g) -> pass(0.1%%) %.2f cut(0.01%%) %.2f | SI10 held-out max %.2f" % (
            prof, (~S).sum(), S.sum(), m, s, stats.shapiro(a[:5000]).pvalue, pas, cut, np.nanmax(L[~S & use])))
        a = Xd[S & use]; mu = a.mean(0); sd = np.maximum(a.std(0), SD_FLOOR); w = cells_weights(Xd, S, FI, use)
        a10 = Fo[~S]; a20 = Fo[S]; g = Fo.mean(0); m10 = a10.mean(0); m20 = a20.mean(0)
        b = ((m10 - g) ** 2 * len(a10) + (m20 - g) ** 2 * len(a20)) / n; ww = (((a10 - m10) ** 2).sum(0) + ((a20 - m20) ** 2).sum(0)) / n + 1e-2
        idx = np.argsort(np.where(vout, b / ww, 0))[::-1][:K_OUT]
        out.update({prof + "_w": w.astype(np.float32), prof + "_mu": mu.astype(np.float32), prof + "_sd": sd.astype(np.float32), prof + "_pass": np.float32(pas), prof + "_cut": np.float32(cut),
                    prof + "_out_idx": idx, prof + "_out_c10": m10[idx].astype(np.float32), prof + "_out_c20": m20[idx].astype(np.float32)})
    np.savez_compressed(os.path.join(HERE, "si_diamond.npz"), **out); print("saved si_diamond.npz")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
