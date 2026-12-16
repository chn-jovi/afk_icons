"""FI (gem count) models for every profile of profiles.json -> fi_models.npz (replaces fi_red.npz / fi_gray.npz and the fi cut-offs in config.json).
Data: tools/dataset.py variants of the labelled Ascended roster icons (k shifted / rescaled / degraded copies each). Gem shapes come from fi_masks.npz.
Per spot (C / L / R): red colour model (per-pixel Lab mean / sd of gem-present variants, edge-distance^2 weights; score = weighted mean of exp(-.5 sum(((Lab-mu)/max(sd, floor))^2)))
and grayscale pattern model (Fisher-weighted template; score = weighted correlation, Fisher z). Band: gray (the second cue) decides every spot whose red score lies between the 0.001 % point (cut2) and pass; the gem-absent red scores stay far below cut2.
Cut-offs: the score of gem-present spots is scored by 5-fold models
that never saw that hero; its logit (red) / Fisher z (gray) is ~normal; pass = 0.1 % point, cut = 0.01 % point of that fit.
Usage: python3 tools/build_fi.py [k=8] [seed=0]"""
import sys, os
import cv2, numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
from tails import tail_points
R = D.R; HERE = D.HERE; FLOOR = R.CFG["fi"]["sd_floor"]
M = np.load(os.path.join(HERE, "fi_masks.npz")); SH = {k: M["red_" + k] > 0 for k in "CLR"}
REG = {k: cv2.dilate(SH[k].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0 for k in "CLR"}
WT = {k: cv2.distanceTransform(np.pad(SH[k].astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1][SH[k]] ** 2 for k in "CLR"}


def features(profile, k, seed):
    S = [s for s in D.roster() if s["row"]["ascension"].startswith("Ascended") and s["row"]["fi"] in ("0", "3", "9")]
    V = {c: [] for c in "CLR"}; G = {c: [] for c in "CLR"}; lab = []; hero = []; R.FRAMED = True
    for smp, c, j in D.variants(profile, k=k, seed=seed, samples=S):
        L = cv2.cvtColor(c, cv2.COLOR_BGR2Lab).astype(np.float32) if c.shape[0] == 200 else R.fi_lab(c); g = R.fi_gray(c)
        for s in "CLR":
            V[s].append(L[SH[s]]); v = g[REG[s]]; G[s].append((v - v.mean()) / (v.std() + 1e-6))
        lab.append(int(smp["row"]["fi"])); hero.append(smp["row"]["name"])
    R.FRAMED = False
    return {s: np.array(V[s]) for s in "CLR"}, {s: np.array(G[s]) for s in "CLR"}, np.array(lab), np.array(hero)


def positive(lab, s): return (lab == 3) & (s == "C") | (lab == 9) & (s in "LR")


def fit(V, G, lab, idx):
    m = {}
    for s in "CLR":
        pos = positive(lab, s)[idx]; Vi = V[s][idx]; Gi = G[s][idx]; v = Vi[pos]
        m["mu_" + s] = v.mean(0); m["sd_" + s] = v.std(0)
        p, n = Gi[pos], Gi[~pos]; mp, mn = p.mean(0), n.mean(0); F = (mp - mn) ** 2 / (p.var(0) + n.var(0) + 1e-3)
        m["tmpl_" + s] = mp; m["w_" + s] = F / F.max()
    return m


def red(m, s, V): return (WT[s] * np.exp(-0.5 * (((V - m["mu_" + s]) / np.maximum(m["sd_" + s], FLOOR)) ** 2).sum(-1))).sum(-1) / WT[s].sum()
def gray(m, s, G): 
    w = m["w_" + s]; a = G - (w * G).sum(-1, keepdims=True) / w.sum(); b = m["tmpl_" + s] - (w * m["tmpl_" + s]).sum() / w.sum()
    return (w * a * b).sum(-1) / np.sqrt((w * a * a).sum(-1) * (w * b * b).sum() + 1e-9)


def main(k=8, seed=0):
    out = {}
    for prof in D.PROFILES:
        V, G, lab, hero = features(prof, k, seed); names = sorted(set(hero)); fold = np.array([names.index(h) % 5 for h in hero]); zr = []; zg = []; negr = []; negz = []
        for f in range(5):
            m = fit(V, G, lab, np.where(fold != f)[0]); te = np.where(fold == f)[0]
            for s in "CLR":
                pos = positive(lab, s)[te]; r = red(m, s, V[s][te]); g = gray(m, s, G[s][te])
                zr += list(np.log(np.clip(r[pos], 1e-4, 1 - 1e-4) / (1 - np.clip(r[pos], 1e-4, 1 - 1e-4)))); zg += list(np.arctanh(np.clip(g[pos], -.999, .999))); negr += list(r[~pos]); negz += list(np.log(np.clip(r[~pos], 1e-4, 1 - 1e-4) / (1 - np.clip(r[~pos], 1e-4, 1 - 1e-4))))
        zr, zg = np.array(zr), np.array(zg); sg = lambda z: 1 / (1 + np.exp(-z)); q = lambda a, p: a.mean() + stats.norm.ppf(p) * a.std(ddof=1)
        th = dict(pass_=sg(q(zr, 1e-3)), cut=sg(q(zr, 1e-4)), gray_pass=np.tanh(q(zg, 1e-3)), gray_cut=np.tanh(q(zg, 1e-4)), cut2=sg(q(zr, 1e-5)))
        print("%s: n gem-present spots %d; red logit mean %.2f sd %.2f (shapiro p %.2g) -> pass %.3f cut %.3f | gem-absent max %.3f | 0.001%% point %.3f | gray z mean %.2f sd %.2f -> pass %.3f cut %.3f" % (
            prof, len(zr), zr.mean(), zr.std(ddof=1), stats.shapiro(zr[:5000]).pvalue, th["pass_"], th["cut"], max(negr), th['cut2'], zg.mean(), zg.std(ddof=1), th["gray_pass"], th["gray_cut"]))
        m = fit(V, G, lab, np.arange(len(lab)))
        for s in "CLR":
            for key in ("mu", "sd", "tmpl", "w"): out["%s_%s_%s" % (prof, key, s)] = m["%s_%s" % (key, s)].astype(np.float32)
        for key, v in th.items(): out["%s_%s" % (prof, key)] = np.float32(v)
    for s in "CLR": out["T_" + s] = SH[s]; out["W_" + s] = WT[s].astype(np.float32); out["reg_" + s] = REG[s]
    np.savez_compressed(os.path.join(HERE, "fi_models.npz"), **out); print("saved fi_models.npz")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
