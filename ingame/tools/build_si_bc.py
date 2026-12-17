"""SI steps A (<=20 vs >=30, wings -> si_a.npz), B (0 vs 10-or-20 -> si_b_l.npz / si_b_g.npz) and C (30 vs 40 -> si_c.npz) for every profile of profiles.json, from tools/dataset.py variants.
Ring region (recognize.si_c_region: frame box -> 200x200 Lab, rows 0:72, cols 0:100). Per-pixel/channel mean mu and sd (floor) of the reference class (A: SI 0/10/20 together, floor 20; B: SI0, floor 20; C: SI30, floor 6),
diagonal-LDA weights w = (mean of the other class(es) - mu) / sd^2 (A: mean of the SI30 and SI40 class means; B as two cues si_b_l.npz (lightness level) and si_b_g.npz (lightness gradient) with the same fit (1 channel; colour a/b was tried and carries no information for B); B: mean of the SI10 and SI20 class means; only the K=200 largest |w*sd| kept), score t = sum(w*(x-mu)) / sqrt(sum(w^2 sd^2)).
Cut-offs: 5 folds by hero (weights included); the reference-class score is right-skewed: pass (<=) = 0.1 % upper point, cut (>) = 0.01 % upper point of its Yeo-Johnson-normalised fit (tools/tails.py).
Usage: python3 tools/build_si_bc.py [k=6] [seed=0]"""
import sys, os
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
from tails import tail_points
R = D.R; HERE = D.HERE
K = 200


def fit(L, si, m, ref, others, sdf, topk, chans=None):
    a = L[m & np.isin(si, ref)]; mu = a.mean(0); sd = np.maximum(a.std(0, ddof=1), sdf)
    w = (np.mean([L[m & (si == o)].mean(0) for o in others], 0) - mu) / sd ** 2
    if chans is not None: w = w * np.isin(np.arange(3), chans)   # use only these Lab channels (0 = L = grayscale, 1/2 = a, b = colour)
    if topk: sc = np.abs(w * sd); w = np.where(sc >= np.sort(sc.ravel())[-topk], w, 0)
    return mu, sd, w


def score(x, mu, sd, w): return float((w * (x - mu)).sum() / np.sqrt((w ** 2 * sd ** 2).sum()))


def run(name, ref, others, sdf, topk, k, seed, chans=None, key=None, feat=None):
    ref = (ref,) if isinstance(ref, str) else tuple(ref); classes = ref + tuple(others); out = {}
    S = [s for s in D.roster() if s["row"]["si"] in classes]
    for prof in D.PROFILES:
        L = []; si = []; hero = []; R.FRAMED = True
        for smp, c, j in D.variants(prof, k=k, seed=seed, samples=S): L.append((feat or R.si_c_region)(c)); si.append(smp["row"]["si"]); hero.append(smp["row"]["name"])
        R.FRAMED = False; L = np.array(L); si = np.array(si); hero = np.array(hero); names = sorted(set(hero)); fold = np.array([names.index(h) % 5 for h in hero]); t = np.zeros(len(L))
        for f in range(5):
            m = fit(L, si, fold != f, ref, others, sdf, topk, chans)
            for i in np.where(fold == f)[0]: t[i] = score(L[i], *m)
        t0 = t[np.isin(si, ref)]; tp = t[~np.isin(si, ref)]; mean, sd = t0.mean(), t0.std(ddof=1); (p, c), info = tail_points(t0, True)
        mu, sdv, w = fit(L, si, np.ones(len(L), bool), ref, others, sdf, topk, chans); out.update({prof + "_mu": mu, prof + "_sd": sdv, prof + "_w": w, prof + "_pass": p, prof + "_cut": c})
        print("%s %s: SI%s n=%d mean %.1f sd %.1f max %.1f skew %.2f tail fit %s (p %.2g) | pass %.1f cut %.1f | others n=%d min %.1f | ref above pass %d, others below cut %d" % (
            name, prof, "/".join(ref), len(t0), mean, sd, t0.max(), stats.skew(t0), info['method'], info['p'], p, c, len(tp), tp.min(), (t0 > p).sum(), (tp <= c).sum()))
    np.savez_compressed(os.path.join(HERE, "si_%s.npz" % (key or name.lower())), **out)


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 6; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    run("A", ("0", "10", "20"), ("30", "40"), 20.0, K, k, seed); run("C", "30", ("40",), 6.0, 0, k, seed)
    run("B-L", "0", ("10", "20"), 20.0, K, k, seed, None, "b_l", lambda c: R.ring_feat(c, "L")); run("B-G", "0", ("10", "20"), 20.0, K, k, seed, None, "b_g", lambda c: R.ring_feat(c, "G"))   # step B as two grayscale cues: level and edges
