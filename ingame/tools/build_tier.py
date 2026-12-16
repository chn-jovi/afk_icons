"""Frame colour classes (Ascended / Mythic / Elite / Legendary) for every profile of profiles.json -> tier_models.npz.
Feature: mean Lab (a, b) over strips on all four frame edges (recognize.frame_ab). Class centre = mean over the variants of that class (tools/dataset.py).
Check: log(distance to the own centre) of held-out heroes (5 folds by hero) is ~normal; pass = 0.1 % upper point (distance above it -> "tier uncertain"), cut = 0.01 % point.
Usage: python3 tools/build_tier.py [k=8] [seed=0]"""
import sys, os
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
R = D.R; HERE = D.HERE; CLASSES = ["Ascended", "Mythic", "Elite", "Legendary"]


def main(k=8, seed=0):
    out = {"classes": np.array(CLASSES)}
    for prof in D.PROFILES:
        X, Y, hero = [], [], []; R.FRAMED = True
        for smp, c, j in D.variants(prof, k=k, seed=seed):
            X.append(R.frame_ab(c, 0, 0, 164)); Y.append(CLASSES.index(smp["row"]["ascension"].split(" ")[0].rstrip("+"))); hero.append(smp["row"]["name"])
        R.FRAMED = False; X = np.array(X); Y = np.array(Y); fold = np.zeros(len(Y), int)
        for c in range(4):   # folds by hero, spread inside every class
            hs = sorted(set(h for h, y in zip(hero, Y) if y == c))
            for i in range(len(Y)):
                if Y[i] == c: fold[i] = hs.index(hero[i]) % 5
        d = np.zeros(len(Y)); wrong = 0
        for f in range(5):
            tr = fold != f; C = np.array([X[tr & (Y == c)].mean(0) for c in range(4)])
            for i in np.where(~tr)[0]:
                dd = np.hypot(*(C - X[i]).T); d[i] = dd[Y[i]]; wrong += int(np.argmin(dd) != Y[i])
        z = np.log(d); mu, sd = z.mean(), z.std(ddof=1); pas, cut = float(np.exp(mu + stats.norm.ppf(1 - 1e-3) * sd)), float(np.exp(mu + stats.norm.ppf(1 - 1e-4) * sd))
        C = np.array([X[Y == c].mean(0) for c in range(4)]); gap = min(np.hypot(*(C[a] - C[b])) for a in range(4) for b in range(a))
        print("%s: n %d, held-out misclassified %d; log distance mean %.2f sd %.2f (shapiro p %.2g) -> pass %.1f cut %.1f | max distance %.1f | nearest centre gap %.1f" % (
            prof, len(Y), wrong, mu, sd, stats.shapiro(z[:5000]).pvalue, pas, cut, d.max(), gap))
        out[prof + "_centres"] = C.astype(np.float32); out[prof + "_pass"] = np.float32(pas); out[prof + "_cut"] = np.float32(cut)
    np.savez_compressed(os.path.join(HERE, "tier_models.npz"), **out); print("saved tier_models.npz")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
