"""'+' tier ornaments (top-right and bottom-left frame corners) -> plus.npz, for every profile of profiles.json.
Per corner (0.17 of the frame box, frame box -> 200x200 Lab): mean over pixels of exp(-0.5*sum(((Lab - tan)/sg)^2)), tan = Lab (170,131,155) (median of the
ornament pixels of '+' icons), sg = (25,12,12). Score = min of the two corners (recognize.plus_score). Data: tools/dataset.py variants of the non-Ascended icons;
logit(score) of '+' icons: pass (>=) = 0.1 % lower point, cut (<) = 0.01 % lower point (tools/tails.py; Yeo-Johnson when the plain normal fit is worse) -> '+', no '+', between -> warning.
The two constants are fixed, nothing is learnt from the icons, so no hold-out is needed. Usage: python3 tools/build_plus.py [k=8] [seed=0]"""
import sys, os
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
from tails import tail_points
R = D.R; HERE = D.HERE; sg = lambda z: 1 / (1 + np.exp(-z))


def main(k=8, seed=0):
    out = {"tan": R.PLUS_TAN, "sg": R.PLUS_SG}; S = [s for s in D.roster() if not s["row"]["ascension"].startswith("Ascended")]
    for prof in D.PROFILES:
        sc = []; plus = []
        for smp, c, j in D.variants(prof, k=k, seed=seed, samples=S): sc.append(R.plus_score(c)); plus.append(smp["row"]["ascension"].endswith("+"))
        sc = np.array(sc); plus = np.array(plus); z = np.log(np.clip(sc[plus], 1e-6, 1 - 1e-6) / (1 - np.clip(sc[plus], 1e-6, 1 - 1e-6)))
        (p, c), info = tail_points(z, False); out.update({prof + "_pass": sg(p), prof + "_cut": sg(c)})
        print("%s: '+' n=%d logit mean %.2f sd %.2f skew %.2f (tail fit %s) -> pass %.3f cut %.3f | '+' min %.3f | plain n=%d max %.3f" % (prof, plus.sum(), z.mean(), z.std(ddof=1), stats.skew(z), info["method"], sg(p), sg(c), sc[plus].min(), (~plus).sum(), sc[~plus].max()))
    np.savez_compressed(os.path.join(HERE, "plus.npz"), **out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
