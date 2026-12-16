"""'+' tier ornaments (top-right and bottom-left frame corners), plus.npz.
Per corner (0.17 of the frame box, frame box -> 200x200 Lab): mean over pixels of exp(-0.5*sum(((Lab - tan)/sg)^2)), tan = Lab (170,131,155) (median of the
ornament pixels of '+' icons), sg = (25,12,12). Score = min of the two corners; logit(score) of '+' icons is ~normal. The fit uses the '+' icons at
shifts 0 and +-2 px (164 px scale, frame-detection jitter). pass (>=) = 0.1% lower point -> '+', cut (<) = 0.01% lower point -> no '+', between -> warning.
Profiles 'hi' (roster size) and 'lo' (stat-screen size, see recognize.degrade_stat)."""
import csv, sys, os, cv2, numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
rows = [r for r in csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))) if not r["ascension"].startswith("Ascended")]
def frame(r):
    im = cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"])); x, y, s = [int(round(v)) for v in R._geom(im)]; return im[max(y, 0):y + s, max(x, 0):x + s]
F = [frame(r) for r in rows]; plus = np.array([r["ascension"].endswith("+") for r in rows])
def shifted(c, d):
    s = c.shape[1]; k = d * s / 164.; out = []
    for dx, dy in ((0, 0), (k, 0), (-k, 0), (0, k), (0, -k)) if d else ((0, 0),):
        out.append(cv2.warpAffine(c, np.float32([[1, 0, dx], [0, 1, dy]]), (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return out
out = {"tan": R.PLUS_TAN, "sg": R.PLUS_SG}
for prof, fn in (("hi", lambda c: c), ("lo", R.degrade_stat)):
    zp = [np.log(m / (1 - m)) for c, p in zip(F, plus) if p for q in shifted(fn(c), 2) for m in [R.plus_score(q)]]
    zn = [R.plus_score(fn(c)) for c, p in zip(F, plus) if not p]
    zp = np.array(zp); mu, sd = zp.mean(), zp.std(ddof=1); lo_, hi_ = mu + stats.norm.ppf(1e-3) * sd, mu + stats.norm.ppf(1e-4) * sd
    sg = lambda z: 1 / (1 + np.exp(-z))
    out.update({prof + "_pass": sg(lo_), prof + "_cut": sg(hi_)})
    print(prof, "'+' n=%d (shifted copies) logit mean %.2f sd %.2f shapiro p %.2g | pass %.3f cut %.3f | '+' min %.3f | plain n=%d max %.3f" % (len(zp), mu, sd, stats.shapiro(zp).pvalue, sg(lo_), sg(hi_), sg(zp.min()), len(zn), max(zn)))
np.savez_compressed(os.path.join(HERE, "plus.npz"), **out)
