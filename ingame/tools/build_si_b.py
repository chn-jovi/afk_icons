"""SI step B (0 vs 10-or-20), si_b.npz. Same ring region as step C (recognize.si_c_region: 200x200 Lab, rows 0:72, cols 0:100).
Per-pixel/channel mean mu and sd (floor SDF=20) from SI0 icons; weights w = (mean of the SI10 and SI20 class means - mu)/sd^2
(equal class weight), only the K=200 largest |w*sd| entries kept (rest 0); score t = sum(w*(x-mu))/sqrt(sum(w^2 sd^2)), larger = more 10/20.
Cut-offs from the normal fit of the SI0 scores (leave-one-hero-out incl. weight selection): pass (<=) 0.1% upper point -> 0, cut (>) 0.01% point -> 10/20.
Profiles 'hi' (roster size) and 'lo' (stat-screen size: darkened art, 82 px, enlarged to 164 px)."""
import csv, sys, os, cv2, numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
SDF, K = 20.0, 200
rows = [r for r in csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))) if r["si"] in ("0", "10", "20")]
si = np.array([r["si"] for r in rows]); nm = np.array([r["name"] for r in rows])
def load(lo):
    out = []
    for r in rows:
        im = cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"])); x, y, s = [int(round(v)) for v in R._geom(im)]
        c = im[max(y, 0):y + s, max(x, 0):x + s]
        out.append(R.si_c_region(R.degrade_stat(c) if lo else c))
    return np.array(out)
def fit(L, m):
    a = L[m & (si == "0")]; mu = a.mean(0); sd = np.maximum(a.std(0, ddof=1), SDF)
    w = (0.5 * (L[m & (si == "10")].mean(0) + L[m & (si == "20")].mean(0)) - mu) / sd ** 2
    sc = np.abs(w * sd); w = np.where(sc >= np.sort(sc.ravel())[-K], w, 0); return mu, sd, w
def score(x, mu, sd, w): return float((w * (x - mu)).sum() / np.sqrt((w ** 2 * sd ** 2).sum()))
out = {}
for prof, lo in (("hi", False), ("lo", True)):
    L = load(lo); t = np.array([score(L[i], *fit(L, nm != nm[i])) for i in range(len(L))]); t0, tp = t[si == "0"], t[si != "0"]
    m, s = t0.mean(), t0.std(ddof=1); p = m + stats.norm.ppf(1 - 1e-3) * s; c = m + stats.norm.ppf(1 - 1e-4) * s
    mu, sd, w = fit(L, np.ones(len(L), bool)); out.update({prof + "_mu": mu, prof + "_sd": sd, prof + "_w": w, prof + "_pass": p, prof + "_cut": c})
    print(prof, "SI0 n=%d mean %.1f sd %.1f max %.1f skew %.2f shapiro p %.2g | pass %.1f cut %.1f | SI10/20 (n=%d) min %.1f | SI0 above pass %d, 10/20 below cut %d" % (len(t0), m, s, t0.max(), stats.skew(t0), stats.shapiro(t0).pvalue, p, c, len(tp), tp.min(), (t0 > p).sum(), (tp <= c).sum()))
    np.savez("/tmp/sib_t_%s.npz" % prof, t0=t0, tp=tp, sp=si[si != "0"], np_=nm[si != "0"])
np.savez_compressed(os.path.join(HERE, "si_b.npz"), **out)
