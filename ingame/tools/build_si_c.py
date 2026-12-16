"""SI step C (30 vs 40) model, si_c.npz. Ring region (frame box -> 200x200 Lab, rows 0:72, cols 0:100, above the gems).
Per-pixel/channel mean mu and sd (floor 6) from SI30 icons; weights w = (mean40 - mu)/sd^2 (diagonal LDA); score
t = sum(w*(x-mu)) / sqrt(sum(w^2 sd^2)), larger = more like SI40. Cut-offs from the normal fit of SI30 scores
(leave-one-hero-out): pass (<=) = 0.1% upper point, cut (>) = 0.01% upper point. Two profiles: 'hi' = roster size (164 px frame),
'lo' = stat-screen size (82 px frame, art darkened, enlarged to 164 px cubic, as in recognize.read_framed)."""
import csv, sys, os, cv2, numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
GAIN = np.array([.62, .65, .70], np.float32); SDF = 6.0
rows = [r for r in csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))) if r["si"] in ("30", "40")]
si = np.array([r["si"] for r in rows]); nm = np.array([r["name"] for r in rows])
def load(lo):
    out = []
    for r in rows:
        im = cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"])); x, y, s = [int(round(v)) for v in R._geom(im)]
        c = im[max(y, 0):y + s, max(x, 0):x + s]
        if lo: c = R.degrade_stat(c)
        out.append(R.si_c_region(c))
    return np.array(out)
def fit(L, m):
    a = L[m & (si == "30")]; b = L[m & (si == "40")]; mu = a.mean(0); sd = np.maximum(a.std(0, ddof=1), SDF); return mu, sd, (b.mean(0) - mu) / sd ** 2
def score(x, mu, sd, w): return float((w * (x - mu)).sum() / np.sqrt((w ** 2 * sd ** 2).sum()))
out = {}
for prof, lo in (("hi", False), ("lo", True)):
    L = load(lo); t = np.array([score(L[i], *fit(L, nm != nm[i])) for i in range(len(L))]); t30, t40 = t[si == "30"], t[si == "40"]
    m, s = t30.mean(), t30.std(ddof=1); p = m + stats.norm.ppf(1 - 1e-3) * s; c = m + stats.norm.ppf(1 - 1e-4) * s
    mu, sd, w = fit(L, np.ones(len(L), bool)); out.update({prof + "_mu": mu, prof + "_sd": sd, prof + "_w": w, prof + "_pass": p, prof + "_cut": c})
    print(prof, "SI30 mean %.1f sd %.1f max %.1f | pass %.1f cut %.1f | SI40 min %.1f (n=%d)" % (m, s, t30.max(), p, c, t40.min(), len(t40)), "shapiro p %.2f" % stats.shapiro(t30).pvalue)
np.savez_compressed(os.path.join(HERE, "si_c.npz"), **out)
