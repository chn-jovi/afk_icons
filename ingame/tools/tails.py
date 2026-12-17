"""Cut-off points of a score distribution that is only roughly normal.
tail_points(x, upper) -> (pass_point, cut_point): the 0.1 % and 0.01 % points of the tail ('upper' = high scores are bad, else low scores are bad).
The scores are first made normal with a Yeo-Johnson transform (lambda fitted by maximum likelihood; skewed scores otherwise put far too many points outside a normal
fit), the normal points are taken there and mapped back (monotone, by bisection). If the transform does not improve the Shapiro-Wilk p-value the plain normal fit is used."""
import numpy as np
from scipy import stats


def _inv(y, lam):
    lo, hi = -1e3, 1e3; f = lambda v: stats.yeojohnson(np.array([v]), lmbda=lam)[0]
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < y: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def tail_points(x, upper, p1=1e-3, p2=1e-4):
    x = np.asarray(x, float); sgn = 1 if upper else -1; q = lambda a, p: a.mean() + stats.norm.ppf(1 - p) * a.std(ddof=1)
    plain = (q(x, p1), q(x, p2)) if upper else (x.mean() - stats.norm.ppf(1 - p1) * x.std(ddof=1), x.mean() - stats.norm.ppf(1 - p2) * x.std(ddof=1))
    s = x[:5000]; y, lam = stats.yeojohnson(x)
    if stats.shapiro(y[:5000]).pvalue <= stats.shapiro(s).pvalue: return plain, dict(method="normal", p=stats.shapiro(s).pvalue)
    if upper: pts = (_inv(y.mean() + stats.norm.ppf(1 - p1) * y.std(ddof=1), lam), _inv(y.mean() + stats.norm.ppf(1 - p2) * y.std(ddof=1), lam))
    else: pts = (_inv(y.mean() - stats.norm.ppf(1 - p1) * y.std(ddof=1), lam), _inv(y.mean() - stats.norm.ppf(1 - p2) * y.std(ddof=1), lam))
    rg = x.max() - x.min(); lo, hi = x.min() - 3 * rg, x.max() + 3 * rg   # a back-transform that runs away (the transform blows a thin tail up) is rejected (more than 3 data ranges beyond the data)
    if not all(np.isfinite(v) and lo <= v <= hi for v in pts): return plain, dict(method="normal (Yeo-Johnson rejected)", p=stats.shapiro(s).pvalue)
    return pts, dict(method="yeo-johnson", lam=lam, p=stats.shapiro(y[:5000]).pvalue)
