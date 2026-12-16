"""Cross-checks of the star reading, with 0.1% / 0.01% lines per profile ('hi' roster size, 'lo' stat-screen size), written to config.json star.checks.
count: dev = strip width / (star_width*frame) - n (n = round of it); normal with mean 0 and sd = rms(dev) over the icons with stars:
  |dev| <= pass (0.1% two-sided point) -> count confirmed; > cut (0.01% point) -> not confirmed; between -> warning (both warn).
no-star icons (no bar): log(ratio) ~ normal; ratio >= nobar_pass (0.1% lower point) -> no bar, below nobar_cut -> bar (nobar_pass > ... between = uncertain).
bar: ratio = median(brightness just below the bar's top edge / just above it); log(ratio) of icons with stars is ~normal:
  ratio <= pass (0.1% upper point) -> bar present; above -> bar missing / uncertain (a warning when stars were found); cut = 0.01% upper point."""
import csv, sys, os, json, cv2, numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
allrows = list(csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))))
rows = [r for r in allrows if r["ascension"].startswith("Ascended") and r["stars"] not in ("", "0")]
nostar = [r for r in allrows if not (r["ascension"].startswith("Ascended") and r["stars"] not in ("", "0"))]
def frames(rs):
    out = []
    for r in rs:
        im = cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"])); R.FRAMED = False; x, y, s = [int(round(v)) for v in R._geom(im)]
        out.append(cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (164, 164), interpolation=cv2.INTER_AREA))
    return out
NS = frames(nostar)
F = []
for r in rows:
    im = cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"])); R.FRAMED = False; x, y, s = [int(round(v)) for v in R._geom(im)]
    F.append((cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (164, 164), interpolation=cv2.INTER_AREA), int(r["stars"])))
R.FRAMED = True; chk = {}
for prof, fn in (("hi", lambda c: c), ("lo", R.degrade_stat)):
    dev = []; rat = []
    for c, n_lab in F:
        q = fn(c); m, _, _ = R._star_mask(q, 0, 0, 164); has, box = R.step_has_stars(m, 164)
        if has:
            w = (box[1] - box[0]) / (R.CFG["star"]["star_width"] * 164); dev.append(w - max(1, round(w)))
        rat.append(R.step_bar(q, 0, 0, 164)[1])
    neg = np.array([R.step_bar(fn(c), 0, 0, 164)[1] for c in NS]); zn = np.log(neg); nm_, ns_ = zn.mean(), zn.std(ddof=1)
    dev = np.array(dev); sd = float(np.sqrt((dev ** 2).mean())); rat = np.array(rat); z = np.log(rat); mu, sg = z.mean(), z.std(ddof=1)
    chk[prof] = dict(count_pass=round(stats.norm.ppf(1 - 5e-4) * sd, 4), count_cut=round(stats.norm.ppf(1 - 5e-5) * sd, 4),
                     bar_pass=round(float(np.exp(mu + stats.norm.ppf(1 - 1e-3) * sg)), 4), bar_cut=round(float(np.exp(mu + stats.norm.ppf(1 - 1e-4) * sg)), 4),
                     nobar_pass=round(float(np.exp(nm_ + stats.norm.ppf(1e-3) * ns_)), 4), nobar_cut=round(float(np.exp(nm_ + stats.norm.ppf(1e-4) * ns_)), 4))
    print(prof, "icons with stars %d, strips found %d | count dev rms %.3f max |dev| %.3f -> pass %.3f cut %.3f | bar ratio median %.2f max %.2f -> pass %.3f cut %.3f (log skew %.2f) | no-star icons n=%d min %.2f median %.2f -> no-bar 0.1%% lower point %.3f, 0.01%% %.3f" % (
        len(rat), len(dev), sd, np.abs(dev).max(), chk[prof]["count_pass"], chk[prof]["count_cut"], np.median(rat), rat.max(), chk[prof]["bar_pass"], chk[prof]["bar_cut"], stats.skew(z), len(neg), neg.min(), np.median(neg), chk[prof]["nobar_pass"], chk[prof]["nobar_cut"]))
p = os.path.join(HERE, "config.json"); c = json.load(open(p)); c["star"]["checks"] = chk; json.dump(c, open(p, "w"), indent=1)
