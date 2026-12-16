"""Star templates and lines (star_tpl.npz). Per colour (yellow/orange/red) a per-pixel Lab mean and sd (floor 12) of a 26x26 star patch from all stars of that
colour in the labelled Ascended icons (164x164 frame box; profile 'lo' = darkened 82 px copies enlarged to 164 px, recognize.degrade_stat).
Lines come from leave-one-hero-out scores of the correct (colour, count) hypothesis: star score logit ~ normal -> pass = 0.1% lower point, cut = 0.01% lower point;
margin = logit(correct) - logit(best other hypothesis) ~ normal -> margin_pass = 0.1% lower point. Layout (star centres, pitch) in config.json star_tpl."""
import csv, sys, os, cv2, numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
rows = list(csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))))
FR = []; lab = []
for r in rows:
    im = cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"])); R.FRAMED = False; x, y, s = [int(round(v)) for v in R._geom(im)]
    FR.append(cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (164, 164), interpolation=cv2.INTER_AREA))
    st = int(r["stars"]) if (r["ascension"].startswith("Ascended") and r["stars"] not in ("", "0")) else 0
    lab.append((st, r["star_colour"] if st else "", r["name"]))
COL = R.CFG["star_tpl"]["colours"]; FL = R.CFG["star_tpl"]["sd_floor"]; lg = lambda v: np.log(v / (1 - v)); out = {}
for prof in ("hi", "lo"):
    fr = [R.degrade_stat(c) for c in FR] if prof == "lo" else FR
    L = np.array([cv2.cvtColor(c, cv2.COLOR_BGR2Lab) for c in fr]).astype(np.float32)
    S = {}
    for i, (n, c, nm) in enumerate(lab):
        if not n: continue
        for cx in R._stpl_cxs(n):
            p = R.star_patch(L[i], cx).astype(np.float64); e = S.setdefault((nm, c), [0, 0, 0]); e[0] += 1; e[1] = e[1] + p; e[2] = e[2] + p * p
    tot = {k: [sum(S[h][0] for h in S if h[1] == k), sum(S[h][1] for h in S if h[1] == k), sum(S[h][2] for h in S if h[1] == k)] for k in COL}
    def tpl(excl=None):
        T = {}
        for k in COL:
            c, s1, s2 = tot[k]; e = S.get((excl, k))
            if e: c, s1, s2 = c - e[0], s1 - e[1], s2 - e[2]
            m = s1 / c; v = (s2 - c * m * m) / (c - 1); T[k] = (m.astype(np.float32), np.maximum(np.sqrt(np.maximum(v, 0)), FL).astype(np.float32))
        return T
    cache = {}; cor = []; mg = []; ok = 0; nst = 0; neg = []
    for i, (n, c, nm) in enumerate(lab):
        if nm not in cache: cache[nm] = tpl(nm)
        sc = R.star_hypotheses(L[i], cache[nm]); o = sorted(sc, key=sc.get, reverse=True)
        if n:
            nst += 1; ok += (o[0] == (c, n)); cor.append(sc[(c, n)]); oth = max(v for h, v in sc.items() if h != (c, n)); mg.append(lg(sc[(c, n)]) - lg(oth))
        else: neg.append(sc[o[0]])
    z = lg(np.array(cor)); m, s = z.mean(), z.std(ddof=1); sg = lambda v: 1 / (1 + np.exp(-v)); mg = np.array(mg); mm, ms = mg.mean(), mg.std(ddof=1)
    T = tpl(); out.update({prof + "_pass": sg(m + stats.norm.ppf(1e-3) * s), prof + "_cut": sg(m + stats.norm.ppf(1e-4) * s), prof + "_margin_pass": mm + stats.norm.ppf(1e-3) * ms, prof + "_margin_cut": mm + stats.norm.ppf(1e-4) * ms})
    for k in COL: out[prof + "_mu_" + k] = T[k][0]; out[prof + "_sd_" + k] = T[k][1]
    print(prof, "LOO correct %d/%d | score logit mean %.2f sd %.2f -> pass %.3f cut %.3f | no-star best max %.3f (n=%d) | margin mean %.2f sd %.2f min %.2f -> pass %.2f cut %.2f" % (
        ok, nst, m, s, out[prof + "_pass"], out[prof + "_cut"], max(neg), len(neg), mm, ms, mg.min(), out[prof + "_margin_pass"], out[prof + "_margin_cut"]))
np.savez_compressed(os.path.join(HERE, "star_tpl.npz"), **out)
