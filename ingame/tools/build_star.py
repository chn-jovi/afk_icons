"""Stars: colour-specific star templates + lines (star_tpl.npz) and the bottom-bar lines (config.json star.checks) for every profile of profiles.json.
Data: tools/dataset.py variants of all roster icons. Per colour (yellow / orange / red) a per-pixel Lab mean and sd (floor) of the 26x26 star patch at the layout positions
(config star_tpl: cx per star count, pitch, cy). Hypotheses: 15 = colour x count; score = S_in x S_out (recognize.star_hypotheses).
Lines: 5 folds by hero (a hero is never in its own template); star score of the correct hypothesis, logit ~ normal -> pass = 0.1 % lower point, cut = 0.01 % lower point;
margin = logit(correct) - logit(best other) -> margin_pass / margin_cut. Bar: ratio of brightness below / above the bar's top edge (recognize.step_bar); log(ratio) of icons with
stars ~ normal: bar_pass / bar_cut = 0.1 % / 0.01 % upper points; icons without stars: nobar_pass / nobar_cut = 0.1 % / 0.01 % lower points.
Usage: python3 tools/build_star.py [k=4] [seed=0]"""
import sys, os, json
import cv2, numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
from tails import tail_points
R = D.R; HERE = D.HERE; COL = R.CFG["star_tpl"]["colours"]; FL = R.CFG["star_tpl"]["sd_floor"]; lg = lambda v: np.log(v / (1 - v)); sg = lambda v: 1 / (1 + np.exp(-v))


def main(k=4, seed=0):
    out = {}; chk = {}
    for prof in D.PROFILES:
        L = []; lab = []; bar = []; R.FRAMED = True
        for smp, c, j in D.variants(prof, k=k, seed=seed):
            r = smp["row"]; st = int(r["stars"]) if (r["ascension"].startswith("Ascended") and r["stars"] not in ("", "0")) else 0
            L.append(R.star_lab(c, 0, 0, 164)); lab.append((st, r["star_colour"] if st else "", r["name"])); bar.append(R.step_bar(c, 0, 0, 164)[1])
        R.FRAMED = False; S = {}
        for Li, (n, c, nm) in zip(L, lab):
            if not n: continue
            for cx in R._stpl_cxs(n):
                p = R.star_patch(Li, cx).astype(np.float64); e = S.setdefault((nm, c), [0, 0, 0]); e[0] += 1; e[1] = e[1] + p; e[2] = e[2] + p * p
        tot = {c: [sum(S[h][i] for h in S if h[1] == c) for i in range(3)] for c in COL}
        def tpl(excl):
            T = {}
            for c in COL:
                n_, s1, s2 = tot[c]
                for h in excl:
                    e = S.get((h, c))
                    if e: n_, s1, s2 = n_ - e[0], s1 - e[1], s2 - e[2]
                m = s1 / n_; v = (s2 - n_ * m * m) / (n_ - 1); T[c] = (m.astype(np.float32), np.maximum(np.sqrt(np.maximum(v, 0)), FL).astype(np.float32))
            return T
        names = sorted(set(l[2] for l in lab)); fold = {h: i % 5 for i, h in enumerate(names)}; cache = {}; cor = []; mg = []; ok = nst = 0; neg = []
        for Li, (n, c, nm) in zip(L, lab):
            f = fold[nm]
            if f not in cache: cache[f] = tpl([h for h in names if fold[h] == f])
            sc = R.star_hypotheses(Li, cache[f]); o = sorted(sc, key=sc.get, reverse=True)
            if n: nst += 1; ok += o[0] == (c, n); cor.append(sc[(c, n)]); mg.append(lg(sc[(c, n)]) - lg(max(v for h, v in sc.items() if h != (c, n))))
            else: neg.append(sc[o[0]])
        z = lg(np.array(cor)); m, s = z.mean(), z.std(ddof=1); mg = np.array(mg); mm, ms = mg.mean(), mg.std(ddof=1); T = tpl([])
        (zp, zc), _ = tail_points(z, False); (mp, mc), _ = tail_points(mg, False)
        out.update({prof + "_pass": sg(zp), prof + "_cut": sg(zc), prof + "_margin_pass": mp, prof + "_margin_cut": mc})
        for c in COL: out[prof + "_mu_" + c] = T[c][0]; out[prof + "_sd_" + c] = T[c][1]
        print(prof, "held-out hero: correct %d/%d | score logit mean %.2f sd %.2f (skew %.2f) -> pass %.3f cut %.3f | no-star best max %.3f (n=%d) | margin mean %.2f sd %.2f min %.2f -> pass %.2f cut %.2f" % (
            ok, nst, m, s, stats.skew(z), out[prof + "_pass"], out[prof + "_cut"], max(neg), len(neg), mm, ms, mg.min(), out[prof + "_margin_pass"], out[prof + "_margin_cut"]))
        bar = np.array(bar); has = np.array([l[0] > 0 for l in lab]); zb = np.log(bar[has]); zn = np.log(bar[~has])
        (bp, bc), _ = tail_points(zb, True); (np_, nc), _ = tail_points(zn, False)
        chk[prof] = dict(bar_pass=round(float(np.exp(bp)), 4), bar_cut=round(float(np.exp(bc)), 4), nobar_pass=round(float(np.exp(np_)), 4), nobar_cut=round(float(np.exp(nc)), 4))
        print("   bar ratio with stars median %.2f max %.2f (log skew %.2f) -> pass %.3f cut %.3f | without stars min %.2f median %.2f -> nobar_pass %.3f nobar_cut %.3f" % (
            np.median(bar[has]), bar[has].max(), stats.skew(zb), chk[prof]["bar_pass"], chk[prof]["bar_cut"], bar[~has].min(), np.median(bar[~has]), chk[prof]["nobar_pass"], chk[prof]["nobar_cut"]))
    np.savez_compressed(os.path.join(HERE, "star_tpl.npz"), **out)
    p = os.path.join(HERE, "config.json"); c = json.load(open(p)); c["star"]["checks"] = chk; json.dump(c, open(p, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
