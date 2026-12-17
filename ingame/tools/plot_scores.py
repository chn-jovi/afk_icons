"""Score distributions per profile with the stored pass / cut lines (read-only; used by compare.py --plot).
Rows: SI step A (wings), B (0 vs 10/20), C (30 vs 40), '+' ornaments (lower score = worse for '+'). Columns: profiles. Strip plot per class (one dot per variant),
orange dashed = pass line (0.1 % point), red dashed = cut line (0.01 % point). Data: fresh tools/dataset.py variants (seed given), scored with the stored models."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
R = D.R; HERE = D.HERE


def scores(profs, k, seed):
    S = D.roster(); out = {}
    for p in profs:
        M = {n: np.load(os.path.join(HERE, "si_%s.npz" % n)) for n in "abc"}; rows = []
        R.FRAMED = True; R.LOWRES = p != "hi"
        for smp, c, j in D.variants(p, k=k, seed=seed, samples=S):
            r = smp["row"]; asc = r["ascension"].startswith("Ascended"); e = dict(si=r["si"] if asc else "", plus=None if asc else r["ascension"].endswith("+"))
            if asc and r["si"] != "": e.update({n: R.ring_score(c, 0, 0, 164, M[n], p + "_") for n in "abc"})
            if not asc: e["ps"] = R.plus_score(c)
            rows.append(e)
        R.FRAMED = R.LOWRES = False; out[p] = rows
    return out


def plot(profs, k=4, seed=900, path="compare_scores.png"):
    jp = [f.name for f in fm.fontManager.ttflist if any(s in f.name for s in ("Noto Sans CJK", "IPA", "Takao", "VL Gothic", "Noto Sans JP"))]; plt.rcParams["font.family"] = jp[0] if jp else "sans-serif"
    sc = scores(profs, k, seed); rng = np.random.RandomState(0)
    panels = [("a", "SI 羽の有無 (A)", [("SI 0/10/20", lambda e: e["si"] in ("0", "10", "20"), "#1b9e77"), ("SI 30/40", lambda e: e["si"] in ("30", "40"), "#b2182b")], True),
              ("b", "SI 0 か 10/20 (B)", [("SI 0", lambda e: e["si"] == "0", "#1b9e77"), ("SI 10/20", lambda e: e["si"] in ("10", "20"), "#b2182b")], True),
              ("c", "SI 30 か 40 (C)", [("SI 30", lambda e: e["si"] == "30", "#1b9e77"), ("SI 40", lambda e: e["si"] == "40", "#b2182b")], True),
              ("ps", "「+」の点数", [("「+」あり", lambda e: e["plus"] is True, "#1b9e77"), ("「+」なし", lambda e: e["plus"] is False, "#b2182b")], False)]
    fig, ax = plt.subplots(len(panels), len(profs), figsize=(4.2 * len(profs), 2.3 * len(panels)), squeeze=False)
    for i, (key, title, groups, upper) in enumerate(panels):
        allv = [e[key] for p in profs for e in sc[p] if key in e]; lo, hi = min(allv), max(allv)
        for j, p in enumerate(profs):
            A = ax[i, j]
            for g, (lab, f, col) in enumerate(groups):
                v = np.array([e[key] for e in sc[p] if key in e and f(e)]); A.scatter(v, g + rng.uniform(-.3, .3, len(v)), s=4, alpha=.4, color=col, label="%s (n=%d)" % (lab, len(v)))
            d = np.load(os.path.join(HERE, "plus.npz" if key == "ps" else "si_%s.npz" % key))
            A.axvline(d[p + "_pass"], color="orange", ls="--"); A.axvline(d[p + "_cut"], color="red", ls="--")
            A.set_xlim(lo - .03 * (hi - lo), hi + .03 * (hi - lo)); A.set_yticks([]); A.set_title("%s  [%s]" % (title, p), fontsize=9); A.legend(fontsize=6, loc="upper center", ncol=2, markerscale=2)
    fig.suptitle("点数の分布（橙: 合格線 0.1%点 / 赤: 失敗線 0.01%点）", fontsize=10); plt.tight_layout(); plt.savefig(path, dpi=70); return path
