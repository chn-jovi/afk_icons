"""Standard figure: score distributions per profile with the stored pass / cut lines (read-only; used by compare.py --plot). Input: rows of tools/scores_table.py.
Rows of the figure: SI A / B / C, '+', FI red (per spot, logit), star score (logit), name gray and Lab16 correlation of the read hero. Columns: profiles.
One dot per variant, one strip per class; orange dashed = pass line (0.1 % point), red dashed = cut line (0.01 % point). Anything else: draw it from the CSV."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
G, B = "#1b9e77", "#b2182b"


def _f(v):
    try: return float(v)
    except (TypeError, ValueError): return np.nan


def plot(rows, profs, path):
    jp = [f.name for f in fm.fontManager.ttflist if any(s in f.name for s in ("Noto Sans CJK", "IPA", "Takao", "VL Gothic", "Noto Sans JP"))]; plt.rcParams["font.family"] = jp[0] if jp else "sans-serif"
    L = {n: np.load(os.path.join(HERE, n + ".npz")) for n in ("si_a", "si_b_l", "si_b_g", "si_c", "plus", "fi_models", "star_tpl", "name_model", "si_diamond")}
    def vals(p, f, key, tr=lambda v: v): return np.array([tr(_f(r[key])) for r in rows if r["profile"] == p and r["model"] == p and f(r) and np.isfinite(_f(r.get(key)))])
    def fi_spot(p, present):   # red scores of the gem-present / gem-absent spots
        out = []
        for r in rows:
            if r["profile"] != p or r["model"] != p or r["label_fi"] == "" or not r["asc"].startswith("Ascended"): continue
            for k, pr in (("C", r["label_fi"] == "3"), ("L", r["label_fi"] == "9"), ("R", r["label_fi"] == "9")):
                if pr == present: out.append(lg(_f(r["fi_red_" + k])))
        return np.array(out)
    sic = lambda a, b: [(a[0], lambda r: r["label_si"] in a[1], G), (b[0], lambda r: r["label_si"] in b[1], B)]
    P = [("SI 羽の有無 (A)", sic(("SI 0/10/20", ("0", "10", "20")), ("SI 30/40", ("30", "40"))), lambda p, f, k="si_a": vals(p, f, k), "si_a", None),
         ("SI 0 か 10/20 (B 明るさ)", sic(("SI 0", ("0",)), ("SI 10/20", ("10", "20"))), lambda p, f, k="si_b_l": vals(p, f, k), "si_b_l", None),
         ("SI 0 か 10/20 (B 輪郭)", sic(("SI 0", ("0",)), ("SI 10/20", ("10", "20"))), lambda p, f, k="si_b_g": vals(p, f, k), "si_b_g", None),
         ("SI 30 か 40 (C)", sic(("SI 30", ("30",)), ("SI 40", ("40",))), lambda p, f, k="si_c": vals(p, f, k), "si_c", None),
         ("SI 10 か 20 (D)", sic(("SI 10", ("10",)), ("SI 20", ("20",))), lambda p, f, k="si_d": vals(p, f, k), "si_d", None),
         ("「+」の点数", [("「+」あり", lambda r: r["asc"].endswith("+"), G), ("「+」なし", lambda r: not r["asc"].endswith("+") and not r["asc"].startswith("Ascended"), B)], lambda p, f: vals(p, f, "plus_score"), "plus", None),
         ("FI 赤の点数 logit（1か所ごと）", [("宝石あり", True, G), ("宝石なし", False, B)], lambda p, f: fi_spot(p, f), "fi", None),
         ("星の点数 logit", [("星あり", lambda r: r["label_stars"] not in ("", "0") and r["asc"].startswith("Ascended"), G), ("星なし", lambda r: r["label_stars"] in ("", "0") and r["asc"].startswith("Ascended"), B)],
          lambda p, f: vals(p, f, "star_score", lg), "star", None),
         ("名前 白黒の相関（読んだ英雄）", [("正解", lambda r: r["read_name"] == r["hero"], G), ("不正解", lambda r: r["read_name"] != r["hero"], B)], lambda p, f: vals(p, f, "name_gray"), "name_gray", None),
         ("名前 Lab16の相関（読んだ英雄）", [("正解", lambda r: r["read_name"] == r["hero"], G), ("不正解", lambda r: r["read_name"] != r["hero"], B)], lambda p, f: vals(p, f, "name_lab16"), "name_lab16", None)]
    def lines(key, p):
        if key in ("si_a", "si_b_l", "si_b_g", "si_c", "plus"): d = L[key]; return d[p + "_pass"], d[p + "_cut"]
        if key == "si_d": d = L["si_diamond"]; return float(d[p + "_pass"]), float(d[p + "_cut"])
        if key == "fi": d = L["fi_models"]; return lg(d[p + "_pass_"]), lg(d[p + "_cut"])
        if key == "star": d = L["star_tpl"]; return lg(d[p + "_pass"]), lg(d[p + "_cut"])
        m = key.split("_")[1]; d = L["name_model"]; return np.tanh(d[p + "_zp_" + m]), np.tanh(d[p + "_zc_" + m])
    fig, ax = plt.subplots(len(P), len(profs), figsize=(4.2 * len(profs), 2.1 * len(P)), squeeze=False); rng = np.random.RandomState(0)
    for i, (title, groups, get, key, _) in enumerate(P):
        data = {p: [get(p, f) for _, f, _ in groups] for p in profs}; flat = np.concatenate([v for p in profs for v in data[p] if len(v)]); lo, hi = flat.min(), flat.max()
        for j, p in enumerate(profs):
            A = ax[i, j]
            for g, ((lab, f, col), v) in enumerate(zip(groups, data[p])): A.scatter(v, g + rng.uniform(-.3, .3, len(v)), s=4, alpha=.4, color=col, label="%s (n=%d)" % (lab, len(v)))
            pa, cu = lines(key, p); A.axvline(pa, color="orange", ls="--"); A.axvline(cu, color="red", ls="--")
            A.set_xlim(min(lo, pa, cu) - .03 * (hi - lo), max(hi, pa, cu) + .03 * (hi - lo)); A.set_yticks([]); A.set_ylim(-.6, 1.9); A.set_title("%s  [%s]" % (title, p), fontsize=9); A.legend(fontsize=6, loc="upper center", ncol=2, markerscale=2)
    fig.suptitle("点数の分布（橙: 合格線 0.1%点 / 赤: 失敗線 0.01%点）", fontsize=10); plt.tight_layout(rect=(0, 0, 1, .98)); plt.savefig(path, dpi=70); return path
