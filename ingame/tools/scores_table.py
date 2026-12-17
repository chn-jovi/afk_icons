"""One row per fresh variant (tools/dataset.py, seed not used by any builder) and profile with the label, the reading and every score the recognizer uses
-> compare_scores.csv (read-only: models are only read). Used by compare.py; load it with csv / pandas to draw any figure.
Columns: profile (image), model (whose models read it), key, hero, asc, label_stars/engraving/si/fi, read_tier/stars/engraving/si/fi/name, name_status, warn, tier_dist, star_score, star_margin, bar_ratio,
si_a / si_b_l / si_b_g / si_c (ring scores; B = lightness level and lightness gradient), si_d (diamond logit) / si_d_out (outside-diamond score, > 0 means SI20; used only in the warning band), SI 10/20 icons only, plus_score, fi_red_C/L/R (raw red score), name_gray / name_lab16 (correlation with the read hero), name_margin, name_second, name_second_gray/lab16, correct flags."""
import sys, os, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D, evaluate as E
R = D.R; HERE = D.HERE


def table(profs, k=4, seed=900, models=None):
    S = D.roster(); rows = []; M = {n: np.load(os.path.join(HERE, "si_%s.npz" % n)) for n in ("a", "b_l", "b_g", "c")}; FI = np.load(os.path.join(HERE, "fi_models.npz")); SM = np.load(os.path.join(HERE, "si_stages.npz"))["mask"]; DI = np.load(os.path.join(HERE, "si_diamond.npz")); TI = np.load(os.path.join(HERE, "tier_models.npz"), allow_pickle=True)
    for p in profs:
      for smp, c, j in D.variants(p, k=k, seed=seed, samples=S):
        for m in (models or [p]):
            r = smp["row"]; o = D.read(c, p, m); asc = r["ascension"].startswith("Ascended"); R.FRAMED = True; R.LOWRES = m != "hi"; R.PROF = m
            try:
                e = dict(profile=p, model=m, key=smp["key"], hero=r["name"], asc=r["ascension"], label_stars=r["stars"], label_engraving=r["engraving"], label_si=r["si"], label_fi=r["fi"],
                         read_tier=o.get("tier"), read_stars=o.get("stars"), read_engraving=o.get("engraving"), read_si=o.get("si"), read_fi=o.get("fi"), read_name=o.get("name"),
                         name_status=o.get("name_status"), warn=o.get("warn") or "", star_score=o.get("star_score"), star_margin=o.get("star_margin"), si_margin=o.get("si_margin"))
                ab = R.frame_ab(c, 0, 0, 164); i = list(TI["classes"]).index(r["ascension"].split(" ")[0].rstrip("+")); e["tier_dist"] = float(np.hypot(*(TI[m + "_centres"][i] - ab)))
                e["bar_ratio"] = R.step_bar(c, 0, 0, 164)[1]; e["plus_score"] = R.plus_score(c) if not asc else ""
                if asc and r["si"] in ("10", "20"):
                    d = DI; w = d[m + "_w"]; q = float((w * np.exp(-0.5 * ((R.diamond_feature(c, d["mask"]) - d[m + "_mu"]) / d[m + "_sd"]) ** 2)).sum() / w.sum()); q = min(max(q, 1e-4), 1 - 1e-4); e["si_d"] = float(np.log(q / (1 - q))); gx, gy, gs = R._geom(c); v = R.si_feature(c, gx, gy, gs, SM); ix = d[m + "_out_idx"]; e["si_d_out"] = float((np.linalg.norm(v[ix] - d[m + "_out_c10"]) - np.linalg.norm(v[ix] - d[m + "_out_c20"])) / np.sqrt(len(ix)))
                if asc and r["si"] != "":
                    for n in ("a", "c"): e["si_" + n] = R.ring_score(c, 0, 0, 164, M[n], m + "_")
                    for n, kd in (("b_l", "L"), ("b_g", "G")): e["si_" + n] = R.ring_score_k(c, 0, 0, 164, M[n], m + "_", kd)
                if asc:
                    L = R.fi_lab(c)
                    for kk in "CLR":
                        V = L[FI["T_" + kk]]; sd = np.maximum(FI["%s_sd_%s" % (m, kk)], R.CFG["fi"]["sd_floor"])
                        e["fi_red_" + kk] = float((FI["W_" + kk] * np.exp(-0.5 * (((V - FI["%s_mu_%s" % (m, kk)]) / sd) ** 2).sum(1))).sum() / FI["W_" + kk].sum())
                ni = o.get("name_info") or {}
                e.update(name_gray=ni.get("gray"), name_lab16=ni.get("lab16"), name_margin=ni.get("margin"), name_second=ni.get("second"), name_second_gray=ni.get("second_gray"), name_second_lab16=ni.get("second_lab16"))
            finally: R.FRAMED = R.LOWRES = False; R.PROF = None
            e.update({"ok_" + s: v for s, v in E.judge(r, o).items()}); rows.append(e)
    return rows


def save(rows, path):
    cols = []
    for r in rows:
        for c in r:
            if c not in cols: cols.append(c)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
