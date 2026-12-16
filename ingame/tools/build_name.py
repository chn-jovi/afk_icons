"""Hero-name model (name_model.npz) for every profile of profiles.json: templates of the 351 heroes in ../match warped into the 200x200 frame box (config name.template_warp),
features (grayscale + Lab 16x16 over the rectangle in config name.rect, cut from an 82 px frame), and per-profile cut-offs.
Cut-offs: Fisher z (atanh) of the correct-hero score over tools/dataset.py variants of the labelled roster icons (shifted / rescaled / degraded to the profile);
normal fit per axis -> pass = 0.1 % point, cut = 0.01 % point. The templates do not come from the roster icons, so no hold-out is needed. Icons whose art differs from the
template (EXCLUDE) are left out of the fit. Usage: python3 tools/build_name.py [k=6] [seed=0]"""
import sys, os, csv
import cv2, numpy as np
from PIL import Image
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D
R = D.R; HERE = D.HERE; M = os.path.join(os.path.dirname(HERE), "match")
EXCLUDE = {("acc1", "Belinda"), ("acc1", "Talene")}


def templates(W=None):
    W = W or R.CFG["name"]["template_warp"]; Mx = np.float32([[W["f"], 0, W["ox"]], [0, W["f"], W["oy"]]]); idx = list(csv.DictReader(open(os.path.join(M, "index.csv")))); T = {m: [] for m in ("gray", "lab16")}
    for r in idx:
        t = cv2.cvtColor(np.array(Image.open(os.path.join(M, r["file"])).convert("RGB")), cv2.COLOR_RGB2BGR)
        a = cv2.warpAffine(t, Mx, (200, 200), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for m, v in R.name_feats(a).items(): T[m].append(v)
    return [r["name"] for r in idx], {m: np.array(v, np.float32) for m, v in T.items()}


def scores(names, T, prof, k, seed):
    Z = {m: [] for m in T}; S = [s for s in D.roster() if s["row"]["name"] in names and (s["row"]["account"], s["row"]["name"]) not in EXCLUDE]
    for smp, c, j in D.variants(prof, k=k, seed=seed, samples=S):
        F = R.name_feats(cv2.resize(c, (200, 200), interpolation=cv2.INTER_AREA)); i = names.index(smp["row"]["name"])
        for m in T: Z[m].append(np.arctanh(np.clip(float(T[m][i] @ F[m]), -.999, .999)))
    return {m: np.array(v) for m, v in Z.items()}


def main(k=6, seed=0):
    names, T = templates(); out = dict(names=np.array(names))
    for m in T: out["T_" + m] = T[m]
    for prof in D.PROFILES:
        Z = scores(names, T, prof, k, seed)
        for m in T:
            z = Z[m]; mu, sd = z.mean(), z.std(ddof=1)
            out.update({"%s_mu_%s" % (prof, m): mu, "%s_sd_%s" % (prof, m): sd, "%s_zp_%s" % (prof, m): mu + stats.norm.ppf(R.CFG["name"]["pass_p"]) * sd, "%s_zc_%s" % (prof, m): mu + stats.norm.ppf(R.CFG["name"]["cut_p"]) * sd})
            print(prof, m, "n", len(z), "mu %.3f sd %.3f skew %.2f pass(score) %.3f cut(score) %.3f" % (mu, sd, stats.skew(z), np.tanh(out["%s_zp_%s" % (prof, m)]), np.tanh(out["%s_zc_%s" % (prof, m)])))
    np.savez_compressed(os.path.join(HERE, "name_model.npz"), **out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
