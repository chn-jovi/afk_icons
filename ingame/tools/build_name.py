"""Build the hero-name model (name_model.npz): templates of the 351 heroes in ../match warped into the 200x200 frame box,
features (grayscale + Lab 16x16 over the rectangle in config name.rect, cut from an 82 px frame), and the cut-offs.
Cut-offs: Fisher z of the correct-hero score over the labelled roster icons (degraded x BGR gain of the stat screens),
normal fit -> pass = 0.1% point, cut = 0.01% point, per axis. Icons whose art differs from the template (list EXCLUDE) are left out of the fit."""
import csv, sys, os, cv2, numpy as np
from PIL import Image
from scipy import stats
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
ROOT = os.path.dirname(HERE); M = os.path.join(ROOT, "match")
GAIN = np.array([0.62, 0.65, 0.70], np.float32)   # stat-screen darkening (B, G, R), measured
EXCLUDE = {("acc1", "Belinda"), ("acc1", "Talene")}
idx = list(csv.DictReader(open(os.path.join(M, "index.csv")))); names = [r["name"] for r in idx]
W = R.CFG["name"]["template_warp"]; Mx = np.float32([[W["f"], 0, W["ox"]], [0, W["f"], W["oy"]]])
T = {m: [] for m in ("gray", "lab16")}
for r in idx:
    t = cv2.cvtColor(np.array(Image.open(os.path.join(M, r["file"])).convert("RGB")), cv2.COLOR_RGB2BGR)
    a = cv2.warpAffine(t, Mx, (200, 200), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for m, v in R.name_feats(a).items(): T[m].append(v)
T = {m: np.array(v, np.float32) for m, v in T.items()}
rows = [r for r in csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))) if r["name"] in names]
Z = {m: [] for m in T}; keep = []
for r in rows:
    im = cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"])); x, y, s = [int(round(v)) for v in R._geom(im)]
    a = cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (200, 200), interpolation=cv2.INTER_AREA)
    F = R.name_feats(np.clip(a * GAIN, 0, 255).astype(np.uint8)); j = names.index(r["name"])
    for m in T: Z[m].append(np.arctanh(np.clip(float(T[m][j] @ F[m]), -.999, .999)))
    keep.append((r["account"], r["name"]) not in EXCLUDE)
keep = np.array(keep); out = dict(names=np.array(names))
for m in T:
    z = np.array(Z[m])[keep]; mu, sd = z.mean(), z.std(ddof=1)
    out.update({"T_" + m: T[m], "mu_" + m: mu, "sd_" + m: sd, "zp_" + m: mu + stats.norm.ppf(R.CFG["name"]["pass_p"]) * sd, "zc_" + m: mu + stats.norm.ppf(R.CFG["name"]["cut_p"]) * sd})
    print(m, "n", len(z), "mu %.3f sd %.3f pass(score) %.3f cut(score) %.3f" % (mu, sd, np.tanh(out["zp_" + m]), np.tanh(out["zc_" + m])))
np.savez_compressed(os.path.join(HERE, "name_model.npz"), **out)
