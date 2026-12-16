"""Build grayscale gem templates (fi_gray.npz): per spot, mean positive pattern + Fisher weights, inside the gem shape dilated by 8 px."""
import csv, sys, os, cv2, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
d = np.load(os.path.join(HERE, "fi_masks.npz"))
el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
REG = {k: cv2.dilate((d["red_" + k] > 0).astype(np.uint8), el) > 0 for k in "CLR"}
P = {k: [] for k in "CLR"}; N = {k: [] for k in "CLR"}
for r in csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))):
    if not r["ascension"].startswith("Ascended") or r["fi"] not in ("0", "3", "9"): continue
    g = R.fi_gray(cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"]))); f = int(r["fi"])
    for k in "CLR":
        v = g[REG[k]]; v = (v - v.mean()) / (v.std() + 1e-6)
        if (f == 3 and k == "C") or (f == 9 and k in "LR"): P[k].append(v)
        elif f == 0 or (f == 3 and k in "LR"): N[k].append(v)
out = {}
for k in "CLR":
    p, n = np.array(P[k]), np.array(N[k]); mp, mn = p.mean(0), n.mean(0)
    F = (mp - mn) ** 2 / (p.var(0) + n.var(0) + 1e-3)
    out["reg_" + k] = REG[k]; out["tmpl_" + k] = mp.astype(np.float32); out["w_" + k] = (F / F.max()).astype(np.float32)
np.savez_compressed(os.path.join(HERE, "fi_gray.npz"), **out); print("saved fi_gray.npz", {k: (len(P[k]), len(N[k])) for k in "CLR"})
