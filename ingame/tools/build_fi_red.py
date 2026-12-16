"""Build the red-colour gem model (fi_red.npz): per spot (C/L/R) the gem shape, per-pixel Lab mean and sigma from gem-present icons,
and edge-distance^2 weights. Score = weighted mean over shape pixels of exp(-0.5*sum(((lab-mu)/sd)^2)) (sd floored at 16)."""
import csv, sys, os, cv2, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
SD_FLOOR = 16.0
def lab200(im):
    x, y, s = [int(round(v)) for v in R._geom(im)]
    return cv2.cvtColor(cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (200, 200), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2Lab).astype(np.float32)
def load(rows):
    return [lab200(cv2.imread(os.path.join(HERE, "raw/2026-12-16", r["account"], r["file"]))) for r in rows]
def shapes():
    d = np.load(os.path.join(HERE, "fi_masks.npz")); return {k: d["red_" + k] > 0 for k in "CLR"}
def weights(T):
    return {k: cv2.distanceTransform(np.pad(T[k].astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1][T[k]] ** 2 for k in "CLR"}
def score(L, T, W, mu, sd):
    V = L[T]; s = np.exp(-0.5 * (((V - mu) / np.maximum(sd, SD_FLOOR)) ** 2).sum(1)); return float((W * s).sum() / W.sum())
if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv"))) if r["ascension"].startswith("Ascended") and r["fi"] in ("0", "3", "9")]
    LAB = load(rows); FI = np.array([int(r["fi"]) for r in rows]); T = shapes(); W = weights(T); out = {}
    for k in "CLR":
        pos = np.array([(f == 3 and k == "C") or (f == 9 and k in "LR") for f in FI])
        V = np.array([m[T[k]] for m, p in zip(LAB, pos) if p]); out["T_" + k] = T[k]; out["W_" + k] = W[k].astype(np.float32); out["mu_" + k] = V.mean(0).astype(np.float32); out["sd_" + k] = V.std(0).astype(np.float32)
    np.savez_compressed(os.path.join(HERE, "fi_red.npz"), **out); print("saved fi_red.npz", {k: int(T[k].sum()) for k in "CLR"})
