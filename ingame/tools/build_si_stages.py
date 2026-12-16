"""Rebuild si_stages.npz from labels/<date>.csv (needs the `si` column) and the raw icon crops.
Usage: python3 tools/build_si_stages.py labels/2026-12-16.csv
Steps: A wings (<=20 vs >=30), B 0 vs >=10 (class 10 stands for 10/20; step D, tools/build_si_diamond.py, splits 10/20), C 30/40. For each step the N pixels of the ring region that best
separate its classes (Fisher ratio) are kept; classification = nearest class centre on those pixels."""
import csv, sys, os, json
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import recognize as R

CFG = R.CFG
X0, X1, Y0, Y1 = CFG["si_region"]
W = 128
H = int(round(W * (Y1 - Y0) / (X1 - X0)))
ND = {"A": 60, "B": 60, "C": 60}


def disc_mask():
    yy, xx = np.mgrid[0:H, 0:W]
    cx = (0.166 - X0) / (X1 - X0) * W; cy = (0.18 - Y0) / (Y1 - Y0) * H
    return (((xx - cx) / (W * .125 / (X1 - X0))) ** 2 + ((yy - cy) / (H * .125 / (Y1 - Y0))) ** 2) > 1


def main(csv_path):
    mask = disc_mask()
    feats, lab = [], []
    for r in csv.DictReader(open(csv_path)):
        if r.get("si", "") == "": continue
        im = cv2.imread(os.path.join("raw", os.path.basename(csv_path)[:-4], r["account"], r["file"]))
        x, y, s = R.locate(im)
        feats.append(R.si_feature(im, x, y, s, mask)); lab.append(int(r["si"]))
    X = np.array(feats); y = np.array(lab)

    def build(sel, labels):
        classes = sorted(set(labels[sel])); Xs = X[sel]; ys = labels[sel]
        mu = np.array([Xs[ys == c].mean(0) for c in classes]); gm = Xs.mean(0)
        b = sum((mu[i] - gm) ** 2 * (ys == c).sum() for i, c in enumerate(classes)) / len(ys)
        w = sum(((Xs[ys == c] - mu[i]) ** 2).sum(0) for i, c in enumerate(classes)) / len(ys) + 1e-2
        f = np.where(mask.ravel(), b / w, 0)
        return np.array(classes), f

    out = {"mask": mask}
    wing = np.where(y <= 20, 0, 30)
    zero = np.where(y >= 10, 10, 0)
    for name, sel, labels in (("A", np.ones(len(y), bool), wing), ("B", y <= 20, zero), ("C", y >= 30, y)):
        classes, f = build(sel, labels); idx = np.argsort(f)[::-1][:ND[name]]
        cent = np.array([X[sel][labels[sel] == c][:, idx].mean(0) for c in classes])
        out[name + "_classes"] = classes; out[name + "_idx"] = idx; out[name + "_cent"] = cent.astype(np.float32)
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "si_stages.npz"), **out)
    print("saved", {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main(sys.argv[1])
