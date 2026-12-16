"""Build fi_masks.npz (gem masks for FI) from labels/<date>.csv (needs `fi` column; Ascended rows only).
Usage: python3 tools/build_fi_masks.py labels/2026-12-16.csv
Frame box is resized to 200x200. Red mask = mean red map of the icons that have a gem at that spot
(centre gem: FI 3, left/right gems: FI 9). Gold mask = mean gold map in a band around the gem (soft weights)."""
import csv, sys, os
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import recognize as R

N = 200
def main(csv_path):
    RED, GOLD, Y = [], [], []
    for r in csv.DictReader(open(csv_path)):
        if not r["ascension"].startswith("Ascended") or r["fi"] not in ("0", "3", "9"): continue
        im = cv2.imread(os.path.join("raw", os.path.basename(csv_path)[:-4], r["account"], r["file"]))
        red, gold = R.fi_maps(im)
        RED.append(red); GOLD.append(gold); Y.append(int(r["fi"]))
    RED, GOLD, Y = np.array(RED), np.array(GOLD), np.array(Y)
    r3, r9 = RED[Y == 3].mean(0), RED[Y == 9].mean(0)
    g3, g9 = GOLD[Y == 3].mean(0), GOLD[Y == 9].mean(0)
    n, lab, st, cen = cv2.connectedComponentsWithStats((r9 > 0.4).astype(np.uint8))
    ids = sorted(sorted(range(1, n), key=lambda i: -st[i, 4])[:2], key=lambda i: cen[i][0])
    shp = {"C": r3 > 0.4, "L": lab == ids[0], "R": lab == ids[1]}
    allsh = shp["C"] | shp["L"] | shp["R"]
    out = {}
    for k in "CLR":
        wr = (r3 if k == "C" else r9) * shp[k]
        near = (cv2.dilate(shp[k].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & ~allsh
        wg = (g3 if k == "C" else g9) * near
        out["red_" + k] = wr.astype(np.float32)
        out["gold_" + k] = np.where(wg > 0.15, wg, 0).astype(np.float32)
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fi_masks.npz"), **out)
    print("saved", {k: int((v > 0).sum()) for k, v in out.items()})

if __name__ == "__main__":
    main(sys.argv[1])
