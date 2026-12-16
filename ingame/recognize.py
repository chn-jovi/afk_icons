"""Read ascension stars / engraving from an in-game hero icon crop.
Usage: python3 recognize.py raw/2026-12-16/acc1/Jerome.png [more.png ...]
Crops must come from the roster screen pipeline (frame at fixed relative position, see config.json).
Output: stars (0-5), star colour (yellow/orange/red/none), engraving (0/30/60, blank if no stars).
"""
import sys, json, os
import cv2, numpy as np

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "config.json")))

def read_icon(path):
    im = cv2.imread(path)
    W = im.shape[1]
    fs = CFG["frame_size_ratio"] * W            # frame side in px
    f0 = CFG["frame_offset_ratio"] * W          # frame top-left in px
    b = CFG["star_band"]
    x0, x1 = int(f0 + b["x"][0] * fs), int(f0 + b["x"][1] * fs)
    y0, y1 = int(f0 + b["y"][0] * fs), int(f0 + b["y"][1] * fs)
    hsv = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    H, S, V = [hsv[:, :, i].astype(int) for i in range(3)]
    c = CFG["colour"]
    yel = (H >= c["gold_h"][0]) & (H <= c["gold_h"][1]) & (S > c["gold_s"]) & (V > c["v"])
    red = ((H <= c["red_h_lo"]) | (H >= c["red_h_hi"])) & (S > c["red_s"]) & (V > c["v"])
    ya, ra = int(yel.sum()), int(red.sum())
    min_area = CFG["min_area_ratio"] * fs * fs
    if max(ya, ra) < min_area:
        return dict(stars=0, colour="none", engraving="")
    m, colour = (red, "red") if ra > ya else (yel, "gold")
    cols = np.where(m.sum(0) >= 2)[0]
    width = cols.max() - cols.min() + 1
    stars = max(1, round(width / (CFG["star_width_ratio"] * fs)))
    if colour == "gold":
        colour = "orange" if np.median(H[m]) <= c["orange_max_h"] else "yellow"
    eng = {"yellow": 0, "orange": 30, "red": 60}[colour]
    return dict(stars=int(stars), colour=colour, engraving=eng)

def read_tier(path):
    """Tier from frame colour + corner ornaments (ornament present => '+').
    Returns e.g. 'Elite', 'Elite+', 'Legendary+', 'Mythic', 'Ascended'."""
    im = cv2.imread(path)
    W = im.shape[1]
    fs = int(CFG["frame_size_ratio"] * W); f0 = int(CFG["frame_offset_ratio"] * W)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    p = hsv[f0 + int(fs * .45):f0 + int(fs * .60), f0 + max(1, int(.006 * fs)):f0 + max(2, int(.0385 * fs))].reshape(-1, 3)
    h = int(np.median(p[:, 0]))
    t = CFG["tier"]
    if h <= t["gold_max_h"]: base = "Legendary"
    elif h >= t["red_min_h"]: base = "Mythic"
    elif h >= t["elite_min_h"]: base = "Elite"
    else: base = "Ascended"
    s = int(t["corner_ratio"] * fs)
    def tan(y0, y1, x0, x1):
        c = hsv[y0:y1, x0:x1].reshape(-1, 3)
        return int(((c[:, 0] >= 10) & (c[:, 0] <= 28) & (c[:, 1] >= 40) & (c[:, 1] <= 170) & (c[:, 2] >= 140)).sum())
    bl = tan(f0 + fs - s, f0 + fs + 3, f0 - 3, f0 + s)
    tr = tan(f0 - 3, f0 + s, f0 + fs - s, f0 + fs + 3)
    plus = bl > t["ornament_min"] and tr > t["ornament_min"]
    return base + ("+" if plus and base != "Ascended" else "")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = read_icon(p)
        if r["stars"] == 0: r["tier"] = read_tier(p)
        print(p, r)
