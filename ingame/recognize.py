"""Read ascension / engraving / tier from an in-game hero icon image (any size).
Usage: python3 recognize.py icon.png [more.png ...]
Everything is measured relative to the detected frame (see config.json), so image size does not matter.
Output: tier (Elite..Mythic+, Ascended), stars (0-5), star colour (yellow/orange/red), engraving (0/30/60).
"""
import sys, json, os
import cv2, numpy as np

CFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")))


def locate(im):
    """Frame square (x, y, side) incl. outline, found from the flat background colour.
    Columns/rows covering >= half of the longest run are frame edges, so wings/ornaments are ignored."""
    corners = np.vstack([im[:3, :3].reshape(-1, 3), im[:3, -3:].reshape(-1, 3),
                         im[-3:, :3].reshape(-1, 3), im[-3:, -3:].reshape(-1, 3)])
    bg = np.median(corners, 0)
    d = np.abs(im.astype(int) - bg).sum(2) > CFG["frame"]["bg_diff"]
    cc, rr = d.sum(0), d.sum(1)
    xs = np.where(cc >= 0.5 * cc.max())[0]
    ys = np.where(rr >= 0.5 * rr.max())[0]
    side = ((xs.max() - xs.min() + 1) + (ys.max() - ys.min() + 1)) / 2
    return int(xs.min()), int(ys.min()), side


def _geom(im):
    x, y, s = locate(im)
    return x, y, s            # frame outline box; all ratios below are fractions of s


def _tan(hsv, y0, y1, x0, x1):
    c = hsv[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
    return int(((c[:, 0] >= 10) & (c[:, 0] <= 28) & (c[:, 1] >= 40) & (c[:, 1] <= 170) & (c[:, 2] >= 140)).sum())


def step_frame_colour(im, x, y, s):
    """Frame colour from Lab (a, b) averaged over strips on all four edges (large area, stable).
    Each edge votes for the nearest class centre; returns (class, votes, warn)."""
    t = CFG["tier"]
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    w0, w1 = t["edge_w"]; m0, m1 = t["edge_span"]
    strips = {"L": (w0, w1, m0, m1), "R": (1 - w1, 1 - w0, m0, m1), "T": (m0, m1, w0, w1), "B": (m0, m1, 1 - w1, 1 - w0)}
    votes = []
    for xa, xb, ya, yb in strips.values():
        ab = lab[int(y + ya * s):int(y + yb * s), int(x + xa * s):int(x + xb * s)].reshape(-1, 3)[:, 1:].mean(0)
        votes.append(min(t["centres"], key=lambda k: np.hypot(*(ab - np.array(t["centres"][k])))))
    best = max(set(votes), key=votes.count)
    return best, votes.count(best), len(votes)


def step_ornaments(im, x, y, s):
    """Corner ornaments appear only on '+' tiers (top-right and bottom-left corners).
    Ornament pixels (tan), normalised by frame size; '+' if both corners exceed the limit.
    (Top-left / bottom-right are measured for reference only: the SI wings and ring make them unusable as a baseline.)"""
    t = CFG["tier"]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    c = int(t["corner_ratio"] * s); S = int(s); e = 3
    bl = _tan(hsv, y + S - c, y + S + e, x - e, x + c)
    tr = _tan(hsv, y - e, y + c, x + S - c, x + S + e)
    tl = _tan(hsv, y - e, y + c, x - e, x + c)
    br = _tan(hsv, y + S - c, y + S + e, x + S - c, x + S + e)
    k = (s / 160) ** 2
    return (bl / k > t["ornament_min"] and tr / k > t["ornament_min"]), dict(bl=bl, tr=tr, tl=tl, br=br)


def read_tier(path_or_img):
    """Tier = frame colour (position -> colour -> ornaments)."""
    im = cv2.imread(path_or_img) if isinstance(path_or_img, str) else path_or_img
    x, y, s = _geom(im)
    base, n, tot = step_frame_colour(im, x, y, s)
    plus, _ = step_ornaments(im, x, y, s)
    return base + ("+" if plus and base != "Ascended" else "")


def _star_mask(im, x, y, s):
    """Colour mask (gold or red) of the star band, in frame-relative coordinates."""
    b = CFG["star"]
    x0, x1 = int(x + b["band_x"][0] * s), int(x + b["band_x"][1] * s)
    y0, y1 = int(y + b["band_y"][0] * s), int(y + b["band_y"][1] * s)
    hsv = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    H, S, V = [hsv[:, :, i].astype(int) for i in range(3)]
    yel = (H >= b["gold_h"][0]) & (H <= b["gold_h"][1]) & (S > b["gold_s"]) & (V > b["v"])
    red = ((H <= b["red_h_lo"]) | (H >= b["red_h_hi"])) & (S > b["red_s"]) & (V > b["v"])
    is_red = red.sum() > yel.sum()
    return (red if is_red else yel), is_red, (x0, y0, x1, y1)


def step_has_stars(m, s):
    """Step 1: are there stars at all?  Enough area, a thin horizontal strip of star height, densely filled."""
    b = CFG["star"]
    if m.sum() < b["min_area"] * s * s:
        return False, None
    cols = np.where(m.sum(0) >= 2)[0]; rws = np.where(m.sum(1) >= 2)[0]
    if len(cols) == 0 or len(rws) == 0:
        return False, None
    w, h = cols.max() - cols.min() + 1, rws.max() - rws.min() + 1
    fill = m.sum() / (w * h)
    if fill < b["min_fill"] or not (b["height"][0] <= h / s <= b["height"][1]):
        return False, None            # scattered artwork, not a star strip
    return True, (cols.min(), cols.max() + 1, rws.min(), rws.max() + 1)


def step_count_stars(m, box, s):
    """Step 2: how many?  Strip width / one star width; checked by every slot centre being star-coloured."""
    b = CFG["star"]
    c0, c1, r0, r1 = box
    width = c1 - c0
    n = max(1, round(width / (b["star_width"] * s)))
    cy = (r0 + r1) // 2
    ok = 0
    for i in range(n):
        cx = int(c0 + (i + .5) * width / n)
        ok += int(m[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3].mean() > 0.5)
    return int(n), ok == n


def step_star_colour(im, x, y, s, m, is_red, box, n, offs):
    """Step 3: which colour?  Lab 'a' (redness) in a small window at each star centre."""
    b = CFG["star"]
    x0, y0 = offs
    c0, c1, r0, r1 = box
    width = c1 - c0
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    half = max(1, int(round(b["centre_half"] * width / n)))
    cy = int(round(y0 + (r0 + r1) / 2))
    av = []
    for i in range(n):
        cx = int(round(x0 + c0 + (i + .5) * width / n))
        av.append(float(lab[cy - half:cy + half + 1, cx - half:cx + half + 1, 1].mean()))
    a = round(float(np.median(av)), 1)
    if is_red: return "red", a
    return ("orange" if a >= b["orange_min_a"] else "yellow"), a


def step_bar(im, x, y, s):
    """Cross-check: icons with stars have a dark translucent bar at the bottom with a sharp top edge.
    Brightness just below the edge / just above it, median over the bar width, is low (<0.56) when the bar exists."""
    b = CFG["star"]["bar"]
    V = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2].astype(float)
    xa, xb = int(x + b["x"][0] * s), int(x + b["x"][1] * s)
    A = V[int(y + b["above"][0] * s):int(y + b["above"][1] * s), xa:xb].mean(0)
    B = V[int(y + b["below"][0] * s):int(y + b["below"][1] * s), xa:xb].mean(0)
    ratio = float(np.median(B / np.maximum(A, 1)))
    return ratio < b["max_ratio"], round(ratio, 2)


def read_icon(path):
    """Frame first, then stars in three steps: presence -> count -> colour."""
    im = cv2.imread(path)
    tier = read_tier(im)
    none = dict(tier=tier, stars=0, colour="none", engraving="")
    if not tier.startswith("Ascended"):
        return none
    x, y, s = _geom(im)
    m, is_red, (x0, y0, _, _) = _star_mask(im, x, y, s)
    has, box = step_has_stars(m, s)
    bar, bar_ratio = step_bar(im, x, y, s)
    if not has:
        if bar: none["warn"] = "bar present but no stars found"
        return none
    n, count_ok = step_count_stars(m, box, s)
    colour, a = step_star_colour(im, x, y, s, m, is_red, box, n, (x0, y0))
    out = dict(tier=tier, stars=n, colour=colour, engraving={"yellow": 0, "orange": 30, "red": 60}[colour], a=a)
    if not count_ok: out["warn"] = "star count not confirmed"
    elif not bar: out["warn"] = "stars found but bottom bar missing"
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, read_icon(p))
