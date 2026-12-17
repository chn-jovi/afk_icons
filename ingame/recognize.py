"""Read ascension / engraving / tier from an in-game hero icon image (any size).
Usage: python3 recognize.py icon.png [more.png ...]
Everything is measured relative to the detected frame (see config.json), so image size does not matter.
Output: tier (Elite..Mythic+, Ascended), stars (0-5), star colour (yellow/orange/red), engraving (0/30/60).
"""
import sys, json, os
import cv2, numpy as np

FI_N = 200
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


RULE = "or"         # two-cue rule (default "or" since 2026-12-17): "and" = warn only when BOTH cues are doubtful (a clear second cue rescues a band score); "or" = warn when EITHER cue is doubtful (no rescue)
PROF = None         # model profile override (tools: image of one profile read with the models of another); None = _prof()


def _prof(): return PROF or ("lo" if LOWRES else "hi")


FRAMED = False   # True: the image is exactly the frame box (e.g. cut from a stat screen), skip frame detection


def _geom(im):
    if FRAMED: return 0, 0, im.shape[1]
    x, y, s = locate(im)
    return x, y, s            # frame outline box; all ratios below are fractions of s


def _tan(hsv, y0, y1, x0, x1):
    c = hsv[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
    return int(((c[:, 0] >= 10) & (c[:, 0] <= 28) & (c[:, 1] >= 40) & (c[:, 1] <= 170) & (c[:, 2] >= 140)).sum())


def frame_ab(im, x, y, s):
    """Mean Lab (a, b) over strips on all four edges of the frame (large area, stable)."""
    t = CFG["tier"]; lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float); w0, w1 = t["edge_w"]; m0, m1 = t["edge_span"]
    strips = ((w0, w1, m0, m1), (1 - w1, 1 - w0, m0, m1), (m0, m1, w0, w1), (m0, m1, 1 - w1, 1 - w0)); v = []
    for xa, xb, ya, yb in strips: v.append(lab[int(y + ya * s):int(y + yb * s), int(x + xa * s):int(x + xb * s)].reshape(-1, 3)[:, 1:].mean(0))
    return np.mean(v, 0)


_TIER = None


def step_frame_colour(im, x, y, s):
    """Frame colour class = nearest centre (tier_models.npz, tools/build_tier.py; profile hi / lo) to the mean edge (a, b). log(distance) to the own centre is ~normal:
    distance <= pass (0.1% upper point) -> sure, otherwise uncertain (the nearest class is still returned). Returns (class, uncertain)."""
    global _TIER
    if _TIER is None: _TIER = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tier_models.npz"), allow_pickle=True)
    d = _TIER; p = _prof(); ab = frame_ab(im, x, y, s); dist = np.hypot(*(d[p + "_centres"] - ab).T); i = int(np.argmin(dist))
    return str(d["classes"][i]), bool(dist[i] > float(d[p + "_pass"]))


PLUS_TAN = np.array([170., 131., 155.], np.float32)   # Lab of the tan corner ornament
PLUS_SG = np.array([25., 12., 12.], np.float32)


def plus_score(c):
    """Frame box -> 200x200 Lab; per corner (top-right, bottom-left, 0.17 of the frame) mean Gaussian closeness to the ornament tan; min of the two."""
    L = cv2.cvtColor(cv2.resize(c, (200, 200), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2Lab).astype(np.float32); k = int(.17 * 200)
    return float(min(np.exp(-0.5 * (((a - PLUS_TAN) / PLUS_SG) ** 2).sum(2)).mean() for a in (L[:k, 200 - k:], L[200 - k:, :k])))


_PLUS = None


def step_ornaments(im, x, y, s):
    """'+' tiers have ornaments in the top-right and bottom-left corners. Score = plus_score (see tools/build_plus.py, plus.npz): >= pass (0.1% lower point of
    the '+' distribution, logit-normal) -> '+', < cut (0.01% point) -> no '+', in between -> nearer side with uncertain=True.
    Returns (is_plus, dict(score, uncertain))."""
    global _PLUS
    if _PLUS is None: _PLUS = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plus.npz"))
    p = _prof() + "_"; sc = plus_score(im[max(y, 0):y + int(round(s)), max(x, 0):x + int(round(s))])
    if sc >= _PLUS[p + "pass"]: return True, dict(score=round(sc, 3), uncertain=False)
    if sc < _PLUS[p + "cut"]: return False, dict(score=round(sc, 3), uncertain=False)
    return sc >= 0.5 * (_PLUS[p + "pass"] + _PLUS[p + "cut"]), dict(score=round(sc, 3), uncertain=True)


def read_tier_ex(path_or_img):
    """Tier = frame colour + '+' ornaments. Returns (tier, uncertain)."""
    im = cv2.imread(path_or_img) if isinstance(path_or_img, str) else path_or_img
    x, y, s = _geom(im)
    base, unc = step_frame_colour(im, x, y, s)
    if base == "Ascended": return base, unc
    plus, info = step_ornaments(im, x, y, s)
    return base + ("+" if plus else ""), info["uncertain"] or unc


def read_tier(path_or_img):
    """Tier = frame colour (position -> colour -> ornaments)."""
    return read_tier_ex(path_or_img)[0]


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
    """Step 2: how many?  Strip width / one star width, rounded; confirmed when the width is within the 0.1% point (config star.checks) of that integer."""
    b = CFG["star"]
    c0, c1, r0, r1 = box
    width = c1 - c0
    w = width / (b["star_width"] * s)
    n = max(1, round(w))
    return int(n), abs(w - n) <= b["checks"][_prof()]["count_pass"]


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
    return ratio <= CFG["star"].get("checks", {}).get(_prof(), {}).get("bar_pass", b["max_ratio"]), round(ratio, 3)


# ---------------- stars: colour-specific star templates ----------------
def _stpl_cxs(n):
    t = CFG["star_tpl"]; return [t["cx"][str(n)] + (i - (n - 1) / 2) * t["pitch"] for i in range(n)]


def star_patch(L, cx, dx=0, dy=0):
    t = CFG["star_tpl"]; h = t["half"]; x = int(round(cx)) + dx; y = t["cy"] + dy; return L[y - h:y + h, x - h:x + h]


def star_lab(im, x, y, s):
    """Frame box -> 164x164 Lab (float32)."""
    return cv2.cvtColor(cv2.resize(im[max(y, 0):y + int(round(s)), max(x, 0):x + int(round(s))], (164, 164), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2Lab).astype(np.float32)


def _clos(P, t):
    return np.exp(-0.5 * (((P - t[0]) / t[1]) ** 2).sum(2))


def star_hypotheses(L, T):
    """Score of every (colour, count) hypothesis. T = {colour: (mean, sd)} per-pixel Lab star templates (26x26).
    score = S_in * S_out; S_in = mean closeness of the star slots to the colour template, S_out = how little the two neighbouring slots
    (one pitch beyond the strip, if inside the image) look like any star. closeness = exp(-0.5*sum(((Lab-mean)/sd)^2)).
    The frame position is uncertain by a pixel or two (stat screens): every hypothesis takes its best score over offsets of +-shift px (config star_tpl.shift)."""
    t = CFG["star_tpl"]; cols = t["colours"]; lo, hi = t["band_x"]; h = t["half"]; sh = t["shift"]; cache = {}
    def clos(k, cx, dx, dy):
        key = (k, int(round(cx)), dx, dy)
        if key not in cache: cache[key] = float(_clos(star_patch(L, cx, dx, dy), T[k]).mean())
        return cache[key]
    out = {}
    for n in range(1, 6):
        xs = _stpl_cxs(n); fl = [f for f in (xs[0] - t["pitch"], xs[-1] + t["pitch"]) if h + sh <= f <= 164 - h - sh]
        for k in cols:
            best = 0.0
            for dy in range(-sh, sh + 1):
                for dx in range(-sh, sh + 1):
                    sout = float(np.mean([1 - max(clos(kk, f, dx, dy) for kk in cols) for f in fl])) if fl else 1.0
                    best = max(best, float(np.mean([clos(k, cx, dx, dy) for cx in xs])) * sout)
            out[(k, n)] = best
    return out


_STPL = None


def step_stars(im, x, y, s):
    """Stars (Ascended frames): best (colour, count) hypothesis; star score = its score; margin = logit(best) - logit(second best).
    Lines per profile (star_tpl.npz, tools/build_star_tpl.py): score >= pass (0.1% point of the correct-score distribution, logit-normal) -> stars,
    < cut (0.01% point) -> none, between -> uncertain; margin < margin_pass (0.1% lower point) -> colour/count uncertain.
    Returns dict(n, colour, score, margin, status 'stars'/'none'/'uncertain', margin_ok)."""
    global _STPL
    if _STPL is None: _STPL = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "star_tpl.npz"))
    d = _STPL; p = _prof() + "_"; cols = CFG["star_tpl"]["colours"]
    T = {k: (d[p + "mu_" + k], d[p + "sd_" + k]) for k in cols}; sc = star_hypotheses(star_lab(im, x, y, s), T); o = sorted(sc, key=sc.get, reverse=True)
    lg = lambda v: float(np.log(v / (1 - v + 1e-9) + 1e-12)); (k, n), b, b2 = o[0], sc[o[0]], sc[o[1]]
    margin = lg(b) - lg(b2); status = "stars" if b >= d[p + "pass"] else "none" if b < d[p + "cut"] else "uncertain"
    return dict(n=n, colour=k, score=round(b, 3), margin=round(margin, 2), status=status, margin_ok=bool(margin >= d[p + "margin_pass"]))


_SI = None


def si_feature(im, x, y, s, mask):
    """Gray ring region (config si_region, frame-relative) resized to the mask shape, standardised over the mask."""
    Ht, Wd = mask.shape
    rx0, rx1, ry0, ry1 = CFG["si_region"]
    x0, y0, x1, y1 = int(x + rx0 * s), int(y + ry0 * s), int(x + rx1 * s), int(y + ry1 * s)
    p = max(0, -x0, -y0) + 2
    big = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_REPLICATE)
    g = cv2.cvtColor(cv2.resize(big[y0 + p:y1 + p, x0 + p:x1 + p], (Wd, Ht), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    return ((g - g[mask].mean()) / (g[mask].std() + 1e-6)).ravel()


def _nearest(v, classes, idx, cent):
    d = np.array([np.linalg.norm(v[idx] - c) / np.sqrt(len(idx)) for c in cent])
    o = np.argsort(d)
    return int(classes[o[0]]), float(d[o[1]] - d[o[0]])


def diamond_feature(im, mask):
    """Frame box resized to 400x400 grayscale, values at the diamond mask pixels (float32)."""
    x, y, s = [int(round(v)) for v in _geom(im)]
    c = cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (400, 400), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)[mask]


_DI = None


def step_diamond(im, x, y, s, v):
    """SI10 vs SI20 (only after step B said 10 or 20). Score = logit of the weighted per-pixel closeness of the grayscale
    ornament diamond to the SI20 model (si_diamond.npz); the SI20 scores are ~normal. score >= pass (0.1% point) -> 20,
    score < cut (0.01% point) -> 10, in between (warning band) -> decided by the ring-region score outside the diamond
    (nearest of the SI10 / SI20 centres on 400 pixels). Returns (level, margin, "D"); margin is 0 inside the warning band,
    else the distance to the nearest line."""
    global _DI
    if _DI is None:
        _DI = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "si_diamond.npz"))
    d = _DI; p = _prof()
    g = diamond_feature(im, d["mask"]); w = d[p + "_w"]
    r = float((w * np.exp(-0.5 * ((g - d[p + "_mu"]) / d[p + "_sd"]) ** 2)).sum() / w.sum())
    r = min(max(r, 1e-4), 1 - 1e-4); sc = float(np.log(r / (1 - r))); pas, cut = float(d[p + "_pass"]), float(d[p + "_cut"])
    if sc >= pas: return 20, round(sc - pas, 3), "D"
    if sc < cut: return 10, round(cut - sc, 3), "D"
    idx = d[p + "_out_idx"]; k = np.sqrt(len(idx))
    out = (np.linalg.norm(v[idx] - d[p + "_out_c10"]) - np.linalg.norm(v[idx] - d[p + "_out_c20"])) / k
    return (20 if out > 0 else 10), 0.0, "D"


STAT_GAIN = np.array([.62, .65, .70], np.float32)   # stat-screen darkening of the art area (B, G, R)
LOWRES = False      # set by read_framed for stat-screen icons (selects the 'lo' profile of si_c.npz)


def degrade_stat(c):
    """Roster frame box -> what a stat-screen icon looks like: art area darkened, 82 px, enlarged to 164 px (cubic)."""
    s = c.shape[1]; m = np.zeros(c.shape[:2], np.float32); a0, a1, b0, b1 = [int(round(v * s)) for v in (.30, .90, .28, .76)]; m[b0:b1, a0:a1] = 1
    c = c.astype(np.float32) * (1 - m[..., None] + m[..., None] * STAT_GAIN)
    c = cv2.resize(np.clip(c, 0, 255).astype(np.uint8), (82, 82), interpolation=cv2.INTER_AREA)
    return cv2.resize(c, (164, 164), interpolation=cv2.INTER_CUBIC)


def si_c_region(c):
    """Frame box -> 200x200 Lab -> ring region above the gems (rows 0:72, cols 0:100), float32 (72, 100, 3)."""
    return cv2.cvtColor(cv2.resize(c, (200, 200), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2Lab).astype(np.float32)[:72, :100]


def ring_score(im, x, y, s, d, p):
    """Diagonal-LDA distance of the ring region from the model with prefix p (mu, sd, w in si_b.npz / si_c.npz)."""
    L = si_c_region(im[max(y, 0):y + int(round(s)), max(x, 0):x + int(round(s))])
    return float((d[p + "w"] * (L - d[p + "mu"])).sum() / np.sqrt((d[p + "w"] ** 2 * d[p + "sd"] ** 2).sum()))


def ring_feat(c, kind):
    """Ring region as one channel (72, 100, 1): kind 'L' = lightness (grayscale level), 'G' = gradient magnitude of the lightness (grayscale edges). Frame box -> 200x200 Lab first."""
    a = cv2.cvtColor(cv2.resize(c, (200, 200), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2Lab).astype(np.float32)[..., 0]
    if kind == "G": a = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3))
    return a[:72, :100, None]


def ring_score_k(im, x, y, s, d, p, kind):
    L = ring_feat(im[max(y, 0):y + int(round(s)), max(x, 0):x + int(round(s))], kind)
    return float((d[p + "w"] * (L - d[p + "mu"])).sum() / np.sqrt((d[p + "w"] ** 2 * d[p + "sd"] ** 2).sum()))


def step_b(im, x, y, s):
    """0 vs 10-or-20 on two grayscale cues of the ring region (si_b_l.npz: lightness, si_b_g.npz: lightness gradient; colour a / b carry no information for this step: measured).
    Per cue (diagonal-LDA distance from the SI0 model, larger = more 10/20): <= pass (0.1% point of the SI0 distribution) -> 0, > cut (0.01% point) -> 10/20, between = band.
    Two-cue rule: decided when no cue says the opposite and at least one is decisive (the other may be in its band); conflict or both in the band -> nearer side by the mean
    position in the band, margin 0 (uncertain). Returns (class 0 or 10, margin 1.0 decided / 0 uncertain)."""
    global _SIBL, _SIBG
    base = os.path.dirname(os.path.abspath(__file__))
    if _SIBL is None: _SIBL = np.load(os.path.join(base, "si_b_l.npz")); _SIBG = np.load(os.path.join(base, "si_b_g.npz"))
    p = _prof() + "_"; lv = []; pos = []
    for d, kind in ((_SIBL, "L"), (_SIBG, "G")):
        t = ring_score_k(im, x, y, s, d, p, kind); pa, cu = float(d[p + "pass"]), float(d[p + "cut"]); lv.append(0 if t <= pa else 2 if t > cu else 1); pos.append((t - pa) / (cu - pa))
    if RULE == "or":
        if lv == [2, 2]: return 10, 1.0
        if lv == [0, 0]: return 0, 1.0
    else:
        if 2 in lv and 0 not in lv: return 10, 1.0
        if 0 in lv and 2 not in lv: return 0, 1.0
    return (10 if float(np.mean(pos)) >= 0.5 else 0), 0.0


_SIBL = None
_SIBG = None
_SIB = None
_SIA = None


def step_a(im, x, y, s):
    """Wings or not (SI >= 30 or <= 20), same kind of score as steps B / C (si_a.npz): score <= pass (0.1% upper point of the SI 0/10/20 distribution) -> no wings;
    > cut (0.01% point) -> wings; in between -> nearer side, margin 0 (uncertain). Returns (wings, margin 1.0 decided / 0 uncertain)."""
    global _SIA
    if _SIA is None: _SIA = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "si_a.npz"))
    d = _SIA; p = _prof() + "_"; t = ring_score(im, x, y, s, d, p)
    if t <= d[p + "pass"]: return False, 1.0
    if t > d[p + "cut"]: return True, 1.0
    return t >= 0.5 * (d[p + "pass"] + d[p + "cut"]), 0.0


def step_c(im, x, y, s):
    """30 vs 40 on the ring colour/ornament pixels: score = naive-Bayes (diagonal LDA) distance from the SI30 model, larger = more SI40.
    score <= pass (0.1% upper point of the SI30 distribution) -> 30; > cut (0.01% point) -> 40; in between -> nearer side, margin 0 (uncertain).
    Returns (level, margin, 'C'); margin 1.0 = decided, 0 = in the warning band."""
    global _SIC
    if _SIC is None: _SIC = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "si_c.npz"))
    d = _SIC; p = _prof() + "_"
    t = ring_score(im, x, y, s, d, p)
    if t <= d[p + "pass"]: return 30, 1.0, "C"
    if t > d[p + "cut"]: return 40, 1.0, "C"
    return (30 if t < 0.5 * (d[p + "pass"] + d[p + "cut"]) else 40), 0.0, "C"


_SIC = None


def step_si(im, x, y, s):
    """SI level (0/10/20/30/40) in four small steps, each using only a few pixels of the ring region
    (top-left, frame-relative; the emblem disc is masked out):
      A) wings or not (<=20 / >=30)   B) among <=20: 0 / (10 or 20)   C) among >=30: 30 / 40   D) 10 / 20 (diamond, step_diamond).
    Pixels are the ones that separate that step's classes best; nearest class centre.
    Returns (level, margin, step). Small margin => uncertain."""
    global _SI
    if _SI is None:
        _SI = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "si_stages.npz"))
    d = _SI
    v = si_feature(im, x, y, s, d["mask"])
    wing, ma = step_a(im, x, y, s)
    if not wing:
        lvl, mb = step_b(im, x, y, s)
        if lvl == 10:   # class 10 of step B stands for "10 or 20"
            l2, md, st = step_diamond(im, x, y, s, v)
            return (l2, 0.0, "B") if mb == 0.0 else (l2, md if ma else 0.0, st)
        return 0, (mb if ma else 0.0), "B"
    lv, mc, st = step_c(im, x, y, s)
    return lv, (mc if ma else 0.0), st


def fi_maps(im):
    """Frame box resized to FI_N x FI_N -> (red map, gold map) as float32 0/1 (HSV thresholds in config fi)."""
    x, y, s = [int(round(v)) for v in _geom(im)]
    c = cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (FI_N, FI_N), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); h = hsv[..., 0].astype(int); S = hsv[..., 1]; V = hsv[..., 2]
    f = CFG["fi"]
    red = ((h <= f["red_h_max"]) | (h >= f["red_h_min"])) & (S > f["red_s"]) & (V > f["red_v"])
    gold = (h >= f["gold_h"][0]) & (h <= f["gold_h"][1]) & (S > f["gold_s"][0]) & (S < f["gold_s"][1]) & (V > f["gold_v"])
    return red.astype(np.float32), gold.astype(np.float32)


def fi_lab(im):
    """Frame box -> 200x200 Lab (float32)."""
    x, y, s = [int(round(v)) for v in _geom(im)]
    return cv2.cvtColor(cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (200, 200), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2Lab).astype(np.float32)


def fi_gray(im):
    """Frame box -> 200x200 grayscale (float32)."""
    x, y, s = [int(round(v)) for v in _geom(im)]
    return cv2.cvtColor(cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (200, 200), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


def _wcorr(v, t, w):
    a = v - (w * v).sum() / w.sum(); b = t - (w * t).sum() / w.sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum() + 1e-9))


_FI = None


def step_fi(im):
    """Gem count (models of tools/build_fi.py, profile hi / lo in fi_models.npz). Main score per spot (centre / left / right): the red colour score. Per gem-shape pixel
    exp(-0.5*sum(((Lab-mean)/sigma)^2)) against the gem-present colour model (sigma floored), averaged with edge-distance^2 weights. logit(score) of gem-present spots
    is ~normal: red >= pass (0.1% point) -> gem, red < cut (0.01% point) -> no gem. Only a spot with cut <= red < pass gets the grayscale check (weighted correlation with the
    gem pattern; Fisher z ~ normal): gray < gray_cut (0.01% point) -> no gem, gray_cut <= gray < gray_pass (0.1% point) -> gem with a warning, gray >= gray_pass -> gem.
    left+right -> 9, centre only -> 3, none -> 0. Returns (fi, scores, uncertain)."""
    global _FI
    if _FI is None: _FI = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fi_models.npz"))
    d = _FI; p = _prof(); f = CFG["fi"]; L = fi_lab(im); sc = {}; has = {}; unc = False; gray = None
    cut, pas, gcut, gpas = [float(d["%s_%s" % (p, k)]) for k in ("cut", "pass_", "gray_cut", "gray_pass")]; cut01 = cut; cut = float(d[p + "_cut2"])   # red below the 0.001% point of gem-present spots: no gem; between it and pass the grayscale cue decides
    for k in "CLR":
        V = L[d["T_" + k]]; sd = np.maximum(d["%s_sd_%s" % (p, k)], f["sd_floor"])
        r = float((d["W_" + k] * np.exp(-0.5 * (((V - d["%s_mu_%s" % (p, k)]) / sd) ** 2).sum(1))).sum() / d["W_" + k].sum())
        sc[k] = (round(r, 2),); has[k] = r >= pas
        if cut <= r < pas:
            if RULE == "or": unc = True   # red in its band: no rescue by the grayscale cue, warn
            if gray is None: gray = fi_gray(im)
            v = gray[d["reg_" + k]]; v = (v - v.mean()) / (v.std() + 1e-6); y = _wcorr(v, d["%s_tmpl_%s" % (p, k)], d["%s_w_%s" % (p, k)])
            sc[k] = (round(r, 2), round(y, 2)); has[k] = y >= gcut
            if (has[k] and y < gpas) or (not has[k] and r >= cut01): unc = True   # the cues disagree (red looks like a gem, gray does not) -> warning
    fi = 9 if (has["L"] and has["R"]) else 3 if has["C"] else 0
    return fi, sc, unc


# ---------------- hero name ----------------
NAME_N = 82   # frame box -> 82 px (stat-screen icon size); the rectangle is cut from this


def _name_crop(a):
    n = NAME_N; x0, y0, x1, y1 = [int(round(v * n)) for v in CFG["name"]["rect"]]
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)[y0:y1, x0:x1]


def name_feats(a):
    """a: 200x200 BGR frame image (uint8). Returns {'gray': vec, 'lab16': vec}; each channel standardised, scaled so that the
    dot product of two vectors = mean channel Pearson correlation."""
    c = _name_crop(a); l = cv2.cvtColor(c, cv2.COLOR_BGR2Lab).astype(np.float32); out = {}
    for m, g in (("gray", cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32).reshape(-1, 1)),
                 ("lab16", cv2.resize(l, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1, 3))):
        g = (g - g.mean(0)) / (g.std(0) + 1e-6); out[m] = (g / np.sqrt(len(g)) / np.sqrt(g.shape[1])).ravel()
    return out


def step_name(im):
    """Hero name from the rectangle inside the frame (avoids Lv band, star band, emblem, gem, SP mark).
    Two scores per candidate: grayscale correlation and Lab 16x16 correlation, both compared in Fisher z (atanh).
    Candidate = highest mean of the two standardised z. Per axis: z >= pass (0.1% point of the correct-score distribution) pass,
    z < cut (0.01% point) fail, between = warn. Combined: any fail -> fail ('not in DB'), both pass -> pass, otherwise warn.
    Returns (name, status, info)."""
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "name_model.npz"), allow_pickle=False)
    x, y, s = [int(round(v)) for v in _geom(im)]; p = _prof() + "_"
    a = cv2.resize(im[max(y, 0):y + s, max(x, 0):x + s], (200, 200), interpolation=cv2.INTER_AREA)
    F = name_feats(a); Z = {}
    for m in ("gray", "lab16"):
        Z[m] = np.arctanh(np.clip(d["T_" + m] @ F[m], -.999, .999))
    st = sum((Z[m] - d[p + "mu_" + m]) / d[p + "sd_" + m] for m in Z) / 2
    o = np.argsort(-st); b, b2 = int(o[0]), int(o[1]); names = d["names"]
    lv = []
    for m in ("gray", "lab16"):
        z = Z[m][b]; lv.append("pass" if z >= d[p + "zp_" + m] else "fail" if z < d[p + "zc_" + m] else "warn")
    margin = float(st[b] - st[b2])
    if RULE == "and" and "fail" not in lv and margin >= d[p + "margin_pass"]: lv = ["pass" if v == "warn" else v for v in lv]   # a spot in the warning band is accepted when the hero clearly beats every other candidate
    status = "fail" if "fail" in lv else "pass" if lv == ["pass", "pass"] else "warn"
    info = dict(margin=round(margin, 2), gray=round(float(np.tanh(Z["gray"][b])), 3), lab16=round(float(np.tanh(Z["lab16"][b])), 3), levels=lv,
                second=str(names[b2]), second_gray=round(float(np.tanh(Z["gray"][b2])), 3), second_lab16=round(float(np.tanh(Z["lab16"][b2])), 3))
    return str(names[b]), status, info


def _read_core(path):
    """Frame first, then tier / SI / FI, then stars (step_stars: colour-specific star templates; presence, count and colour in one score, cross-checked by the bottom bar)."""
    im = cv2.imread(path) if isinstance(path, str) else path
    tier, plus_unc = read_tier_ex(im)
    x, y, s = _geom(im)
    si, si_margin, si_step = step_si(im, x, y, s)
    si_warn = "SI uncertain" if si_margin < CFG["si_warn_margin"][si_step] else None
    none = dict(tier=tier, stars=0, colour="none", engraving="", si=si, si_margin=si_margin, fi="-")
    if plus_unc: none["warn"] = "tier uncertain"
    if si_warn: none["warn"] = (none.get("warn", "") + " " + si_warn).strip()
    if not tier.startswith("Ascended"):
        return none
    fi, fi_scores, fi_unc = step_fi(im)
    none["fi"] = fi; none["fi_scores"] = fi_scores
    if fi_unc: none["warn"] = (none.get("warn", "") + " FI uncertain").strip()
    st = step_stars(im, x, y, s); bar, bar_ratio = step_bar(im, x, y, s); ck = CFG["star"]["checks"][_prof()]
    def warn(d, msg): d["warn"] = (d.get("warn", "") + " " + msg).strip()
    if st["status"] == "none":
        if bar_ratio < ck["nobar_pass"]: warn(none, "bar present but no stars found")
        none["star_score"] = st["score"]
        return none
    out = dict(tier=tier, stars=st["n"], colour=st["colour"], engraving={"yellow": 0, "orange": 30, "red": 60}[st["colour"]], star_score=st["score"], star_margin=st["margin"],
               si=si, si_margin=si_margin, fi=fi, fi_scores=fi_scores)
    if "warn" in none: out["warn"] = none["warn"]
    # two cues (star score, bottom bar): a star score in the warning band is accepted when the bar is there; a clear star score is not doubted for a bar between its 0.1 % and 0.01 % lines
    if st["status"] == "uncertain" and (RULE == "or" or not bar): warn(out, "star score uncertain")
    if not st["margin_ok"]: warn(out, "star colour/count uncertain")
    if (st["status"] == "stars" and bar_ratio > ck["bar_cut"]) or (st["status"] == "uncertain" and not bar): warn(out, "stars found but bottom bar missing")
    return out


def read_icon(path):
    """Tier / stars / engraving / SI / FI (see _read_core) plus hero name (step_name)."""
    out = _read_core(path); im = cv2.imread(path) if isinstance(path, str) else path
    name, st, info = step_name(im)
    out["name"] = name if st != "fail" else "not in DB"; out["name_status"] = st; out["name_info"] = info
    if st == "fail": out["name_guess"] = name
    if st == "warn": out["warn"] = (out.get("warn", "") + " name uncertain").strip()
    return out


def crop_box(im, x, y, s, n=164):
    """Sub-pixel crop of the frame box (x, y, s; pixel i covers [i, i+1), so integer values equal im[y:y+s, x:x+s]) -> n x n, cubic."""
    k = s / n; M = np.float32([[k, 0, x + .5 * k - .5], [0, k, y + .5 * k - .5]])
    return cv2.warpAffine(im, M, (n, n), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def read_stat(im, x, y, s):
    """Stat-screen icon with its (sub-pixel) frame box (tools/frame_align.py) -> same reading as read_framed, without a second resampling."""
    return read_framed(crop_box(im, x, y, s), low=True)


def read_framed(frame_img, low=None):
    """Icon cut exactly at the frame box (e.g. from a stat screen, ~82 px). Enlarged to the roster size (164 px, cubic) when smaller,
    then the same reading as read_icon; small icons use the 'lo' profile of the SI step C."""
    global FRAMED, LOWRES
    if low is None: low = frame_img.shape[1] < 120
    if frame_img.shape[1] != 164: frame_img = cv2.resize(frame_img, (164, 164), interpolation=cv2.INTER_CUBIC)
    FRAMED, LOWRES = True, low
    try: return read_icon(frame_img)
    finally: FRAMED = LOWRES = False


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, read_icon(p))
