"""Common training / test data for every judgement model.
A *profile* (profiles.json) says how the target images look: icon size in px, darkening of the art area, JPEG quality (0 = none), and the residual frame
alignment error left after tools/frame_align.py (jitter_px is in units of the profile's own pixels, jitter_scale is the relative size error).
roster()    -> list of dict(row, img, box): labelled roster icons (labels/2026-12-16.csv) with their sub-pixel frame box (frame_boxes.json).
variants()  -> yields (sample, crop164, k): every roster icon k times, cut at a randomly shifted / rescaled box and degraded to the profile (crop164 is
               the frame box at 164 px, ready for recognize.read_icon with FRAMED = True, LOWRES = (profile != 'hi')).
Models built from these variants see the same position noise and blur that the real input has, so their cut-offs (0.1 % / 0.01 % points of the correct-class
score distribution) already contain it."""
import csv, json, os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
PROFILES = json.load(open(os.path.join(HERE, "profiles.json")))
DATE = "2026-12-16"


def roster(date=DATE):
    boxes = json.load(open(os.path.join(HERE, "frame_boxes.json"))); out = []
    for r in csv.DictReader(open(os.path.join(HERE, "labels", date + ".csv"))):
        key = "%s/%s" % (r["account"], r["file"]); im = cv2.imread(os.path.join(HERE, "raw", date, key)); b = boxes[key]
        out.append(dict(row=r, img=im, box=b[:3], ncc=b[3], aligned=bool(b[4]), key=key))
    return out


def degrade(c, p):
    """164 px frame crop -> what the profile's input looks like (art darkening, resize to p.size, JPEG, back to 164 px cubic)."""
    n = c.shape[1]; m = np.zeros(c.shape[:2], np.float32); a0, a1, b0, b1 = [int(round(v * n)) for v in (.30, .90, .28, .76)]; m[b0:b1, a0:a1] = 1
    g = np.array(p["gain"], np.float32); c = c.astype(np.float32) * (1 - m[..., None] + m[..., None] * g)
    c = np.clip(c, 0, 255).astype(np.uint8)
    if p["size"] != n: c = cv2.resize(c, (p["size"], p["size"]), interpolation=cv2.INTER_AREA)
    if p["jpeg"]: c = cv2.imdecode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, int(p["jpeg"])])[1], 1)
    if p.get("restore"): c = cv2.fastNlMeansDenoisingColored(c, None, p["restore"], p["restore"], 5, 15)   # JPEG "restoration" at the icon's own size, before enlarging
    return cv2.resize(c, (164, 164), interpolation=cv2.INTER_CUBIC) if p["size"] != 164 else c


def variants(profile, k=8, seed=0, samples=None, aligned_only=True):
    p = PROFILES[profile] if isinstance(profile, str) else profile; rng = np.random.RandomState(seed)
    for smp in (samples or roster()):
        if aligned_only and not smp["aligned"]: continue
        x, y, s = smp["box"]
        for j in range(k):
            jp = p["jitter_px"] * s / p["size"]; dx, dy = rng.uniform(-jp, jp, 2); ds = rng.uniform(-1, 1) * p["jitter_scale"]
            c = R.crop_box(smp["img"], x + dx - s * ds / 2, y + dy - s * ds / 2, s * (1 + ds)); yield smp, degrade(c, p), j


def read(c164, profile, model=None):
    """Run the whole recognizer on a 164 px frame crop with the models of `model` (default: the image's own profile)."""
    R.FRAMED = True; R.LOWRES = (model or profile) != "hi"; R.PROF = model or profile
    try: return R.read_icon(c164)
    finally: R.FRAMED = R.LOWRES = False; R.PROF = None
