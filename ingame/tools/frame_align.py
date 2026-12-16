"""Sub-pixel alignment of the icon frame (roster and stat screens).
Frame box (x, y, s): pixel i covers [i, i+1), so integer values equal the slice im[y:y+s, x:x+s]; fractional values are cut with recognize.crop_box.
Templates: one per frame class (Ascended / Mythic / Elite / Legendary; the frames look different), each the mean roster frame (grayscale, 200 px) of its class, built by iterative alignment (each icon is moved to +-0.06 px of the mean, the mean is rebuilt, 4 rounds;
icons whose box moves by more than 2.5 px / 1.5 px size, or whose final NCC < 0.5, are left out). Score: masked NCC over the outer ring (10 % of the frame
on every side; the art and the gems differ between heroes). Stat screen: all rows of the icon column share x and size, only y is free per row
(coordinate search, steps 1 .. 1/16 px, size kept within +-3 px of the start), which is much more robust than fitting every icon alone.
Usage: python3 tools/frame_align.py build      (writes frame_tpl.npz)"""
import glob, os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import recognize as R
RING = .10


def ringmask(n, w=RING):
    m = np.ones((n, n), np.float32); a = int(round(w * n)); m[a:n - a, a:n - a] = 0; return m


def warp(g, x, y, s, n):
    k = s / n; M = np.float32([[k, 0, x + .5 * k - .5], [0, k, y + .5 * k - .5]])
    return cv2.warpAffine(g, M, (n, n), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def ncc(a, b, m):
    w = m / m.sum(); ma = (a * w).sum(); mb = (b * w).sum()
    return float(((a - ma) * (b - mb) * w).sum() / np.sqrt(((a - ma) ** 2 * w).sum() * ((b - mb) ** 2 * w).sum() + 1e-9))


CLASSES = ["Ascended", "Mythic", "Elite", "Legendary"]


def templates():
    d = np.load(os.path.join(HERE, "frame_tpl.npz")); return [d["T_" + c] for c in CLASSES]


def refine_rows(grays, inits, n=82, steps=(1, .5, .25, .125, .0625), size_tol=3.0):
    """grays: one grayscale image per row (the same image may be repeated); inits: [(x, y, s)] per row.
    Every row uses the template of the frame class that fits it best at the start (small local search). Returns (x, s, [y per row], mean NCC); x and s are shared by all rows."""
    Ts = [cv2.resize(T, (n, n), interpolation=cv2.INTER_AREA) for T in templates()]; M = ringmask(n); r = len(inits)
    pick = []
    for i in range(r):
        x0, y0, s0 = inits[i]; sc = [max(ncc(warp(grays[i], x0 + dx, y0 + dy, s0, n), T, M) for dx in (-1, 0, 1) for dy in (-1, 0, 1)) for T in Ts]; pick.append(Ts[int(np.argmax(sc))])
    p = np.array([np.median([i[0] for i in inits]), np.median([i[2] for i in inits])] + [i[1] for i in inits], float); s0 = p[1]
    f = lambda q: sum(ncc(warp(grays[i], q[0], q[2 + i], q[1], n), pick[i], M) for i in range(r)) / r
    best = f(p)
    for st in steps:
        imp = True
        while imp:
            imp = False
            for j in range(len(p)):
                for sg in (1, -1):
                    q = p.copy(); q[j] += sg * st
                    if j == 1 and abs(q[1] - s0) > size_tol: continue
                    v = f(q)
                    if v > best + 1e-6: best, p, imp = v, q, True
    return p[0], p[1], list(p[2:]), best


def build():
    import csv, json
    cls = {"%s/%s" % (r["account"], r["file"]): r["ascension"].split(" ")[0].rstrip("+") for r in csv.DictReader(open(os.path.join(HERE, "labels/2026-12-16.csv")))}
    ims = []; boxes = []; names = []
    for f in sorted(glob.glob(os.path.join(HERE, "raw/2026-12-16/*/*.png"))):
        names.append(os.path.relpath(f, os.path.join(HERE, "raw/2026-12-16"))); im = cv2.imread(f); R.FRAMED = False; b = [float(v) for v in R.locate(im)]
        ims.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)); boxes.append(b)
    N = 200; M = ringmask(N); out = {}; res = {}
    for c in CLASSES:
        ix = [i for i, n in enumerate(names) if cls[n] == c]; b0 = np.array([boxes[i] for i in ix]); bx = b0.copy(); g_ = [ims[i] for i in ix]
        T = np.mean([warp(g, *b, N) for g, b in zip(g_, bx)], 0)
        for it in range(4):
            nb = []; sc = []
            for g, b, bi in zip(g_, bx, b0):
                p = np.array(b, float); f = lambda q: ncc(warp(g, *q, N), T, M); best = f(p)
                for st in (1., .5, .25, .125):
                    imp = True
                    while imp:
                        imp = False
                        for d in ([st, 0, 0], [-st, 0, 0], [0, st, 0], [0, -st, 0], [0, 0, st], [0, 0, -st]):
                            q = p + np.array(d)
                            if abs(q[0] - bi[0]) > 2.5 or abs(q[1] - bi[1]) > 2.5 or abs(q[2] - bi[2]) > 1.5: continue
                            v = f(q)
                            if v > best + 1e-6: best, p, imp = v, q, True
                nb.append(p); sc.append(best)
            bx = np.array(nb); sc = np.array(sc); good = sc > 0.5
            T = np.mean([warp(g, *b, N) for g, b, ok in zip(g_, bx, good) if ok], 0)
        print(c, "icons", len(ix), "aligned (NCC > .5)", int(good.sum()), "mean NCC %.3f" % sc[good].mean())
        out["T_" + c] = T.astype(np.float32)
        for i, n, b, b0_, c_, ok in zip(ix, [names[i] for i in ix], bx, b0, sc, good): res[n] = [round(float(v), 3) for v in (b if ok else b0_)] + [round(float(c_), 3), bool(ok)]
    np.savez_compressed(os.path.join(HERE, "frame_tpl.npz"), **out)
    json.dump(res, open(os.path.join(HERE, "frame_boxes.json"), "w"))   # aligned box per roster icon (the locate() box where the alignment failed)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]: build()
    else: print(__doc__)
