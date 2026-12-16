"""Sub-pixel alignment of the icon frame (roster and stat screens).
Frame box (x, y, s): pixel i covers [i, i+1), so integer values equal the slice im[y:y+s, x:x+s]; fractional values are cut with recognize.crop_box.
Template: mean roster frame (grayscale, 200 px), built by iterative alignment (each icon is moved to +-0.06 px of the mean, the mean is rebuilt, 4 rounds;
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


def template():
    return np.load(os.path.join(HERE, "frame_tpl.npz"))["T"]


def refine_rows(grays, inits, T=None, n=82, steps=(1, .5, .25, .125, .0625), size_tol=3.0):
    """grays: one grayscale image per row (the same image may be repeated); inits: [(x, y, s)] per row.
    Returns (x, s, [y per row], mean NCC). x and s are shared by all rows."""
    T = template() if T is None else T; Tn = cv2.resize(T, (n, n), interpolation=cv2.INTER_AREA); M = ringmask(n); r = len(inits)
    p = np.array([np.median([i[0] for i in inits]), np.median([i[2] for i in inits])] + [i[1] for i in inits], float); s0 = p[1]
    f = lambda q: sum(ncc(warp(grays[i], q[0], q[2 + i], q[1], n), Tn, M) for i in range(r)) / r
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
    ims = []; boxes = []
    for f in sorted(glob.glob(os.path.join(HERE, "raw/2026-12-16/*/*.png"))):
        im = cv2.imread(f); R.FRAMED = False; b = [float(v) for v in R.locate(im)]
        ims.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)); boxes.append(b)
    N = 200; M = ringmask(N); b0 = np.array(boxes); bx = b0.copy(); T = np.mean([warp(g, *b, N) for g, b in zip(ims, bx)], 0)
    for it in range(4):
        nb = []; sc = []
        for g, b, bi in zip(ims, bx, b0):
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
        T = np.mean([warp(g, *b, N) for g, b, ok in zip(ims, bx, good) if ok], 0)
        print("round", it, "mean NCC %.3f" % sc[good].mean(), "icons used", good.sum(), "of", len(good))
    np.savez_compressed(os.path.join(HERE, "frame_tpl.npz"), T=T.astype(np.float32))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]: build()
    else: print(__doc__)
