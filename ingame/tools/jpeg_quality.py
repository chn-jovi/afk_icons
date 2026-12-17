"""Estimate the JPEG quality of a screenshot from the 8-px block-grid discontinuity of the WHOLE image at its native resolution.
blockiness(img) = max over the 8 grid phases of (mean |neighbour difference| across that phase / mean over phases), averaged over columns and rows (1.0 = no grid).
Measured on two real stat screens (2388x1668, PNG originals) re-encoded as JPEG: PNG 1.06, q95 1.06, q90 1.09, q80 1.15, q70 1.20, q60 1.25, q50 1.28, q40 1.34 (same on both screens, +-0.005).
Limits: only valid when the screen has not been resized after the JPEG step (at 0.5x the values collapse to 1.04-1.09), and not from a small icon crop (too few blocks, content edges dominate).
Usage: python3 tools/jpeg_quality.py screenshot.png"""
import sys, cv2, numpy as np
TABLE = [(1.06, 100), (1.085, 90), (1.15, 80), (1.20, 70), (1.25, 60), (1.28, 50), (1.34, 40)]


def blockiness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); dx = np.abs(np.diff(g, axis=1)).mean(0); dy = np.abs(np.diff(g, axis=0)).mean(1)
    def ph(d): n = len(d) // 8 * 8; m = d[:n].reshape(-1, 8).mean(0); return m / (m.mean() + 1e-6)
    return float((ph(dx) + ph(dy)).max() / 2)


def estimate_quality(img):
    """-> (blockiness, rough JPEG quality 40..100 by interpolation of TABLE; 100 = no visible JPEG)."""
    b = blockiness(img); xs, qs = zip(*TABLE); return b, float(np.interp(b, xs, qs))


if __name__ == "__main__":
    b, q = estimate_quality(cv2.imread(sys.argv[1])); print("blockiness %.3f -> JPEG quality about %.0f" % (b, q))
