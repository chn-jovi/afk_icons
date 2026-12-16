"""si_stages.npz = the mask of the SI ring region (128 px wide, emblem disc masked out) used by recognize.si_feature / the SI diamond step's outside model.
The wing / 0-vs-10 / 30-vs-40 steps now live in si_a.npz / si_b.npz / si_c.npz (tools/build_si_bc.py). Usage: python3 tools/build_si_stages.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import recognize as R
X0, X1, Y0, Y1 = R.CFG["si_region"]; W = 128; H = int(round(W * (Y1 - Y0) / (X1 - X0)))


def disc_mask():
    yy, xx = np.mgrid[0:H, 0:W]; cx = (0.166 - X0) / (X1 - X0) * W; cy = (0.18 - Y0) / (Y1 - Y0) * H
    return (((xx - cx) / (W * .125 / (X1 - X0))) ** 2 + ((yy - cy) / (H * .125 / (Y1 - Y0))) ** 2) > 1


if __name__ == "__main__":
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "si_stages.npz"), mask=disc_mask()); print("saved si_stages.npz (mask)")
