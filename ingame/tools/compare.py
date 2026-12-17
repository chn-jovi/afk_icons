"""Compare profiles on fresh variants (read-only: no model is built or changed).
Usage: python3 tools/compare.py [profile ...] [--cross] [--rule and|or (default: recognize.RULE)] [--k 4] [--seed 900] [--plot]      (default profiles: all of profiles.json)
Default: every profile's images read with its own models. --cross: every profile's images read with the models of EVERY profile (matrix model x image;
the images are those of the named profiles, the models are all profiles of profiles.json). --k = variants per icon (2 is enough for a quick cross check).
Writes ingame/compare_scores.csv (one row per variant, image profile and model profile, with every score; see tools/scores_table.py), --plot also
ingame/compare_scores.png (standard figure, own-model rows only). Prints per step the share ok / ok+warn / wrong+warn / WRONG silent / not in DB and the stored pass / cut lines."""
import sys, os, collections, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import dataset as D, scores_table
a = sys.argv[1:]; k = int(a[a.index("--k") + 1]) if "--k" in a else 4; seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 900; cross = "--cross" in a; rule = a[a.index("--rule") + 1] if "--rule" in a else D.R.RULE
profs = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--k", "--seed", "--rule"))] or list(D.PROFILES); models = list(D.PROFILES) if cross else None
STEPS = ("name", "tier", "stars", "si", "fi"); KEYS = ["ok", "ok+warn", "wrong+warn", "WRONG silent", "fail(not in DB)"]


def job(p):
    D.R.RULE = rule
    return scores_table.table([p], k, seed, models)


if __name__ == "__main__":
    with Pool(min(2, len(profs))) as pool: rows = [r for part in pool.map(job, profs) for r in part]
    scores_table.save(rows, os.path.join(HERE, "..", "compare_scores.csv"))
    if "--plot" in a:
        import plot_scores; print("plot:", plot_scores.plot([r for r in rows if r["model"] == r["profile"]], profs, os.path.join(HERE, "..", "compare_scores.png")))
    cnt = collections.defaultdict(collections.Counter)
    for r in rows:
        for s in STEPS:
            if "ok_" + s in r: cnt[(r["model"], r["profile"], s)][r["ok_" + s]] += 1
    pairs = sorted({(r["model"], r["profile"]) for r in rows}); print("%-6s %-7s %-7s " % ("step", "model", "image") + " ".join("%14s" % x for x in KEYS))
    for s in STEPS:
        for m, p in pairs:
            c = cnt[(m, p, s)]; n = sum(c.values()) or 1; print("%-6s %-7s %-7s " % (s, m, p) + " ".join("%13.1f%%" % (100 * c.get(x, 0) / n) for x in KEYS))
    print("\npass / cut lines in the models")
    for f in ("si_a", "si_b_l", "si_b_g", "si_c", "plus"):
        d = np.load(os.path.join(HERE, "..", f + ".npz"))
        for p in D.PROFILES:
            if p + "_pass" in d.files: print("%-6s %-8s pass %.3f  cut %.3f" % (f, p, d[p + "_pass"], d[p + "_cut"]))
