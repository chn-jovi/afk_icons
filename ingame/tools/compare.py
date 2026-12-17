"""Compare profiles side by side on fresh variants (read-only: no model is built or changed).
Usage: python3 tools/compare.py [profile ...] [--k 4] [--seed 900] [--plot]  (always writes ingame/compare_scores.csv, one row per variant with every score; --plot also writes ingame/compare_scores.png)    (default: all profiles of profiles.json)
Prints per step the share ok / ok+warn / wrong+warn / WRONG silent / not in DB for each profile, and the pass / cut lines stored in the models."""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import dataset as D, evaluate as E
a = sys.argv[1:]; k = int(a[a.index("--k") + 1]) if "--k" in a else 4; seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 900
profs = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--k", "--seed"))] or list(D.PROFILES)
import scores_table
rows = scores_table.table(profs, k, seed); scores_table.save(rows, os.path.join(HERE, "..", "compare_scores.csv"))
if "--plot" in a:
    import plot_scores; print("plot:", plot_scores.plot(rows, profs, os.path.join(HERE, "..", "compare_scores.png")))
res = {p: E.evaluate(p, k, seed, verbose=False) for p in profs}
keys = ["ok", "ok+warn", "wrong+warn", "WRONG silent", "fail(not in DB)"]
print("%-6s %-8s " % ("step", "profile") + " ".join("%14s" % x for x in keys))
for step in ("name", "tier", "stars", "si", "fi"):
    for p in profs:
        c = res[p][step]; n = sum(c.values()) or 1
        print("%-6s %-8s " % (step, p) + " ".join("%13.1f%%" % (100 * c.get(x, 0) / n) for x in keys))
print("\npass / cut lines in the models")
for f in ("si_a", "si_b", "si_c", "plus"):
    d = np.load(os.path.join(HERE, "..", f + ".npz"))
    for p in profs:
        if p + "_pass" in d.files: print("%-6s %-8s pass %.3f  cut %.3f" % (f, p, d[p + "_pass"], d[p + "_cut"]))
