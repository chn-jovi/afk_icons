"""Rebuild every model for every profile of profiles.json, in dependency order, and print the time of each step.
Usage: python3 tools/build_all.py [seed=0]      (the builders keep their own k = copies per icon; each writes one file holding all profiles)
Needs: labels/*.csv (via tools/dataset.py), fi_masks.npz (tools/build_fi_masks.py, only when the labels' gem positions change).
Check the result with tools/compare.py (different seed, models are not touched)."""
import sys, os, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); seed = sys.argv[1] if len(sys.argv) > 1 else "0"
STEPS = [("si_stages (ring mask)", "build_si_stages.py", []), ("tier", "build_tier.py", ["8", seed]), ("stars", "build_star.py", ["4", seed]),
         ("name", "build_name.py", ["6", seed]), ("plus", "build_plus.py", ["8", seed]), ("SI A/B/C", "build_si_bc.py", ["4", seed]),
         ("SI diamond", "build_si_diamond.py", ["8", seed]), ("FI", "build_fi.py", ["8", seed])]
t0 = time.time()
for label, f, a in STEPS:
    t = time.time(); r = subprocess.run([sys.executable, os.path.join(HERE, f)] + a, capture_output=True, text=True)
    print("%-22s %5.0f s  %s" % (label, time.time() - t, "ok" if r.returncode == 0 else "FAILED"), flush=True)
    if r.returncode: print(r.stderr[-1500:]); sys.exit(1)
print("total %.0f s" % (time.time() - t0))
