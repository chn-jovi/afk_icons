"""Test the whole recognizer on variants of the roster icons (tools/dataset.py): for every step the share of correct / correct-with-warning / wrong-with-warning / wrong-silently.
Usage: python3 tools/evaluate.py <profile> [k=4] [seed=100]   (use a seed different from the one the models were built with)"""
import sys, os, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dataset as D


def judge(r, o):
    a = r["ascension"]; asc = a.startswith("Ascended"); w = o.get("warn") or ""; out = {}
    out["name"] = ("ok" if o["name"] == r["name"] and o["name_status"] == "pass" else "ok+warn" if o["name"] == r["name"] else "fail(not in DB)" if o["name_status"] == "fail" else "WRONG silent")
    t_ok = o["tier"].rstrip("+") == a.split(" ")[0].rstrip("+") and (asc or o["tier"].endswith("+") == a.endswith("+"))
    out["tier"] = "ok" if t_ok else ("wrong+warn" if "tier" in w else "WRONG silent")
    if asc and r["stars"] not in ("", "0"):
        ok = o["stars"] == int(r["stars"]) and str(o["engraving"]) == r["engraving"]; sw = "star" in w or "bar" in w
        out["stars"] = ("ok" if ok and not sw else "ok+warn" if ok else "wrong+warn" if sw else "WRONG silent")
        if r["fi"] != "":
            ok = str(o["fi"]) == r["fi"]; fw = "FI" in w; out["fi"] = ("ok" if ok and not fw else "ok+warn" if ok else "wrong+warn" if fw else "WRONG silent")
    if r["si"] != "":
        ok = str(o["si"]) == r["si"]; sw = "SI" in w; out["si"] = ("ok" if ok and not sw else "ok+warn" if ok else "wrong+warn" if sw else "WRONG silent")
    return out


def evaluate(profile, k=4, seed=100, verbose=True):
    cnt = collections.defaultdict(collections.Counter); S = D.roster()
    for smp, c, j in D.variants(profile, k=k, seed=seed, samples=S):
        for step, v in judge(smp["row"], D.read(c, profile)).items(): cnt[step][v] += 1
    if verbose:
        for step in ("name", "tier", "stars", "si", "fi"):
            n = sum(cnt[step].values()); print("%-6s n=%4d  " % (step, n) + "  ".join("%s %.1f%%" % (a, 100 * b / n) for a, b in sorted(cnt[step].items(), key=lambda t: -t[1])))
    return cnt


if __name__ == "__main__":
    evaluate(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 100)
