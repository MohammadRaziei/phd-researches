"""Compare results/ and figures/ with a reference copy (e.g. a snapshot taken before a refactor) to show that nothing changed.

    python check_unchanged.py /path/to/old/results [/path/to/old/figures]

json: equal up to relative 1e-9 (timing fields `ms`, `t_pair_us` are ignored); tex: byte-equal except the two timing tables;
png: equal pixel arrays. Files only present on one side are listed. Exit code 1 if anything differs."""
import json, os, sys
import numpy as np

TIMING_KEYS = {"ms", "t_pair_us"}; TIMING_TEX = {"speed_table.tex", "speed_methods_table.tex"}; SKIP = {"theory_checks.log"}


def eq(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys(): return f"{path}: keys differ ({sorted(set(a) ^ set(b))[:3]})"
        for k in a:
            if k in TIMING_KEYS: continue
            r = eq(a[k], b[k], f"{path}/{k}")
            if r: return r
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = eq(x, y, f"{path}[{i}]")
            if r: return r
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if a != a and b != b: return None                              # nan == nan
        return None if a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b)) else f"{path}: {a} vs {b}"
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def compare(old, new, ext, how):
    diffs, same, only = [], 0, []
    for f in sorted(os.listdir(old)):
        if not f.endswith(ext) or f in SKIP: continue
        if not os.path.exists(os.path.join(new, f)): only.append(f"{f} (only in reference)"); continue
        r = how(os.path.join(old, f), os.path.join(new, f), f)
        if r: diffs.append(f"{f}: {r}")
        else: same += 1
    only += [f"{f} (new)" for f in sorted(os.listdir(new)) if f.endswith(ext) and f not in SKIP and not os.path.exists(os.path.join(old, f))]
    return same, diffs, only


def j(a, b, f): return eq(json.load(open(a)), json.load(open(b)))
def t(a, b, f): return None if f in TIMING_TEX or open(a, "rb").read() == open(b, "rb").read() else "text differs"
def p(a, b, f):
    from PIL import Image
    A, B = np.array(Image.open(a)), np.array(Image.open(b)); return None if A.shape == B.shape and (A == B).all() else "pixels differ"


if __name__ == "__main__":
    old_res = sys.argv[1]; old_fig = sys.argv[2] if len(sys.argv) > 2 else None; bad = 0
    for label, old, new, ext, how in [("json", old_res, "results", ".json", j), ("tex", old_res, "results", ".tex", t)] + ([("png", old_fig, "figures", ".png", p)] if old_fig else []):
        same, diffs, only = compare(old, new, ext, how); bad += len(diffs) + len([o for o in only if "reference" in o])
        print(f"{label}: {same} identical, {len(diffs)} different, {len(only)} only on one side")
        for d in diffs + only: print("   ", d)
    sys.exit(1 if bad else 0)
