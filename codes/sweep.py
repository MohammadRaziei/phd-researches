"""Sweep x = k/sqrt(q) for several primes q = 3 (mod 4); append one JSON line per run.
Usage: python3 sweep.py [out.jsonl]"""
import json, math, sys, time
import numpy as np
from common import legendre_matrix, sub, tr4, ils

QS = [1019, 2003, 4003, 8011]
XS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5]
RUNS, ROUNDS, KMAX = 3, 30, 260
out = sys.argv[1] if len(sys.argv) > 1 else "results/sweep.jsonl"
import os
done = set()
if os.path.exists(out):                       # resumable: skip finished (q,k,run)
    for line in open(out):
        r = json.loads(line)
        done.add((r["q"], r["k"], r["run"]))

for q in QS:
    X = legendre_matrix(q)
    for x in XS:
        k = round(x * math.sqrt(q))
        if k > KMAX or k < 8:
            continue
        for r in range(RUNS):
            if (q, k, r) in done:
                continue
            rng = np.random.default_rng(1000 * q + 10 * k + r)
            S = rng.choice(q, k, replace=False)
            rnd = tr4(sub(X, S)) / k ** 3
            t = time.time()
            v, _ = ils(X, k, rng, rounds=ROUNDS)
            rec = dict(q=q, k=k, x=k / math.sqrt(q), run=r, random=rnd, climbed=v,
                       sec=round(time.time() - t, 1))
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(rec, flush=True)
