"""Sweep for the spectral-norm objective. Output: results/sweep_lmax.jsonl (resumable).
Each record: q,k,x,run, L=||A_S||^4/k^3, delta=||A_S||/sqrt(q), L_random."""
import json, math, os, sys, time
import numpy as np
from common import legendre_matrix, sub
from lmax import lam2, ils_l

QS = [1019, 2003, 4003, 8011]
XS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
RUNS, ROUNDS, KMAX = 3, 20, 260
out = sys.argv[1] if len(sys.argv) > 1 else "results/sweep_lmax.jsonl"
done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l); done.add((r["q"], r["k"], r["run"]))
for q in QS:
    X = legendre_matrix(q)
    for x in XS:
        k = round(x * math.sqrt(q))
        if k > KMAX or k < 8: continue
        for r in range(RUNS):
            if (q, k, r) in done: continue
            rng = np.random.default_rng(7000 * q + 10 * k + r)
            S = rng.choice(q, k, replace=False)
            s2r, _ = lam2(sub(X, S))
            t = time.time()
            s2, _ = ils_l(X, k, rng, rounds=ROUNDS)
            rec = dict(q=q, k=k, x=k / math.sqrt(q), run=r, L=s2 ** 2 / k ** 3,
                       delta=math.sqrt(s2) / math.sqrt(q), L_random=s2r ** 2 / k ** 3,
                       sec=round(time.time() - t, 1))
            open(out, "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
