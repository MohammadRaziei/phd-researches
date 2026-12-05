"""Summarize results/*.jsonl produced by `make bench`: median over seeds, per thread count.
Works with one interpreter (e.g. only 3.14t) or both (GIL vs no-GIL columns). Standard library only."""
import sys, glob, json, statistics as st
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else 'results/*.jsonl')) for l in open(f) if l.strip()]
if not rows: sys.exit('no results found')
V = [(g, n) for g, n in ((True, 'GIL'), (False, 'noGIL')) if any(r['gil'] == g for r in rows)]
nan = float('nan')
med = lambda xs: st.median(xs) if xs else nan
print(f"cores={rows[0]['nproc']}  N={rows[0]['N']}  BLAS threads={rows[0]['blas_threads']}  runs: " +
      ', '.join(f"{n}={sum(r['gil'] == g for r in rows)}" for g, n in V))
hdr = ''.join(f"{n:>9s}" for _, n in V)
print(f"\nSingle thread (s){'':10s}{hdr}")
for k, lab in [('batch_time', 'batch K-graphs'), ('prune_time', 'pruned K-graphs')]:
    print(f"  {lab:24s}" + ''.join(f"{med([r[k] for r in rows if r['gil'] == g]):9.3f}" for g, _ in V))
print(f"  graph-learning share of batch time: {med([r['batch_gl_share'] for r in rows]):.2f}")
Ts = sorted({s['T'] for r in rows for s in r['sweep']})
sp = lambda g, T, key: med([s[key + '_seq'] / s[key + '_thr'] for r in rows if r['gil'] == g for s in r['sweep'] if s['T'] == T])
print("\nSpeed-up of threads over sequential: restarts (T starts on a 5% subsample)")
print('   T' + hdr + '   identical')
for T in Ts:
    ok = all(s['restarts_same'] for r in rows for s in r['sweep'] if s['T'] == T)
    print(f"  {T:2d}" + ''.join(f"{sp(g, T, 'restarts'):9.2f}" for g, _ in V) + f"   {ok}")
print("\nSpeed-up of threads over sequential: assignment step split in T chunks")
print('   T' + hdr + '   labels-equal  bitwise  max-rel-diff')
for T in Ts:
    ss = [s for r in rows for s in r['sweep'] if s['T'] == T]
    print(f"  {T:2d}" + ''.join(f"{sp(g, T, 'assign'):9.2f}" for g, _ in V) +
          f"   {all(s['assign_labels_same'] for s in ss)!s:12s}  {all(s['assign_bitwise'] for s in ss)!s:7s}  {max(s['assign_maxrel'] for s in ss):.1e}")
print('\nK=5 independent graph solves, 5 threads vs sequential')
for g, n in V:
    v = [r['gl_seq'] / r['gl_thr'] for r in rows if r['gil'] == g]
    print(f"  {n:6s} speed-up {med(v):.2f}   identical {all(r['gl_same'] for r in rows if r['gil'] == g)}")
