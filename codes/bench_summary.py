"""Summarize results/*.jsonl produced by `make bench`: median over seeds, per interpreter and thread count."""
import sys, glob, json, statistics as st
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else 'results/*.jsonl')) for l in open(f) if l.strip()]
if not rows: sys.exit('no results found')
print(f"cores={rows[0]['nproc']}  N={rows[0]['N']}  BLAS threads={rows[0]['blas_threads']}  runs/interpreter: " +
      ', '.join(f"{'noGIL' if not g else 'GIL'}={sum(r['gil']==g for r in rows)}" for g in (False, True)))
med = lambda xs: st.median(xs)
print('\nSingle thread (s)            GIL      noGIL')
for k, lab in [('batch_time', 'batch K-graphs'), ('prune_time', 'pruned K-graphs')]:
    v = {g: med([r[k] for r in rows if r['gil'] == g] or [float('nan')]) for g in (True, False)}
    print(f"  {lab:24s} {v[True]:8.3f} {v[False]:8.3f}   (noGIL/GIL = {v[False]/v[True]:.2f})")
print(f"  graph-learning share      {med([r['batch_gl_share'] for r in rows]):.2f} of batch time")
Ts = sorted({s['T'] for r in rows for s in r['sweep']})
print("\nSpeed-up of threads over sequential, restarts (T starts on a 5% subsample)")
print('   T      GIL    noGIL   identical')
for T in Ts:
    sp = {g: med([s['restarts_seq'] / s['restarts_thr'] for r in rows if r['gil'] == g for s in r['sweep'] if s['T'] == T] or [float('nan')]) for g in (True, False)}
    ok = all(s['restarts_same'] for r in rows for s in r['sweep'] if s['T'] == T)
    print(f"  {T:2d}  {sp[True]:7.2f}  {sp[False]:7.2f}   {ok}")
print("\nSpeed-up of threads over sequential, assignment step split in T chunks")
print('   T      GIL    noGIL   labels-equal  bitwise  max-rel-diff')
for T in Ts:
    ss = [s for r in rows for s in r['sweep'] if s['T'] == T]
    sp = {g: med([s['assign_seq'] / s['assign_thr'] for r in rows if r['gil'] == g for s in r['sweep'] if s['T'] == T] or [float('nan')]) for g in (True, False)}
    print(f"  {T:2d}  {sp[True]:7.2f}  {sp[False]:7.2f}   {all(s['assign_labels_same'] for s in ss)!s:12s}  {all(s['assign_bitwise'] for s in ss)!s:7s}  {max(s['assign_maxrel'] for s in ss):.1e}")
print('\nK=5 independent graph solves, 5 threads vs sequential')
for g, lab in [(True, 'GIL  '), (False, 'noGIL')]:
    v = [r['gl_seq'] / r['gl_thr'] for r in rows if r['gil'] == g]
    if v: print(f"  {lab} speed-up {med(v):.2f}   identical {all(r['gl_same'] for r in rows if r['gil'] == g)}")
