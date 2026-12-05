"""Summarize results/*.jsonl produced by `make bench`: medians over seeds. Standard library only."""
import sys, glob, json, statistics as st
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else 'results/*.jsonl')) for l in open(f) if l.strip()]
rows = [r for r in rows if 'assign_chunks' in r]
if not rows: sys.exit('no results found (results from older versions of bench_threads.py are not readable; run make bench again)')
nan = float('nan'); med = lambda xs: st.median(xs) if xs else nan
print(f"python {rows[0]['py']}  GIL enabled={rows[0]['gil']}  cores={rows[0]['nproc']}  N={rows[0]['N']}  BLAS threads={rows[0]['blas_threads']}  block={rows[0]['bch']}  runs={len(rows)}")
print(f"\nSingle thread: batch K-graphs {med([r['batch_time'] for r in rows]):.2f} s   pruned {med([r['prune_time'] for r in rows]):.2f} s   "
      f"graph-learning share of batch time {med([r['batch_gl_share'] for r in rows]):.2f}")
keys = sorted({(c['variant'], c['chunk']) for r in rows for c in r['assign_chunks']}, key=lambda k: (k[0] != 'blocked', -k[1]))
base = med([c['ms'] for r in rows for c in r['assign_chunks'] if (c['variant'], c['chunk']) == ('blocked', 200000)])
print("\nAssignment kernel, one thread (blocked 200000 = current assign_costs)")
print('  variant   chunk       ms   x current   max-rel-diff  labels-equal')
for v, ch in keys:
    cs = [c for r in rows for c in r['assign_chunks'] if (c['variant'], c['chunk']) == (v, ch)]
    ms = med([c['ms'] for c in cs])
    print(f"  {v:8s} {ch:6d} {ms:8.1f} {base / ms:9.2f}x   {max(c['maxrel'] for c in cs):10.1e}  {all(c['labels_same'] for c in cs)}")
Ts = sorted({s['T'] for r in rows for s in r['sweep']})
print("\nRestarts (T starts on a 5% subsample): threads vs sequential")
print('   T  speed-up  ceiling(sum/max)  epochs per start (min-max)  identical')
for T in Ts:
    ss = [s for r in rows for s in r['sweep'] if s['T'] == T]
    sp = med([s['restarts_seq'] / s['restarts_thr'] for s in ss]); ce = med([sum(s['start_times']) / max(s['start_times']) for s in ss])
    ep = [e for s in ss for e in s['start_epochs']]
    print(f"  {T:2d}  {sp:7.2f}  {ce:15.2f}  {min(ep):12d}-{max(ep):<10d}  {all(s['restarts_same'] for s in ss)}")
print("\nAssignment of all N signals split in T threads: time in ms and speed-up over the ORIGINAL kernel on one thread")
names = ['orig', 'blocked', 'fused']
print('   T ' + ''.join(f"{n + ' ms':>13s}{'x orig-1thr':>13s}" for n in names) + '   labels-ok  threads==seq')
for T in Ts:
    ss = [s['assign'] for r in rows for s in r['sweep'] if s['T'] == T]
    o1 = med([a['orig']['seq'] for a in ss]) * 1e3
    cols = ''
    for n in names:
        ms = med([a[n]['thr'] for a in ss]) * 1e3; cols += f"{ms:13.1f}{o1 / ms:12.2f}x"
    print(f"  {T:2d} {cols}   {all(a[n]['labels_vs_orig'] for a in ss for n in names)!s:9s}  {all(a[n]['bitwise'] or a[n]['maxrel'] < 1e-5 for a in ss for n in names)}")
print('\nK=5 independent graph solves, 5 threads vs sequential: speed-up %.2f  identical %s' %
      (med([r['gl_seq'] / r['gl_thr'] for r in rows]), all(r['gl_same'] for r in rows)))
