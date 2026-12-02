"""Tables for the output-equivalence check and the restart experiment -> report/generated.
usage: python3 summarize_extra.py ../report/generated"""
import json, sys, numpy as np
out = sys.argv[1]
ORC = {'A1': 0.938, 'B': 0.888}
# ---- output equivalence
rows = []
for tag in ['A1', 'B']:
    d = json.load(open(f'obj_check_{tag}.json'))
    ob = np.array([r['obj_batch'] for r in d]); oo = np.array([r['obj_online'] for r in d]); ag = np.array([r['agree'] for r in d])
    rel = 100 * (oo - ob) / ob
    rows.append((tag, ob.mean(), oo.mean(), rel.mean(), rel.min(), rel.max(), int((ag > 0.999).sum()), ag.mean(), ag.min()))
with open(f'{out}/tab_obj.tex', 'w') as f:
    f.write("\\begin{tabular}{lrrrrr}\\toprule\nSetting & $\\Phi$ batch & $\\Phi$ e-graphs & rel.\\ diff. & identical & agreement\\\\\\midrule\n")
    nm = {'A1': 'A1', 'B': 'B'}
    for t, a, b, rm, rmin, rmax, ident, agm, agmin in rows:
        f.write(f"{nm[t]} & {a:.4f} & {b:.4f} & {rm:+.2f}\\% & {ident}/10 & {agm:.3f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# ---- restarts
single = json.load(open('obj_restarts.json')); b3 = json.load(open('obj_restarts_batch.json'))
with open(f'{out}/tab_restart.tex', 'w') as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\nMethod & $\\Phi$ & CAR & fail & time [s]\\\\\\midrule\n")
    for tag in ['A1', 'B']:
        s = [r for r in single if r['tag'] == tag]; b = [r for r in b3 if r['tag'] == tag]; thr = 0.95 * ORC[tag]
        g = lambda L, k: np.array([r[k] for r in L])
        f.write(f"\\multicolumn{{5}}{{l}}{{\\emph{{Setting {tag}}}}}\\\\\n")
        for name, L, o, c, t in [('batch K-graphs, 1 run', s, 'obj_batch', 'car_batch', 't_batch'),
                                 ('e-graphs, 1 run', s, 'obj_single', 'car_single', 't_single'),
                                 ('batch K-graphs, best of 3', b, 'obj_batch3', 'car_batch3', 't_batch3'),
                                 ('e-graphs, best of 3', s, 'obj_best3', 'car_best3', 't_best3')]:
            f.write(f"\\quad {name} & {g(L,o).mean():.4f} & {g(L,c).mean():.3f} & {int((g(L,c)<thr).sum())}/10 & {np.median(g(L,t)):.2f}\\\\\n")
        if tag == 'A1': f.write("\\midrule\n")
    f.write("\\bottomrule\\end{tabular}\n")
print(open(f'{out}/tab_obj.tex').read()); print(open(f'{out}/tab_restart.tex').read())
