"""Builds report/generated/tab_e3.tex, data_e3.dat from exp3.log (+ batch times from exp2.log).
usage: python3 summarize_e3.py exp2.log exp3.log ../report/generated"""
import json, sys, numpy as np
exp2, exp3, out = sys.argv[1:4]
e1 = [json.loads(l) for l in open(exp2) if l.startswith('{')]
tb = {r['seed']: r['batch']['time'] for r in e1 if r['exp'] == 'E1' and r['tag'] == 'A2'}
e3 = [json.loads(l) for l in open(exp3) if l.startswith('{') and '"R"' in l]
with open(f'{out}/tab_e3.tex', 'w') as f:
    f.write("\\begin{tabular}{rrrrrr}\\toprule\n$R$ & updates & CAR & APS & time [s] & GL share\\\\\\midrule\n")
    for R in [2, 6, 12, 24]:
        a = [r for r in e3 if r['R'] == R]
        f.write(f"{R} & {a[0]['updates']} & {np.mean([r['car'] for r in a]):.3f} & {np.mean([r['aps'] for r in a]):.3f} & {np.median([r['time'] for r in a]):.2f} & {100*np.mean([r['t_gl']/r['time'] for r in a]):.0f}\\%\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
sp = [tb[r['seed']] / r['time'] for r in e3 if r['R'] == 24]
print("per-seed speedup batch/EMA(R=24):", [round(x, 2) for x in sp], "median", round(float(np.median(sp)), 2))
with open(f'{out}/data_e3.dat', 'w') as f:
    f.write("R time glshare\n")
    for R in [2, 6, 12, 24]:
        a = [r for r in e3 if r['R'] == R]
        f.write(f"{R} {np.median([r['time'] for r in a]):.3f} {100*np.mean([r['t_gl']/r['time'] for r in a]):.1f}\n")
json.dump(dict(speedup_R24=sp), open(f'{out}/e3_summary.json', 'w'))
