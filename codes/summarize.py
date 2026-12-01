"""Aggregate exp2.log into LaTeX tables + a JSON summary."""
import json, sys, numpy as np, os
from scipy.stats import wilcoxon
log = sys.argv[1]; outdir = sys.argv[2]
os.makedirs(outdir, exist_ok=True)
rows = [json.loads(l) for l in open(log) if l.startswith('{')]
E0 = [r for r in rows if r['exp']=='E0']; E1=[r for r in rows if r['exp']=='E1']; E2=[r for r in rows if r['exp']=='E2']
S = {}
# ---- oracle ceilings
orc = {}
for tag in sorted({r['tag'] for r in E0}):
    a = [r for r in E0 if r['tag']==tag]
    orc[tag] = dict(true=np.mean([r['oracle_true_L'] for r in a]), learned=np.mean([r['oracle_learned_L'] for r in a]), n=len(a))
S['oracle']=orc
with open(f'{outdir}/tab_oracle.tex','w') as f:
    f.write("\\begin{tabular}{lcc}\\toprule\nSetting & true $\\mathbf L_k$ & learned from labels\\\\\\midrule\n")
    names={'A1':'A1: $K{=}5$, 15\\,dB','B_hard':'B: $K{=}8$, 10\\,dB'}
    for t,v in orc.items(): f.write(f"{names.get(t,t)} & {v['true']:.3f} & {v['learned']:.3f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# ---- E1
S['E1']={}
names={'A1':'A1: $N{=}10^5,K{=}5$, 15\\,dB','B_hard':'B: $N{=}2{\\cdot}10^5,K{=}8$, 10\\,dB','A2':'A2: $N{=}10^6,K{=}5$, 15\\,dB'}
with open(f'{outdir}/tab_e1.tex','w') as f:
    f.write("\\begin{tabular}{lrrrrrrr}\\toprule\n & seeds & \\multicolumn{2}{c}{CAR (mean)} & \\multicolumn{2}{c}{time [s] (median)} & \\multicolumn{2}{c}{speed-up}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\nSetting & & batch & EMA & batch & EMA & median & range\\\\\\midrule\n")
    for tag in ['A1','B_hard','A2']:
        a=[r for r in E1 if r['tag']==tag]
        if not a: continue
        cb=np.array([r['batch']['car'] for r in a]); co=np.array([r['online']['car'] for r in a])
        tb=np.array([r['batch']['time'] for r in a]); to=np.array([r['online']['time'] for r in a])
        sp=tb/to; eb=np.array([r['batch']['epochs'] for r in a])
        try: p=wilcoxon(co-cb).pvalue
        except Exception: p=float('nan')
        S['E1'][tag]=dict(n=len(a),car_b=cb.mean(),car_o=co.mean(),dcar=(co-cb).mean(),p_wilcoxon=p,t_b=float(np.median(tb)),t_o=float(np.median(to)),
                          sp_med=float(np.median(sp)),sp_min=float(sp.min()),sp_max=float(sp.max()),epochs_b=[int(x) for x in eb],
                          aps_b=np.mean([r['batch']['aps'] for r in a]),aps_o=np.mean([r['online']['aps'] for r in a]),
                          gl_share=float(np.mean([r['online']['t_gl']/r['online']['time'] for r in a])),
                          fail_b=float((cb<0.95*orc.get({'A1':'A1','B_hard':'B_hard'}.get(tag,'A1'),{'true':1})['true']).mean()),
                          fail_o=float((co<0.95*orc.get({'A1':'A1','B_hard':'B_hard'}.get(tag,'A1'),{'true':1})['true']).mean()))
        f.write(f"{names[tag]} & {len(a)} & {cb.mean():.3f} & {co.mean():.3f} & {np.median(tb):.2f} & {np.median(to):.2f} & {np.median(sp):.1f}$\\times$ & {sp.min():.1f}--{sp.max():.1f}$\\times$\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# ---- E2
S['E2']={}
vn={'full':'full (reference)','no_revive':'no revival','final_ema':'final = EMA','R8':'update every 8 batches','R32':'update every 32 batches','B1024':'$B{=}1024$','soft5':'soft, $\\tau{=}5$','soft20':'soft, $\\tau{=}20$'}
with open(f'{outdir}/tab_e2.tex','w') as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\nVariant & CAR mean & CAR med. & fail & time [s]\\\\\\midrule\n")
    ref=orc.get('B_hard',{'true':1})['true']
    for v in vn:
        a=[r for r in E2 if r['variant']==v]
        if not a: continue
        c=np.array([r['car'] for r in a]); t=np.array([r['time'] for r in a])
        S['E2'][v]=dict(n=len(a),car_mean=c.mean(),car_med=float(np.median(c)),fail=float((c<0.95*ref).mean()),time=float(np.mean(t)),aps=float(np.mean([r['aps'] for r in a])))
        f.write(f"{vn[v]} & {c.mean():.3f} & {np.median(c):.3f} & {int((c<0.95*ref).sum())}/{len(a)} & {t.mean():.2f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# per-seed data for the speed figure (A2)
with open(f'{outdir}/data_a2.dat','w') as f:
    f.write("seed batch online\n")
    for r in [r for r in E1 if r['tag']=='A2']: f.write(f"{r['seed']} {r['batch']['time']:.3f} {r['online']['time']:.3f}\n")
json.dump(S,open(f'{outdir}/summary.json','w'),indent=1,default=float)
print(json.dumps(S,indent=1,default=float))
