"""One sample of every layout, black dots on white. Run from project root -> results/layouts.png"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
g={}; exec(open('code/table.py').read().split("t=np.arange(-3,3.001,.025)")[0],g)
items=[('disk',n,X) for n,X in g['disk'].items()]+[('square',n,X) for n,X in g['square'].items()]
fig,ax=plt.subplots(3,4,figsize=(14,11),facecolor='white')
for A,(shape,name,X) in zip(ax.flat,items):
    p=X[0]; A.plot(*p.T,'k.',ms=8)
    if shape=='disk': A.add_patch(plt.Circle((0,0),g['a'],fill=False,lw=.6,color='.6'))
    else: A.add_patch(plt.Rectangle((-g['h'],)*2,2*g['h'],2*g['h'],fill=False,lw=.6,color='.6'))
    A.set_title(f"{name} ({shape}, N={len(p)})",fontsize=11); A.set_aspect('equal'); A.set_xlim(-2.8,2.8); A.set_ylim(-2.8,2.8); A.axis('off')
fig.tight_layout(); fig.savefig('results/layouts.png',dpi=150)
