"""Grating/PSL levels of fresh draws from the learned force. Run from project root."""
import numpy as np, sys
exec(open('code/learn_force.py').read().replace("__name__=='__main__'","False"))
gr=open('code/grating.py').read()
D=1/(10*a); t=np.arange(-4,4+D,D); U,V=np.meshgrid(t,t); q=np.hypot(U,V)
m=(q>r0)&(q<=4)&((V>0)|((V==0)&(U>0))); U,V,q=U[m],V[m],q[m]; KC=(1.9,2.0,2.5,3.0,4.0)
exec(gr[gr.index("def levels"):gr.index("d=np.sqrt(2")])
w=np.load('results/force_w.npy'); rng=np.random.default_rng(2026)
X=np.array([relax(rng,w) for _ in range(60)]); np.save('results/learned.npy',X)
show('learned force',X)
L=levels(X); i=np.argmin(L[:,3]); print('best draw (by |q|<=3):',L[i].round(1))
