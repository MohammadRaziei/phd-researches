# Regenerates the two figures of main.tex (analytic S(k); PSL-vs-steering from the tables in results/).
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=np.linspace(1e-3,2,800);k=2*np.pi*d
S={'Poisson':np.ones_like(d),'CUE / sine process':np.minimum(d,1.0)}
x=k/2;S['Jittered lattice']=1-(np.sin(x)/x)**2
ph=np.exp(1j*k*.5)/(1-1j*k*.5);S['Hard-core renewal ($d_{\\min}=0.5$)']=np.real((1+ph)/(1-ph))
plt.figure(figsize=(5,3.2))
for n,s in S.items():plt.plot(d,s,label=n)
plt.xlabel(r'$d=k/2\pi$ (cycles per wavelength)');plt.ylabel(r'$S(k)$');plt.ylim(0,1.7);plt.legend(fontsize=7);plt.grid(alpha=.3);plt.tight_layout();plt.savefig('figs/fig_Sk.pdf')
u0=[0,.5,.707,.9]
sp={'Poisson':[-8.0,-7.7,-7.7,-7.6],'Hard-core':[-11.2,-8.2,-7.5,-7.3],'Jittered':[-9.5,-8.4,-8.2,-8.0],'CUE':[-10.0,-8.5,-8.2,-8.1]}
de={'Poisson':[-8.6,-8.3,-8.2,-8.1],'Hard-core':[-12.2,-11.9,-11.6,-11.3],'Jittered':[-12.6,-10.9,-10.1,-9.7],'CUE':[-12.6,-11.4,-10.8,-10.2],'Regular':[-13.2]*4}
fig,ax=plt.subplots(1,2,figsize=(7,3),sharey=False)
for a,(t,D) in zip(ax,[('sparse, $L=30\\lambda$',sp),('dense, $L=15\\lambda$',de)]):
    for n,v in D.items():a.plot(u0,v,'o-',label=n)
    a.set_title(t,fontsize=9);a.set_xlabel(r'steering $u_0=\sin\theta_0$');a.grid(alpha=.3)
ax[0].set_ylabel('PSL (dB)');ax[1].legend(fontsize=7);plt.tight_layout();plt.savefig('figs/fig_psl_steer.pdf')
