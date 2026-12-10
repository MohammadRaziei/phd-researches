import numpy as np, sys
sys.argv=['x']
exec(open('gibbs4.py').read().split("print(f\"{'gamma'")[0])   # reuse definitions
def psl_series(X,u0):
    d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d
    return np.array([10*np.log10((abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N**2)[mask].max()) for x in X])
def ess(s):
    s=s-s.mean();n=len(s);ac=np.correlate(s,s,'full')[n-1:]/(s.var()*n);t=1
    for a in ac[1:]:
        if a<0.05:break
        t+=2*a
    return n/t
print("independent chains (different seeds); thin=8 sweeps; burn=2500")
for g in (0,.5,1):
    for seed in (1,2,3):
        rng=np.random.default_rng(seed*100+int(g*10))
        X,em=chain(g)
        a=psl_series(X,0);b=psl_series(X,.707)
        print(f"gamma={g:3.1f} seed={seed} <E>={em:4.0f} | u0=0: {a.mean():6.2f}±{a.std():.2f} ESS~{ess(a):4.0f} | 45deg: {b.mean():6.2f}±{b.std():.2f} ESS~{ess(b):4.0f}",flush=True)
