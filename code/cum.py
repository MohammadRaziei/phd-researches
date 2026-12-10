import numpy as np
rng=np.random.default_rng(12)
N=200;C=200.;M=6000
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)));return (np.angle(np.linalg.eigvals(Q))+np.pi)/(2*np.pi)*C
def hc(dm=.5):
    e=rng.exponential(size=N);g=dm+(C-N*dm)*e/e.sum();return (np.cumsum(g)+rng.random()*C)%C
def poi():return rng.random(N)*C   # fixed-N Poisson (binomial counts) ~ Poisson for R<<C
def cumulants(c):
    c=np.asarray(c,float);m=c.mean();d=c-m;k2=(d**2).mean();k3=(d**3).mean();k4=(d**4).mean()-3*k2**2;return m,k2,k3,k4
print("window R=10 (mean count mu=10): kappa1..kappa4 of the count")
for name,f in [('Poisson',poi),('Hard-core',hc),('CUE',cue)]:
    cnt=[]
    for _ in range(M):
        x=f();s=rng.random()*C;cnt.append(np.sum(((x-s)%C)<10))
    m,k2,k3,k4=cumulants(cnt);print(f"{name:10s} k1={m:5.2f} k2={k2:5.2f} k3={k3:6.2f} k4={k4:6.2f}   k2/k1={k2/m:.2f}")
