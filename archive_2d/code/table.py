"""One table: pattern + beamforming + multi-user metrics for every layout (same N and same aperture per shape).
Run from project root: python code/table.py  -> results/table.csv"""
import numpy as np, csv
mimo=open('code/mimo.py').read(); M={}; exec(mimo.split("for K in (8,20):")[0],M)
sq={}; exec(open('code/square.py').read().split("for R,tag in")[0],sq)
a=M['a']; h=sq['h']
def fit(X,lim,norm): return [p*lim/norm(p) for p in np.array(X)]
rad=lambda p:np.hypot(*p.T).max(); box=lambda p:abs(p).max()
disk={k:M['sets'][k] for k in ('Poisson','Ginibre','hex lattice','pair-force')}
for name,f in (('electrons L2','electrons'),('MC beta=1','mc_K1.9_b1'),('learned force','learned'),('optimised PSL K=1.9','opt_dmin0.5'),('optimised PSL K=3','opt_K3.0')):
    disk[name]=fit(np.load(f'results/{f}.npy'),a,rad)
square={k:sq['sets'][k] for k in ('Poisson','square grid 8x8','pair-force')}
t=np.arange(-3,3.001,.025); U,V=np.meshgrid(t,t); q=np.hypot(U,V); half=(V>0)|((V==0)&(U>0))
ray=np.arange(0,1,.002); th=np.linspace(0,np.pi,36,endpoint=False)
def pattern(p,main):
    N=len(p); P=abs((np.exp(2j*np.pi*np.outer(t,p[:,1]))@np.exp(2j*np.pi*np.outer(p[:,0],t)))/N)**2
    db=lambda k:10*np.log10(P[main&half&(q<=k)].max())
    pts=ray[:,None,None]*np.c_[np.cos(th),np.sin(th)]; B=abs(np.exp(2j*np.pi*(pts@p.T)).mean(-1))**2
    hp=np.mean([2*np.degrees(np.arcsin(ray[np.argmax(B[:,i]<.5)])) for i in range(len(th))])
    r=np.hypot(*(p[:,None]-p[None]).transpose(2,0,1))
    return [db(1.9),db(3),hp,10*np.log10(N**2/np.sinc(2*r).sum()),r[np.triu_indices(N,1)].min()]
rows=[]
for shape,S,env,main in (('disk',disk,M,q>.61/a),('square',square,sq['g'],np.maximum(abs(U),abs(V))>1/(2*h))):
    for name,X in S.items():
        m=np.mean([pattern(p,main) for p in X],0)
        env['R']=.9; o=env['rates'](X,20); env['R']=1.35; o2=env['rates'](X,20); env['R']=.9
        rows.append([shape,name,len(X[0]),len(X),*m,o['MRT'].mean(),np.percentile(o['MRT'],5),o['ZF'].mean(),np.percentile(o['ZF'],5),np.percentile(o2['ZF'],5)])
head='shape,layout,N,samples,PSL_dB,grating_dB,HPBW_deg,directivity_dBi,min_spacing,MRT,MRT5,ZF,ZF5,ZF5_1.5f'.split(',')
csv.writer(open('results/table.csv','w')).writerows([head]+[r[:4]+[round(float(x),2) for x in r[4:]] for r in rows])
print(open('results/table.csv').read())
