"""Held-out check of ring_fix.py on sizes, spacings and windows not used to build it. Run from study2d/."""
import csv, numpy as np, size_test as st, ring_fix as rf
rows=[["d","a","Q","sim10","sim50","sim90","new10","new50","new90"]]
st.DRAWS=1
W=(.8,1.5,2.5)
def sim(a,n,d,Q,draws=600):
    h=1/(8*a); u=h*np.arange(-int(Q/h),int(Q/h)+1); v=u[u>=0]; q=np.hypot(*np.meshgrid(u,v)); m=(q>.61/a)&(q<=Q); out=[]
    for i in range(draws):
        p=st.layout(np.random.default_rng([99,i]),a,n,d)
        P=abs(np.exp(2j*np.pi*np.outer(v,p[:,1]))@np.exp(2j*np.pi*np.outer(u,p[:,0])).T/n)**2
        out.append(P[m].max())
    return 10*np.log10(np.quantile(out,(.1,.5,.9)))
for d in (.2,.4):
    for a in (2.0,3.3,5.0):
        n=int(round(st.RHO*np.pi*a*a))
        for Q in W:
            s=sim(a,n,d,Q); p=[rf.predict(a,n,d,Q,pr) for pr in (.1,.5,.9)]
            rows.append([d,a,Q,*np.round(s,2).tolist(),*np.round(p,2).tolist()]); print(*rows[-1],flush=True)
csv.writer(open('out/ring_holdout.csv','w',newline='')).writerows(rows)
e=np.array(rows[1:],float); e=e[:,6:9]-e[:,3:6]
print('mean|err| q10,50,90',np.round(abs(e).mean(0),2),'max',np.round(abs(e).max(0),2))
