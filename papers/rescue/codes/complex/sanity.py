# Sanity: complex-safe port must reproduce the repo's RESCUE exactly on the repo's own real DCT problems.
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # papers/rescue/codes
import core, rescue as R0
import cx
rows=[]
for scen,kw in [("S1a",dict(N=1024,K=30,p=0.3)),("S3b burst",dict(N=1024,K=30,p=0.4,mask_kind="burst")),("S4 filt",dict(N=1024,K=30,p=0.4,cutoff=0.35,support="random"))]:
  for snr in (None,20,10):
    for seed in range(3):
        pr=core.make_problem(noise_snr_db=snr,seed=seed,**kw)
        N=pr.N; E=np.eye(N)
        Afull=np.column_stack([pr.A(E[:,j]) for j in range(N)])      # N x N, zero rows where unobserved
        pr.pairs=0
        Am=Afull[pr.mask,:]
        q=cx.P(Am,pr.c_true,None,None); q.y=pr.y[pr.mask]
        for dp in (False,True):
            r0=R0.rescue(pr,do_prune=dp); c1,i1=cx.rescue(q,do_prune=dp)
            rows.append((scen,snr,seed,dp,np.max(np.abs(r0.c-c1)),r0.info['pairs'],i1['pairs'],r0.info['stopped'],i1['stopped']))
bad=[r for r in rows if r[4]>1e-8 or abs(r[5]-r[6])>1e-9 or r[7]!=r[8]]
print("cases",len(rows),"mismatches",len(bad))
for r in bad[:10]: print(r)
print("max |c diff|",max(r[4] for r in rows))
