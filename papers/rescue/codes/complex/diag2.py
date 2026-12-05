# DIAGNOSTIC (not a valid tuned result): why does base RESCUE stop with a tiny support at p=0.2?  Vary tol / maxit; fresh seeds 30000+.
import numpy as np, cx, run_main as R
for kind in ("pdft",):
  for snr in (20,):
    print(kind,"K=51 p=0.2 snr",snr)
    for kw in [dict(), dict(tol=1e-4), dict(tol=1e-8, maxit=400), dict(kick=True, tol=1e-8, maxit=400)]:
        ok=[];ns=[];st=[];pairs=[]
        for sd in range(30):
            pr=R.make(kind,51,0,snr,30_000+sd,p=0.2); orc=cx.oracle_snr(pr)
            c,info=cx.rescue(pr,do_prune=False,**kw)
            ok.append(info["stopped"] and pr.snr(c)>=orc-3); ns.append(np.count_nonzero(c)); st.append(info["stopped"]); pairs.append(info["pairs"])
        print("  ",kw,"succ %.0f%%  median |S| %d  stopped %.0f%%  median pairs %.0f"%(100*np.mean(ok),np.median(ns),100*np.mean(st),np.median(pairs)),flush=True)
