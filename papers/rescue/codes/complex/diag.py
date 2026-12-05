# DIAGNOSTIC ONLY (parameters varied on the same seeds as the test => not a valid tuned result)
import numpy as np, cx, run_main as R
def go(kind,K,sp,snr,**kw):
    ok=[];ns=[]
    for sd in range(30):
        pr=R.make(kind,K,sp,snr,10_000+sd); orc=cx.oracle_snr(pr); c,info=cx.rescue(pr,**kw)
        ok.append(info["stopped"] and pr.snr(c)>=orc-3); ns.append(np.count_nonzero(c))
    return 100*np.mean(ok), np.median(ns)
for cell in [("phase",16,20,10),("phase",16,20,20)]:
    print(cell)
    for kw in [dict(),dict(do_prune=False),dict(a=2.5),dict(a=1.5),dict(nu=0.7),dict(nu=1.4),dict(nu=0.7,a=2.5)]:
        print("  ",kw,"succ %.1f%%  median |S| %d"%go(*cell,**kw),flush=True)
