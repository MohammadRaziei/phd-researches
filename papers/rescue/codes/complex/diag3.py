# DIAGNOSTIC: first forward step from the empty set, easy cell (pdft, K=30, p=0.3, 20 dB). F with residual-based sigma_hat^2 vs F with the true sigma^2.
import numpy as np, cx, run_main as R
Fr=[];Ft=[];thr=[]
for sd in range(20):
    pr=R.make("pdft",30,0,20,50_000+sd,p=0.3); y=pr.y; g=pr.At(y); j=int(np.argmax(np.abs(g)))
    x=np.linalg.lstsq(pr.Am[:,[j]],y,rcond=None)[0]; rss1=np.linalg.norm(y-pr.Am[:,[j]]@x)**2; rss0=np.linalg.norm(y)**2
    Fr.append((rss0-rss1)/(rss1/(pr.m-1))); Ft.append((rss0-rss1)/pr.sigma**2); thr.append(5*np.log(pr.N/1))
print("median F with residual sigma_hat^2: %.1f | median F with TRUE sigma^2: %.0f | threshold a*ln(N/s)=%.1f"%(np.median(Fr),np.median(Ft),thr[0]))
