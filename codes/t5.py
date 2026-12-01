import numpy as np, json
from kg import *
def study(m,K,N,snr,dseed,ninit=20,T=3,B=4096,a0=0.15):
    rng = np.random.default_rng(dseed)
    Ws = [make_graph(m, rng) for _ in range(K)]
    X,y = gen_data(Ws,N,snr,rng)
    cb,co,tb,to=[],[],[],[]
    for s in range(ninit):
        r2 = np.random.default_rng(1000+s)
        S0 = init_stats(X,K,100,r2)
        gl=GL(m,5,5); rb=kgraphs_batch(X,K,gl,S0,max_epochs=60)
        cb.append(evaluate(X,y,Ws,rb,gl)['car']); tb.append(rb['time'])
        gl2=GL(m,5,5); ro=egraphs(X,K,gl2,S0,100,T=T,B=B,alpha0=a0,seed=s)
        co.append(evaluate(X,y,Ws,ro,gl2)['car']); to.append(ro['time'])
    cb,co=np.array(cb),np.array(co)
    print(f"m={m} K={K} N={N} snr={snr} dataseed={dseed}: ")
    print("  batch  CAR median %.3f min %.3f  frac<0.9*best: %.2f  time med %.2fs"%(np.median(cb),cb.min(),(cb<0.9*max(cb.max(),co.max())).mean(),np.median(tb)))
    print("  online CAR median %.3f min %.3f  frac<0.9*best: %.2f  time med %.2fs"%(np.median(co),co.min(),(co<0.9*max(cb.max(),co.max())).mean(),np.median(to)))
study(30,5,100000,15,2)
study(30,8,200000,10,1)
study(30,8,200000,10,2)
