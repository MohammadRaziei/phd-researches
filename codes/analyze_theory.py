import json, numpy as np
S=[json.loads(l) for l in open("theory.log")]; NS=sorted({r["n"] for r in S[0]["runs"]}); m,beta=30,5.0
rng=np.random.default_rng(0)
def agg(key): # median over R repeats per seed, then per-n values over seeds
    out={}
    for n in NS: out[n]=np.array([np.median([r[key] for r in s["runs"] if r["n"]==n]) for s in S])
    return out
dl,ep,D,B,lam,car=[agg(k) for k in ("delta","eps","D","bound","lam","car")]
def slope(y):  # log-log slope of seed-wise values vs n, with bootstrap CI over seeds
    x=np.log(NS); Y=np.log(np.array([y[n] for n in NS]))   # (n, seeds)
    f=lambda Yc: np.polyfit(x,Yc.mean(1),1)[0]; s=f(Y); bs=[f(Y[:,rng.integers(0,Y.shape[1],Y.shape[1])]) for _ in range(2000)]
    return s,np.percentile(bs,[2.5,97.5])
for name,y in (("eps (||S^-Sigma||)",ep),("delta (||M^-M*||)",dl),("D (disagreement)",D)):
    s,ci=slope(y); print(f"slope log {name} vs log n: {s:.3f}  95% CI [{ci[0]:.3f},{ci[1]:.3f}]")
allr=[r for s in S for r in s["runs"]]
viol=sum(r["D"]>r["bound"]+1e-9 for r in allr); print(f"deterministic inequality D <= F(2 delta): violated in {viol}/{len(allr)} runs")
L=np.array([r["lam"] for r in allr]); trmin=min(min(s["trL"]) for s in S)
Lth=(2*np.sqrt(m-1)+np.sqrt(2)*m)*np.sqrt(2)*m/(beta*trmin)
print(f"Lambda_emp: median {np.median(L):.4f}, max {L.max():.4f};  Lambda_theory (tau={trmin:.1f}): {Lth:.2f};  ratio theory/max-emp = {Lth/L.max():.0f}")
# margin function F(t)=P(g<=t||x||^2): fit kappa*t^gamma
ts=np.array(S[0]["F_t"]); F=np.mean([s["F"] for s in S],0); g,lk=np.polyfit(np.log(ts),np.log(F),1); print("margin F(t):",{f"{t:g}":round(float(f),4) for t,f in zip(ts,F)}); print(f"fit F(t) ~ kappa t^gamma: gamma={g:.2f}, kappa={np.exp(lk):.2f}")
print("n   | eps    delta   D       bound   CAR   (median over seeds)")
for n in NS: print(f"{n:6d} {np.median(ep[n]):.3f} {np.median(dl[n]):.4f} {np.median(D[n]):.4f} {np.median(B[n]):.3f} {np.median(car[n]):.4f}")
cs=np.median([s["car_star"] for s in S]); print("CAR of population-graph assignment (median):",round(float(cs),4))
# slope of D vs delta (effective margin exponent)
x=np.log(np.array([np.median(dl[n]) for n in NS])); y=np.log(np.array([np.median(D[n]) for n in NS])); print("slope log D vs log delta:",round(np.polyfit(x,y,1)[0],3))
# pgfplots coordinates
for nm,d in (("delta",dl),("eps",ep),("D",D),("bound",B)): print(nm," ".join(f"({n},{np.median(d[n]):.5g})" for n in NS))
