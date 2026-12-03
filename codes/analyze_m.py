import json, numpy as np, sys
files={30:"theory.log",60:"theory_m60.log",120:"theory_m120.log",240:"theory_m240.log"}
rng=np.random.default_rng(0); res={}
for m,f in files.items():
    try: S=[json.loads(l) for l in open(f)]
    except FileNotFoundError: continue
    S=S[:5] if m==30 else S                   # same number of graph draws as the others for a fair comparison? (m=30 has 20; use all below)
    S=[json.loads(l) for l in open(f)]
    NS=sorted({r["n"] for r in S[0]["runs"]})
    per={n:{k:np.array([np.median([r[k] for r in s["runs"] if r["n"]==n]) for s in S]) for k in ("delta","eps","D","lam","car")} for n in NS}
    tau=min(min(s["trL"]) for s in S); lam_th=(2*np.sqrt(m-1)+np.sqrt(2)*m)*np.sqrt(2)*m/(5.0*tau)
    sig=np.median([ (lambda p: p)(0) for s in S]) # placeholder
    res[m]=dict(S=S,NS=NS,per=per,tau=tau,lam_th=lam_th,car_star=np.median([s["car_star"] for s in S]))
    print(f"m={m}: {len(S)} graph draws, n in {NS[0]}..{NS[-1]}, tau_min={tau:.1f}, Lambda_th={lam_th:.1f}, Lambda_emp(max)={max(r['lam'] for s in S for r in s['runs']):.4f}, CAR(pop. assignment)={res[m]['car_star']:.3f}")
    for k in ("eps","delta","D"):
        x=np.log(NS); Y=np.log(np.array([per[n][k] for n in NS])); s_=np.polyfit(x,Y.mean(1),1)[0]; print(f"   slope log {k} vs log n = {s_:.3f}")
    viol=sum(r["D"]>r["bound"]+1e-9 for s in S for r in s["runs"]); print(f"   inequality D<=F(2delta) violated in {viol}/{sum(len(s['runs']) for s in S)} runs")
# constant c(m) = n * delta^2 (and n*D^2), over the n range common to all m (n >= 3200 > 6m for m<=120 ... use n in common set)
common=sorted(set.intersection(*[set(v["NS"]) for v in res.values()])); common=[n for n in common if n>=1600]
print("common n:",common)
ms=sorted(res); 
for key,name in (("delta","n*delta^2"),("D","n*D^2")):
    c=[]
    for m in ms:
        vals=np.array([[np.median(res[m]["per"][n][key]**2)*n for n in common]]); c.append(vals.mean())
    a=np.polyfit(np.log(ms),np.log(c),1)[0]; print(f"{name}: "+", ".join(f"m={m}:{ci:.4g}" for m,ci in zip(ms,c))+f"  -> exponent in m: {a:.2f}")
# CAR loss vs population assignment at n=1600 per m
for m in ms: print(f"m={m}: CAR(a^) - CAR(a*) at n=1600,3200,6400,12800:", [round(float(np.median(res[m]['per'][n]['car'])-res[m]['car_star']),4) for n in (1600,3200,6400,12800)])
