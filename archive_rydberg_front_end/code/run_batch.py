import json, sys, time
from sim import design, ml_rmse
specs = json.loads(sys.argv[1]); out = sys.argv[2]
for sp in specs:
    ml = sp.pop("ml", False); t0 = time.time()
    r, p, ctx = design(**sp)
    if ml: r["ml_rmse_deg"] = ml_rmse(p, ctx, sp["N"])
    r["time_s"] = round(time.time()-t0,1); r.pop("crb_per_theta")
    with open(out, "a") as f: f.write(json.dumps(r) + "\n")
    print(r["family"], r["K"], r["Q"], round(r["rmse_deg_mean"],3), round(r["rmse_deg_worst"],3), r.get("ml_rmse_deg"), r["time_s"], flush=True)
