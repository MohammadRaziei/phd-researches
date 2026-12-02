"""Is the label-free objective a usable proxy for accuracy? (seeds 100-109; needs exp2.log, obj_check_*.json)"""
import json, numpy as np
from scipy.stats import spearmanr
e1 = [json.loads(l) for l in open('exp2.log') if l.startswith('{')]
e1 = [r for r in e1 if r['exp'] == 'E1']
for tag, f in [('A1', 'obj_check_A1.json'), ('B_hard', 'obj_check_B.json')]:
    obj = {r['seed']: r for r in json.load(open(f))}
    xs, ys, pairs = [], [], []
    for r in [r for r in e1 if r['tag'] == tag]:
        o = obj[r['seed']]
        xs += [o['obj_batch'], o['obj_online']]; ys += [r['batch']['car'], r['online']['car']]
        pairs.append((o['obj_online'] - o['obj_batch'], r['online']['car'] - r['batch']['car']))
    rho, p = spearmanr(xs, ys)
    cons = [(d, c) for d, c in pairs if abs(d) > 1e-3 and abs(c) > 1e-3]
    agree = sum(1 for d, c in cons if (d < 0) == (c > 0))
    print(f"{tag}: Spearman(objective, CAR) over {len(xs)} runs = {rho:+.2f} (p={p:.3f}); within-seed sign agreement {agree}/{len(cons)}")
