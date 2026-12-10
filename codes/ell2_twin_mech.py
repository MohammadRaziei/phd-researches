"""Why is kappa(M U_S) large?  Localized eigenvectors, structural twins, and graph families.
python3 ell2_twin_mech.py kappa     # kappa<3 vs >=3, erase probability by participation ratio (RGG N=500, K=30, p=0.4; 100 graphs x 4 uniform masks)
python3 ell2_twin_mech.py twins     # what the eigenvectors with PR<10 are (20 RGGs)
python3 ell2_twin_mech.py families  # RGG / BA / ER / WS (30 graphs each)"""
import sys, numpy as np, networkx as nx
from scipy.stats import spearmanr
from ell2_common import *
p, K, B = 0.4, 30, 4
mode = sys.argv[1]

if mode == "kappa":
    rows = []; per_eig = []; graphs = []
    for i in range(100):
        rng = np.random.default_rng(90_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G); mu2 = (U ** 2).max(1)
        S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K)
        pw = probs_from(mu2, .5, p * N); PR = 1 / (U ** 4).sum(0); U2 = U ** 2; deg = np.asarray(A.sum(1)).ravel()
        gi = dict(nloc30=int((PR < 30).sum()), nloc60=int((PR < 60).sum()), mind=int(deg.min()), nlowdeg=int((deg <= 4).sum()), meand=float(deg.mean()),
                  maxmu=float(N * mu2.max() / mu2.sum()), PR_S_min=float(PR[S].min()), nlocS=int((PR[S] < 60).sum()), trials=[])
        for scheme, pt in (("uniform", np.full(N, p)), ("coherence", pw)):      # same random-number stream as ell2_kappa.py
            for _ in range(B):
                m = (rng.random(N) < pt).astype(float)
                if scheme != "uniform": continue
                sv = np.linalg.svd(U[m > 0][:, S], compute_uv=False); o = U2.T @ m; js = S[np.argmin(o[S])]
                t = dict(kappa=float(sv[0] / sv[-1]), smin=float(sv[-1]), omin_S=float(o[S].min()), PR_js=float(PR[js]))
                rows.append(t); gi['trials'].append(t); per_eig.append((PR, o))
        graphs.append(gi)
    kap = np.array([r['kappa'] for r in rows]); om = np.array([r['omin_S'] for r in rows]); smin = np.array([r['smin'] for r in rows]); prj = np.array([r['PR_js'] for r in rows])
    print("bound sigma_min^2 <= min_{j in S} ||M u_j||^2 holds in all trials:", bool(np.all(smin ** 2 <= om + 1e-9)))
    lo = kap < 3; hi = kap >= 3
    print(f"\n{lo.sum()} trials with kappa<3, {hi.sum()} with kappa>=3\n                                   kappa<3        kappa>=3")
    print("min_{j in S} observed energy o_j : median %.3f   median %.4f" % (np.median(om[lo]), np.median(om[hi])))
    print("participation ratio of that weakest eigenvector: median %.0f vs %.0f ; fraction PR<30: %.2f vs %.2f" % (np.median(prj[lo]), np.median(prj[hi]), (prj[lo] < 30).mean(), (prj[hi] < 30).mean()))
    for th in (0.05, 0.07, 0.10, 0.15):
        m = om < th; print(f"   min o_S < {th:4.2f}: n={m.sum():3d}  fraction with kappa>=3: {(kap[m]>=3).mean():.2f}   |  min o_S >= {th:4.2f}: n={(~m).sum():3d}  fraction kappa>=3: {(kap[~m]>=3).mean():.2f}")
    PRs = np.concatenate([a for a, b in per_eig]); Os = np.concatenate([b for a, b in per_eig])
    print("\nOne eigenvector, one random uniform mask (p=0.4): chance that the mask sees < 7% / < 15% of its energy, by participation ratio PR")
    print(" PR bin        share of eigenvectors   P(o<0.07)   P(o<0.15)")
    for lo_, hi_ in ((1, 10), (10, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 1e9)):
        mm = (PRs >= lo_) & (PRs < hi_); print(f" [{lo_:>4.0f},{hi_ if hi_<1e8 else 'inf'})   {mm.mean():8.3f}            {(Os[mm]<0.07).mean() if mm.sum() else float('nan'):8.3f}   {(Os[mm]<0.15).mean() if mm.sum() else float('nan'):8.3f}")
    share = (PRs < 10).mean(); pe = (Os[PRs < 10] < 0.07).mean()
    print(f"\nsupport-hit model: P(kappa>=3) ~ 1-(1-{share:.3f}*{pe:.3f})^{K} = {1-(1-share*pe)**K:.2f} ; observed {hi.mean():.2f} (same data: consistency, not validation)")
    gk = np.array([np.mean([t['kappa'] >= 3 for t in g_['trials']]) for g_ in graphs])
    print("\nGRAPH level (100 RGGs; fraction of masks with kappa>=3 vs graph descriptors, Spearman):")
    for k in ('nloc30', 'nloc60', 'nlowdeg', 'mind', 'meand', 'maxmu', 'PR_S_min', 'nlocS'):
        v = np.array([g_[k] for g_ in graphs]); print(f"   {k:9s} rho = {spearmanr(v, gk)[0]:+.2f}   (range {v.min():.3g}..{v.max():.3g})")

elif mode == "twins":
    rec = []; deg_all = []; bd_all = []; tw = []; loc = []; sizes = []; expl = []
    for i in range(20):
        rng = np.random.default_rng(90_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G)
        pos = np.array([G.nodes[k]['pos'] for k in range(N)]); deg = np.asarray(A.sum(1)).ravel(); U2 = U ** 2; PR = 1 / (U ** 4).sum(0)
        bd = np.minimum.reduce([pos[:, 0], 1 - pos[:, 0], pos[:, 1], 1 - pos[:, 1]]); deg_all.append(deg); bd_all.append(bd)
        for j in np.where(PR < 10)[0]:
            order = np.argsort(-U2[:, j]); k = int(np.searchsorted(np.cumsum(U2[order, j]), 0.9) + 1); top = order[:k]
            rec.append(dict(k=k, deg=deg[top].mean(), bd=bd[top].mean(), lam=lam[j], interior=(bd[top] > 0.09).mean()))
        Ad = A.toarray() + np.eye(N); cl = {}
        for v in range(N): cl.setdefault(tuple(np.nonzero(Ad[v])[0]), []).append(v)
        big = [c_ for c_ in cl.values() if len(c_) > 1]; tw.append(sum(len(c_) - 1 for c_ in big)); loc.append(int((PR < 10).sum())); sizes += [len(c_) for c_ in big]
        T = []
        for c_ in big:
            for a in c_[1:]:
                v = np.zeros(N); v[c_[0]] = 1; v[a] = -1; T.append(v / np.sqrt(2))
        if T: Q, _ = np.linalg.qr(np.array(T).T); expl.append(np.mean(np.linalg.norm(Q.T @ U[:, PR < 10], axis=0) ** 2))
    R = lambda key: np.array([r[key] for r in rec])
    print(f"{len(rec)} eigenvectors with PR<10 in 20 RGGs ({len(rec)/20:.0f} per graph)")
    print("vertices carrying 90%% of the energy: median %d (range %d-%d)" % (np.median(R('k')), R('k').min(), R('k').max()))
    print("their mean degree: median %.1f   (graph-wide median degree %.1f)" % (np.median(R('deg')), np.median(np.concatenate(deg_all))))
    print("distance to the boundary of the unit square: median %.3f (graph-wide %.3f; r=0.09); interior fraction %.2f (graph-wide %.2f)" % (np.median(R('bd')), np.median(np.concatenate(bd_all)), R('interior').mean(), np.mean(np.concatenate(bd_all) > 0.09)))
    print("eigenvalue lambda: median %.3f; fraction within 0.02 of 1: %.2f ; of 2: %.2f" % (np.median(R('lam')), (np.abs(R('lam') - 1) < 0.02).mean(), (np.abs(R('lam') - 2) < 0.02).mean()))
    print("\nper graph: #eigenvectors with PR<10: mean %.1f ; twin dimension (sum of class size - 1 over classes of vertices with identical closed neighbourhoods): mean %.1f" % (np.mean(loc), np.mean(tw)))
    print("twin class sizes:", {int(a): int(b) for a, b in zip(*np.unique(sizes, return_counts=True))})
    print("mean energy of a PR<10 eigenvector inside the span of the twin vectors e_a-e_b: %.3f" % np.mean(expl))

elif mode == "families":
    print(f"{'family':6s} {'mean deg':>8s} {'#eig PR<10':>10s} {'twin dim':>9s} {'P(kappa>=3)':>12s} {'P(kappa>=6)':>12s} {'median kappa':>12s} {'unif. IMAT succ.':>16s}")
    for name in P.GRAPHS:
        nl = []; tw = []; kk = []; deg = []; ok = []
        for i in range(30):
            rng = np.random.default_rng(777 + i); G = P.make_graph(name, rng); U, d = P.basis(G); A = nx.to_numpy_array(G); PR = 1 / (U ** 4).sum(0); deg.append(d.mean()); nl.append(int((PR < 10).sum()))
            cl = {}; op = {}; Ac = A + np.eye(N)
            for v in range(N): cl.setdefault(tuple(np.nonzero(Ac[v])[0]), []).append(v); op.setdefault(tuple(np.nonzero(A[v])[0]), []).append(v)
            tw.append(sum(len(c_) - 1 for c_ in cl.values() if len(c_) > 1) + sum(len(c_) - 1 for c_ in op.values() if len(c_) > 1))
            S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
            for _ in range(B):
                m = (rng.random(N) < p).astype(float); sv = np.linalg.svd(U[m > 0][:, S], compute_uv=False); kk.append(sv[0] / sv[-1]); ok.append(P.snr(x, P.imat(U, x, m, p)) > 30)
        kk = np.array(kk); print(f"{name:6s} {np.mean(deg):8.1f} {np.mean(nl):10.1f} {np.mean(tw):9.1f} {(kk>=3).mean():12.2f} {(kk>=6).mean():12.2f} {np.median(kk):12.2f} {np.mean(ok):16.2f}")
