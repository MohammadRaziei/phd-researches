"""SPARK-graphs on a GPU (PyTorch). Same recipe as exp6 / spark_par.spark_par: R restarts of K-graphs on a p% subsample,
best one by the label-free cheap_obj, then refinement on all the data.

Differences from the CPU code, on purpose:
  * NO pruning. On a GPU the full N x K assignment is cheap (memory bandwidth ~8x the CPU's), and pruning needs irregular
    gathers that GPUs do badly. So the refinement is plain batch K-graphs on warm-started graphs (same fixed points as the
    pruned version, which is exact w.r.t. batch).
  * the cost kernel is the fused GEMM: one matmul against [L_1/tr_1 | ... | L_K/tr_K] per block of rows.
  * second moments: stats='f32chunk' (default): per block of 65536 rows in float32, accumulated in float64 across blocks
    (relative difference to full float64 ~3e-7, measured; same CAR and labels); stats='f64': everything in float64, as the CPU
    code, ~6x slower on a consumer GPU (RTX 4060 laptop: refinement 0.53 s vs 0.09 s at N=1e6), where float64 runs at 1/64 rate.
  * the graph solves (K small problems, ~1% of the time at N=1e6) stay on the CPU (numpy), the K second-moment
    matrices come back from the GPU every epoch (K*m*m doubles).
  * float32 matmuls run at full precision (TF32 off), so labels match the CPU code except on near-ties.
Works on device='cpu' too (used for testing)."""
import time
import numpy as np
import torch
from kg import GL, lap_from, init_stats
from fast import graphs_from

def _sync(dev):
    if torch.device(dev).type == 'cuda': torch.cuda.synchronize()

def costs_gpu(X, Ls, trs, chunk=262144):
    """c_k(x) = x^T L_k x / tr_k for all rows of X (N x m float32 tensor). Returns an N x K float32 tensor."""
    N, m = X.shape; K = len(Ls); dev = X.device
    Lcat = torch.cat([torch.as_tensor(np.asarray(L, dtype=np.float64) / float(t), dtype=torch.float32, device=dev)
                      for L, t in zip(Ls, trs)], dim=1)                       # m x (K*m)
    C = torch.empty(N, K, dtype=torch.float32, device=dev)
    for s in range(0, N, chunk):
        xb = X[s:s + chunk]; n = xb.shape[0]
        b = (xb @ Lcat).view(n, K, m)                                         # block k = x L_k / tr_k
        C[s:s + n] = (b * xb.unsqueeze(1)).sum(-1)
    return C

def stats_gpu(X, a, K, mode='f64', chunk=None):
    """sum over {i: a_i = k} of x_i x_i^T (float64, K x m x m) and the counts."""
    N, m = X.shape; dev = X.device
    chunk = chunk or (262144 if mode == 'f64' else 65536)
    S = torch.zeros(K, m, m, dtype=torch.float64, device=dev); ks = torch.arange(K, device=dev)
    for s in range(0, N, chunk):
        xb = X[s:s + chunk]; hot = a[s:s + chunk, None] == ks[None]            # n x K bool
        if mode == 'f64':
            x64 = xb.double()
            for k in range(K): S[k] += (x64 * hot[:, k:k + 1]).T @ x64
        else:
            for k in range(K): S[k] += ((xb * hot[:, k:k + 1]).T @ xb).double()
    return S.cpu().numpy(), torch.bincount(a, minlength=K).cpu().numpy()

def kgraphs_gpu(X, K, gl, S0=None, init=None, max_epochs=60, gl_iters=60, init_iters=300, tol=1e-4,
                stats='f32chunk', chunk=262144):
    """Batch K-graphs with the assignment and the second moments on the GPU. X: N x m float32 tensor on the device.
    init=(Ws, states) warm start (then S0 is unused). Same result keys as kg.kgraphs_batch ('a' is a numpy array)."""
    torch.set_float32_matmul_precision('highest')
    dev = X.device; t0 = time.perf_counter(); tgl = 0.0
    if init is not None:
        Ws, states = [w.copy() for w in init[0]], list(init[1])
    else:
        Ws, states = [], []
        for k in range(K):
            t = time.perf_counter(); W, st = gl.solve(S0[k], None, init_iters)
            states.append(st); Ws.append(W); tgl += time.perf_counter() - t
    prev = None
    for ep in range(1, max_epochs + 1):
        Ls = [lap_from(W) for W in Ws]; trs = [np.trace(L) for L in Ls]
        a = costs_gpu(X, Ls, trs, chunk).argmin(1)
        changed = 1.0 if prev is None else (a != prev).double().mean().item()
        prev = a
        S, cnt = stats_gpu(X, a, K, stats)                                    # also for the last epoch (final statistics)
        if changed < tol: break
        for k in range(K):
            if cnt[k] < 5: continue
            t = time.perf_counter(); Ws[k], states[k] = gl.solve(S[k] / cnt[k], states[k], gl_iters)
            tgl += time.perf_counter() - t
    _sync(dev)
    Sfin = [S[k] / max(1, cnt[k]) for k in range(K)]
    return dict(a=a.cpu().numpy(), S=Sfin, states=states, epochs=ep, time=time.perf_counter() - t0, t_gl=tgl)

def cheap_obj_gpu(Xs, res, gl, iters=100, chunk=262144):
    """label-free selection score, as fast.cheap_obj: mean min normalised cost after a few extra solver steps"""
    K = len(res['S'])
    Ms = [lap_from(gl.solve(res['S'][k], res['states'][k], iters)[0]) for k in range(K)]
    return float(costs_gpu(Xs, Ms, [np.trace(M) for M in Ms], chunk).min(1).values.mean())

def warmup(device='cuda'):
    """first CUDA calls (context, cuBLAS, float64 kernels) cost ~1 s: pay it before timing"""
    dev = torch.device(device); x = torch.randn(4096, 30, device=dev)
    for dt in (torch.float32, torch.float64):
        (x.to(dt) @ torch.randn(30, 150, device=dev, dtype=dt)).sum().item()
    stats_gpu(x, torch.randint(0, 5, (4096,), device=dev), 5); _sync(dev)

def spark_gpu(X, K, S0, p=5, R=3, seed=0, make_gl=None, device='cuda', max_epochs=60, stats='f32chunk', chunk=262144):
    """X: numpy N x m float32. The transfer to the GPU is included in the reported time (t_transfer shows it)."""
    N, m = X.shape; make_gl = make_gl or (lambda: GL(m, 5, 5)); dev = torch.device(device)
    t0 = time.perf_counter()
    Xt = torch.from_numpy(np.ascontiguousarray(X)).to(dev); _sync(dev); t_transfer = time.perf_counter() - t0
    idx = np.random.default_rng(seed + 7).permutation(N)[:N * p // 100]
    Xs = Xt[torch.from_numpy(idx).to(dev)]
    S0s = [S0] + [init_stats(X, K, 100, np.random.default_rng(10_000 * seed + j)) for j in range(1, R)]
    starts = []
    for j in range(R):
        g = make_gl(); rs = kgraphs_gpu(Xs, K, g, S0=S0s[j], max_epochs=max_epochs, stats=stats, chunk=chunk)
        starts.append((cheap_obj_gpu(Xs, rs, g, chunk=chunk), rs, g))
    scores = [s[0] for s in starts]; j = int(np.argmin(scores)); _, best, g = starts[j]
    t_restarts = time.perf_counter() - t0
    res = kgraphs_gpu(Xt, K, g, init=graphs_from(best, g), max_epochs=max_epochs, stats=stats, chunk=chunk)
    res.update(time_refine=res['time'], time_restarts=t_restarts - t_transfer, t_transfer=t_transfer,
               time=time.perf_counter() - t0, restart_scores=scores, best_restart=j, gl=g)
    return res
