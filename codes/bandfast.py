"""Memory-lean versions of the band machinery: no B x (M+1) table, no (4M+1) x (M+1) cosine matrix.
 band energies  e_b = sum_n C[b,n] mu_n   ->  FFT (DST) of g_n mu_n 2/(n pi), O(M + B) memory, O(M log M) time
 projector coefficients for a kept set -> one FFT of the band-boundary indicator differences
 design (window-peak coherence) -> density on the grid by an FFT (DCT) per block of vertices; moments stored for all vertices (O(M N)) unless vblock is given (recompute the recursion per vertex block: O(M vblock) memory, time x N/vblock)
Everything is checked against the table-based versions in `check_fast()`."""
import numpy as np, scipy.sparse as sp
class Bands:
    def __init__(self, N, M, CW=2.0):
        self.N, self.M, self.B = N, M, M // 2; n = np.arange(M + 1)
        self.jack = ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
        self.wpos = max(1, int(round(CW * np.pi / M / (np.pi / (4 * M))))); self.L = 4 * M
    def energies(self, mu):                                      # e_b for all B bands from moments mu[0..M]
        M, B = self.M, self.B; n = np.arange(1, M + 1); a = self.jack[1:] * mu[1:] * 2 / (n * np.pi); fold = np.zeros(2 * B)
        np.add.at(fold, n % (2 * B), a); Sf = -np.imag(np.fft.fft(fold))[:B + 1]; return self.jack[0] * mu[0] / B + Sf[1:] - Sf[:-1]
    def coef(self, keep):                                        # sum_{b in keep} C[b, :]
        M, B = self.M, self.B; w = np.zeros(B + 2); w[np.asarray(keep) + 1] = 1; d = w[:-1] - w[1:]          # d_j = w_{j-1} - w_j, j=0..B
        F = np.fft.fft(d, 2 * B); n = np.arange(1, M + 1); out = np.empty(M + 1); out[0] = self.jack[0] * len(keep) / B
        out[1:] = self.jack[1:] * 2 / (n * np.pi) * (-np.imag(F[n % (2 * B)])); return out
def mu_of(Lt, x, M):
    T0, T1 = x, Lt @ x; m = np.empty(M + 1); m[0], m[1] = x @ T0, x @ T1
    for k in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; m[k] = x @ T1
    return m
def proj(Lt, x, coef):
    T0, T1 = x, Lt @ x; out = coef[0] * T0 + coef[1] * T1
    for n in range(2, len(coef)): T0, T1 = T1, 2 * (Lt @ T1) - T0; out = out + coef[n] * T1
    return out
def band_imat(Lt, y, mask, p, cnt, Bn, NIT=150, DEC=0.1):
    M = Bn.M; sc = lambda v: np.sqrt(np.maximum(Bn.energies(mu_of(Lt, v, M)), 0) / np.maximum(cnt, 1)); f = y.copy(); T0 = sc(y).max() / p
    for k in range(NIT):
        keep = np.nonzero(sc(f) > T0 * np.exp(-DEC * k))[0]; g = proj(Lt, f, Bn.coef(keep)) if len(keep) else np.zeros(len(y)); f = (1 - mask) * g + y
    return f
def design_w(Lt, Z, Bn, vblock=None, dtype=np.float64):         # per-vertex window peak of the diagonal LDOS (Hutchinson probes Z: N x S)
    N, M, L, wpos = Bn.N, Bn.M, Bn.L, Bn.wpos; vb = vblock or N; w = np.empty(N); rec = (2 * (np.arange(M + 1) > 0) + (np.arange(M + 1) == 0)) * Bn.jack
    for s0 in range(0, N, vb):
        sl = slice(s0, min(N, s0 + vb)); Zs = Z[sl]; T0 = Z; T1 = Lt @ Z; m = np.empty((M + 1, Zs.shape[0]), dtype); m[0] = 1; m[1] = (Zs * T1[sl]).mean(1)
        for k in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; m[k] = (Zs * T1[sl]).mean(1)
        for c0 in range(0, m.shape[1], 64):                      # density on the grid by DCT (rfft of the zero-padded cosine series), block of 64 vertices at a time
            f = m[:, c0:c0 + 64] * rec[:, None]; rho = np.fft.rfft(f, n=2 * L, axis=0).real / np.pi; cs = np.vstack([np.zeros((1, rho.shape[1])), np.cumsum(rho, 0) * (np.pi / L)])
            w[sl.start + c0: sl.start + c0 + f.shape[1]] = (cs[wpos:] - cs[:-wpos]).max(0)
    return w
