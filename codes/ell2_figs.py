"""Figures for Section VI-P (report/figs/*.pdf).  python3 ell2_figs.py
fig_twins     : one RGG, its twin pairs, and one twin eigenvector under a bad and a good uniform mask (graph 65 of the ell2_kappa stream)
fig_twin_rule : the twin rule on a region of the same graph (uniform mask vs twin_full mask), the rule as a schematic, and success of the rules
fig_rule_pred : parameter-free prediction (1-h/N)^K vs observed success
Bars and scatter read the result files ell2_twin_results.txt, ell2_audit_validate_results.txt, ell2_audit_families_results.txt."""
import os, re, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from ell2_common import *
from ell2_twin_audit import twin_classes, hidden, twin_full_mask
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'report', 'figs'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'legend.fontsize': 6.5, 'pdf.fonttype': 42})
BLUE, GRAY, ORG, RED, GRN = '#1f77b4', '#8c8c8c', '#ff7f0e', '#d62728', '#2ca02c'
p, K = 0.4, 30

# ---------------- graph 65 and its masks (same random stream as ell2_kappa.py) ----------------
rng = np.random.default_rng(90_065); G = make_rgg(rng); U, lam, Lt, A, d = basis(G); U2 = U ** 2; mu2 = U2.max(1)
S = rng.choice(N, K, replace=False); pw = probs_from(mu2, .5, p * N); PR = 1 / (U ** 4).sum(0); ms = []
for scheme, pt in (("uniform", np.full(N, p)), ("coherence", pw)):
    for _ in range(4):
        m = (rng.random(N) < pt).astype(float)
        if scheme == "uniform": sv = np.linalg.svd(U[m > 0][:, S], compute_uv=False); ms.append((sv[0] / sv[-1], m, U2.T @ m))
kb, mb, ob = [t for t in ms if t[0] >= 3.5][0]; kg, mg, og = [t for t in ms if t[0] < 2.3][0]
assert abs(kb - 156.4) < 1 and abs(kg - 1.94) < 0.05, (kb, kg)
js = S[np.argmin(ob[S])]; top = np.argsort(-U2[:, js])[:2]; pos = np.array([G.nodes[k]['pos'] for k in range(N)]); E = list(G.edges())
classes = twin_classes(A); twins = sorted({v for c in classes for v in c}); npairs = sum(len(c) - 1 for c in classes)
def edges(a, sel=None, lw=.4, col='#c9c9c9'):
    for u, v in E:
        if sel is None or (sel[u] and sel[v]): a.plot([pos[u, 0], pos[v, 0]], [pos[u, 1], pos[v, 1]], c=col, lw=lw, zorder=1)

# ================= Fig. 1: twins =================
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55)); ctr = pos[top].mean(0); W = 0.14
a = ax[0]; edges(a, lw=.2, col='#e3e3e3'); a.scatter(pos[:, 0], pos[:, 1], s=2, c=GRAY, zorder=2)
a.scatter(pos[twins, 0], pos[twins, 1], s=9, c=ORG, zorder=3); a.scatter(pos[top, 0], pos[top, 1], s=55, facecolors='none', edgecolors=RED, linewidths=1.3, zorder=4)
a.add_patch(Rectangle((ctr[0] - W, max(ctr[1] - W, 0)), 2 * W, min(2 * W, 1 - max(ctr[1] - W, 0)), fill=False, ec=RED, lw=.8, ls='--', zorder=5))
a.set_xlim(-.01, 1.01); a.set_ylim(-.01, 1.01); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
a.set_title(f'(a) an RGG, $N$=500: {npairs} twin dimensions', loc='left'); a.text(.02, .02, 'orange: twin vertices', color=ORG, fontsize=6.5, transform=a.transAxes, bbox=dict(fc='w', ec='none', pad=1))
inwin = (np.abs(pos[:, 0] - ctr[0]) < W) & (np.abs(pos[:, 1] - ctr[1]) < W)
for a, m, k, o, lab in ((ax[1], mb, kb, ob[js], 'b'), (ax[2], mg, kg, og[js], 'c')):
    edges(a, sel=inwin, lw=.5); s = m > 0
    a.scatter(pos[inwin & s, 0], pos[inwin & s, 1], s=26, c=BLUE, zorder=3, label='sampled'); a.scatter(pos[inwin & ~s, 0], pos[inwin & ~s, 1], s=26, facecolors='w', edgecolors=GRAY, linewidths=.8, zorder=3, label='not sampled')
    a.scatter(pos[top, 0], pos[top, 1], s=150, facecolors='none', edgecolors=RED, linewidths=1.5, zorder=4); a.annotate('twin pair', pos[top].mean(0), textcoords='offset points', xytext=(9, 9), color=RED, fontsize=6.5)
    a.set_xlim(ctr[0] - W, ctr[0] + W); a.set_ylim(ctr[1] - W, ctr[1] + W); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.legend(loc='lower right', framealpha=.9)
    a.set_title(f'({lab}) {"bad" if lab == "b" else "good"} mask: {int((m[top] > 0).sum())} of 2 twins sampled\n$\\kappa$={k:.3g}, mask sees {100 * o:.0f}% of the twin eigenvector', loc='left')
plt.tight_layout(pad=.4, rect=[0, 0, 1, .93]); plt.savefig(os.path.join(OUT, 'fig_twins.pdf'), bbox_inches='tight', pad_inches=.03); plt.savefig('/tmp/fig_twins.png', dpi=150, bbox_inches='tight', pad_inches=.03); plt.close()

# ================= Fig. 2: the twin rule =================
cen = np.array([pos[c].mean(0) for c in classes]); W2 = 0.24; best = None
for c0 in cen:                                   # twin classes sit mostly near the boundary: slide the window to stay inside the unit square
    cc = np.clip(c0, W2, 1 - W2); n = int(((np.abs(cen[:, 0] - cc[0]) < W2) & (np.abs(cen[:, 1] - cc[1]) < W2)).sum())
    if best is None or n > best[0]: best = (n, cc)
c0 = best[1]; box = lambda xy: (np.abs(xy[:, 0] - c0[0]) < W2) & (np.abs(xy[:, 1] - c0[1]) < W2)
# the uniform mask shown is the draw (seed 1..60) whose number of hidden dimensions inside the window is closest to its expectation (not a lucky or unlucky one)
inclass = {v: ci for ci, c in enumerate(classes) for v in c}; win_cls = [ci for ci in range(len(classes)) if box(cen[ci][None])[0]]
exp_h = sum(hidden(len(classes[ci]), p) for ci in win_cls)
def hid_dims(m): return sum(max(len(classes[ci]) - int(sum(m[v] > 0 for v in classes[ci])) - 1, 0) for ci in win_cls)
seed = min(range(1, 61), key=lambda sd: (abs(hid_dims((np.random.default_rng(sd).random(N) < p).astype(float)) - exp_h), sd))
mu_ = (np.random.default_rng(seed).random(N) < p).astype(float); mt_ = twin_full_mask(A, p, np.random.default_rng(seed))
fig = plt.figure(figsize=(7.2, 6.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=.30, wspace=.24)
def zoom(a, m, title):
    wv = box(pos); a.set_xlim(c0[0] - W2, c0[0] + W2); a.set_ylim(c0[1] - W2, c0[1] + W2); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
    edges(a, sel=wv, lw=.4, col='#d5d5d5'); nh = 0
    for v in np.where(wv)[0]:
        if v in inclass: continue
        a.scatter(*pos[v], s=9, **(dict(c=BLUE) if m[v] > 0 else dict(facecolors='w', edgecolors='#b5b5b5', linewidths=.6)), zorder=2)
    for ci in win_cls:
        c = classes[ci]; k = int(sum(m[v] > 0 for v in c)); hid = max(len(c) - k - 1, 0); nh += hid > 0
        ang = np.linspace(0, 2 * np.pi, len(c), endpoint=False) + .6
        for t, v in enumerate(c):
            xy = cen[ci] + .0085 * np.array([np.cos(ang[t]), np.sin(ang[t])])
            a.scatter(*xy, s=26, **(dict(c=BLUE) if m[v] > 0 else dict(facecolors='w', edgecolors='k', linewidths=.9)), zorder=4)
        a.add_patch(Circle(cen[ci], .0225, fill=False, ec=(RED if hid else GRN), lw=1.5, zorder=3))
    a.set_title(f'{title}: {nh} of {len(win_cls)} twin classes hide an eigenvector', loc='left'); return nh
a1 = fig.add_subplot(gs[0, 0]); h1 = zoom(a1, mu_, '(a) uniform mask'); a2 = fig.add_subplot(gs[0, 1]); h2 = zoom(a2, mt_, '(b) twin rule')
from matplotlib.lines import Line2D
hs = [Line2D([], [], marker='o', ls='', mfc=BLUE, mec=BLUE, ms=5, label='sampled'), Line2D([], [], marker='o', ls='', mfc='w', mec='k', ms=5, label='twin vertex, not sampled'),
      Line2D([], [], c=RED, lw=1.6, label='ring: twin eigenvector hidden'), Line2D([], [], c=GRN, lw=1.6, label='ring: twin eigenvector visible')]
fig.legend(handles=hs, loc='center', bbox_to_anchor=(0.5, 0.505), ncol=4, frameon=False, fontsize=6.5, columnspacing=1.4, handletextpad=.4)
# (c) schematic
a3 = fig.add_subplot(gs[1, 0]); a3.set_xlim(0, 10); a3.set_ylim(0, 6.4); a3.set_aspect('equal', adjustable='box'); a3.axis('off'); a3.set_title('(c) the rule: from a class of $s$ twins sample $s-1$', loc='left')
def row(y, filled, label, note):
    for t, f in enumerate(filled): a3.add_patch(Circle((.75 + .8 * t, y), .3, fc=BLUE if f else 'w', ec='k' if not f else BLUE, lw=1.1))
    a3.text(4.15, y + .12, label, va='center', fontsize=6.8); a3.text(4.15, y - .45, note, va='center', fontsize=6, color='#555555')
row(5.2, [1, 0], 'pair ($s$=2): sample 1 of 2', '$e_a-e_b$ is seen through one member')
row(3.9, [1, 1, 0], 'triple ($s$=3): sample 2 of 3', 'both class eigenvectors stay visible')
row(2.6, [1, 1, 1, 0], 'quadruple ($s$=4): sample 3 of 4', '$k$ sampled: $\\max(s-k-1,0)$ hidden')
rr = np.random.default_rng(3)
for t in range(5): a3.add_patch(Circle((.75 + .6 * t, 1.25), .2, fc=BLUE if rr.random() < .4 else 'w', ec=BLUE if True else 'k', lw=.8))
a3.text(4.15, 1.37, 'all other vertices: Bernoulli($q$)', va='center', fontsize=6.8); a3.text(4.15, .8, 'forced $T\\approx$15% of $pN$', va='center', fontsize=6, color='#555555')
# (d) success
a4 = fig.add_subplot(gs[1, 1]); res = {}
for line in open(os.path.join(HERE, 'ell2_twin_results.txt')):
    m_ = re.match(r'^(uniform|twin_full|twin|coherence)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', line)
    if m_: res[m_.group(1)] = (float(m_.group(3)), float(m_.group(4)))
names = [('uniform', 'uniform', GRAY), ('twin', 'twin\n(1 per class)', '#98df8a'), ('twin_full', 'twin\n($s-1$ per class)', GRN), ('coherence', 'coherence\n(needs $\\mathbf{U}$)', BLUE)]
for i, (k, lab, col) in enumerate(names):
    v, se = res[k]; a4.bar(i, v, .62, yerr=se, color=col, capsize=2, error_kw=dict(lw=.8)); a4.text(i, v + se + .02, f'{v:.2f}', ha='center', fontsize=7)
a4.set_xticks(range(4)); a4.set_xticklabels([n[1] for n in names], fontsize=6.3); a4.set_ylim(0, 1.12); a4.set_ylabel('IMATGI success (SNR > 30 dB)')
a4.set_title('(d) equal budget (200 samples), 400 paired masks', loc='left'); a4.spines[['top', 'right']].set_visible(False)
plt.savefig(os.path.join(OUT, 'fig_twin_rule.pdf'), bbox_inches='tight'); plt.savefig('/tmp/fig_twin_rule.png', dpi=150, bbox_inches='tight'); plt.close()
print("fig2 window: %d twin classes, expected hidden dims %.1f, seed %d; hidden classes under uniform: %d, under twin rule: %d" % (len(win_cls), exp_h, seed, h1, h2))

# ================= Fig. 3: prediction vs observation =================
pts = []
for line in open(os.path.join(HERE, 'ell2_audit_validate_results.txt')):
    m_ = re.match(r'^K=(\d+),p=([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)', line)
    if m_: pts.append((f'({m_.group(1)},{m_.group(2)})', float(m_.group(3)), float(m_.group(4))))
fam = []
for line in open(os.path.join(HERE, 'ell2_audit_families_results.txt')):
    m_ = re.match(r'^(RGG|BA|ER|WS)\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)', line)
    if m_: fam.append((m_.group(1), float(m_.group(2)), float(m_.group(3))))
fig, a = plt.subplots(figsize=(3.4, 3.1)); a.plot([.3, 1.02], [.3, 1.02], c='k', lw=.7, ls='--', zorder=1); a.fill_between([.3, 1.02], [.23, .95], [.37, 1.09], color='#eeeeee', zorder=0, label=r'$\pm0.07$')
a.scatter([q[1] for q in pts], [q[2] for q in pts], s=26, c=BLUE, zorder=3, label='RGG, 5 settings $(K,p)$')
off = {'(45,0.4)': (-4, 6, 'right'), '(30,0.3)': (4, -10, 'left')}
for q in pts:
    dx, dy, ha = off.get(q[0], (4, -9, 'left')); a.annotate(q[0], (q[1], q[2]), textcoords='offset points', xytext=(dx, dy), fontsize=5.5, color=BLUE, ha=ha)
cm = {'RGG': 'w', 'BA': RED, 'ER': GRN, 'WS': '#9467bd'}
for n_, pr, ob_ in fam: a.scatter(pr, ob_, s=(70 if n_ == 'ER' else 24 if n_ == 'WS' else 34), marker='s', facecolors=cm[n_], edgecolors=(BLUE if n_ == 'RGG' else cm[n_]), linewidths=1, zorder=4, label=f'{n_} ($K$=30, $p$=0.4)')
a.annotate('BA: no failure\nobserved', (fam[1][1], fam[1][2]), textcoords='offset points', xytext=(-38, -26), fontsize=6, color=RED, arrowprops=dict(arrowstyle='-', color=RED, lw=.6))
a.set_xlim(.3, 1.02); a.set_ylim(.3, 1.05); a.set_xlabel(r'predicted success $(1-h/N)^K$, from the twin classes'); a.set_ylabel('observed success (uniform masks)'); a.legend(loc='lower right', fontsize=5.8, framealpha=.95)
a.spines[['top', 'right']].set_visible(False); plt.tight_layout(pad=.4); plt.savefig(os.path.join(OUT, 'fig_rule_pred.pdf')); plt.savefig('/tmp/fig_rule_pred.png', dpi=170); plt.close()
print("done ->", os.path.abspath(OUT))
