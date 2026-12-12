"""Rewrites main.tex for the final RESCUE (rescue2.py): abstract, method (clean-up, growth, second pass), algorithms, TikZ figures, experiments and conclusion.
Every anchor must exist exactly where expected, otherwise the script stops.  Numbers come from tables/numbers.tex (make_tables.py).   python patch_tex.py  (run once on the first-version main.tex)"""
import sys

P = "../main.tex"
L = open(P).read().split("\n")
if any("nmpoolFin" in l for l in L): sys.exit("main.tex is already patched")


def idx(prefix, start=0):
    for i in range(start, len(L)):
        if L[i].startswith(prefix): return i
    raise SystemExit("anchor not found: " + prefix)


def replace_line(prefix, new): i = idx(prefix); L[i:i + 1] = new.split("\n")
def insert_after(prefix, new): i = idx(prefix); L[i + 1:i + 1] = new.split("\n")
def insert_before(prefix, new): i = idx(prefix); L[i:i] = new.split("\n")


def replace_block(start, end, new):
    i = idx(start); j = idx(end, i); L[i:j + 1] = new.split("\n")


# ------------------------------------------------------------------ preamble
insert_after(r"\algrenewcommand{\algorithmicensure}", r"""\input{tables/numbers.tex}  % numbers quoted in the text, written by codes/make_tables.py
\newcommand{\Core}{\textsc{Core}}
\newcommand{\CleanUp}{\textsc{CleanUp}}""")

# ------------------------------------------------------------------ abstract
replace_line("Reconstructing a signal from randomly missing samples", r"""Reconstructing a signal from randomly missing samples when it is sparse in a transform such as the DCT is commonly done with IMAT, an iterative method whose hard threshold decays on a fixed exponential schedule. That schedule is an open-loop clock: its two parameters and the stopping tolerance have to be tuned for every scenario and noise level, and the method has no way to decide that it has found the right support. We propose RESCUE, which replaces the clock by feedback at three levels. Inside the iteration the threshold is proportional to the norm of the current residual, so that its only parameter $\nu$ is dimensionless; conjugate gradients solve the least-squares problem on the support as soon as it repeats, and the iteration stops on the relative change of the coefficients. A clean-up then removes and adds coefficients with F-tests whose level $a\ln(N/s)$ depends only on the current support size $s$ and whose noise variance is estimated from the fit. Finally the fraction $\rho$ of the data energy that the cleaned solution leaves unexplained, an estimate of the noise-to-signal ratio, sets through a smooth step $\beta^\ast(\rho)$ how far the threshold of a second pass is lowered; $\beta^\ast=1$ leaves the first pass unchanged. Neither the sparsity $K$ nor the noise level is an input, and the constants are the same in every experiment. We show that a stationary point of the threshold rule cannot miss only a few coefficients, give the exact condition under which the zero vector is stationary, and obtain from a Bernstein bound on the leakage of the random mask a sufficient condition on $\nu$; this analysis concerns the first pass. In 720 noisy runs of six scenarios with $N=1024$ and input SNR of 40, 20 and 10\,dB, RESCUE ends within 3\,dB of least squares on the true support in \nmpoolFin\% of the runs, against \nmpoolImat\% for IMAT whose parameters were tuned for each scenario and noise level, \nmpoolHtp\% for hard thresholding pursuit and \nmpoolCgiht\% for restarted CGIHT, the last two given the exact $K$ and the noise level; the first version of RESCUE reached \nmpoolOne\%. With about five measurements per nonzero ($p=0.15$, $K=30$) one pass succeeds in \nmhardAPassHi\% of the runs at 40\,dB and RESCUE in \nmhardAFinHi\%, against \nmhardAHtpHi\% for hard thresholding pursuit given $K$ and the noise level; with $K=70$ and $p=0.3$ the figures are \nmhardBPassHi\%, \nmhardBFinHi\% and \nmhardBHtpHi\%. When the first pass is already right the second pass is not run, and the cost is that of one pass (a median of \nmablPFinHi{} to \nmablPFinLo{} transform pairs of the successful runs, from 40 to 10\,dB). In the harder cases the cost grows by a factor of about 3, and hard thresholding pursuit given $K$ and the noise level is cheaper at large $N$. RESCUE succeeds in 12\% to 30\% of the runs of the scenario whose magnitudes span 55\,dB, and at 10\,dB with five or fewer measurements per nonzero no method succeeds. Global convergence is not proved.""")

# ------------------------------------------------------------------ contributions and problem statement
replace_line(r"  \item \emph{Method.}", r"""  \item \emph{Method.} RESCUE (\cref{sec:method}) has no sparsity input and no noise input. It has three levels of feedback: a threshold that follows the residual with conjugate gradients and a relative-change stop (one pass), a clean-up with F-tests and a growth step, and a second pass whose threshold is lowered by a smooth function of the unexplained fraction $\rho$ of the data.""")
replace_line(r"  \item \emph{Analysis.}", r"""  \item \emph{Analysis.} A stationary point of the threshold rule cannot miss only a few coefficients (\cref{thm:stat}); the zero vector is stationary exactly when $\nu\ge\nu_0(\bm y)$ (\cref{prop:nu0}); a Bernstein bound gives a sufficient $\nu$ for one step without false inclusions (\cref{prop:leak}). These results concern the first pass. Global convergence is not proved, and nothing is proved for the clean-up, the growth step or the second pass.""")
replace_line(r"  \item \emph{Evaluation.}", r"""  \item \emph{Evaluation.} Six scenarios, three noise levels, 40 fresh seeds per cell, a baseline set that is given more information than RESCUE, an ablation of every part, scenarios with few measurements per nonzero and with dense sampling, four transforms and $N$ up to $16384$, the cost in transform pairs and in time, and the failure cases (\cref{sec:experiments}).""")
replace_line(r"We keep the setting of \cref{eq:model} and ask for an iteration", r"""We keep the setting of \cref{eq:model} and ask for an iteration that (1) does not need $K$ or the noise level, (2) does not need a hand-set schedule $(T_0,\alpha)$ or a hand-set stopping tolerance, so that the threshold and the stop are derived from quantities that the iteration observes, (3) decides for itself which of the coefficients it has found are real, and (4) does not stop with only a few of the coefficients when there are few measurements per nonzero.""")

# ------------------------------------------------------------------ method: introduction
replace_line("RESCUE replaces the clock of IMAT by a threshold driven by the residual", r"""RESCUE has three levels. A \emph{pass} (\cref{alg:core}) is the iteration itself: a threshold driven by the residual (\cref{sec:ing1}), conjugate gradients on the support when it repeats (\cref{sec:ing2}) and a stop on the relative change of the coefficients (\cref{sec:stop}). A \emph{clean-up} (\cref{alg:prune}) follows each pass: F-tests remove the coefficients that only fit noise (\cref{sec:prune}) and a growth step adds those that the residual still shows (\cref{sec:grow}). The fraction of the data that the cleaned solution leaves unexplained then decides, through a smooth function, whether a second pass with a lower threshold is needed and how low the threshold goes (\cref{sec:second}). \Cref{alg:rescue} gives the complete procedure; \cref{fig:blocks,fig:twopass} compare its structure with IMAT.""")

# dense sampling remark (end of ingredient 1)
insert_before(r"\subsection{Ingredient 2", r"""\begin{remark}[dense sampling, $p>0.5$]\label{rem:dense}
The factor $\sqrt{1-p}$ in $\kappa_\nu$ comes from the leakage of the mask and shrinks with the fraction of missing samples, whereas the noise in the residual does not shrink with it; for $p>0.5$ the threshold $\kappa_\nu\norm{\bm r}$ would then fall below the noise. For $p>0.5$ we replace $\sqrt{1-p}$ by $\sqrt{0.7}$, which is its value at $p=0.3$, where the rule $\kappa_\nu$ was calibrated; for $p\le0.5$ nothing changes. This is an empirical correction without a derivation. It matters in the scenario with $p=0.7$ of \cref{sec:exp-hard}: at 10\,dB the first version, without it, succeeds in no run and the final method in all.
\end{remark}
""")

# ------------------------------------------------------------------ ingredient 4: clean-up
replace_line(r"\subsection{Ingredient 4: Backward Pruning by an F-Test}", r"\subsection{Ingredient 4: Clean-Up by F-Tests}\label{sec:prune}")
insert_after(r"For a coefficient that only fits noise, $F_j$ is of order one", r"""
\paragraph*{A floor for $\hat\sigma^2$.} The residual sum of squares that a CG fit delivers is accurate only to about $(\epsilon_{\mathrm{CG}}\norm{\bm y})^2$, where $\epsilon_{\mathrm{CG}}=10^{-3}$ is the CG tolerance. Without noise $\mathrm{RSS}_s$ is below this accuracy, $\tilde F_j$ below is then a ratio of two numbers of the order of the rounding error, and the batch step is unreliable. We therefore use
\begin{equation}\label{eq:floor}
\hat\sigma^2=\frac{\max\{\mathrm{RSS}_s,\ (\epsilon_{\mathrm{CG}}\norm{\bm y})^2\}}{m-s}.
\end{equation}
The floor is a property of the CG fit, not of the noise level, and changes nothing as soon as the noise is above it.""")
replace_block(r"The procedure has two steps, both using only quantities defined above", r"\end{enumerate}", r"""The procedure has two steps, both using only quantities defined above (\cref{alg:prune}).
\begin{enumerate}
  \item \emph{Batch step, repeated.} All coefficients with $\tilde F_j=\dfrac{(m/N)\,x_j^2}{\hat\sigma^2}\le a\ln(N/s)$ are removed at once and the rest is refitted. The step is repeated with the new $s$ and $\hat\sigma^2$ until nothing is removed. Here $\tilde F_j$ replaces $\Delta_j$ by $p\,x_j^2$, which is the value for orthogonal columns of unit scaled norm $p$, so it is exact only for nearly orthogonal columns. The batch step is a heuristic for saving transforms; the exact step that follows decides.
  \item \emph{Exact backward step, gated.} Repeatedly remove the coefficient of smallest magnitude, refit by CG started from the previous solution, compute $F=(\mathrm{RSS}_{s-1}-\mathrm{RSS}_s)/\hat\sigma^2$ and stop at the first removal with $F>\min\{a\ln(N/s),60\}$; that removal is not kept. The step is skipped when the weakest coefficient already has $\tilde F_j>5\,a\ln(N/s)$, since the first removal would then be rejected at the price of one refit. A gate at 5 gave the same outcomes as no gate on a confirmation set and saves about $8\%$ of the transforms.
\end{enumerate}""")

# ------------------------------------------------------------------ ingredients 5 and 6, figures for the second pass
insert_after(r"The residual sum of squares needs no further transform", r"""
\subsection{Ingredient 5: Growth}\label{sec:grow}
The F-tests only remove coefficients. After them, the support may still miss coefficients that the residual shows. For the cleaned $\bm c$ and $\bm r=\bm y-\bm A\bm c$, every $j\notin S$ with $|(\bm A^\hermition\bm r)_j|>\beta\,\kappa_\nu\norm{\bm r}$ is added ($\beta=1$ in the first pass, see \cref{sec:second} for the second), the coefficients are refitted, and the clean-up is applied again; this is repeated at most three times and stops when the support does not change. The intended reason is that the removal of false coefficients lowers the leakage that inflated $\norm{\bm r}$, so that the same threshold rule now passes coefficients that it did not pass before. We did not test this mechanism directly; what \cref{sec:exp-ablation} measures is the effect, which is concentrated in S1c, the scenario with the largest dynamic range.

\subsection{Ingredient 6: A Second Pass Whose Threshold Follows the Unexplained Fraction}\label{sec:second}
\paragraph*{Why one pass can stall.} The threshold $\kappa_\nu\norm{\bm r}$ is high while $\norm{\bm r}$ is high. With few measurements per nonzero the first pass may stop with only a few coefficients; the residual still holds the energy of all the others, the threshold stays above them, and the clean-up cannot add what the threshold does not admit.

\paragraph*{The unexplained fraction.} After the clean-up of the first pass let
\begin{equation}\label{eq:rho}
\rho=\frac{\mathrm{RSS}}{\norm{\bm y}^2}\in[0,1]
\end{equation}
with the RSS of the last CG fit, so no additional transform is needed. It is the share of the data energy that the solution does not explain, and for a correct support it estimates $\hat\sigma^2(m-s)/\norm{\bm y}^2$, a noise-to-signal ratio, without a noise level as input. Empirically it is bimodal (\cref{fig:rho}a): among \nmrhoN{} problems, \nmrhoLow{} have $\rho<0.3$, \nmrhoHigh{} have $\rho>0.6$ and \nmrhoMid{} lie in between. In the first group the one-pass solution is as good as the noise allows; in the second it explains less than $40\%$ of the data.

\paragraph*{A smooth step.} The threshold of the second pass is multiplied by
\begin{equation}\label{eq:bstar}
\beta^\ast(\rho)=1-(1-\beta_{\min})\,S\!\Bigl(\operatorname{clip}\bigl(\tfrac{\rho-0.3}{0.3},0,1\bigr)\Bigr),\qquad S(x)=3x^2-2x^3,\qquad\beta_{\min}=0.5,
\end{equation}
that is, by $1$ for $\rho\le0.3$, by $\beta_{\min}$ for $\rho\ge0.6$ and by a cubic Hermite interpolation in between (\cref{fig:rho}b). The function is continuous and has a continuous derivative; there is no threshold on the data at which a different procedure starts. The values $0.3$ and $0.6$ are arbitrary: no problem of the data in \cref{fig:rho} lies between them, so any other transition region inside $(0.1,0.7)$ would have given the same decisions. A step $\mathbb 1[\rho>0.5]$ gave the same outcomes on 2160 problems, and the smooth form is preferred for its continuity.

\paragraph*{The second pass.} Pass 2 runs \cref{alg:core} with $\beta^\ast$: the threshold is $\tau_i=\lambda\kappa_\nu\max\{\beta^\ast,e^{-0.1(i-1)}\}\norm{\bm r}$, so the iteration starts as the first pass and reaches $\beta^\ast\kappa_\nu\norm{\bm r}$ after about $10\ln(1/\beta^\ast)$ iterations, as in IMAT's decay but only down to a floor and driven by the residual; the support is capped at $m/2$ coefficients (the largest $|u_j|$), which keeps the least-squares problems well conditioned; the stop is checked once $\beta_i$ has reached $\beta^\ast$; and the clean-up uses the growth threshold $\beta^\ast\kappa_\nu\norm{\bm r}$. Its result is the output: there is no selection between the two passes, which did not improve the outcomes in our tests. For $\beta^\ast=1$ pass 2 is the first pass and nothing is recomputed.

\paragraph*{Why a lowered threshold is used only with the clean-up and the cap.} A threshold $\beta\kappa_\nu\norm{\bm r}$ with $\beta<1$ corresponds to $\beta\nu$, which is below the sufficient value of \cref{prop:leak}, so false inclusions are no longer excluded; the F-tests have to remove them. In exploratory runs a lowered threshold from the first iteration on, in every problem, without the cap, raised the cost about fivefold and lowered the success in easy scenarios (probably because supports of hundreds of coefficients leave too little redundancy for the F-test), which is why $\beta^\ast$ depends on $\rho$.
""")

# ------------------------------------------------------------------ algorithms: Core, CleanUp, RESCUE
i0 = idx(r"\caption{RESCUE}\label{alg:rescue}") - 1
assert L[i0] == r"\begin{algorithm}[!t]", L[i0]
i1 = idx(r"\caption{\textsc{Prune}", i0); j = idx(r"\end{algorithm}", i1)
L[i0:j + 1] = r"""\begin{algorithm}[!t]
\caption{\Core: one pass of the threshold iteration with lowering factor $\beta^\ast$}\label{alg:core}
\begin{algorithmic}[1]
\Require $\bm{y}$, $\bm{A}$, $p$, $\beta^\ast\in(0,1]$ ($\beta^\ast=1$: first pass); constants $\lambda=1$, $\nu=1$, $\epsilon_{\mathrm{stop}}=0.01$, $n_{\mathrm{CG}}=30$
\Ensure $\bm{c}$
\State $\bm{c}_0\gets \bm{0}$, \quad $S_0\gets\emptyset$, \quad $\kappa_\nu\gets\nu\sqrt{2\ln N}\sqrt{(1-p)/N}$ \Comment{for $p>0.5$: $\sqrt{0.7}$ replaces $\sqrt{1-p}$}
\For{$i=1,2,\dots$}
  \State $\bm{r}\gets \bm{y}-\bm{A}\bm{c}_{i-1}$; \quad $\beta_i\gets\max\{\beta^\ast,\,e^{-0.1(i-1)}\}$
  \State $\tau_i\gets\lambda\,\kappa_\nu\,\beta_i\,\norm{\bm{r}}$ \Comment{closed loop}
  \State $\bm u\gets\bm c_{i-1}+\lambda\bm A^\hermition\bm r$; \quad $\bm{c}_i\gets\Hs_{\tau_i}(\bm u)$
  \If{$\beta^\ast<1$ \textbf{and} $|\supp(\bm c_i)|>m/2$} keep the $\lfloor m/2\rfloor$ largest $|u_j|$ \Comment{cap} \EndIf
  \State $S_i\gets\supp(\bm c_i)$
  \If{$S_i=S_{i-1}$ \textbf{and} not yet solved on $S_i$}
    \State $(\bm{c}_i)_{S_i}\gets\mathrm{CG}\big(\bm{F}_{S_i},\,\bm{A}_{S_i}^\hermition\bm{y},\,(\bm{c}_i)_{S_i},\,n_{\mathrm{CG}}\big)$ \Comment{CG}
  \EndIf
  \If{$\beta_i=\beta^\ast$ \textbf{and} $\norm{\bm c_i-\bm c_{i-1}}<\epsilon_{\mathrm{stop}}\,\norm{\bm y}/\sqrt p$} \textbf{break} \Comment{stop}
  \EndIf
\EndFor
\State \Return $\bm c_i$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}[!t]
\caption{\CleanUp: F-tests with a floored $\hat\sigma^2$, gated exact removal and growth, without $K$ and $\sigma$}\label{alg:prune}
\begin{algorithmic}[1]
\Require $\bm c$, $\bm y$, $\bm A$, $\beta^\ast$; constants $a=5$, $\epsilon_{\mathrm{CG}}=10^{-3}$
\Ensure $\hat{\bm c}$ and its residual sum of squares
\State fit $\bm x_S$ on $S=\supp(\bm c)$ by CG; $s\gets|S|$
\Repeat \Comment{batch step}
  \State $\hat\sigma^2\gets\max\{\mathrm{RSS}_s,(\epsilon_{\mathrm{CG}}\norm{\bm y})^2\}/(m-s)$; \quad $D\gets\{j\in S:\ (m/N)\,x_j^2/\hat\sigma^2\le a\ln(N/s)\}$
  \If{$D\ne\emptyset$ \textbf{and} $D\ne S$} $S\gets S\setminus D$; refit on $S$ \EndIf
\Until{nothing was removed}
\If{$\min_{j\in S}(m/N)\,x_j^2/\hat\sigma^2\le5\,a\ln(N/s)$} \Comment{exact backward step, gated}
  \While{$|S|>1$}
    \State $j\gets\arg\min_{k\in S}|x_k|$; refit on $S\setminus\{j\}$ from the current solution
    \State $F\gets(\mathrm{RSS}_{|S|-1}-\mathrm{RSS}_{|S|})/\hat\sigma^2$
    \If{$F>\min\{a\ln(N/|S|),\,60\}$} \textbf{break} \Comment{first rejected removal: keep $j$}
    \EndIf
    \State $S\gets S\setminus\{j\}$; update $\hat\sigma^2$ by \cref{eq:floor}
  \EndWhile
\EndIf
\For{up to three rounds} \Comment{growth}
  \State $\bm r\gets\bm y-\bm A\bm x_S$; \quad $G\gets\{j\notin S:\ |(\bm A^\hermition\bm r)_j|>\beta^\ast\kappa_\nu\norm{\bm r}\}$
  \If{$G=\emptyset$} \textbf{break} \EndIf
  \State $S\gets S\cup G$; refit; repeat the batch and the exact step; \textbf{break} if $S$ did not change
\EndFor
\State \Return $\bm x_S$ placed on $S$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}[!t]
\caption{RESCUE}\label{alg:rescue}
\begin{algorithmic}[1]
\Require $\bm y$, $\bm A$, $p$; $\beta_{\min}=0.5$, transition region $(0.3,0.6)$, and the constants of \cref{alg:core,alg:prune}
\Ensure $\hat{\bm c}$
\State $\bm c_1\gets\Core(1)$; \quad $\hat{\bm c}_1\gets\CleanUp(\bm c_1;1)$ \Comment{pass 1}
\State $\rho\gets\mathrm{RSS}(\hat{\bm c}_1)/\norm{\bm y}^2$; \quad $\beta^\ast\gets\beta^\ast(\rho)$ by \cref{eq:bstar}
\State $\bm c_2\gets\Core(\beta^\ast)$; \quad $\hat{\bm c}\gets\CleanUp(\bm c_2;\beta^\ast)$ \Comment{pass 2; for $\beta^\ast=1$ this is $\hat{\bm c}_1$ and nothing is recomputed}
\State \Return $\hat{\bm c}$
\end{algorithmic}
\end{algorithm}""".split("\n")

# ------------------------------------------------------------------ figures
i = idx(r"\node[anchor=west,font=\small\bfseries] at (-0.5,2.6) {(b) RESCUE};"); L[i] = L[i].replace("(b) RESCUE}", "(b) RESCUE, one pass}")
i = idx(r"\node[cgb] (b7)"); L[i] = L[i].replace(r"\textsc{Prune}\\[-1pt]{\scriptsize F-test}", r"clean-up\\[-1pt]{\scriptsize F-tests, growth}")
i = idx(r"\caption{Block diagrams.")
L[i] = r"\caption{Block diagrams. (a) IMAT: the threshold is a function of the iteration counter. (b) One pass of RESCUE: the threshold is proportional to the residual norm (dashed arrow from the data step), conjugate gradients run on the support when it repeats, the iteration stops on the relative change of the coefficients, and a clean-up removes coefficients by F-tests and adds those that the residual shows. \Cref{fig:twopass} shows how one or two such passes are combined.}\label{fig:blocks}"
j = idx(r"\end{figure}", i)
L[j + 1:j + 1] = r"""
\begin{figure}[!t]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  blk/.style={draw,rounded corners,fill=blue!6,font=\small,align=center,inner sep=3pt,minimum height=8mm},
  cgb/.style={draw,rounded corners,fill=green!10,font=\small,align=center,inner sep=3pt,minimum height=8mm},
  dec/.style={draw,rounded corners,fill=orange!15,font=\small,align=center,inner sep=3pt,minimum height=8mm},
  >=Stealth]
\node (y) at (0,0) {$\bm y,\bm A$};
\node[blk] (p1) at (2.2,0) {pass 1\\[-1pt]{\scriptsize $\Core(1)$}};
\node[cgb] (c1) at (5.1,0) {clean-up\\[-1pt]{\scriptsize F-tests, growth}};
\node[dec] (rho) at (8.4,0) {$\rho=\mathrm{RSS}/\norm{\bm y}^2$\\[-1pt]{\scriptsize unexplained fraction}};
\node[dec] (bs) at (12.0,0) {$\beta^\ast(\rho)$\\[-1pt]{\scriptsize smooth step \cref{eq:bstar}}};
\node[blk,text width=5.6cm] (p2) at (12.0,-2.7) {pass 2: $\Core(\beta^\ast)$\\[-1pt]{\scriptsize $\beta_i=\max\{\beta^\ast,e^{-0.1(i-1)}\}$, support $\le m/2$}};
\node[cgb,text width=3.6cm] (c2) at (6.4,-2.7) {clean-up\\[-1pt]{\scriptsize growth at $\beta^\ast\kappa_\nu\norm{\bm r}$}};
\node (out) at (2.2,-2.7) {$\hat{\bm c}$};
\draw[->] (y) -- (p1); \draw[->] (p1) -- (c1); \draw[->] (c1) -- (rho); \draw[->] (rho) -- (bs);
\draw[->] (bs.south) -- (p2.north); \draw[->] (p2) -- (c2); \draw[->] (c2) -- (out);
\draw[->,dashed] (c1.south) -- ++(0,-1.0) -| (out.north); \node[font=\scriptsize,anchor=north west,align=left] at (2.35,-1.45) {$\beta^\ast=1$ ($\rho\le0.3$):\\ pass 2 is not run, $\hat{\bm c}=\hat{\bm c}_1$};
\end{tikzpicture}}
\caption{RESCUE. The first pass is the iteration of \cref{fig:blocks}(b). The unexplained fraction $\rho$ of its cleaned solution, an estimate of the noise-to-signal ratio, sets $\beta^\ast\in[\beta_{\min},1]$ through the smooth step of \cref{eq:bstar}; the threshold of the second pass is lowered by $\beta^\ast$, with a cap on the support, and its clean-up removes the coefficients that the lower threshold let in. For $\beta^\ast=1$ the second pass would repeat the first and is not run.}\label{fig:twopass}
\end{figure}

\begin{figure}[!t]
\centering
\input{tables/fig_rho.tex}
\caption{(a) Distribution of $\rho$ after pass 1 (\nmrhoN{} problems: the six scenarios and three harder ones of \cref{sec:exp-hard}, noise-free and 40, 20, 10\,dB, 60 seeds each; heights on a log scale, counts above the bars). No problem has $\rho$ between $0.3$ and $0.6$. (b) The smooth step $\beta^\ast(\rho)$ of \cref{eq:bstar}.}\label{fig:rho}
\end{figure}""".split("\n")

# ------------------------------------------------------------------ remarks
replace_block(r"\begin{remark}[pruning is optional]", r"\end{remark}", r"""\begin{remark}[no switch and no flag]\label{rem:flag}
The first version of RESCUE had a Boolean flag that switched the pruning on or off. The final method has no flag: the clean-up belongs to every pass, since a pass alone stops with noise coefficients in the support and before the coefficients have converged (\cref{sec:exp-ablation}), and the second pass is a function of $\rho$ only. The threshold schedule of the second pass is a continuous function of $\rho$, so that a small error in $\rho$ changes the threshold only slightly; we do not claim that the support returned is a continuous function of $\rho$.
\end{remark}""")
replace_line(r"The constants $\lambda=1$, $\nu=1$, $\epsilon_{\mathrm{stop}}=0.01$, $n_{\mathrm{CG}}=30$ and $a=5$ do not depend on", r"""The constants $\lambda=1$, $\nu=1$, $\epsilon_{\mathrm{stop}}=0.01$, $n_{\mathrm{CG}}=30$, $a=5$, $\epsilon_{\mathrm{CG}}=10^{-3}$, the gate $5$, the cap $60$, the three growth rounds, $\beta_{\min}=0.5$, the transition region $(0.3,0.6)$, the decay $0.1$ and the cap $m/2$ do not depend on $K$, on $\sigma$ or on the scenario. The level $a\ln(N/s)$ uses the size $s$ of the support that is currently being tested, which the iteration knows, and not $K$; the factor $\beta^\ast$ uses $\rho$, which is computed from the data and the solution, and not $\sigma$. The sampling density $p=m/N$ is known.""")

# ------------------------------------------------------------------ analysis: scope
insert_after("Unless stated otherwise the data are noise-free", r"""
\paragraph*{Scope.} The analysis concerns the first pass up to its stop, that is, \cref{alg:core} with $\beta^\ast=1$. It says nothing about the clean-up, the growth step or the second pass. In the second pass the threshold corresponds to $\beta^\ast\nu$, which can be below the sufficient value of \cref{prop:leak}; false inclusions are then possible, and the clean-up is what removes them.""")

# ------------------------------------------------------------------ experiments
insert_after("All methods were implemented in Python with NumPy", r"""
\paragraph*{Versions of the method.} \emph{RESCUE} is the final method (\cref{alg:rescue}). \emph{RESCUE-1} is the first version: one pass of \cref{alg:core} with $\beta^\ast=1$ followed by an F-test pruning with a single batch step, the exact step without the gate, a CG tolerance of $10^{-9}$ in the pruning, no floor for $\hat\sigma^2$, no growth and, for $p>0.5$, the unchanged $\kappa_\nu$. The studies of unknown $K$, of $\nu$, of the pruning constant $a$ and of complex matrices (\cref{sec:exp-K,sec:exp-nu,sec:exp-a,sec:exp-complex}) were run with RESCUE-1, before the clean-up, the growth step and the second pass existed, and call it RESCUE; they were not repeated. The first column of \cref{tab:wrongk} is the exception: it is the final method. The new parts are evaluated in \cref{sec:exp-main,sec:exp-ablation,sec:exp-hard,sec:exp-gen,sec:exp-cost}.""")
replace_line(r"\paragraph*{Seeds.}", r"""\paragraph*{Seeds.} The main comparison uses 40 seeds per cell (seeds $20000$ to $20039$), and the study of $\nu$ uses 20 of them. The study of the pruning constant uses seeds from 30000. The parameters of the IMAT baseline were chosen on separate seeds (100 to 107). The scenarios of \cref{sec:exp-hard} use the same 40 seeds as the main comparison; the other transforms (\cref{sec:exp-gen}) use seeds from 140000 (30 per cell, 10 for $N=4096$), the distribution of $\rho$ seeds from 127000 (60 per cell) and the timings seeds from 150000. The clean-up, the growth step and the second pass were designed in exploratory runs on seeds from 109000 on, on the scenarios of \cref{tab:scen} and of \cref{sec:exp-hard} but never on seeds 20000 to 20039; their constants were therefore chosen on the same scenario families as the ones in which they are reported, though on other seeds (\cref{sec:limits}).""")
replace_line(r"  \item \textbf{RESCUE}: ", r"""  \item \textbf{RESCUE}: \cref{alg:rescue} with $\nu=1$, $\lambda=1$, $\epsilon_{\mathrm{stop}}=0.01$, $a=5$, at most 150 iterations per pass, and the constants of \cref{rem:noK}. Nothing is tuned for a scenario or a noise level.
  \item \textbf{RESCUE-1}: the first version (see above), with the results of the first draft of this paper.""")
replace_line(r"  \item \textbf{Ablation}:", r"""  \item \textbf{Ablation}: ``threshold + stop'' (no CG, no clean-up; from the runs of RESCUE-1), ``+ CG'' (\cref{alg:core} with $\beta^\ast=1$), ``+ clean-up'' (floored batch step and gated exact step, no growth), ``+ growth'' (one pass: \cref{alg:rescue} with $\beta_{\min}=1$) and RESCUE.""")

replace_line(r"\Cref{tab:main} gives success and cost in every cell.", r"""\Cref{tab:main} gives success and cost in every cell. Pooled over the 18 cells (720 runs per method) RESCUE succeeds in \nmpoolFin\% of the runs, RESCUE-1 in \nmpoolOne\%, tuned IMAT in \nmpoolImat\%, HTP with the exact $K$ and $\sigma$ in \nmpoolHtp\% and CGIHT-R in \nmpoolCgiht\%. Without S1c, which is a limitation of all methods (below), the figures are \nmpoolNoCFin\%, \nmpoolNoCOne\%, \nmpoolNoCImat\%, \nmpoolNoCHtp\% and \nmpoolNoCCgiht\%. In the paired comparison over the 720 runs RESCUE succeeds where tuned IMAT fails in \nmwinImat{} runs and fails where it succeeds in \nmloseImat; against HTP the counts are \nmwinHtp{} and \nmloseHtp, against CGIHT-R \nmwinCgiht{} and \nmloseCgiht, and against RESCUE-1 \nmwinOne{} and \nmloseOne. The second pass runs only in S1b (in 41 of its 120 runs, and in none of the 600 runs of the other five scenarios); there it turns 13 failures of the first pass into successes and no success into a failure.""")
replace_line(r"\caption{Success rate (\%) / median transform pairs of the successful runs, 40 seeds per cell.", r"""\caption{Success rate (\%) / median transform pairs of the successful runs, 40 seeds per cell. IMAT parameters were tuned for every cell; HTP and CGIHT-R were given the exact $K$ and $\sigma$; RESCUE-1 (first version) and RESCUE use fixed constants and no side information. ``--'': no successful run.}\label{tab:main}""")
replace_line(r"\paragraph*{What the table shows.}", r"""\paragraph*{What the table shows.} (i) In the scenarios with comparable magnitudes (S1a, S1b, S3a, S3b, S4) RESCUE succeeds in all 40 runs of every cell at 40 and 20\,dB except S3a at 20\,dB (98\%); HTP given $K$ and $\sigma$ does the same, whereas tuned IMAT does not (S1b at 20\,dB 0\%, S3a at 20\,dB 65\%, S4 at 20\,dB 55\%). (ii) At 10\,dB RESCUE is ahead of HTP in S1a (100\% against 65\%), S3a (82\% against 28\%), S3b (100\% against 65\%) and S4 (75\% against 35\%). (iii) The cost has fallen against RESCUE-1: S1a at 40\,dB needs a median of 20 pairs instead of 48. RESCUE is cheaper than tuned IMAT in S1a at 40 and 20\,dB (20 and 28 pairs against 43 and 40), tuned IMAT is cheaper at 10\,dB (29 against 46) and in S3b at 20 and 10\,dB (23 and 20 against 27 and 42). HTP given $K$ and $\sigma$ needs 14 pairs in S1a, 1.4 to 2 times fewer than RESCUE at 40 and 20\,dB. (iv) S1b at 10\,dB is a failure for all (RESCUE 15\%, RESCUE-1 12\%, tuned IMAT and HTP 0\%). (v) S1c is a failure for all methods (RESCUE 12\%, 28\% and 30\% at 40, 20 and 10\,dB; tuned IMAT 0\%, 15\%, 28\%; HTP 2\%, 2\%, 0\%; CGIHT-R 2\%, 0\%, 0\%); see \cref{sec:limits}.""")
replace_line(r"\paragraph*{About the 3\,dB criterion.}", r"""\paragraph*{About the 3\,dB criterion.} HTP and CGIHT-R stop on a discrepancy rule and finish typically at the edge of the 3\,dB window (the median gap of CGIHT-R with the exact $K$ is 3.5\,dB). With a window of 6\,dB the pooled success is \nmpoolSixFin\% for RESCUE, \nmpoolSixOne\% for RESCUE-1, \nmpoolSixImat\% for IMAT, \nmpoolSixHtp\% for HTP and \nmpoolSixCgiht\% for CGIHT-R, so the ranking is unchanged.""")

replace_line(r"\subsection{Ablation of the Four Parts}", r"\subsection{Ablation of the Parts}\label{sec:exp-ablation}")
replace_line(r"\Cref{tab:abl} adds the parts one at a time.", r"""\Cref{tab:abl} adds the parts one at a time. The residual-scaled threshold with the relative-change stop alone stops before the coefficients have converged, so the result is more than 3\,dB from least squares (0\% at 40\,dB). Adding CG raises the success to \nmablCoreHi\%, \nmablCoreMid\% and \nmablCoreLo\% at 40, 20 and 10\,dB at a median of \nmablPCoreHi{} to \nmablPCoreLo{} pairs. The clean-up raises it to \nmablCleanHi\%, \nmablCleanMid\% and \nmablCleanLo\% at \nmablPCleanHi{} to \nmablPCleanLo{} pairs, the largest gain being at 10\,dB, where the stopped support contains noise coefficients. This is the success of the pruning of RESCUE-1 (\nmablOneHi\%, \nmablOneMid\% and \nmablOneLo\%) at about half of its cost (\nmablPOneHi{} to \nmablPOneLo{} pairs); in separate runs the saving came from the looser CG tolerance in the pruning ($10^{-3}$ instead of $10^{-9}$, half the cost with the same success) and from the gate (about 8\%), and the floor of \cref{eq:floor} raised the share of exact supports without noise from 71\% to 81\% when the exact step is omitted. Growth adds \nmablPassHi\% against \nmablCleanHi\% at 40\,dB and nothing at 20 and 10\,dB, and the gain is in S1c (0\% to 12\% at 40\,dB). The second pass raises the success to \nmablFinHi\%, \nmablFinMid\% and \nmablFinLo\% at \nmablPFinHi{} to \nmablPFinLo{} pairs; as in \cref{sec:exp-main} it acts only in S1b. Over all 720 runs the mean cost is \nmmeanPairsCore{} pairs for the CG core, \nmmeanPairsPass{} for one pass, \nmmeanPairsFin{} for RESCUE and \nmmeanPairsOne{} for RESCUE-1.""")
replace_line(r"\caption{Ablation: success (\%) and median pairs of successful runs", r"""\caption{Ablation: success (\%) and median pairs of successful runs, pooled over the six scenarios (240 runs per noise level). The last row is the first version for reference.}\label{tab:abl}""")

# new subsections before "Unknown Sparsity"
insert_before(r"\subsection{Unknown Sparsity}", r"""\subsection{Few Measurements per Nonzero and Dense Sampling}\label{sec:exp-hard}
The six scenarios have $m/K$ between 4.8 and 10. We add three scenarios with flat magnitudes, $N=1024$ and the same 40 seeds: $p=0.15$ and $K=30$ ($m/K\approx5.1$), $p=0.3$ and $K=70$ ($m/K\approx4.4$), and $p=0.7$ with $K=30$ (dense sampling). \Cref{tab:hard} and \cref{fig:hard} give the results. These scenarios were used while the second pass and the rule for $p>0.5$ were developed, on other seeds; the seeds are new, the scenarios are not.

\begin{table}[!t]
\centering\small
\caption{Success rate (\%) / median transform pairs of the successful runs, 40 seeds per cell. ``One pass'' is \cref{alg:rescue} without the second pass. HTP and CGIHT-R were given the exact $K$ and $\sigma$.}\label{tab:hard}
\input{tables/hard.tex}
\end{table}

\begin{figure}[!t]
\centering
\input{tables/fig_hard.tex}
\caption{Success (\%) in the three harder scenarios at 40 and 20\,dB (the data of \cref{tab:hard}). At 10\,dB no method succeeds in the first two scenarios.}\label{fig:hard}
\end{figure}

\paragraph*{What the table shows.} (i) With about five or fewer measurements per nonzero, one pass and RESCUE-1 stop with too few coefficients: at 40\,dB they succeed in \nmhardAPassHi\% of the runs for $p=0.15$ and in \nmhardBPassHi\% for $K=70$, and RESCUE in \nmhardAFinHi\% and \nmhardBFinHi\%. At 20\,dB the figures are \nmhardAPassMid\% and \nmhardBPassMid\% against \nmhardAFinMid\% and \nmhardBFinMid\%. (ii) HTP and CGIHT-R, given $K$ and $\sigma$, reach \nmhardAHtpHi\% and \nmhardACgihtHi\% for $p=0.15$ and \nmhardBHtpHi\% and \nmhardBCgihtHi\% for $K=70$ at 40\,dB; RESCUE without that information is in the same range, below them for $p=0.15$ and above them for $K=70$. (iii) At 10\,dB no method succeeds in either scenario. (iv) For $p=0.7$ one pass and RESCUE succeed in all runs at all three noise levels (\nmhardCPassHi\%, \nmhardCPassMid\% at 40 and 20\,dB), RESCUE-1 fails at 10\,dB (0\%) and CGIHT-R, given $K$ and $\sigma$, at 40 and 20\,dB (\nmhardCCgihtHi\% and \nmhardCCgihtMid\%); the effect at 10\,dB is that of the rule for $p>0.5$ (\cref{rem:dense}). (v) The cost of RESCUE in the first two scenarios is higher: a mean of \nmhardMeanPairsFin{} pairs per run over the 40 and 20\,dB cells of this table, against \nmhardMeanPairsPass{} for one pass and \nmhardMeanPairsHtp{} for HTP.

\subsection{Other Transforms and Larger $N$}\label{sec:exp-gen}
\Cref{tab:gen} repeats the hard case ($p=0.15$ and $K=30$, with $K=120$ for $N=4096$, flat magnitudes) with the DCT, the discrete Hartley transform, the Walsh-Hadamard transform and a random orthogonal matrix at $N=1024$, and with the DCT at $N=4096$. In the easy case ($p=0.3$) one pass and RESCUE succeed in all runs of all five settings at 40 and 20\,dB, and in 97\% to 100\% at 10\,dB, at the same cost (about 21 pairs, \cref{tab:cost}); HTP given $K$ and $\sigma$ succeeds there in 97\% (100\% for $N=4096$) at 40 and 20\,dB, and in 60\% to 83\% at 10\,dB for $N=1024$ and 70\% for $N=4096$. In the hard case the second pass raises the success in every setting from 0\%--20\% to 60\%--100\%, in the range of HTP; at 10\,dB every setting has 0\% except one run in 30 for the random matrix. The numbers of seeds are small (30 per cell, 10 for $N=4096$), so the differences between the bases in the table are within the sampling error of about 9 percentage points.

\begin{table}[!t]
\centering\small
\caption{Hard case ($p=0.15$, flat magnitudes). Success (\%): one pass / \textbf{RESCUE} / HTP given $K$ and $\sigma$. Noise-free column: exact support recovered. Seeds per cell as stated; $K=30$ ($K=120$ for $N=4096$).}\label{tab:gen}
\input{tables/gen.tex}
\end{table}

\subsection{Computational Cost}\label{sec:exp-cost}
All timings are for one CPU core, Python with NumPy and SciPy, data generation excluded, runs in sequence. One pair is one application of $\bm A$ and one of $\bm A^\hermition$. In the seven easier scenarios at $N=1024$ (25 seeds, four noise levels including noise-free) one pass takes on average \nmcostMainA{} ms (\nmcostMainPA{} pairs), RESCUE \nmcostMainR{} ms (\nmcostMainPR{} pairs, a factor \nmcostMainRatio) and HTP given $K$ and $\sigma$ \nmcostMainH{} ms (\nmcostMainPH{} pairs); the second pass runs in \nmcostMainSec\% of the runs. In the two harder scenarios the second pass runs in \nmcostWeakSec\% of the runs and the means are \nmcostWeakA{} ms for one pass, \nmcostWeakR{} ms for RESCUE (factor \nmcostWeakRatio) and \nmcostWeakH{} ms for HTP (\nmcostWeakPA, \nmcostWeakPR{} and \nmcostWeakPH{} pairs). The longest run of RESCUE took \nmcostMainMax{} ms. \Cref{tab:cost} shows how the cost scales: in the easy case it equals one pass, about 21 pairs for $N$ from 1024 to 16384, and the time per pair is the same for all methods in a setting. In the hard case RESCUE takes 2.6 to 3.4 times the pairs of one pass; at $N=1024$ it is as expensive as HTP (146 against 213 pairs), but HTP given $K$ and $\sigma$ is cheaper at $N=4096$ (56 against 170) and $N=16384$ (63 against 356). The timings at $N=16384$ rest on 3 seeds per noise level and are indicative only. Memory was not measured.

\begin{table}[!t]
\centering\small
\caption{Mean cost of one pass, RESCUE and HTP (given $K$ and $\sigma$), 40\,dB, 20\,dB and noise-free pooled, flat magnitudes, $K=30,\,120,\,480$ for $N=1024,\,4096,\,16384$. ``dense'' is a random orthogonal matrix. Seeds: 12 ($N=1024$), 8 ($N=4096$), 3 ($N=16384$).}\label{tab:cost}
\input{tables/cost.tex}
\end{table}
""")

# notes at the start of the studies that used RESCUE-1
insert_after(r"\subsection{Unknown Sparsity}", r"This section compares the final RESCUE with CGIHT-R.")
insert_after(r"\subsection{The Threshold Parameter $\nu$}", r"The runs of this subsection use RESCUE-1 (called RESCUE here).")
insert_after(r"\subsection{The Pruning Constant $a$}", r"The runs of this subsection use RESCUE-1 (called RESCUE here).")
insert_after(r"\subsection{Complex Sensing Matrices and Few Measurements per Nonzero (Preliminary)}", r"All runs of this subsection use RESCUE-1 (called RESCUE here); the final method was not run on complex models.")

# ------------------------------------------------------------------ limitations and conclusion
replace_line(r"  \item \textbf{Large dynamic range.}", r"""  \item \textbf{Large dynamic range.} In S1c RESCUE succeeds in 12\%, 28\% and 30\% of the runs at 40, 20 and 10\,dB (RESCUE-1: 0\%, 28\%, 30\%). The smallest coefficients are weaker than the noise in the 40\,dB case, and a rule that removes weak coefficients will remove some of them; the same scenario was the weakest for tuned IMAT, HTP and CGIHT-R. At 20 and 10\,dB the first-pass core without the clean-up is better than RESCUE in this scenario (47\% against 28\% and 30\% in the ablation runs).""")
replace_line(r"  \item \textbf{Low SNR and large $K/N$.}", r"""  \item \textbf{Low SNR and few measurements.} At 10\,dB the pooled success is \nmablFinLo\%, and with $m/K\le5.1$ no method, including HTP and CGIHT-R given $K$ and $\sigma$, succeeds at 10\,dB (\cref{tab:hard}). RESCUE with $p=0.15$ is below HTP given $K$ and $\sigma$ at 40 and 20\,dB.""")
replace_line(r"  \item \textbf{Few measurements per nonzero.}", r"""  \item \textbf{Complex matrices.} In the complex models of \cref{sec:exp-complex}, with about four measurements per nonzero ($K/N\approx5\%$, $p=0.2$) and flat magnitudes, RESCUE-1 with the fixed constants succeeds in no run, while OMP with the exact $K$ succeeds in 15\% to 75\% of the runs. For complex coefficients, $\nu=1/\sqrt2$ and $a=2.5$ (an explanation found after the fact and then tested on new seeds) helped RESCUE-1 in the tested models and hurt it on the real scenarios. The final method, with the second pass, was not run on complex models, so whether the second pass replaces these constants is open.""")
replace_line(r"  \item \textbf{Cost.}", r"""  \item \textbf{Cost.} In the harder scenarios RESCUE runs a second pass in most runs and costs about 3 times one pass; HTP with exact $K$ and $\sigma$ is cheaper at $N\ge4096$ (\cref{sec:exp-cost}). The timings are for one Python implementation on one CPU core, and memory was not measured.""")
replace_line(r"  \item \textbf{Scope.}", r"""  \item \textbf{Scope.} One-dimensional signals, $N$ up to 4096 for the success rates and up to 16384 for timing, the DCT in the main experiments and three more real orthogonal transforms in \cref{sec:exp-gen} (with 30 or 10 seeds per cell), Bernoulli and burst masks, Gaussian noise. There are no images or measured data, no non-Gaussian noise; the constant $\sqrt{2\ln N}$ was derived for real transforms. \Cref{sec:exp-complex} is only a preliminary check with complex matrices.""")
replace_line(r"  \item \textbf{Selection of constants.}", r"""  \item \textbf{Selection of constants.} $a$ and $\nu$ were chosen on the same family of scenarios as the one reported. The constants of the clean-up (floor, gate $5$, cap $60$, three growth rounds) and of the second pass ($\beta_{\min}=0.5$, the decay $0.1$, the cap $m/2$) were chosen in exploratory runs on the scenarios of \cref{tab:scen} and \cref{sec:exp-hard}, on other seeds than those of the tables; $\lambda$, $\epsilon_{\mathrm{stop}}$ and $n_{\mathrm{CG}}$ were set once. The transition region $(0.3,0.6)$ of \cref{eq:bstar} is arbitrary, because no problem fell inside it. A confirmation on other scenario families is needed.""")
replace_line(r"  \item \textbf{Theory.}", r"""  \item \textbf{Theory.} There is no proof of global convergence and none for the clean-up, the growth step or the second pass (\cref{thm:stat,prop:leak} concern the first pass before the clean-up). The batch step uses an approximation of $F_j$ whose accuracy was not analysed, and the bimodality of $\rho$ is an observation in the tested scenarios, not a property that we proved.""")
replace_line(r"IMAT has a threshold that depends on the iteration counter", r"""IMAT has a threshold that depends on the iteration counter, and that requires parameters to be tuned for every scenario and noise level. RESCUE replaces it by feedback at three levels: a threshold proportional to the residual norm with conjugate gradients and a relative-change stop; a clean-up by F-tests whose level depends only on the current support size, with the noise variance estimated from the fit, and a growth step; and a second pass whose threshold is lowered by a smooth function of the fraction $\rho$ of the data that the first pass leaves unexplained. It needs neither $K$ nor $\sigma$ and uses the same constants in every experiment. In the six scenarios it was more often within 3\,dB of least squares than tuned IMAT (\nmpoolFin\% against \nmpoolImat\%) and than HTP given $K$ and $\sigma$ (\nmpoolHtp\%), and cheaper than its first version, and with about five measurements per nonzero the second pass takes it from 0\%--40\% to the range of HTP given $K$ and $\sigma$ at 40 and 20\,dB, at about three times the cost. It fails when coefficient magnitudes span 55\,dB, at 10\,dB with few measurements per nonzero, and the analysis covers only the first pass. Open points are a derivation of the constants of the clean-up and of the second pass, a test on other scenario families, on complex matrices and on images and measured data, and a cheaper second pass.""")

open(P, "w").write("\n".join(L))
print("main.tex patched:", len(L), "lines")
