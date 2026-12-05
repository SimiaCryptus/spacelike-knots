# Publishable Research and Experiment Agenda — Spacelike Knots

## 1. Research Thesis & Target Venues

### Central Scientific Question

> _When a closed 3D polygonal knot $K \subset \mathbb{R}^3$ is endowed with a $(2+1)$-dimensional flat Minkowski metric $ds^2 = \Delta r^2 - c^2 \Delta t^2$, how do its $\mathrm{SO}(3)$-extremal causal fractions (timelike, spacelike, lightlike) and causal-inversion structures reflect its topological complexity, and how does differentiable pairwise-distance Shannon entropy regularization reshape knot equilibria relative to classical repulsive knot energies?_

A key mathematical observation anchors this agenda: **a planar circle (unknot $0_1$) admits an orientation where $\Delta t_{ij} \equiv 0$, making 100% of vertex pairs spacelike for every $c > 0$. By contrast, every non-trivial knot is non-planar: in every projection direction $v \in S^2$, every crossing produces pairs with $\Delta r_{ij} = 0$ and $\Delta t_{ij} \ne 0$, guaranteeing strictly timelike pairs for all $c > 0$.** Quantifying this gap—alongside the behavior of distance-entropy-extremal knots and the QQN + frozen-spline solver—bridges Lorentzian geometry, geometric knot theory, and numerical optimization.

### Target Publication Venues

| Venue                                                     | Focus & Fit                                                                    | Expectations                                                                                                               |
| :-------------------------------------------------------- | :----------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------- |
| _**Experimental Mathematics**_ (Taylor & Francis)         | Empirical conjectures, phase diagrams, and partial proofs in geometry/topology | Rigorous reproducible datasets, clear conjectures backed by high-precision sweeps, and analytical propositions (Section 5) |
| _**Journal of Knot Theory and Its Ramifications (JKTR)**_ | Geometric knot theory, knot energies, computational invariants                 | Comparison against standard knot tables ($0_1$ through $8_{21}$) and topological invariant verification (`pyknotid`)       |
| _**Bridges Conference Proceedings**_                      | Mathematical visualization, 3D printing (STL), interactive/VR math             | Strong visual clarity (Playwright-rendered causal diagrams + STL prints) paired with accessible, sound mathematics         |
| _**Journal of Open Source Software (JOSS)**_              | Companion software paper for the decoupled Node.js/Playwright lab & CLI        | Clean modular API (`js/core/`), automated tests (`verify`), documentation, and reproducible workflows                      |

---

## 2. Research Questions & Falsifiable Hypotheses

Tied directly to the three research gaps identified in `docs/prior-work.md` (§6):

- **RQ1 (Causal Extremality & Crossing Complexity — Gap 1):** How do the $\mathrm{SO}(3)$-extremal spacelike fraction $f_S^*(K, c) = \max_{R \in \mathrm{SO}(3)} f_S(R \cdot K, c)$ and timelike fraction $f_T^*(K, c) = \max_{R \in \mathrm{SO}(3)} f_T(R \cdot K, c)$ scale with knot crossing number $c(K)$ and speed-of-light $c$?
  - **H1:** For relaxed canonical knots at fixed $c > 0$, $1 - f_S^*(K, c)$ (the irreducible timelike + null defect under the most spacelike orientation) is $0$ for the planar unknot $0_1$ and strictly positive for all non-trivial knots, increasing monotonically with minimal crossing number $c(K)$ across prime knots ($3_1, 4_1, 5_1, 5_2, 6_1, \dots$).
  - _Confirmation:_ Statistically significant monotonic rank correlation (Spearman $\rho > 0.85$, $p < 0.01$) between $1 - f_S^*(K, c)$ and $c(K)$ across relaxed prime knots for $c \in [0.2, 2.0]$.
  - _Refutation:_ Non-monotonic ordering where higher-crossing knots achieve smaller timelike defect than $3_1$ due to flatter relaxed aspect ratios.

- **RQ2 (Causal-Inversion Islands vs. Diagram Crossings — Gap 1):** Do connected timelike regions (causal-inversion islands) in the Minkowski matrix at small $c$ recover the projection crossing count $c_{\text{proj}}(R \cdot K)$?
  - **H2:** As $c \to 0^+$ (above discretization noise $c \gg d_0 / \Delta t_{\min}$), the number of connected off-diagonal timelike components in the upper triangle of the Minkowski matrix converges to $c_{\text{proj}}(R \cdot K)$, providing a continuous matrix-based crossing detector.
  - _Confirmation:_ Exact match ($\ge 95\%$ of orientations) between timelike island count and geometric 2D-projection crossing count in the asymptotic window $c \in [0.05, 0.25]$ for $N \ge 128$.
  - _Refutation:_ Merging of adjacent crossing islands or spurious near-miss islands persists even at $N = 256$.

- **RQ3 (Entropy-Extremal Symmetry Breaking — Gap 2):** How does signed distance-entropy regularization $L_{\text{entropy}} = -w_H H(D)$ alter the geometry and symmetry of relaxed knots?
  - **H3:** There exists a critical positive weight $w_H^* > 0$ above which the symmetric planar circle ($0_1$) undergoes a continuous symmetry-breaking bifurcation into an asymmetric non-circular curve with higher $H(D)$ (approaching $\ln 32 \approx 3.4657$), while negative weights $w_H < 0$ (once enabled) decrease $H(D)$ and increase spherical/planar symmetry (lower eccentricity / higher circularity).
  - _Confirmation:_ Sharp increase in asymmetry order parameter (e.g., ratio of principal moments of inertia $\lambda_2 / \lambda_1$ or distance-histogram variance) crossing $w_H^*$ across all seeds, with $H(D)$ increasing by $> 0.3$ nats.
  - _Refutation:_ $H(D)$ saturates smoothly with no symmetry breaking, or the unknot collapses/self-intersects before symmetry breaks.

- **RQ4 (Optimizer & Redistribution Trade-Offs vs. Topological Fidelity — Gap 3):** Does `qqn` with alternating frozen-spline redistribution outperform `adam` and `lbfgs`, and when does soft repulsion allow strand pass-through?
  - **H4:** (a) `qqn` reaches target loss tolerance in fewer gradient steps than `adam` and with lower divergence rate than fixed-step `lbfgs`, though `adam` wins in wall-clock time per step (due to QQN's $12\times$ loss-eval line search); (b) disabling redistribution (`--redist-lr 0`) increases edge-length variance (`edgeLenStd`) by $> 3\times$; and (c) knot-type preservation exhibits a sharp phase boundary in $(r/k, \eta)$ space below which trefoils unknot.
  - _Confirmation:_ Quantitative separation in bootstrap 95% CIs across 30 random-spline and perturbed-trefoil seeds, with knot types verified by Alexander polynomial (`pyknotid`).
  - _Refutation:_ `qqn` fails to beat `adam` in step count due to frozen-spline redistribution corrupting L-BFGS secant pairs ($y_k^T s_k \le 10^{-8}$).

---

## 3. Experimental Program (CLI-Driven Studies)

> **Prerequisite Fixes Before Production Sweeps:** Before executing Suites 1–5, resolve the three mathematical bugs identified in `docs/algorithm-and-math.md` (§6): (1) repair `generateCinquefoil` to a closed $(2, 5)$ torus knot, (2) change `entropyWeight > 0` to `entropyWeight !== 0` so negative $w_H$ is active, and (3) multiply `temporal` by $c$ inside `optimizeRotation('lightlike')`.

### Suite 1: Baseline & Validation Suite

- **Goal:** Reproduce known analytical benchmarks (unknot relaxes to planar circle; $f_S^*(0_1, c) = 1$; discrete Möbius-like energy ordering $0_1 < 3_1 < 4_1 < 5_1$).
- **Grid:** `--knot` $\in \{\text{unknot}, \text{trefoil}, \text{figure8}, \text{cinquefoil}\}$, `--n` $= 64$, `--steps` $= 1000$, `--optimizer` $= \text{adam}$, `--lr` $= 0.01$, `--stiffness` $= 10.0$, `--repel` $= 0.5$, `--cutoff` $= 0.5$, `--entropy-weight` $= 0.0$.
- **Seeds & Compute:** 5 seeds (with small Gaussian perturbation $\sigma = 0.01$ to test basin stability); 20 runs total (~2 min on 4 CPU cores).

### Suite 2: Minkowski Causal Phase Diagram & $\mathrm{SO}(3)$ Extremality (Tests H1 & H2)

- **Goal:** Map $(f_T^*, f_S^*, f_N^*)$ and causal-inversion island counts over $c$ and knot type.
- **Grid:** Relaxed equilibria of $0_1, 3_1, 4_1, 5_1$ plus 10 additional prime knots imported from KnotPlot/KnotInfo JSON (`5_2, 6_1, 6_2, 6_3, 7_1, 8_{19}, ...`); `optimize-rotation` over `--c` $\in \{0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0\}$ and targets $\in \{\text{timelike}, \text{spacelike}, \text{lightlike}\}$, plus 200 Fibonacci-sphere reference orientations per knot to verify global optimality of Euler-angle Adam.
- **Seeds & Compute:** 10 multi-start initial Euler angles per `(knot, c, target)`; ~4,000 rotation runs (~15 min on 4 cores).

### Suite 3: Discretization & Finite-Size Scaling Study (Tests H2 & Convergence)

- **Goal:** Verify that equilibrium energy, causal fractions, and island counts converge as $N \to \infty$ (with $d_0 \propto 1/N$ so total loop length $N d_0 \approx 9.6$ stays constant).
- **Grid:** `--n` $\in \{32, 64, 96, 128, 192, 256\}$ with `--edge-length` $= 9.6 / N$, `--knot` $\in \{\text{unknot}, \text{trefoil}, \text{figure8}\}$, `--steps` $= 1000$.
- **Seeds & Compute:** 5 seeds each; 90 runs (~30 min on 4 cores; $N = 256$ dominates due to $O(N^2 K_b)$).

### Suite 4: Distance-Entropy Bifurcation Sweep (Tests H3)

- **Goal:** Locate the symmetry-breaking threshold $w_H^*$ and characterize high- vs. low-entropy knot morphologies.
- **Grid:** `--knot` $\in \{\text{unknot}, \text{trefoil}, \text{figure8}\}$, `--entropy-weight` $\in \{-5, -2, -1, -0.5, 0, 0.25, 0.5, 1, 2, 4, 8\}$, `--entropy-tau` $\in \{0.05, 0.1, 0.2\}$, `--n` $= 64$, `--steps` $= 1500$.
- **Seeds & Compute:** 10 perturbed seeds per cell; 990 runs (~25 min on 4 cores).

### Suite 5: Optimizer Ablation & Topological Fidelity Phase Map (Tests H4)

- **Goal:** Benchmark `adam` vs. `lbfgs` vs. `qqn`, ablate frozen-spline redistribution (`--redist-lr` $\in \{0, 0.05\}$), and map strand pass-through rate across $(r/k, \eta)$.
- **Grid:**
  - _Ablation:_ `--optimizer` $\in \{\text{adam}, \text{lbfgs}, \text{qqn}\}$, `--redist-lr` $\in \{0.0, 0.05\}$, `--lr` $\in \{0.005, 0.01, 0.03\}$, `--knot` $\in \{\text{random}, \text{trefoil}, \text{figure8}\}$, 30 seeds (1,620 runs).
  - _Pass-through probe:_ `--knot trefoil`, `--repel` $\in \{0.05, 0.1, 0.25, 0.5, 1.0, 2.0\}$, `--lr` $\in \{0.005, 0.01, 0.02, 0.05, 0.1\}$, 20 seeds (600 runs), post-processed with `pyknotid` to detect unknotting.
- **Compute:** ~45 min total on 4 cores.

---

## 4. Metrics, Statistical Analysis & Figure Plan

### 4.1 New Observables to Add to `js/core/losses.js` and CLI

1. **Causal Fractions:** $f_T, f_S, f_N$ (pairs with $|\Delta r - c|\Delta t|| < \delta_{\text{null}}$) and future/past asymmetry.
1. **Causal-Inversion Island Count $I_{\text{causal}}(c)$:** Connected-component count (4-connected flood fill) of the upper-triangular timelike mask $\{(i, j) : i < j,\; \Delta r_{ij} < c|t_i - t_j|\}$.
1. **Geometric Shape Descriptors:** Total length $L_{\text{tot}}$, edge-length CV ($\sigma_{\text{edge}} / \mu_{\text{edge}}$), gyration-tensor principal eigenvalues $(\lambda_1 \ge \lambda_2 \ge \lambda_3)$, planarity $P = 1 - 3\lambda_3 / (\lambda_1 + \lambda_2 + \lambda_3)$, and 3D writhe $W(K)$ via the discrete Gauss linking integral.
1. **Topological Verification (Post-Processing):** Export `final-points.json` and run a lightweight Python script calling `pyknotid` to compute the Alexander polynomial $\Delta_K(-1)$ and exact knot type, detecting any strand pass-through.

### 4.2 Statistical Methodology

- **Uncertainty Quantification:** Report medians and 95% bias-corrected accelerated (BCa) bootstrap confidence intervals (10,000 resamples) across seeds.
- **Hypothesis Testing:** Spearman rank correlation for H1; paired Wilcoxon signed-rank tests with Holm–Bonferroni correction for optimizer comparisons (H4); segmented/piecewise regression with AIC/BIC comparison for bifurcation onset $w_H^*$ (H3); power-law scaling fits $e(N) = a N^{-\alpha}$ with $R^2$ and residual diagnostics (Suite 3).

### 4.3 Planned Figures & Tables

| Artifact     | Content                                                                                                                               | Data Source (CLI Command)                         |
| :----------- | :------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------ |
| **Figure 1** | System schematic: 3D relaxed trefoil + Euclidean distance matrix + $(2+1)$ Minkowski causal diagram highlighting crossing islands     | `sk:cli render --knot trefoil --metric minkowski` |
| **Figure 2** | Causal phase diagram: $f_S^*(K, c)$, $f_T^*(K, c)$, and $f_N^*(K, c)$ vs. $c$ across $0_1, 3_1, 4_1, 5_1, 6_1$ with 95% CI bands      | Suite 2 (`optimize-rotation`)                     |
| **Figure 3** | Timelike island count $I_{\text{causal}}(c)$ vs. true projection crossing count $c_{\text{proj}}$ and finite-$N$ convergence          | Suites 2 & 3 (`sweep`)                            |
| **Figure 4** | Distance-entropy bifurcation: planarity, asymmetry, and $H(D)$ vs. $w_H \in [-5, 8]$ with inset Playwright renders of extremal shapes | Suite 4 (`sweep` + `render`)                      |
| **Figure 5** | Optimizer convergence (loss vs. steps and wall-clock ms) + $(r/k, \eta)$ topological preservation phase map                           | Suite 5 (`sweep` + `pyknotid`)                    |
| **Table 1**  | Summary of $\mathrm{SO}(3)$-extremal causal invariants across prime knots ($0_1$–$8_{19}$) at $c = 1$                                 | Suite 2                                           |
| **Table 2**  | Ablation of `adam` / `lbfgs` / `qqn` $\times$ `redistributeLr` (final loss, steps, wall time, `edgeLenStd`, unknotting rate)          | Suite 5                                           |

---

## 5. Theoretical & Analytical Extensions

To elevate the work beyond pure empirics (especially for _Experimental Mathematics_ or _JKTR_):

1. **Proposition 1 (Non-Planarity Implies Irreducible Timelike Defect):** Prove that for any smooth (or polygonal) non-trivial knot $K \subset \mathbb{R}^3$, every unit direction $v \in S^2$ admits at least $c(K)$ distinct crossing pairs $(p, q)$ with $\Delta r(p, q) = 0$ and $\Delta t(p, q) = |(p - q) \cdot v| > 0$. By continuity, each crossing induces an open neighborhood of strictly timelike pairs in $S^1 \times S^1$ for every $c > 0$, proving $f_S^*(K, c) < 1$ strictly, whereas $f_S^*(0_1, c) = 1$ for the planar unknot.
1. **Proposition 2 (Closed-Loop Upper Bound on $f_T^*(K, c)$):** Because $t(s) = \gamma(s) \cdot v$ is continuous on compact $S^1$, it attains a global minimum and maximum where $t'(s) = 0$ (locally spacelike). Derive an explicit upper bound on $f_T^*(K, c)$ in terms of $c$ and the curve's spatial diameter / total length.
1. **Continuum Limit of Soft Distance Entropy:** Show that as $N \to \infty$ and $\tau \to 0$ (with $K_b \to \infty$), $H(P)$ converges up to an additive constant $\ln \Delta b$ to the differential Shannon entropy $h(D) = -\int_0^\infty p_D(r) \ln p_D(r)\, dr$ of the pairwise distance distribution of $\gamma$, and compute $h(D)$ analytically for the unit circle ($p_D(r) = \frac{2}{\pi\sqrt{4 - r^2}}$ on $(0, 2)$) as an exact closed-form baseline!

---

## 6. Paper Blueprint

### Working Title Candidates

1. _Minkowski Causal Diagrams and Entropy-Extremal Morphologies of Discrete 3D Knots_
1. _Spacelike Knots: Causal Orientation Extremality and Pairwise-Distance Entropy in $(2+1)$-Dimensional Flat Spacetime_
1. _From Crossings to Causal Inversions: Empirical and Geometric Analysis of Polygonal Knots under the Minkowski Metric_

### Draft Abstract Pitch

> We investigate closed 3D polygonal knots endowed with a $(2+1)$-dimensional flat Minkowski metric, reinterpreting the pairwise distance matrix as a relativistic causal diagram that partitions vertex pairs into timelike (future/past), spacelike, and null regimes. We prove that while the planar unknot admits a purely spacelike orientation for every speed-of-light ratio $c > 0$, every non-trivial knot carries an irreducible timelike defect governed by its crossings, and we systematically characterize $\mathrm{SO}(3)$-extremal timelike, spacelike, and lightlike orientations across prime knot families. Alongside causal analysis, we study a differentiable pairwise-distance Shannon entropy regularizer ("Erdős distance diversity" on a 1-manifold) and benchmark three gradient-based solvers (Adam, L-BFGS, and a quadratic-path quasi-Newton method, QQN) coupled with alternating frozen-spline arc-length redistribution. Headless large-scale sweeps reveal how causal-inversion island counts recover projection crossings in the small-$c$ regime, uncover a symmetry-breaking bifurcation in entropy-extremal unknots, and map the parameter boundary separating topologically faithful relaxation from strand pass-through.

### Section-by-Section Outline

1. **Introduction:** Motivation (crossings as causal inversions), summary of contributions (causal extremality, entropy-extremal knots, QQN + spline redistribution benchmark).
1. **Background & Related Work:** Geometric knot energies (O'Hara, Freedman–He–Wang, Yu–Schumacher–Crane), spacetime causality & linking (Low, Natário–Tod, Chernov–Nemirovski), distance-matrix knot analysis (`pyknotid`, KnotPlot).
1. **Mathematical Model & Algorithms:** State space, composite energy, frozen-spline redistribution, $(2+1)$ Minkowski causal matrix, $\mathrm{SO}(3)$ rotation optimization, QQN formulation, analytical propositions.
1. **Experimental Setup:** Decoupled Node.js/Playwright architecture, fixed bugs vs. original lab, sweep grids (Suites 1–5), `pyknotid` topological verification, statistical protocol.
1. **Results:** Causal phase diagrams & crossing-island recovery (H1, H2), distance-entropy bifurcation (H3), optimizer & topological fidelity benchmarks (H4).
1. **Analysis & Discussion:** Geometric interpretation of causal bounds, comparison with tangent-point energy (Yu et al., 2021), why frozen-spline redistribution interacts with quasi-Newton history.
1. **Limitations & Future Work:** Non-singular repulsion barrier, extension to $(3+1)$ Minkowski space or curved Lorentzian manifolds, Sobolev-preconditioned entropy flows.
1. **Reproducibility Statement:** Open-source repository, deterministic CLI commands, pinned seeds, `run-meta.json` manifests, and archived Zenodo dataset.

---

## 7. Threats to Validity, Risks & Execution Roadmap

### Key Risks & Mitigations

| Risk / Threat to Validity                                                                                           | Mitigation                                                                                                                                                                                  |
| :------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Existing code bugs bias results** (open cinquefoil, ignored negative $w_H$, unscaled $c$ in `lightlike` rotation) | Fix all three bugs in `js/core/` with unit tests before running Suites 1–5; document legacy vs. fixed behavior transparently.                                                               |
| **Strand pass-through invalidates knot-type labels**                                                                | Run `pyknotid` Alexander-polynomial checks on every final configuration in Suites 1–5; report pass-through rates explicitly and filter unknotted runs from Suite 2.                         |
| **Local minima in Euler-angle $\mathrm{SO}(3)$ search**                                                             | Pair 10-start Euler-angle Adam with a deterministic 200-point Fibonacci-sphere grid on $S^2$ (since causal fractions depend only on the unit time-axis direction $v \in S^2 / \{\pm 1\}$!). |
| **Discretization artifacts at small $N$ or fixed histogram range $[0, 2]$**                                         | Run Suite 3 ($N \in [32, 256]$) and check whether any relaxed knot exceeds diameter $2.0$ (if so, normalize or widen `maxRange`).                                                           |
| **Reviewer skepticism on novelty of soft repulsion**                                                                | Explicitly position soft repulsion as a baseline against Möbius/TPE energies, keeping the primary novelty focused on Minkowski causal extremality and distance-entropy bifurcations.        |

### Phased Execution Roadmap

- **Phase 1 (Weeks 1–2) — Core Refactor, Bug Fixes & CLI MVP:** Extract `js/core/`, fix the 3 bugs, implement `tools/cli.mjs` (`run`, `optimize-rotation`, `verify`), run Suite 1 baseline validation.
- **Phase 2 (Weeks 3–4) — Pilot Sweeps & `pyknotid` Integration:** Implement `sweep` worker pool, run pilot grids of Suites 2–5, verify topological preservation and Fibonacci-sphere vs. Adam rotation parity.
- **Phase 3 (Weeks 5–7) — Full Production Sweeps & Analytical Proofs:** Execute full Suites 2–5, complete proofs of Propositions 1–2 and the circular differential-entropy baseline.
- **Phase 4 (Weeks 8–10) — Figures, Manuscript & Reproducibility Package:** Capture Playwright publication renders (`sk:cli render`), generate all statistical figures/tables, draft manuscript, and archive code + seeds.
