# Algorithm and Mathematical Formulation — Spacelike Knots (Knot Topology Lab)

## 1. Overview & Problem Statement

The **Spacelike Knots** experiment (_Knot Topology Lab_, `physics/spacelike-knots/`) investigates discrete closed curves (polygonal knots) embedded in $\mathbb{R}^3$ through two coupled mathematical lenses:

1. **Variational Knot Relaxation with Alternating Arc-Length Redistribution:** A closed polygonal loop of $N$ vertices $P = (p_0, \dots, p_{N-1}) \in \mathbb{R}^{N \times 3}$ is relaxed by gradient-based optimization (Adam, L-BFGS, or Quadratic Quasi-Newton / QQN) of a composite energy combining spring-like target edge lengths, soft-cutoff inverse-square non-adjacent repulsion, and an optional differentiable Shannon entropy term over the pairwise distance distribution. After each physics step, vertices are re-parameterized along the frozen closed Catmull-Rom spline via a one-step gradient update minimizing arc-length gap variance.
1. **Minkowski Causal Structure & $\mathrm{SO}(3)$ Orientation Optimization:** Selecting one coordinate axis ($X$, $Y$, or $Z$) as a time coordinate $t$ with speed-of-light scale factor $c > 0$ endows $\mathbb{R}^3$ with the $(2+1)$-dimensional flat Minkowski metric $ds^2 = \Delta r^2 - c^2 \Delta t^2$. The $N \times N$ pairwise distance matrix becomes a causal diagram partitioning vertex pairs into **timelike** ($\Delta r < c|\Delta t|$, split into future $\Delta t > 0$ and past $\Delta t < 0$), **spacelike** ($\Delta r > c|\Delta t|$), and **null/lightlike** ($\Delta r \approx c|\Delta t|$) regimes. An auxiliary $\mathrm{SO}(3)$ rotation optimizer searches over Euler angles $(r_x, r_y, r_z)$ to maximize timelike, spacelike, or lightlike separation across all non-diagonal pairs.

### System Pipeline

```mermaid
flowchart LR
    A["Knot Init<br/>(Parametric or Random<br/>Catmull-Rom Spline)"] --> B["State Tensor<br/>P in R^(N x 3)<br/>(tf.variable)"]
    B --> C["Step 1: Physics Update<br/>L = L_edge + L_repel + L_entropy<br/>(Adam / L-BFGS / QQN)"]
    C --> D["Step 2: Frozen-Spline<br/>Arc-Length Redistribution<br/>(Catmull-Rom + 1-Step Grad)"]
    D --> B
    B --> E["Optional SO(3) Rotation<br/>Optimization<br/>(Timelike / Spacelike / Lightlike)"]
    E --> B
    B --> F["Pairwise Matrix<br/>Euclidean D[i,j] or<br/>Minkowski (dr, dt, tDiff)"]
    F --> G["2D Canvas / WebXR / STL<br/>& Live Metrics"]
```

---

## 2. Notation & Parameter Reference

| Symbol                          | Code Identifier & Source                                        | Domain / Units                     | Default (UI Bounds)                   | Mathematical / Physical Interpretation                                            |
| :------------------------------ | :-------------------------------------------------------------- | :--------------------------------- | :------------------------------------ | :-------------------------------------------------------------------------------- |
| $N$                             | `state.params.n` (`main.js:30`, `#param-n`)                     | $\mathbb{Z}_{\ge 4}$               | `64` (`[16, 256]`, step `1`)          | Number of discrete vertices along the closed polygonal knot                       |
| $M$                             | `state.params.controlPoints` (`main.js:31`, `#param-ctrl`)      | $\mathbb{Z}_{\ge 4}$               | `14` (`[4, 32]`, step `1`)            | Number of random Catmull-Rom control points (`knotType === 'random'`)             |
| $P \in \mathbb{R}^{N \times 3}$ | `state.points` (`main.js:17`, `535`)                            | `tf.Variable` (`float32`)          | —                                     | Matrix of vertex coordinates; row $i$ is $p_i = (x_i, y_i, z_i) \in \mathbb{R}^3$ |
| $d_0$                           | `state.params.targetEdgeLength` (`main.js:32`, `#param-edge`)   | $\mathbb{R}_{>0}$                  | `0.15` (`[0.05, 0.5]`, step `0.01`)   | Target Euclidean length of each adjacent edge $\|p_i - p_{(i+1)\bmod N}\|_2$      |
| $k$                             | `state.params.edgeStiffness` (`main.js:33`, `#param-stiff`)     | $\mathbb{R}_{>0}$                  | `10.0` (`[0.1, 50]`, step `0.1`)      | Spring stiffness weight on mean squared edge-length deviation                     |
| $r$                             | `state.params.repulsionStrength` (`main.js:34`, `#param-repel`) | $\mathbb{R}_{\ge 0}$               | `0.5` (`[0, 5]`, step `0.05`)         | Strength multiplier on non-adjacent inverse-square repulsion                      |
| $r_c$                           | `state.params.repulsionCutoff` (`main.js:35`, `#param-cutoff`)  | $\mathbb{R}_{>0}$                  | `0.5` (`[0.1, 2.0]`, step `0.05`)     | Soft cutoff radius for repulsion sigmoid mask                                     |
| $\epsilon_{\text{rep}}$         | Hardcoded `0.001` (`main.js:660`)                               | $\mathbb{R}_{>0}$                  | `0.001` (not in UI)                   | Softening denominator constant in $1/(d_{ij}^2 + \epsilon_{\text{rep}})$          |
| $\beta_c$                       | Hardcoded `10` (`main.js:657`)                                  | $\mathbb{R}_{>0}$                  | `10` (not in UI)                      | Steepness of sigmoid cutoff $\sigma(\beta_c (r_c^2 - d_{ij}^2))$                  |
| $w_H$                           | `state.params.entropyWeight` (`main.js:39`, `#param-entropy`)   | $\mathbb{R}$ (only $>0$ active)    | `0.0` (`[-10.0, 10.0]`, step `0.01`)  | Weight on negative Shannon entropy $-w_H H(D)$; see Section 6 for sign bug        |
| $\tau$                          | `state.params.entropyTau` (`main.js:40`, `#param-entropy-tau`)  | $\mathbb{R}_{>0}$                  | `0.1` (`[0.02, 0.5]`, step `0.01`)    | Gaussian RBF kernel bandwidth for soft distance histogram                         |
| $K_b, d_{\max}$                 | `numBins = 32`, `maxRange = 2.0` (`main.js:703-704`)            | $\mathbb{Z}_{>0}, \mathbb{R}_{>0}$ | `32`, `2.0` (not in UI)               | Number of histogram bins and upper bin center on $[0, d_{\max}]$                  |
| $\eta$                          | `state.params.lr` (`main.js:36`, `#param-lr`)                   | $\mathbb{R}_{>0}$                  | `0.01` (`[0.001, 0.1]`, step `0.001`) | Learning rate / step scale for main optimizer (Adam, L-BFGS, or QQN)              |
| $\eta_{\text{red}}$             | `state.params.redistributeLr` (`main.js:37`)                    | $\mathbb{R}_{\ge 0}$               | `0.05` (no UI control)                | Learning rate for alternating arc-length redistribution step                      |
| $f_{\text{red}}$                | `state.params.redistributeEvery` (`main.js:38`)                 | $\mathbb{Z}_{\ge 1}$               | `1` (no UI control)                   | Frequency (in main steps) of arc-length redistribution                            |
| $c$                             | `state.params.c` (`main.js:41`, `#param-c`)                     | $\mathbb{R}_{>0}$                  | `1.0` (`[0.1, 5.0]`, step `0.1`)      | Time-to-space ratio (effective speed of light) in Minkowski metric                |
| $\text{mode}$                   | `state.params.metricMode` (`main.js:43`, `#metric-select`)      | Enum                               | `'euclidean'`                         | `'euclidean'`, `'minkowski'` ($Z$=time), `'minkowski-x'`, `'minkowski-y'`         |
| $\text{knotType}$               | `state.params.knotType` (`main.js:42`, `#knot-select`)          | Enum                               | `'random'`                            | `'random'`, `'trefoil'`, `'figure8'`, `'cinquefoil'`, `'unknot'`                  |
| $\text{opt}$                    | `state.params.optimizerType` (`main.js:44`, `#opt-optimizer`)   | Enum                               | `'adam'`                              | `'adam'`, `'qqn'`, `'lbfgs'`                                                      |
| $m$                             | `this.m` (`js/optimizer-lbfgs.js:8`, `js/optimizer-qqn.js:9`)   | $\mathbb{Z}_{\ge 1}$               | `10` (not in UI)                      | L-BFGS / QQN limited-memory curvature history length                              |
| $\eta_{\text{rot}}$             | Hardcoded `0.05` (`main.js:232`)                                | $\mathbb{R}_{>0}$                  | `0.05` (not in UI)                    | Adam learning rate for 100-step $\mathrm{SO}(3)$ rotation optimization            |

---

## 3. Mathematical Formulation

### 3.1 State Space and Initial Configurations

The state at discrete optimization step $t \in \mathbb{Z}_{\ge 0}$ is an ordered cycle of $N$ vertices:
$$P^{(t)} = \begin{bmatrix} p_0^{(t)} \\ \vdots \\ p_{N-1}^{(t)} \end{bmatrix} \in \mathbb{R}^{N \times 3}, \quad p_i^{(t)} = (x_i, y_i, z_i) \in \mathbb{R}^3,$$
interpreted as a closed piecewise-linear loop with cyclic indexing $p_{i \pm 1} \equiv p_{(i \pm 1) \bmod N}$.

Five initializers are implemented in `main.js:368-531`, with parameter $\theta_i = \frac{2\pi i}{N}$ for $i = 0, \dots, N-1$:

- **Unknot (`generateUnknot`, `main.js:462`):**
  $$p_i = (0.6 \cos \theta_i,\; 0.6 \sin \theta_i,\; 0).$$
- **Trefoil $3_1$ (`generateTrefoil`, `main.js:413`):**
  $$p_i = 0.25 \big(\sin \theta_i + 2 \sin 2\theta_i,\; \cos \theta_i - 2 \cos 2\theta_i,\; -\sin 3\theta_i\big).$$
- **Figure-Eight $4_1$ (`generateFigure8`, `main.js:430`):**
  $$p_i = 0.2 \big((2 + \cos 2\theta_i)\cos 3\theta_i,\; (2 + \cos 2\theta_i)\sin 3\theta_i,\; \sin 4\theta_i\big).$$
- **Cinquefoil (`generateCinquefoil`, `main.js:446` — note closure bug in Section 6):**
  $$p_i = 0.35 \left(\cos \theta_i \left(2 - \cos \tfrac{2\theta_i}{5}\right),\; \sin \theta_i \left(2 - \cos \tfrac{2\theta_i}{5}\right),\; -\sin \tfrac{2\theta_i}{5}\right).$$
- **Random Closed Catmull-Rom Spline (`generateRandomControlPoints`, `generateSplinePoints`, `catmullRom`, `main.js:335-408`):**
  Draw $M$ control points $q_0, \dots, q_{M-1}$ i.i.d. uniformly in the ball $B(0, 0.7) \subset \mathbb{R}^3$ via rejection sampling in $[-1, 1]^3$ scaled by $0.7$. For each $i \in \{0, \dots, N-1\}$, set $u = i/N$, segment $s = \lfloor u M \rfloor$, local parameter $\xi = u M - s \in [0, 1)$, and evaluate the uniform cubic Hermite / Catmull-Rom polynomial with tangents $v_0 = \frac{1}{2}(q_{s+1} - q_{s-1})$, $v_1 = \frac{1}{2}(q_{s+2} - q_s)$ (indices mod $M$):
  $$C(\xi) = (2 q_s - 2 q_{s+1} + v_0 + v_1)\xi^3 + (-3 q_s + 3 q_{s+1} - 2 v_0 - v_1)\xi^2 + v_0 \xi + q_s.$$

### 3.2 Pairwise Distance and Minkowski Causal Structure

**Euclidean Distance Matrix (`computeDistanceMatrix`, `main.js:554`):**
Using the Gram expansion $\|p_i - p_j\|_2^2 = \|p_i\|_2^2 + \|p_j\|_2^2 - 2 p_i \cdot p_j$, the matrix $D \in \mathbb{R}^{N \times N}$ is:
$$D_{ij} = \sqrt{\max\!\left(\|p_i\|_2^2 + \|p_j\|_2^2 - 2 p_i \cdot p_j,\; 10^{-10}\right)}.$$

**Minkowski Decomposition (`computeMinkowskiComponents`, `main.js:568`):**
Depending on `metricMode`, each vertex $p_i = (x_i, y_i, z_i)$ is split into a 2D spatial component $s_i \in \mathbb{R}^2$ and a 1D temporal component $t_i \in \mathbb{R}$:
$$(s_i, t_i) = \begin{cases} ((y_i, z_i), x_i) & \text{if } \text{mode} = \text{minkowski-x}, \\ ((x_i, z_i), y_i) & \text{if } \text{mode} = \text{minkowski-y}, \\ ((x_i, y_i), z_i) & \text{if } \text{mode} = \text{minkowski}\;(Z\text{-time}). \end{cases}$$
The lab computes three $N \times N$ matrices:
$$\Delta r_{ij} = \sqrt{\max\!\left(\|s_i - s_j\|_2^2,\; 0\right)}, \qquad \Delta t_{ij} = c |t_i - t_j|, \qquad \delta t_{ij} = t_i - t_j.$$
The squared Minkowski interval is $\Delta s_{ij}^2 = \Delta r_{ij}^2 - \Delta t_{ij}^2 = \Delta r_{ij}^2 - c^2(t_i - t_j)^2$, which classifies every pair $(i, j)$ into:

- **Spacelike:** $\Delta r_{ij} > \Delta t_{ij}$ ($\Delta s_{ij}^2 > 0$),
- **Timelike (Future / Past):** $\Delta r_{ij} < \Delta t_{ij}$ ($\Delta s_{ij}^2 < 0$), with $\delta t_{ij} > 0$ (future) or $\delta t_{ij} < 0$ (past),
- **Lightlike (Null):** $\Delta r_{ij} = \Delta t_{ij}$ ($\Delta s_{ij}^2 = 0$).

### 3.3 Physics Optimization Objective

In `trainStep()` (`main.js:933-962`), the physics loss minimized with respect to $P \in \mathbb{R}^{N \times 3}$ is:
$$L(P) = L_{\text{edge}}(P) + L_{\text{repel}}(P) + \mathbf{1}_{\{w_H > 0\}} L_{\text{entropy}}(P).$$

1. **Edge-Length Spring Loss (`computeEdgeLoss`, `main.js:613`):**
   $$L_{\text{edge}}(P) = \frac{k}{N} \sum_{i=0}^{N-1} \left( \|p_i - p_{(i+1)\bmod N}\|_2 - d_0 \right)^2.$$
1. **Soft-Cutoff Non-Adjacent Repulsion Loss (`computeRepulsionLoss`, `main.js:634`):**
   Define the cyclic non-adjacency mask $M_{ij} \in \{0, 1\}$ where $M_{ij} = 0$ if $|i - j| \le 1$ or $|i - j| \ge N - 1$, and $M_{ij} = 1$ otherwise (so $N(N-3)$ entries are $1$ and $3N$ entries are $0$). Let $d_{ij}^2 = \|p_i\|_2^2 + \|p_j\|_2^2 - 2 p_i \cdot p_j$ and $\sigma(z) = (1 + e^{-z})^{-1}$. Then:
   $$L_{\text{repel}}(P) = \frac{r}{N^2} \sum_{i=0}^{N-1} \sum_{j=0}^{N-1} \frac{M_{ij} \, \sigma\!\left(10 (r_c^2 - d_{ij}^2)\right)}{d_{ij}^2 + 10^{-3}}.$$
   Note that `tf.mean` divides by the full $N^2$ matrix size (including masked zeros), not by $N(N-3)$.
1. **Differentiable Pairwise-Distance Shannon Entropy Loss (`computeEntropyLoss`, `main.js:682`):**
   Let $b_k = \frac{2 k}{31}$ for $k = 0, \dots, 31$ be $K_b = 32$ uniformly spaced bin centers on $[0, 2]$. Using the same non-adjacency mask $M_{ij}$ and clamped distances $D_{ij} = \sqrt{\max(d_{ij}^2, 10^{-10})}$, compute soft bin counts with Gaussian RBF kernel of width $\tau$:
   $$c_k = \sum_{i=0}^{N-1} \sum_{j=0}^{N-1} M_{ij} \exp\!\left(-\frac{(D_{ij} - b_k)^2}{2 \tau^2}\right), \qquad \hat{p}_k = \frac{c_k}{\sum_{\ell=0}^{31} c_\ell + 10^{-10}}.$$
   The soft Shannon entropy and its loss contribution (when $w_H > 0$) are:
   $$H(P) = -\sum_{k=0}^{31} \hat{p}_k \ln(\hat{p}_k + 10^{-12}), \qquad L_{\text{entropy}}(P) = -w_H \, H(P).$$
   The theoretical maximum entropy for $K_b = 32$ bins is $\ln 32 \approx 3.4657$ nats.

### 3.4 Alternating Frozen-Spline Arc-Length Redistribution

Every `redistributeEvery` steps (default `1`), when `redistributeLr > 0` (default `0.05`), `redistributeAlongFrozenSpline()` (`main.js:852-928`) performs a tangential re-parameterization step:

1. **Freeze Curve:** Treat current vertices $P$ as control points of a closed Catmull-Rom spline $\gamma: [0, 1) \to \mathbb{R}^3$. Sample $\gamma$ at $R = 8N$ uniform parameter values $u_m = m/R$ ($m = 0, \dots, R$) to build a piecewise-linear cumulative arc-length table $\ell_m = \sum_{q=1}^{m} \|\gamma(u_q) - \gamma(u_{q-1})\|_2$ with total length $L_{\text{tot}} = \ell_R$.
1. **Project Vertices:** For each $i \in \{0, \dots, N-1\}$, find the nearest sampled point $m^*(i) = \arg\min_m \|\gamma(u_m) - p_i\|_2^2$ and set $s_i = \ell_{m^*(i)}$.
1. **One-Step Circular Gap-Variance Minimization:** Define wrapped forward arc-length gaps on the circle $\mathbb{R} / L_{\text{tot}}\mathbb{Z}$:
   $$\Delta s_i = \left(\left(s_{(i+1)\bmod N} - s_i + \tfrac{L_{\text{tot}}}{2}\right) \bmod L_{\text{tot}}\right) - \tfrac{L_{\text{tot}}}{2},$$
   and minimize the variance-of-gaps objective with a single step of `state.redistributeOptimizer` (same class as main optimizer, learning rate $\eta_{\text{red}}$):
   $$L_{\text{gap}}(s) = \frac{1}{N} \sum_{i=0}^{N-1} \left(\Delta s_i - \frac{L_{\text{tot}}}{N}\right)^2.$$
1. **Resample via Quadratic-in-$u$ / Cubic-in-Position Interpolation (`pointAtArcLength`, `main.js:771`):** For each updated $s_i'$, wrap $s_i' \in [0, L_{\text{tot}})$, binary-search the bracketing table interval $[\ell_{\text{lo}}, \ell_{\text{hi}}]$, construct a 3-point Lagrange quadratic interpolant $u(s_i')$ through three neighboring $(\ell_{i_k}, u_{i_k})$ pairs (unwrapping $u$ across the $0/1$ seam), and assign $p_i \leftarrow \gamma(u(s_i') \bmod 1)$.

### 3.5 $\mathrm{SO}(3)$ Rotation Optimization for Causal Extremality

Given a fixed knot geometry $P^{(0)} \in \mathbb{R}^{N \times 3}$, `optimizeRotation(target)` (`main.js:221-328`) optimizes Euler angles $\alpha = (r_x, r_y, r_z) \in \mathbb{R}^3$ (initialized at $(0, 0, 0)$) for 100 steps of Adam ($\eta_{\text{rot}} = 0.05$). It constructs the $Z\text{-}Y\text{-}X$ intrinsic rotation matrix $R(\alpha) = R_z(r_z) R_y(r_y) R_x(r_x)$ and applies $P(\alpha) = P^{(0)} R(\alpha)$ (row-vector convention, equivalent to $p_i' = R(\alpha)^T p_i$). Let $\Delta r_{ij}(\alpha) = \sqrt{\max(\|s_i' - s_j'\|_2^2, 10^{-6})}$ and $\Delta t_{ij}^{(1)}(\alpha) = \sqrt{\max((t_i' - t_j')^2, 10^{-6})}$ (note: **unscaled by $c$**, see Section 6), and let $E_{ij} = 1 - \delta_{ij}$. The three objectives are:
$$J_{\text{timelike}}(\alpha) = \frac{1}{N^2} \sum_{i \ne j} \frac{\Delta r_{ij}(\alpha)}{\Delta t_{ij}^{(1)}(\alpha) + 10^{-4}},$$
$$J_{\text{spacelike}}(\alpha) = \frac{1}{N^2} \sum_{i \ne j} \frac{\Delta t_{ij}^{(1)}(\alpha)}{\Delta r_{ij}(\alpha) + 10^{-4}},$$
$$J_{\text{lightlike}}(\alpha) = \frac{1}{N^2} \sum_{i \ne j} \left|\Delta r_{ij}(\alpha) - \Delta t_{ij}^{(1)}(\alpha)\right|.$$

### 3.6 Optimizer Formulations

All three optimizers share the interface `computeGradients(lossFn)` and `applyGradients(grads, lossFn)` over flattened parameter vector $x \in \mathbb{R}^d$ ($d = 3N$ for physics, $d = N$ for redistribution):

- **Adam (`js/optimizer-adam.js`):** Delegates directly to TensorFlow.js `tf.train.adam(lr)` (default $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-7}$).
- **L-BFGS (`js/optimizer-lbfgs.js`):** Standard Nocedal two-loop recursion with history size $m = 10$, curvature pairs $(s_k, y_k) = (x_k - x_{k-1}, g_k - g_{k-1})$ accepted when $y_k^T s_k > 10^{-8}$, initial Hessian scaling $\gamma_k = \frac{s_{k-1}^T y_{k-1}}{y_{k-1}^T y_{k-1}}$, and **fixed step size** without line search:
  $$x_{k+1} = x_k - \eta H_k g_k.$$
- **QQN — Quadratic Quasi-Newton (`js/optimizer-qqn.js`):** Computes the same two-loop L-BFGS direction $d_{\text{lbfgs}} = -\eta H_k g_k$ alongside the steepest-descent step $d_{\text{sd}} = -\eta g_k$, and searches along the quadratic Bézier-like arc
  $$\Delta x(t) = t(1 - t)\, d_{\text{sd}} + t^2\, d_{\text{lbfgs}}, \qquad t \in [0, 1],$$
  using 10 iterations of golden-section search (with $\phi^{-1} = \frac{\sqrt{5}-1}{2}$) evaluating $L(x_k + \Delta x(t))$ directly, then applies $x_{k+1} = x_k + \Delta x(t^*)$. At $t \to 0$, $\Delta x'(0) = d_{\text{sd}}$ (guaranteed descent); at $t = 1$, $\Delta x(1) = d_{\text{lbfgs}}$ (full quasi-Newton step).

### 3.7 Derived Observables and Visual Mappings

- **Scalar Metrics (`main.js:972-1064`):** `totalLoss`, `edgeLoss`, `repulsionLoss`, `entropyLoss`, `entropy` (always evaluated even when $w_H = 0$), and off-diagonal Euclidean distance statistics `minDist`, `maxDist`, `avgDist`. In Minkowski mode, `maxDist = max_{i,j} dr_{ij}`, while `minDist` and `avgDist` are set to `0`.
- **Minkowski Heatmap Colormap (`minkowskiToColor`, `main.js:1118`):** Soft-classified RGB encoding using $\Delta = \Delta r - \Delta t$, $I = \min(1, 0.8(\Delta r + \Delta t + 0.001))$, light-cone Gaussian $w_L = e^{-20 \Delta^2}$, timelike/spacelike sigmoids $w_T = \sigma(-10\Delta)$, $w_S = \sigma(10\Delta)$, and future/past split $w_F = \sigma(10 \delta t)$, $w_P = 1 - w_F$.
- **Parallel-Transport Tube Mesh (`generateTubeMesh`, `main.js:1166`):** Constructs discrete tangents $T_i = \text{normalize}(p_{i+1} - p_{i-1})$, Bishop parallel-transported normal frames $(T_i, N_i, B_i)$, computes the holonomy twist angle $\Theta = \text{atan2}(N_{\text{end}} \cdot B_0, N_{\text{end}} \cdot N_0)$ around the closed loop, and uniformly distributes $-\Theta \cdot (i/N)$ across vertices to close the tube seamlessly for solid-view rendering and ASCII STL export (`exportSTL`, `main.js:1237`).

---

## 4. Algorithmic Specification

### 4.1 Initialization (`initializeKnot`, `main.js:510`)

```text
1. Select generator by state.params.knotType:
   - 'trefoil' | 'figure8' | 'cinquefoil' | 'unknot' -> parametric N points
   - 'random' -> M points in B(0, 0.7) via rejection sampling, then N uniform Catmull-Rom samples
2. Dispose prior state.points; allocate tf.variable(tensor2d(pointsArray)) [float32, shape (N, 3)].
3. Instantiate state.optimizer = createOptimizer() and state.redistributeOptimizer = createRedistributeOptimizer().
4. Dispose state.arcLengthVar if present; set state.arcLengthTable = null, state.step = 0.
5. Call updateDistanceMatrix().
```

### 4.2 Single Optimization Iteration (`trainStep`, `main.js:933`)

```text
Input: state.points (N x 3), state.params, state.optimizer, state.redistributeOptimizer
1. Inside tf.tidy():
   a. Define lossFunction():
      L = computeEdgeLoss(P, d0, k) + computeRepulsionLoss(P, r, r_c)
      if w_H > 0: L += computeEntropyLoss(P, w_H, tau).entropyLoss
      return L
   b. { value, grads } = state.optimizer.computeGradients(lossFunction)
   c. state.optimizer.applyGradients(grads, lossFunction)
2. If redistributeLr > 0 and (state.step % max(1, floor(redistributeEvery)) === 0):
   Call redistributeAlongFrozenSpline():
   a. Copy P to JS array; build Catmull-Rom arc-length table with resolution 8N.
   b. Project each p_i to nearest table sample -> currentArc[i].
   c. Assign currentArc to state.arcLengthVar (tf.variable of shape [N]).
   d. Take 1 step of state.redistributeOptimizer on wrapped gap-variance loss L_gap(s).
   e. Resample each p_i at updatedArc[i] via pointAtArcLength() (quadratic-in-t, cubic spline).
   f. Assign resampled points back into state.points.
3. Recompute edgeLoss, repulsionLoss, entropy, entropyLoss, totalLoss on updated state.points
   and store in state.metrics.
4. Increment state.step += 1.
5. Call updateDistanceMatrix().
```

### 4.3 Animation Loop (`animate`, `main.js:1553`)

Each `requestAnimationFrame` callback executes **3 calls to `trainStep()`** when `state.isTraining === true`, advances `state.rotation.y += 0.005` if `autoRotate && !isDragging`, redraws both 2D canvases (`drawKnot()`, `drawDistanceMatrix()`), and updates DOM text metrics (`updateUI()`).

### 4.4 Random Topology-Preserving Redistribution (`redistributePoints`, `main.js:477`)

Triggered manually via `#btn-distribute`: draws $N$ i.i.d. $U(0, 1)$ samples via `Math.random()`, sorts them ascending to preserve cyclic vertex order, evaluates the current Catmull-Rom spline at those parameters, replaces `state.points`, and resets both optimizers.

---

## 5. Complexity & Numerical Properties

### 5.1 Time and Space Complexity

Let $N$ be the number of vertices, $K_b = 32$ the entropy histogram bin count, and $m = 10$ the L-BFGS/QQN history size.

| Operation                                     | Time Complexity               | Space Complexity | Notes                                                                                           |
| :-------------------------------------------- | :---------------------------- | :--------------- | :---------------------------------------------------------------------------------------------- |
| `computeEdgeLoss`                             | $O(N)$                        | $O(N)$           | Circular slice + norm                                                                           |
| `computeRepulsionLoss`                        | $O(N^2)$                      | $O(N^2)$         | Full $N \times N$ Gram matrix + adjacency/sigmoid masks                                         |
| `computeEntropyLoss`                          | $O(N^2 K_b)$                  | $O(N^2 K_b)$     | Flattened $[N^2, 32]$ Gaussian kernel tensor (dominant when $w_H > 0$ or for reporting)         |
| `OptimizerAdam` / `OptimizerLbfgs` update     | $O(m N)$                      | $O(m N)$         | $d = 3N$, $m = 10$; 1 loss/grad eval per step                                                   |
| `OptimizerQQN` update                         | $O(12 \cdot \text{lossEval})$ | $O(N^2 K_b)$     | 1 grad eval + 12 scalar loss evals (2 initial + 10 golden-section steps)                        |
| `redistributeAlongFrozenSpline`               | $O(N^2)$                      | $O(N)$           | $R = 8N$ table build is $O(N)$; brute-force nearest-sample projection is $N \times 8N = O(N^2)$ |
| `updateDistanceMatrix` + `drawDistanceMatrix` | $O(N^2)$                      | $O(N^2)$         | Per-cell `fillRect` on 2D Canvas                                                                |
| `optimizeRotation` (100 steps)                | $O(100 N^2)$                  | $O(N^2)$         | Synchronous Adam loop yielding every 10 steps via `tf.nextFrame()`                              |

**Per-frame cost (`animate`):** $3 \times O(N^2 K_b)$ during training (or $36 \times O(N^2 K_b)$ with QQN). At $N = 256$, $N^2 K_b \approx 2.1 \times 10^6$ float32 elements per entropy evaluation ($\sim 8.4\text{ MB}$), which can stress WebGL texture memory in browser TF.js.

### 5.2 Numerical Stability & Conditioning

- **Gram Matrix Cancellation:** Pairwise squared distances are computed via $\|p_i\|_2^2 + \|p_j\|_2^2 - 2 p_i \cdot p_j$ in `float32`. For nearby or identical vertices, catastrophic cancellation can produce slightly negative values; `computeDistanceMatrix` and `computeEntropyLoss` clamp with `max(distSq, 1e-10)`, and `computeMinkowskiComponents` clamps with `max(drSq, 0)`. However, `computeRepulsionLoss` (`main.js:660`) does **not** clamp `distSq` before adding `0.001` (safe in practice unless negative error exceeds $10^{-3}$).
- **Non-Singular Repulsion & Strand Pass-Through:** Because the repulsion potential is bounded above by $r / (N^2 \cdot 0.001)$ as $d_{ij} \to 0$, there is **no topological barrier** preventing self-intersection. Large learning rates $\eta$, weak repulsion $r$, or high stiffness $k$ can cause strands to pass through one another and change knot type (e.g., trefoil unknotting to an unknot).
- **L-BFGS Without Line Search:** `OptimizerLbfgs` (`js/optimizer-lbfgs.js:87`) applies a fixed step `direction.mul(this.learningRate)` with no Wolfe or backtracking line search. On non-convex objectives with steep repulsion gradients, this can overshoot or oscillate; `OptimizerQQN` mitigates this via its 10-step golden-section search on $[0, 1]$.
- **Arc-Length Redistribution Coupling:** Because `state.points.assign(newPoints)` modifies `state.points` _outside_ the main optimizer after every step, Adam's first/second moment estimates ($m_t, v_t$) and L-BFGS/QQN's secant history ($s_k, y_k$) observe an effective composite map rather than pure gradient steps on $L(P)$. This can occasionally cause $y_k^T s_k \le 10^{-8}$ (curvature update skipped) or degrade quasi-Newton conditioning.

### 5.3 Precision & Determinism

- **Floating-Point Types:** TensorFlow.js tensors (`state.points`, losses, gradients, distance matrices) run in **`float32`** (typically on the WebGL backend in-browser, or CPU/WASM fallback), whereas spline sampling, arc-length tables, tube mesh generation, and canvas projection run in JavaScript **`float64`**.
- **Randomness:** `Math.random()` is called unseeded in `generateRandomControlPoints()` (`main.js:374-376`) and `redistributePoints()` (`main.js:483`). Parametric knots (`trefoil`, `figure8`, `cinquefoil`, `unknot`) are deterministic given identical TF.js backend and floating-point reduction order, though WebGL parallel reductions are not guaranteed bit-identical across GPUs/drivers.

---

## 6. Implementation Notes & Discrepancies

The following discrepancies between documentation/UI prose and the actual implementation were identified by inspecting `README.md`, `index.html`, `main.js`, and `js/*.js`:

1. **Cinquefoil ($5_1$) Parameterization Does Not Close (`main.js:446-457`):**
   `generateCinquefoil` evaluates $(x, y, z) = 0.35 \big(\cos t (2 - \cos \tfrac{2t}{5}),\; \sin t (2 - \cos \tfrac{2t}{5}),\; -\sin \tfrac{2t}{5}\big)$ over $t \in [0, 2\pi)$. Because $\frac{2t}{5}$ only spans $[0, \frac{4\pi}{5})$ instead of a multiple of $2\pi$, the curve jumps discontinuously from $p_{N-1}$ to $p_0$ and traces only $1/5$ of a $(5, 2)$ torus knot (topologically an unknot with a long closing chord). A closed $(2, 5)$ torus knot over $t \in [0, 2\pi)$ requires $p(t) = ((2 + \cos 5t)\cos 2t,\; (2 + \cos 5t)\sin 2t,\; -\sin 5t)$.
1. **Negative Entropy Weights Are Silently Ignored (`index.html:181` vs. `main.js:949, 987`):**
   The `#param-entropy` slider ranges from `-10.0` to `10.0`, implying support for entropy minimization (negative $w_H$). However, `trainStep()` checks `if (state.params.entropyWeight > 0)`, so any $w_H \le 0$ contributes zero gradient and zero `entropyLoss`.
1. **UI Loss Formula Omits Mean Normalization and Soft Cutoff (`index.html:239-243` vs. `main.js:627, 657, 665`):**
   The sidebar math block writes $L_{\text{edge}} = k \sum (|p_i - p_{i+1}| - d_0)^2$ and $L_{\text{repel}} = r \sum_{i \ne j \pm 1} 1/(|p_i - p_j|^2 + \epsilon)$, whereas the code normalizes $L_{\text{edge}}$ by $1/N$, normalizes $L_{\text{repel}}$ by $1/N^2$ (including masked zeros), and multiplies repulsion by the sigmoid soft cutoff $\sigma(10(r_c^2 - d_{ij}^2))$.
1. **Hidden Active Arc-Length Redistribution (`main.js:37-38, 88-91, 966-969`):**
   `main.js` looks up DOM IDs `param-redist`, `val-redist`, `param-redist-iters`, and `val-redist-iters`, which are absent from `index.html`. Consequently, `redistributeAlongFrozenSpline()` executes silently on every step with hardcoded `redistributeLr = 0.05` and `redistributeEvery = 1`, undocumented in `README.md`.
1. **Rotation Optimization Ignores Speed-of-Light Parameter $c$ (`main.js:268-310`):**
   Unlike `computeMinkowskiComponents()` (`main.js:587`), `optimizeRotation()` does not multiply `temporal` by `state.params.c`. While constant scaling does not affect the argmin of `timelike` ($\Delta r / \Delta t$) or `spacelike` ($\Delta t / \Delta r$), the `lightlike` objective minimizes $|\Delta r - \Delta t|$ instead of $|\Delta r - c \Delta t|$, always targeting $c = 1$.
1. **Redundant / Dead Code & Resource Leaks:**
   - `updateDistanceMatrix()` (`main.js:1019-1021`) contains an empty $O(N^2)$ nested `for` loop.
   - `OptimizerAdam.setLearningRate()` (`js/optimizer-adam.js:32-35`) overwrites `this.optimizer` without calling `.dispose()` on the prior `tf.train.adam` instance.
   - `trainStep()` (`main.js:972-1003`) recomputes all losses (including `computeEntropyLoss`, even when $w_H = 0$) on every single step—3 times per animation frame—solely for UI display.
   - In Minkowski mode, `state.metrics.minDist` and `avgDist` are hardcoded to `0` (`main.js:1034-1035`) rather than reporting Minkowski interval statistics.
