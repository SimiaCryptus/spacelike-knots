# Pure Polygonal Knot Formulation — Disabling the Spline Interpretation for Exact Energy, Crossing-Free Steps, and High-$N$ Dynamics

> **Status:** Architectural & Mathematical Proposal  
> **Scope:** `Math/experiments/spacelike-knots/` (Knot Topology Lab)  
> **Related Docs:** [`algorithm-and-math.md`](./algorithm-and-math.md), [`prior-work.md`](./prior-work.md), [`research-agenda.md`](./research-agenda.md)

---

## 1. Executive Summary & Core Thesis

Currently, **Spacelike Knots** operates with a split geometric representation: the physics losses (`computeEdgeLoss`, `computeRepulsionLoss`, `computeEntropyLoss`) act on discrete vertices $P \in \mathbb{R}^{N \times 3}$, while every optimization step invokes `redistributeAlongFrozenSpline()` (`main.js:852`), which reinterprets $P$ as control points of a closed cubic Catmull-Rom spline, resamples it on the CPU, and overwrites `state.points`.

**Core Proposal:** *Disable the Catmull-Rom spline interpretation entirely and treat the knot strictly as a closed piecewise-linear (polygonal) chain $\Gamma(P) = \bigcup_{i=0}^{N-1} e_i$ of straight line segments $e_i = \overline{p_i p_{i+1}}$.*

Dropping the spline layer unlocks four compounding advantages:

1. **Exact, Fast Differentiable Energy Calculation:** Eliminates GPU$\leftrightarrow$CPU synchronization stalls, $O(N^2)$ CPU arc-length projection, and spline resampling. Straight segments admit closed-form, vectorized segment-segment distances $d(e_i, e_j)$ and compact-support barrier energies directly inside the differentiable tensor graph.
2. **Provable Crossing Prevention During Optimization Steps:** For linear vertex updates $p_i(\alpha) = p_i + \alpha \Delta p_i$, non-crossing is an exact algebraic condition (conservative distance-bound clamping or exact cubic edge-edge Continuous Collision Detection). Integrating the maximum safe step $\alpha_{\max}$ into line search guarantees **ambient isotopy preservation**—strands can never pass through one another.
3. **Scaling to Higher Segment Counts ($N$):** Removing the spline bottleneck and exploiting compact-support segment barriers with broad-phase spatial culling allows $N$ to scale from the current $64\text{–}256$ range to $512\text{–}4096+$ segments.
4. **Better Analytical Behavior & Rigorous Dynamics:** A single, uncorrupted variational objective $E(P)$ restores exact gradient flow, preserves Adam/L-BFGS/QQN momentum and curvature histories, enables exact discrete geometric invariants (e.g., closed-form Gauss writhe), and opens the door to rigorous physical dynamics (bending elasticity, symplectic/variational integrators).

---

## 2. Diagnosis: Why the Spline Interpretation Bottlenecks the Model

As documented in [`algorithm-and-math.md`](./algorithm-and-math.md) (§3.4, §5.1–5.2), the alternating frozen-spline step introduces four structural liabilities:

| Liability | Current Mechanism (`main.js`) | Mathematical / Computational Consequence |
| :--- | :--- | :--- |
| **Geometric Split-Brain** | Losses evaluate vertex-to-vertex chords; redistribution fits a cubic Catmull-Rom spline; tube rendering uses discrete chords. | The energy functional and the re-parameterization step optimize *different curves*. Catmull-Rom splines also lack the convex-hull property and can overshoot tight bends. |
| **GPU$\leftrightarrow$CPU Sync & $O(N^2)$ Projection** | `redistributeAlongFrozenSpline()` calls `state.points.arraySync()`, builds an $8N$-sample CPU arc-length table, runs an $N \times 8N$ brute-force nearest-sample search, steps a secondary TF.js optimizer, and calls `state.points.assign()`. | Forces synchronous GPU readback and upload on *every* step (3 times per animation frame), dominating runtime and capping practical $N$ around $64\text{–}256$. |
| **Optimizer State Corruption** | `state.points.assign(newPoints)` mutates $P$ *outside* the main optimizer between steps. | Corrupts Adam's moment estimates $(m_t, v_t)$ and violates the L-BFGS/QQN secant condition $y_k^T s_k > 0$, degrading quasi-Newton convergence and preventing true monotonic energy descent. |
| **No Topological Barrier** | Vertex repulsion $1/(d_{ij}^2 + 10^{-3})$ is finite at $d_{ij} = 0$, ignores segment interiors, and spline resampling teleports vertices along curved paths. | Strands can pass through each other between vertices or during a large step, silently changing knot type (e.g., trefoil $3_1$ unknotting to $0_1$). |

```mermaid
flowchart LR
    subgraph Current["Current Hybrid Pipeline (Split Geometry)"]
        direction LR
        P1["Vertices P"] --> L1["Vertex-Only Loss<br/>(GPU)"]
        L1 --> U1["Optimizer Step"]
        U1 --> S1["CPU Sync + 8N Spline Table<br/>+ O(N^2) Projection"]
        S1 -->|"Mutates P outside optimizer"| P1
    end
```

---

## 3. The Pure Polygonal Formulation

### 3.1 Unified State Space

Let the knot be an ordered cycle of $N$ vertices $P = (p_0, \dots, p_{N-1}) \in \mathbb{R}^{N \times 3}$ defining $N$ straight closed segments:
$$e_i = \big\{ p_i(u) = (1 - u)\,p_i + u\,p_{(i+1)\bmod N} \;\big|\; u \in [0, 1] \big\}, \qquad i = 0, \dots, N - 1.$$

The configuration space of **embedded** (non-self-intersecting) polygonal knots is the open subset
$$\mathcal{P}_N = \Big\{ P \in \mathbb{R}^{3N} \;\Big|\; e_i \cap e_j = \emptyset \;\;\forall\, (i, j) \text{ non-adjacent},\;\; \|p_{i+1} - p_i\|_2 > 0 \Big\} \subset \mathbb{R}^{3N}.$$

Each connected component of $\mathcal{P}_N$ corresponds to a fixed polygonal ambient isotopy class (knot type). Keeping iterates strictly inside $\mathcal{P}_N$—and keeping the straight-line homotopy between consecutive iterates inside $\mathcal{P}_N$—guarantees topological invariance without any external spline or post-hoc verification.

```mermaid
flowchart LR
    subgraph Proposed["Proposed Pure Polygonal Pipeline (Single Geometry)"]
        direction LR
        P2["Polygon P in P_N"] --> L2["Exact Segment Energy E(P)<br/>Edge + Bending + Barrier (+ Entropy)"]
        L2 --> G2["Clean Gradient / QQN / L-BFGS Direction dP"]
        G2 --> C2["Exact CCD / Distance-Bound<br/>Max Safe Step alpha_max"]
        C2 --> LS2["Line Search on (0, alpha_max]"]
        LS2 --> P2
    end
```

### 3.2 Closed-Form Differentiable Segment-Segment Distance

For any non-adjacent pair of straight segments $e_i = [a_0, a_1]$ and $e_j = [b_0, b_1]$ (with edge vectors $u = a_1 - a_0$, $v = b_1 - b_0$, and offset $w = a_0 - b_0$), the squared closest distance
$$d^2(e_i, e_j) = \min_{s, t \in [0, 1]} \| (a_0 + s u) - (b_0 + t v) \|_2^2$$
is a strictly convex (or degenerate linear) $2 \times 2$ quadratic program on the unit square $[0, 1]^2$. Defining
$$A = u \cdot u, \qquad B = u \cdot v, \qquad C = v \cdot v, \qquad D = u \cdot w, \qquad E = v \cdot w, \qquad \Delta = AC - B^2 \ge 0,$$
the unconstrained minimizer $(s^*, t^*) = \big(\frac{BE - CD}{\Delta},\; \frac{AE - BD}{\Delta}\big)$ is clamped to the boundary of $[0, 1]^2$ in closed form (Ericson, 2004; Lumelsky, 1985), requiring only dot products, divisions, and `clamp` operations—zero iterations, fully vectorizable on GPU/CPU, and differentiable almost everywhere with exact gradients via Danskin's theorem:
$$\nabla_{a_0} d^2(e_i, e_j) = 2(1 - s^*)\,\delta, \quad \nabla_{a_1} d^2(e_i, e_j) = 2 s^*\,\delta, \quad \nabla_{b_0} d^2(e_i, e_j) = -2(1 - t^*)\,\delta, \quad \nabla_{b_1} d^2(e_i, e_j) = -2 t^*\,\delta,$$
where $\delta = p_i(s^*) - p_j(t^*)$ is the closest-point separation vector.

By contrast, exact closest-point distance between two cubic Catmull-Rom segments has no closed-form solution and requires iterative nonlinear root-finding per pair.

### 3.3 Composite Polygonal Energy Functional

Replacing vertex-only soft repulsion and external spline redistribution yields a single, pure, differentiable energy $E(P)$ on $\mathcal{P}_N$:
$$E(P) = E_{\text{edge}}(P) + E_{\text{bend}}(P) + E_{\text{barrier}}(P) + w_H\,E_{\text{entropy}}(P).$$

1. **Edge-Length Stretching Energy ($E_{\text{edge}}$):**
   Identical to the existing spring term, enforcing uniform segment lengths $\ell_i = \|e_i\|_2 \approx d_0$ without needing an external arc-length redistribution pass:
   $$E_{\text{edge}}(P) = \frac{k_s}{2} \sum_{i=0}^{N-1} \left(\frac{\ell_i - d_0}{d_0}\right)^2.$$
   *(Dimensionless normalization by $d_0^2$ makes stiffness $k_s$ scale-invariant as $N$ increases and $d_0 \propto 1/N$.)*

2. **Discrete Bending / Curvature Energy ($E_{\text{bend}}$, Replaces Spline Smoothing):**
   One subtle role the Catmull-Rom spline previously played was smoothing out sharp kinks. On a polygonal chain, this is achieved directly and analytically via discrete elastic-rod bending energy using unit tangents $\hat{t}_i = e_i / \ell_i$:
   $$E_{\text{bend}}(P) = k_b \sum_{i=0}^{N-1} \frac{2\,(1 - \hat{t}_{i-1} \cdot \hat{t}_i)}{\bar{\ell}_i}, \qquad \bar{\ell}_i = \frac{\ell_{i-1} + \ell_i}{2}.$$
   Since $2(1 - \cos\theta_i) = 4\sin^2(\theta_i / 2) \approx \theta_i^2$, this converges as $N \to \infty$ to the classical Euler–Bernoulli elastic bending integral $\frac{1}{2} k_b \int_\Gamma \kappa(s)^2\,ds$ (Bergou et al., 2008). Because it is part of $E(P)$, its gradient is exact and never fights the optimizer.

3. **Compact-Support $C^2$ Crossing-Barrier Potential ($E_{\text{barrier}}$):**
   Replace the bounded vertex repulsion $1/(d_{ij}^2 + 10^{-3})$ with a **diverging, compactly supported $C^2$ logarithmic barrier** (following Incremental Potential Contact / IPC, Li et al., 2020) evaluated on exact non-adjacent segment distances $d_{ij} = d(e_i, e_j)$:
   $$b(d; \hat{d}) = \begin{cases} -(d - \hat{d})^2 \ln\!\left(\dfrac{d}{\hat{d}}\right), & 0 < d < \hat{d}, \\[6pt] 0, & d \ge \hat{d}, \end{cases}$$
   $$E_{\text{barrier}}(P) = \kappa_b \sum_{|i - j|_{\text{cyc}} > 1} b\!\big(d(e_i, e_j);\; \hat{d}\big).$$
   Key analytical properties of $b(d; \hat{d})$:
   - **Infinite topological wall:** $\lim_{d \to 0^+} b(d; \hat{d}) = +\infty$, so no continuous energy-decreasing trajectory can ever reach $\partial \mathcal{P}_N$.
   - **Exact $C^2$ smoothness at cutoff:** $b(\hat{d}) = b'(\hat{d}) = b''(\hat{d}) = 0$, avoiding the non-zero tail of the current sigmoid mask $\sigma(10(r_c^2 - d^2))$ and making second-order/quasi-Newton Hessians (L-BFGS, QQN) well-conditioned.
   - **Strict sparsity:** Pairs with $d(e_i, e_j) \ge \hat{d}$ contribute identically zero energy and zero gradient, enabling exact spatial-hash / BVH culling.

   *(Optional long-range alternative:* For global repulsive relaxation akin to Möbius energy or Tangent-Point Energy, an exact discrete $1/d(e_i, e_j)^p$ or quadrature-evaluated segment TPE term can be summed alongside $E_{\text{barrier}}$.)*

4. **Optional Distance-Entropy Regularizer ($E_{\text{entropy}}$):**
   Retains full compatibility with the existing soft-histogram Shannon entropy $H(D)$ (evaluated on vertices or segment midpoints) while allowing the barrier $E_{\text{barrier}}$ to prevent high-entropy forces from unknotting the curve.

---

## 4. Provable Prevention of String Crossings During Optimization Steps

Even with an infinite energy barrier at $d = 0$, a **finite** discrete optimization step $P^{(k+1)} = P^{(k)} + \alpha\,\Delta P$ can tunnel *across* the barrier in a single jump if $\alpha$ is too large. On a pure polygonal chain, we can prevent tunneling with **mathematical certainty** at two levels of tightness.

### 4.1 Level 1: Conservative Distance-Bound Step Clamping (Fast & Vectorizable)

Suppose every vertex $p_i$ moves linearly along $p_i(\alpha) = p_i + \alpha\,\Delta p_i$ for $\alpha \in [0, 1]$. For any non-adjacent segment pair $(e_i, e_j)$ currently separated by $d_{ij} = d(e_i, e_j) > 0$, the maximum rate at which any point on $e_i(\alpha)$ and any point on $e_j(\alpha)$ can approach each other is bounded by the sum of their endpoint speeds:
$$v_{ij}^{\max} = \max\!\big(\|\Delta p_i\|_2,\, \|\Delta p_{i+1}\|_2\big) + \max\!\big(\|\Delta p_j\|_2,\, \|\Delta p_{j+1}\|_2\big).$$

Therefore, if
$$\alpha < \alpha_{\text{cons}} = \eta \min_{|i - j|_{\text{cyc}} > 1} \frac{d(e_i, e_j)}{v_{ij}^{\max} + \epsilon}, \qquad \eta \in (0.8, 0.95),$$
then **no two non-adjacent segments can touch or cross anywhere on $[0, \alpha]$**.

- **Cost:** Practically $O(1)$ overhead—it reuses the exact $d(e_i, e_j)$ distances already computed for $E_{\text{barrier}}$ (or only active pairs within $\hat{d} + 2\Delta_{\max}$).
- **Vectorization:** Pure element-wise division and `min` reduction in TF.js / WebGPU / TypedArrays.
- **Global fallback:** Even simpler, $\alpha < \eta \frac{d_{\min}}{2 \max_i \|\Delta p_i\|_2}$ is a valid one-line global bound.

### 4.2 Level 2: Exact Edge-Edge Continuous Collision Detection (CCD)

When two strands slide nearly parallel to each other, Level 1's conservative bound can be overly cautious. For exact, tight step bounds, two straight segments $e_i(\alpha) = [a_0(\alpha), a_1(\alpha)]$ and $e_j(\alpha) = [b_0(\alpha), b_1(\alpha)]$ intersect at time $\alpha \in [0, 1]$ **only if** their four endpoints become coplanar:
$$f_{ij}(\alpha) = \det\Big(a_1(\alpha) - a_0(\alpha),\;\; b_0(\alpha) - a_0(\alpha),\;\; b_1(\alpha) - a_0(\alpha)\Big) = 0.$$

Because each argument is affine in $\alpha$, $f_{ij}(\alpha) = c_3 \alpha^3 + c_2 \alpha^2 + c_1 \alpha + c_0$ is a **univariate cubic polynomial** (Provot, 1997; Bridson et al., 2002).

1. **Broad-phase filter:** Only test non-adjacent pairs whose swept axis-aligned bounding boxes (AABBs over $\alpha \in [0, 1]$) overlap. For typical optimization steps, only $O(N)$ pairs survive.
2. **Narrow-phase cubic roots:** Solve $f_{ij}(\alpha) = 0$ on $[0, 1]$ (closed-form Cardano/trigonometric solver or tight inclusion root-finder such as Tight-Inclusion CCD, Wang et al., 2021).
3. **Segment overlap test:** At each real root $\alpha^* \in [0, 1]$, compute the 2D closest-point parameters $(s^*, t^*) \in [0, 1]^2$ for $e_i(\alpha^*)$ and $e_j(\alpha^*)$. If $d(e_i(\alpha^*), e_j(\alpha^*)) \approx 0$ (coplanar intersection), record $\alpha^*$.
4. **Global maximum safe step:** Set $\alpha_{\max} = \eta \min\big(1,\; \min_{(i,j)} \alpha^*_{ij}\big)$ with $\eta \approx 0.9$.

### 4.3 Integration with Existing Optimizers (QQN, L-BFGS, Adam)

| Optimizer | Current Step | Crossing-Free Polygonal Step |
| :--- | :--- | :--- |
| **QQN** (`js/optimizer-qqn.js`) | Golden-section search on $t \in [0, 1]$ along $\Delta x(t) = t(1-t)d_{\text{sd}} + t^2 d_{\text{lbfgs}}$. | Compute $\alpha_{\max}$ for the candidate chord (or re-parameterize the search to $t \in [0, t_{\max}]$ via piecewise linear sub-checks / conservative bound on $\max_{t\in[0,t_{\max}]} \|\Delta x'(t)\|$), then run golden-section search strictly inside the crossing-free domain. |
| **L-BFGS** (`js/optimizer-lbfgs.js`) | Fixed step $x_{k+1} = x_k - \eta H_k g_k$ (no line search; prone to overshoot). | Compute $\alpha_{\max}$ along $d_k = -H_k g_k$, initialize Armijo backtracking at $\alpha = \min(1, \alpha_{\max})$, and halve $\alpha$ until $E(P + \alpha d_k) \le E(P) + c_1 \alpha g_k^T d_k$. Guarantees both monotonic descent and strict non-crossing. |
| **Adam** (`js/optimizer-adam.js`) | Unchecked adaptive step $\Delta P_{\text{adam}}$. | Clamp the proposed step $\Delta P_{\text{adam}} \leftarrow \min(1, \alpha_{\max})\,\Delta P_{\text{adam}}$ before applying. |

**Theorem (Isotopy Invariance of Filtered Descent):** *If $P^{(0)} \in \mathcal{P}_N$ and every iteration updates $P^{(k+1)} = P^{(k)} + \alpha_k \Delta P^{(k)}$ with $\alpha_k \in (0, \alpha_{\max}^{(k)})$, then the straight-line homotopy $H_k(\tau) = P^{(k)} + \tau \alpha_k \Delta P^{(k)}$ lies in $\mathcal{P}_N$ for all $\tau \in [0, 1]$. Consequently, $P^{(k)}$ is ambiently isotopic to $P^{(0)}$ for all $k \ge 0$.*

---

## 5. Scaling to High Segment Counts ($N$) & Complexity Analysis

Disabling the spline interpretation removes the CPU bottleneck immediately, and combining compact-support segment barriers with broad-phase spatial culling breaks the $O(N^2)$ scaling wall for physics steps.

### 5.1 Broad-Phase Spatial Culling (Uniform Grid / Spatial Hash)

Because $b(d; \hat{d}) \equiv 0$ for all $d \ge \hat{d}$, we only need to evaluate segment pairs whose AABBs (expanded by $\hat{d}/2$, or swept by $\Delta P$ for CCD) intersect:

1. Hash each segment's expanded AABB into a 3D uniform spatial grid of cell size $h = \max(\hat{d},\; 2 d_0)$.
2. Collect candidate non-adjacent pairs $(i, j)$ sharing at least one cell.
3. For a well-spaced knot of length $L = N d_0$ and local thickness $\sim \hat{d}$, each segment has $O(1)$ neighbors within distance $\hat{d}$, yielding **$O(N)$ active pairs** instead of $O(N^2)$.

### 5.2 Complexity Comparison

| Operation | Current Hybrid (Spline + Dense Vertex) | Pure Polygonal (Dense Tensor) | Pure Polygonal (Spatial-Hash Culled) |
| :--- | :--- | :--- | :--- |
| **Edge + Bending Energy** | $O(N)$ (edge only) | $O(N)$ | $O(N)$ |
| **Repulsion / Barrier** | $O(N^2)$ (soft vertex, no barrier) | $O(N^2)$ (exact segment barrier) | **$O(N)$ expected** (exact segment barrier) |
| **Arc-Length Redistribution** | $O(N^2)$ CPU + GPU$\leftrightarrow$CPU sync | **Eliminated ($0$)** | **Eliminated ($0$)** |
| **Crossing Prevention (CCD)** | None (allows pass-through) | $O(N^2)$ (Level 1) / $O(N)$ narrow-phase | **$O(N)$ expected** (broad + narrow phase) |
| **Optimizer Conditioning** | Degraded (external mutation of $P$) | **Exact** (uncorrupted $E(P)$) | **Exact** (uncorrupted $E(P)$) |
| **Practical Interactive $N$** | $64\text{–}256$ | $256\text{–}512$ | **$1024\text{–}4096+$** |

*(Note: Evaluating the full $N \times N$ Minkowski distance matrix for visual display or dense entropy remains $O(N^2)$, but it only needs to be computed for rendering or downsampled to a fixed visual resolution—e.g. $256 \times 256$—rather than inside every inner physics/line-search step!)*

---

## 6. Analytical Benefits, Richer Structure & Rigorous Dynamics

Moving to a pure polygonal representation is not merely an optimization—it strengthens the mathematical foundations of the entire lab:

### 6.1 Exact Discrete Differential Geometry & Topological Invariants

On a straight-segment polygon $\Gamma(P)$, classical continuous invariants admit **exact, quadrature-free closed forms**:

- **Exact Discrete Writhe $W(K)$ (Klenin & Langowski, 2000):** The double Gauss integral between two straight segments $e_i$ and $e_j$ equals the signed solid angle $\Omega_{ij} / 4\pi$ of the spherical quadrilateral spanned by the four unit vectors connecting their endpoints—computed analytically via four `atan2` / cross-product evaluations with zero discretization error.
- **Exact Piecewise-Linear Minkowski Causality:** For straight segments in $\mathbb{R}^{2,1}$, the causal character of each segment is constant along its entire edge ($\Delta s_i^2 = \Delta r_i^2 - c^2 \Delta t_i^2$), and the exact crossing points in any projection direction $v \in S^2$ are exact 2D line-segment intersections—making the correspondence between 2D crossings and Minkowski causal-inversion islands (`research-agenda.md` RQ2) analytically exact.
- **Discrete Curvature & Torsion:** Turning angles $\theta_i$ and dihedral angles $\phi_i$ between consecutive osculating planes are exact geometric quantities, directly matching the Bishop parallel-transport frame already used in `generateTubeMesh()`.

### 6.2 Richer Knot Structure at High $N$

Supporting $N = 512\text{–}2048+$ segments without strand pass-through enables experiments that are currently infeasible:

- **Complex Knot Families:** High-crossing prime knots ($7_1, 8_{19}, 10_{124}$), $(p, q)$ torus knots with large $p, q$, composite knots ($3_1 \# 3_1$, granny vs. square knots), and multi-component links (Hopf, Whitehead, Borromean rings—straightforward to support as multiple closed polygonal index ranges).
- **Small-$c$ Causal-Inversion Island Resolution (RQ2):** In [`research-agenda.md`](./research-agenda.md) §2, resolving individual crossing islands as $c \to 0^+$ requires $d_0 \ll c\,\Delta t_{\min}$. Higher $N$ shrinks $d_0 \propto 1/N$, dramatically widening the clean asymptotic window where timelike island counts match crossing numbers.
- **Fine-Scale Entropy Buckling (RQ3):** Distance-entropy maximization ($w_H > 0$) induces multi-scale folding and symmetry breaking that coarse $N = 64$ polygons artificially smooth out or self-intersect through.

### 6.3 Pathway to Rigorous Physical Dynamics

Because $E(P)$ is now a single, smooth ($C^2$), crossing-free potential energy on $\mathcal{P}_N$, the lab can move beyond heuristic gradient descent to **true physical dynamics**:

- **Damped & Conservative Hamiltonian Dynamics:** Assign vertex masses $m_i = \frac{1}{2}\rho(\ell_{i-1} + \ell_i)$ and evolve $(P, V)$ under
  $$M \ddot{P} = -\nabla E(P) - \gamma \dot{P}$$
  using a **variational / implicit-Euler IPC integrator** (minimizing the incremental potential $\frac{1}{2h^2}\|P - \tilde{P}\|_M^2 + E(P)$ at each time step with CCD-filtered L-BFGS/QQN). This guarantees unconditional numerical stability, exact energy dissipation, and zero strand pass-through even under high-velocity elastic recoil or external perturbations.
- **Elastic Rod Twisting (Kirchhoff Rods):** Pairing the Bishop frame already computed in `generateTubeMesh()` with a scalar twist angle per edge extends $E(P)$ to a full discrete elastic rod (Bergou et al., 2008), enabling supercoiling (writhe-to-twist conversion, $\mathrm{Lk} = \mathrm{Tw} + \mathrm{Wr}$) and plectoneme formation in DNA-like knots.

---

## 7. Implementation Roadmap & Migration Path

To preserve full backward compatibility (especially for the Suite 5 ablation study in [`research-agenda.md`](./research-agenda.md) comparing spline redistribution against pure polygonal flow), the migration can be rolled out in four clean phases:

### Phase 1: Decouple & Toggle the Spline Interpretation
- Expose a `geometryMode: 'polygonal' | 'spline-hybrid'` setting (defaulting to `'polygonal'` once validated; `'spline-hybrid'` preserves legacy `redistributeAlongFrozenSpline()` for ablations).
- In `'polygonal'` mode, skip `redistributeAlongFrozenSpline()` completely, eliminating all per-step `arraySync()`/`assign()` calls.
- Add dimensionless `E_edge` and discrete bending energy `E_bend` (with UI/CLI slider `bendStiffness`).

### Phase 2: Exact Segment-Segment Distance & $C^2$ IPC Barrier
- Implement vectorized `computeSegmentPairDistances(points)` (closed-form clamped $2\times 2$ QP) in pure tensor ops (or typed-array / WASM kernel for high-$N$ CLI sweeps).
- Implement `computeBarrierLoss(points, dHat, kappa)` using the $C^2$ clamped log-barrier $b(d; \hat{d})$.
- Add unit tests verifying finite-difference gradient agreement ($< 10^{-5}$ relative error) and barrier divergence as $d \to 0^+$.

### Phase 3: Crossing-Free Step Filtering (CCD + Line Search)
- Implement **Level 1** conservative distance-bound clamping $\alpha_{\text{cons}}$ first (fast, drop-in safety for Adam, L-BFGS, and QQN).
- Upgrade `OptimizerLbfgs` (`js/optimizer-lbfgs.js`) from fixed step size to Armijo backtracking initialized at $\alpha_{\max}$, and constrain `OptimizerQQN` (`js/optimizer-qqn.js`) to the safe interval.
- Implement **Level 2** exact cubic edge-edge CCD with swept-AABB broad-phase filtering for tight, non-conservative steps.
- Verify zero unknotting across the Suite 5 pass-through stress test (`trefoil` under high stiffness / aggressive learning rates) using `pyknotid` Alexander-polynomial checks.

### Phase 4: Spatial Hashing & High-$N$ / Dynamics Extensions
- Add 3D uniform spatial hashing (`cellSize = max(dHat, 2 * d0)`) to reduce barrier and CCD evaluation from $O(N^2)$ to $O(N)$.
- Raise UI/CLI segment limits to $N \in [16, 2048+]$, decoupling the $N \times N$ heatmap canvas resolution from the simulation resolution (downsampling when $N > 256$).
- Optionally add implicit-Euler IPC dynamics and closed-form Klenin–Langowski writhe $W(K)$ to the live metrics panel.

---

## 8. Key References

1. **Li, M., Ferguson, Z., Schneider, T., Langlois, T., Zorin, D., Panozzo, D., Jiang, C., & Kaufman, D. M. (2020).** *Incremental Potential Contact: Intersection- and Inversion-Free, Large-Deformation Dynamics.* ACM Transactions on Graphics (SIGGRAPH), 39(4), Article 49. — Introduces the $C^2$ clamped log-barrier and CCD-filtered line search for guaranteed non-crossing optimization and dynamics.
2. **Provot, X. (1997).** *Collision and Self-Collision Handling in Cloth Model Dedicated to Design Garments.* Graphics Interface, 177–189. — Derives the cubic coplanarity equation for exact edge-edge Continuous Collision Detection.
3. **Bridson, R., Fedkiw, R., & Anderson, J. (2002).** *Robust Treatment of Collisions, Contact and Friction for Cloth Animation.* ACM Transactions on Graphics, 21(3), 594–603. — Standardizes robust cubic CCD root-finding and proximity repulsion for piecewise-linear meshes.
4. **Wang, B., Ferguson, Z., Schneider, T., Jiang, X., Attene, M., & Panozzo, D. (2021).** *A Large-Scale Benchmark and an Inclusion-Based Algorithm for Continuous Collision Detection.* ACM Transactions on Graphics, 40(5), Article 188. — Floating-point-safe tight-inclusion CCD eliminating false negatives from cubic solver round-off.
5. **Bergou, M., Wardetzky, M., Robinson, S., Audoly, B., & Grinspun, E. (2008).** *Discrete Elastic Rods.* ACM Transactions on Graphics (SIGGRAPH), 27(3), Article 63. — Establishes the discrete bending and Bishop-frame twisting energies for polygonal curves.
6. **Klenin, K., & Langowski, J. (2000).** *Computation of Writhe in Modeling of Supercoiled DNA.* Biopolymers, 54(5), 307–317. — Derives the exact closed-form solid-angle formula for the Gauss writhe of polygonal curves.
