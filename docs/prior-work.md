# Prior and Related Work — Spacelike Knots (Knot Topology Lab)

## 1. Executive Positioning

The **Spacelike Knots** lab (`physics/spacelike-knots/`) sits at the intersection of four distinct mathematical and computational fields: **(1) geometric knot theory and repulsive knot energies** (relaxing embedded 3D closed curves via spring-repulsion functionals), **(2) Lorentzian differential geometry and causal knot/link theory** (endowing $\mathbb{R}^3$ with the flat $(2+1)$-dimensional Minkowski metric $\mathbb{E}_1^3$ to interpret pairwise separations as timelike, spacelike, or null), **(3) distance-matrix and contact-map analysis of knotted space curves** (originating in polymer/protein topology), and **(4) differentiable geometric optimization** (comparing first-order Adam, limited-memory quasi-Newton L-BFGS, and a quadratic-path QQN hybrid, plus a continuous Shannon-entropy distance-diversity regularizer inspired by the Erdős distinct-distances problem). While individual components—spring-repulsion knot relaxation, Minkowski $(2+1)$ causal classification, and distance-matrix visualization—have deep roots in prior literature, their synthesis into an interactive Minkowski causal-diagram analyzer with $\mathrm{SO}(3)$ causal-extremal orientation search and distance-entropy regularization represents an underexplored empirical niche.

---

## 2. Foundational Literature

### 2.1 Geometric Knot Energies

- **O'Hara (1991), *Energy of a knot* (*Topology*, 30(2), 241–247; DOI: `10.1016/0040-9383(91)90010-2`):** Introduced scale-invariant renormalized electrostatic repulsion functionals $E^{(\alpha)}(\gamma)$ for smooth closed curves $\gamma \subset \mathbb{R}^3$ that diverge to $+\infty$ as a curve approaches self-intersection, establishing an infinite topological energy barrier preventing strand pass-through under gradient flow.
  - *Connection to this lab:* `computeRepulsionLoss` (`main.js:634`) implements a softened, cutoff-masked discrete $1/(d_{ij}^2 + \epsilon)$ analogue of O'Hara's $1/|x - y|^2$ electrostatic repulsion. Unlike O'Hara's renormalized integral, the lab's finite softening $\epsilon = 0.001$ does *not* enforce an infinite crossing barrier.
- **Freedman, He, and Wang (1994), *Möbius energy of knots and unknots* (*Annals of Mathematics*, 139(1), 1–50; DOI: `10.2307/2946626`):** Proved that O'Hara's $E^{(2)}$ energy is invariant under the 10-dimensional Möbius group of $S^3$, that the round circle uniquely minimizes the energy among all loops, and that every prime knot class admits a $C^{1,1}$ energy minimizer.
  - *Connection to this lab:* Provides the rigorous analytical baseline for canonical knot shapes (unknot as round circle, prime knots as smooth minimizers) against which the lab's spring + soft-cutoff repulsion + arc-length redistribution flow can be benchmarked.

### 2.2 Causality, Spacetime Linking, and Lorentzian Curves

- **Natário and Tod (2004), *Linking, Legendrian linking and causality* (*Proceedings of the London Mathematical Society*, 88(1), 251–272; DOI: `10.1112/S0024611503014424`):** Formalized R. J. Low's conjecture connecting causal relations between events in globally hyperbolic spacetimes to Legendrian linking of their skies (spheres of null geodesics) in the contact manifold of light rays, proving the result in $(2+1)$-dimensional Minkowski space $\mathbb{R}^{2,1}$.
- **Chernov and Nemirovski (2010), *Legendrian links, causality, and the Low conjecture* (*Geometric and Functional Analysis*, 19(4), 1320–1333; DOI: `10.1007/s00039-009-0039-x`, arXiv: `0810.5091`):** Proved the Legendrian Low conjecture for globally hyperbolic spacetimes whose Cauchy surface has universal cover diffeomorphic to an open domain in $\mathbb{R}^m$, establishing that two events are causally related if and only if their skies are non-trivially Legendrian linked.
  - *Connection to this lab:* Whereas Low, Natário–Tod, and Chernov–Nemirovski study causal relations via Legendrian links in the *space of null geodesics*, this lab takes the dual, concrete viewpoint in $\mathbb{R}^{2,1}$: embedding a single closed knot directly in $(2+1)$ Minkowski space and mapping the causal relation (timelike future/past, spacelike, null) for every pair of points $(p_i, p_j)$ along the knot.

### 2.3 Curve Framing, Optimization, and Distance Diversity

- **Bishop (1975), *There is more than one way to frame a curve* (*The American Mathematical Monthly*, 82(3), 246–251):** Introduced the rotation-minimizing (parallel-transport) frame, which remains well-defined at inflection points where the Frenet–Serret frame degenerates.
  - *Connection to this lab:* Directly implemented in `generateTubeMesh()` (`main.js:1166-1235`), which transports a normal frame along discrete tangents and distributes the closed-loop holonomy twist uniformly for solid-view rendering and STL export.
- **Liu and Nocedal (1989), *On the limited memory BFGS method for large scale optimization* (*Mathematical Programming*, 45, 503–528; DOI: `10.1007/BF01589116`):** Defined the two-loop L-BFGS recursion storing the $m$ most recent secant pairs $(s_k, y_k)$.
  - *Connection to this lab:* Directly implemented in `js/optimizer-lbfgs.js` ($m = 10$, fixed step size) and forms the quasi-Newton branch of `js/optimizer-qqn.js`.
- **Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization* (*ICLR 2015*, arXiv: `1412.6980`):** First-order adaptive moment optimizer used as the default solver (`js/optimizer-adam.js`) and for $\mathrm{SO}(3)$ rotation search (`main.js:232`).
- **Guth and Katz (2015), *On the Erdős distinct distances problem in the plane* (*Annals of Mathematics*, 181(1), 155–190; DOI: `10.4007/annals.2015.181.1.2`, arXiv: `1106.1625`):** Resolved Erdős's 1946 conjecture up to a logarithmic factor, showing $N$ points in $\mathbb{R}^2$ determine $\Omega(N / \log N)$ distinct distances.
  - *Connection to this lab:* `index.html:248` and `main.js:676` explicitly frame `computeEntropyLoss` (maximizing Shannon entropy of a soft pairwise-distance histogram) as a continuous 1-manifold "Erdős reframing" maximizing distance diversity.

---

## 3. Closely Related Models & Recent Work

- **Repulsive Curves — Yu, Schumacher, and Crane (2021), *Repulsive Curves* (*ACM Transactions on Graphics*, 40(2), Article 10; DOI: `10.1145/3439429`, arXiv: `2006.07859`):** Minimizes the tangent-point energy (TPE) using fractional Sobolev–Slobodeckij gradient descent and hierarchical multigrid acceleration to relax and untangle 3D curves while strictly preventing self-intersection, with optional inextensibility constraints.
  - *Comparison:* Yu et al. solve the exact topological-preservation and resolution-independence problems that `spacelike-knots`'s plain Euclidean-gradient soft repulsion exhibits, at the cost of significantly more complex Sobolev preconditioning. `spacelike-knots` instead relies on alternating arc-length redistribution (`redistributeAlongFrozenSpline`) and a custom quadratic-path quasi-Newton optimizer (`OptimizerQQN`).
- **Differential Geometry of Closed Spacelike Curves in $\mathbb{E}_1^3$:** A body of Lorentzian differential geometry literature studies curves $\gamma: S^1 \to \mathbb{E}_1^3$ whose tangent vector is everywhere spacelike ($\langle \gamma', \gamma' \rangle > 0$), analyzing Lorentzian Frenet/Bishop frames, total curvature bounds (Fáry–Milnor analogues), and spacelike regular homotopy classes.
  - *Comparison:* In standard Lorentzian geometry, a *spacelike knot* requires the *tangent* $\gamma'(s)$ to be spacelike everywhere (a local differential condition). By contrast, `spacelike-knots` examines the *global pairwise* causal relation $\Delta r_{ij}^2 - c^2 \Delta t_{ij}^2$ between all pairs $(i, j)$, and optimizes global $\mathrm{SO}(3)$ orientations to maximize pairwise spacelike, timelike, or lightlike character. Note that any closed curve in $\mathbb{R}^{2,1}$ cannot be globally timelike (since $t(s)$ must achieve a maximum and minimum, where $dt/ds = 0$), which imposes fundamental geometric bounds on `optimizeRotation('timelike')`.
- **Distance Matrices & Contact Maps in Polymer Knot Topology:** In computational biophysics and polymer physics, $N \times N$ pairwise Euclidean distance matrices and thresholded contact maps are standard diagnostics for knotted proteins and ring polymers, paired with topological identification pipelines (e.g., `pyknotid`, Topoly, persistent homology) to locate slipknots and knotted cores.
  - *Comparison:* `spacelike-knots` extends the classical Euclidean distance matrix directly to a **Minkowski causal matrix** with future/past directional asymmetry ($\delta t_{ij} = t_i - t_j$), turning over/under crossings along the chosen time axis into localized red/blue causal-inversion islands.

---

## 4. Comparable Software, Benchmarks & Interactive Labs

| Tool / Library | Primary Domain | Relaxation / Energy | Causal / Lorentzian Analysis | Headless / Batch Support | Notable Capabilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **KnotPlot** (Scharein, 1998 PhD thesis, UBC) | Interactive 3D knot visualization & topology | Spring + electrostatic repulsion, bead-stick physics | No | Scriptable (CLI / Python / Lua) | Extensive knot zoo, Reidemeister moves, tangle editing, publication rendering |
| **Repulsive Curves** (Yu, Schumacher & Crane, 2021) | Geometric computing & graphics | Tangent-point energy + Sobolev-Slobodeckij + multigrid | No | C++ CLI / batch benchmarks | Resolution-independent convergence, strict non-crossing guarantee |
| **pyknotid** (Taylor et al., 2017, SPOCK project) | Polymer & mathematical knot identification | None (analysis only) | No | Pure Python library / CLI | Alexander, Jones, HOMFLY-PT polynomials, Gauss/DT codes, writhe, crossing matrices |
| **SnapPy** (Culler, Dunfield, Goerner & Weeks) | 3-manifold & hyperbolic knot topology | Hyperbolic triangulation (not curve relaxation) | No (hyperbolic $\mathbb{H}^3$) | Python API & GUI | Exact topological invariants, knot census, rigorous verification |
| **Spacelike Knots** (this lab) | Interactive browser math/physics lab | Edge spring + soft-cutoff $1/(d^2+\epsilon)$ + Shannon distance entropy + alternating spline redistribution | **Yes** — $(2+1)$ Minkowski causal matrix + $\mathrm{SO}(3)$ orientation search | **Not yet** (planned in `docs/cli-plan.md`) | Real-time TF.js optimization (Adam/L-BFGS/QQN), linked matrix-3D hover, WebXR VR, STL export |

---

## 5. Comparative Matrix

| Axis | O'Hara (1991) / Freedman–He–Wang (1994) | Yu, Schumacher & Crane (2021) | Chernov & Nemirovski (2010) | KnotPlot (Scharein, 1998) | **Spacelike Knots (This Lab)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **State Space** | Smooth $C^{1,1}$ curves $\gamma: S^1 \to \mathbb{R}^3$ | Discrete polygonal curves in $\mathbb{R}^3$ | Legendrian spheres in contact space of null geodesics | Polygonal knots/links in $\mathbb{R}^3$ | Polygonal loops $P \in \mathbb{R}^{N \times 3}$ + $(2+1)$ Minkowski metric |
| **Governing Rule** | Variational minimization of Möbius energy $E^{(2)}$ | Fractional Sobolev gradient descent on TPE | Contact isotopy & Legendrian linking | Spring-repulsion ODE / damped dynamics | Alternating TF.js gradient descent (Adam/L-BFGS/QQN) + frozen-spline arc-length step |
| **Topological Preservation** | Guaranteed ($\infty$ barrier) | Guaranteed ($\infty$ TPE barrier + line search) | Exact topological invariant (linking) | Heuristic (short steps + collision checks) | **Not guaranteed** (finite $\epsilon = 0.001$ allows pass-through) |
| **Lorentzian / Causal Structure** | None | None | Global causality in globally hyperbolic spacetimes | None | Pairwise $(2+1)$ Minkowski interval matrix + $\mathrm{SO}(3)$ causal-extremal rotation |
| **Distance-Diversity Objective** | None | None | None | None | Soft-histogram Shannon entropy $H(D)$ ("Erdős reframing") |
| **Per-Step Complexity** | Continuous (or $O(N^2)$ discrete) | $O(N \log N)$ via Barnes–Hut / multigrid | Topological (combinatorial) | $O(N^2)$ or spatial tree | $O(N^2 K_b)$ ($K_b = 32$); $12\times$ for QQN line search |
| **Empirical / Analytical Rigor** | Full analytical proofs | Proofs + large-scale C++ benchmarks | Full analytical proofs | Interactive + thesis benchmarks | Interactive prototype; no systematic benchmarks yet |

---

## 6. Novelty, Gaps & Open Questions

### What Is Well-Established

- **Spring-repulsion knot relaxation:** Using edge-length springs plus inverse-square non-adjacent repulsion is a classic heuristic (going back to Scharein's KnotPlot and discrete O'Hara energies).
- **Parallel-transport tube meshing:** Bishop framing with distributed loop twist is standard in computer graphics and knot visualization.
- **Pairwise distance matrices for knots:** Widely used in polymer physics and structural biology as contact maps.

### What Appears Novel or Underexplored

1. **Global Pairwise Minkowski Causal Diagrams of Embedded 3D Knots:** While Lorentzian geometry studies *locally* spacelike curves ($\langle \gamma', \gamma' \rangle > 0$) and Chernov–Nemirovski/Low study *Legendrian links of skies*, systematically studying the **global pairwise causal matrix** $\Delta s_{ij}^2 = \Delta r_{ij}^2 - c^2(t_i - t_j)^2$ of a 3D knot as a function of $\mathrm{SO}(3)$ orientation and speed-of-light $c$—and quantifying how crossing number / writhe / bridge number constrain the maximum achievable timelike, spacelike, or lightlike pair fractions—does not appear to have a standard quantitative characterization in the surveyed literature.
1. **Distance-Entropy Regularization of 3D Knots ($L_{\text{entropy}} = -w_H H(D)$):** Maximizing (or minimizing, once the sign bug is fixed) the differentiable Shannon entropy of the pairwise Euclidean distance distribution of a closed curve under fixed edge length is an intriguing continuous analogue of Erdős distinct-distance extremality. How high-entropy vs. low-entropy knot equilibria differ geometrically (e.g., symmetry breaking of the round unknot, or unfolding of torus knots) is empirically unexplored.
1. **QQN (Quadratic Quasi-Newton) + Alternating Frozen-Spline Redistribution:** Combining a quadratic Bézier search path $\Delta x(t) = t(1-t)d_{\text{sd}} + t^2 d_{\text{lbfgs}}$ (golden-section searched) with alternating 1-step arc-length gap-variance minimization on a frozen Catmull-Rom spline is an original heuristic hybrid whose convergence speed and stability relative to Adam, pure L-BFGS, and Sobolev-preconditioned flows have not been benchmarked.

### Research Gaps Feeding into `docs/research-agenda.md`

- **Gap 1 (Causal Extremality Bounds & Knot Topology):** What are the supremum/infimum timelike, spacelike, and lightlike pair fractions over $\mathrm{SO}(3)$ for canonical knot families ($0_1, 3_1, 4_1, 5_1, \dots$) as a function of $c$, and do causal-inversion island counts in the Minkowski matrix recover or lower-bound the minimum crossing number?
- **Gap 2 (Entropy-Extremal Knot Morphologies):** Does maximizing pairwise distance entropy $H(D)$ destabilize symmetric equilibrium shapes (like the planar circle for $0_1$ or $D_3$-symmetric trefoil $3_1$) into asymmetric, high-diversity 3D embeddings, and does minimizing $H(D)$ (negative $w_H$) drive knots toward symmetric / constant-distance-shell configurations?
- **Gap 3 (Optimizer & Redistribution Convergence vs. Topological Fidelity):** Under what parameter regimes $(k, r, r_c, \eta, \eta_{\text{red}})$ does the alternating physics + frozen-spline flow preserve knot type (verified by Alexander polynomial / crossing invariant), and does QQN outperform Adam and fixed-step L-BFGS in wall-clock time and final energy?

---

## 7. Annotated Bibliography

1. **O'Hara, J. (1991).** *Energy of a knot.* Topology, 30(2), 241–247. DOI: [10.1016/0040-9383(91)90010-2](https://doi.org/10.1016/0040-9383(91)90010-2). — Introduces renormalized $1/r^2$ self-repulsive knot energies with infinite crossing barriers.
1. **Freedman, M. H., He, Z.-X., & Wang, Z. (1994).** *Möbius energy of knots and unknots.* Annals of Mathematics, 139(1), 1–50. DOI: [10.2307/2946626](https://doi.org/10.2307/2946626). — Proves Möbius invariance, round-circle minimality of the unknot, and existence of smooth minimizers for prime knots.
1. **Yu, C., Schumacher, H., & Crane, K. (2021).** *Repulsive Curves.* ACM Transactions on Graphics, 40(2), Article 10. DOI: [10.1145/3439429](https://doi.org/10.1145/3439429), arXiv: [2006.07859](https://arxiv.org/abs/2006.07859). — Establishes state-of-the-art resolution-independent non-crossing curve optimization via tangent-point energy and Sobolev gradients.
1. **Natário, J., & Tod, P. (2004).** *Linking, Legendrian linking and causality.* Proceedings of the London Mathematical Society, 88(1), 251–272. DOI: [10.1112/S0024611503014424](https://doi.org/10.1112/S0024611503014424). — Connects causal relations in $(2+1)$ Minkowski space and globally hyperbolic spacetimes to Legendrian linking of light-ray skies.
1. **Chernov, V., & Nemirovski, S. (2010).** *Legendrian links, causality, and the Low conjecture.* Geometric and Functional Analysis, 19(4), 1320–1333. DOI: [10.1007/s00039-009-0039-x](https://doi.org/10.1007/s00039-009-0039-x), arXiv: [0810.5091](https://arxiv.org/abs/0810.5091). — Proves the Legendrian Low conjecture linking spacetime causality to topological link invariants.
1. **Bishop, R. L. (1975).** *There is more than one way to frame a curve.* The American Mathematical Monthly, 82(3), 246–251. — Defines the rotation-minimizing parallel-transport frame used in `generateTubeMesh()`.
1. **Liu, D. C., & Nocedal, J. (1989).** *On the limited memory BFGS method for large scale optimization.* Mathematical Programming, 45, 503–528. DOI: [10.1007/BF01589116](https://doi.org/10.1007/BF01589116). — Defines the limited-memory two-loop L-BFGS recursion implemented in `js/optimizer-lbfgs.js` and `js/optimizer-qqn.js`.
1. **Kingma, D. P., & Ba, J. (2015).** *Adam: A Method for Stochastic Optimization.* ICLR 2015. arXiv: [1412.6980](https://arxiv.org/abs/1412.6980). — Defines the adaptive moment optimizer used as the default solver and for $\mathrm{SO}(3)$ rotation optimization.
1. **Guth, L., & Katz, N. H. (2015).** *On the Erdős distinct distances problem in the plane.* Annals of Mathematics, 181(1), 155–190. DOI: [10.4007/annals.2015.181.1.2](https://doi.org/10.4007/annals.2015.181.1.2), arXiv: [1106.1625](https://arxiv.org/abs/1106.1625). — Foundational result on distinct pairwise distances motivating the lab's distance-entropy regularizer.
1. **Scharein, R. G. (1998).** *Interactive Topological Drawing.* Ph.D. thesis, Department of Computer Science, University of British Columbia. URL: [https://knotplot.com](https://knotplot.com). — Introduces KnotPlot, the benchmark interactive spring-repulsion knot relaxation and visualization environment.
1. **Taylor, A. J., & SPOCK Consortium (2017).** *pyknotid: Knot identification toolkit.* Open-source Python package. URL: [https://github.com/SPOCKnots/pyknotid](https://github.com/SPOCKnots/pyknotid). — Reference open-source library for computing topological knot invariants (Alexander/HOMFLY-PT polynomials, Gauss codes) from 3D space curves.
