# Headless CLI and Automation Plan — Spacelike Knots

## 1. Architecture & Runtime Strategy

### 1.1 Browser Dependency Audit

Inspecting `index.html`, `main.js`, and `js/*.js` reveals that **none** of the simulation physics, optimization, spline resampling, or Minkowski metric math depends on browser-only GPU shaders or DOM layout. All browser couplings are strictly in UI wiring, 2D canvas rendering, WebXR, and CDN script loading:

| Dependency                                    | Locations                                       | Role                                                          | Headless Impact                                                                                  |
| :-------------------------------------------- | :---------------------------------------------- | :------------------------------------------------------------ | :----------------------------------------------------------------------------------------------- |
| Global `tf` (TF.js 4.15.0 CDN)                | `index.html:21`, `main.js`, `js/optimizer-*.js` | Tensors, autograd, Adam, `tf.variableGrads`, `tf.nextFrame()` | Replaceable via ES module injection of `@tensorflow/tfjs` (CPU/WASM) or `@tensorflow/tfjs-node`  |
| `document.getElementById` & `els.*`           | `main.js:64-128`, `1542-1878`                   | Top-level DOM queries and UI event listeners                  | Throws immediately in Node.js if `main.js` is imported; must separate core engine from DOM shell |
| 2D Canvas (`knotCtx`, `matrixCtx`)            | `main.js:127-128`, `1069-1540`                  | 3D projection, tube shading, Euclidean/Minkowski heatmap      | Purely visual; not read back by simulation                                                       |
| `requestAnimationFrame` & `tf.nextFrame`      | `main.js:312`, `1566`                           | Drives 3 `trainStep()` calls/frame and rotation yield         | Replace with explicit synchronous `for` loop over `--steps`                                      |
| `navigator.xr` / WebGL2                       | `js/webxr.js`, `main.js:172-216`                | Optional immersive VR viewer                                  | Skip entirely in headless mode                                                                   |
| `navigator.clipboard`, `Blob`, `URL`, `alert` | `main.js:1264-1270`, `1753-1802`                | Copy/paste JSON points and STL download                       | Replace with `node:fs` read/write in CLI                                                         |
| Unseeded `Math.random()`                      | `main.js:374-376`, `483`                        | Random spline control points and manual redistribution        | Must inject seeded PRNG for reproducible sweeps                                                  |

### 1.2 Recommended Strategy: Hybrid (Node.js Core Engine + Playwright Verifier/Renderer)

- **Primary Compute Engine (Pure Node.js + `@tensorflow/tfjs`):** Extract all knot generators, energy functionals, optimizers, arc-length redistribution, Minkowski causal analysis, and $\mathrm{SO}(3)$ rotation search into pure ES modules under `js/core/`. Run single trajectories and multi-seed parameter sweeps directly in Node.js (parallelized via `node:worker_threads`), using the deterministic `cpu` backend for bit-reproducible studies or `@tensorflow/tfjs-node` for high-throughput sweeps.
- **Visual Capture & Parity Harness (Playwright):** Use Playwright headless Chromium against a local HTTP server (`index.html`) strictly for: (1) `verify` parity tests ensuring the extracted Node.js engine matches the live browser app, and (2) `render` commands capturing publication-grade screenshots/videos of the 3D knot and Minkowski causal diagram canvases.

| Criterion               | Pure Node.js                                 | Playwright Only                             | **Hybrid (Recommended)**                  |
| :---------------------- | :------------------------------------------- | :------------------------------------------ | :---------------------------------------- |
| **Sweep Throughput**    | High (~100–500 steps/sec/core; multi-worker) | Low (browser startup + 60 FPS rAF overhead) | **High** (Node.js sweeps)                 |
| **Refactoring Effort**  | Moderate (extract `js/core/` from `main.js`) | Minimal (wrap `index.html`)                 | **Moderate** (clean, reusable core)       |
| **Determinism**         | Exact on TF.js CPU backend + seeded PRNG     | WebGL reduction non-determinism across GPUs | **Exact** for data; visual parity checked |
| **Publication Visuals** | Requires `node-canvas` reimplementation      | Native pixel-exact browser rendering        | **Native** via Playwright `render`        |

---

## 2. Code Decoupling & Refactoring Plan

### 2.1 Modules to Extract (Zero Browser Regressions)

Extract pure math out of `main.js` into `physics/spacelike-knots/js/core/` while keeping `index.html` and `main.js` 100% functional as browser ES modules (no bundler required):

1. **`js/core/prng.js`**: Deterministic `createPrng(seed)` (Mulberry32) returning `() => number` in $[0, 1)$, defaulting to `Math.random` when `seed == null`.
1. **`js/core/knots.js`**: Extract `catmullRom`, `sampleSpline`, `generateRandomControlPoints(M, rng)`, `generateSplinePoints`, `generateTrefoil`, `generateFigure8`, `generateCinquefoil` (plus a `--fix-cinquefoil` or corrected closed $(2, 5)$ torus-knot option; see `docs/algorithm-and-math.md` §6), `generateUnknot`, `buildArcLengthTable`, `pointAtArcLength`, `generateTubeMesh`, and `tubeMeshToStlString` (pure string builder extracted from `exportSTL`).
1. **`js/core/losses.js`**: Extract `computeDistanceMatrix`, `computeMinkowskiComponents`, `computeEdgeLoss`, `computeRepulsionLoss`, `computeEntropyLoss`, and a new `computeCausalSummary(dr, dt, tDiff, epsNull)` returning exact timelike/spacelike/null pair fractions, future/past balance, and causal-inversion island counts. Accept `tf` as an explicit parameter (or imported via a thin `js/core/tf-adapter.js` that returns `globalThis.tf` in browsers and `@tensorflow/tfjs` in Node.js).
1. **`js/core/optimizers.js`**: Refactor `js/optimizer-adam.js`, `js/optimizer-lbfgs.js`, and `js/optimizer-qqn.js` to accept `tf` in their constructor (defaulting to `globalThis.tf`) and add a `.dispose()` method to all three classes (fixing the `OptimizerAdam.setLearningRate` leak).
1. **`js/core/engine.js`**: Encapsulate `KnotEngine` class holding `points`, `optimizer`, `redistributeOptimizer`, `arcLengthVar`, `params`, `metrics`, and `step`, exposing:
   - `init(params, seed)`
   - `step()` (extracted from `trainStep()` + `redistributeAlongFrozenSpline()`)
   - `redistributeRandom(rng)` (extracted from `redistributePoints()`)
   - `optimizeRotation(target, { steps, lr, useC })` (extracted from `optimizeRotation()`, removing DOM/loading/nextFrame calls and optionally fixing the $c$-scaling bug in `lightlike` mode)
   - `getMetrics()` / `getPoints()` / `getMinkowskiSummary()` / `dispose()`
1. **`main.js` (Browser Shell)**: Import `KnotEngine` from `./js/core/engine.js`, bind DOM controls/canvases/WebXR to `engine`, and expose a read/control hook `window.__SPACELIKE_KNOTS__ = { engine, state, renderNow }` for Playwright `verify` and `render` commands.

### 2.2 Packages and Scripts

- **Dependencies (root `package.json`):** Add `@tensorflow/tfjs` (pure JS/CPU/WASM, zero native build friction) and optionally `playwright` (devDependency) for `render` / `verify`. Use Node.js built-in `node:util` `parseArgs` and `node:worker_threads` to avoid extra CLI framework dependencies.
- **Root `package.json` scripts:**

  ```json
  "sk:cli": "node physics/spacelike-knots/tools/cli.mjs",
  "sk:verify": "node physics/spacelike-knots/tools/cli.mjs verify"
  ```

---

## 3. CLI Specification

### 3.1 Invocation & Subcommands

Base command: `node physics/spacelike-knots/tools/cli.mjs <subcommand> [options]` (or `npm run sk:cli -- <subcommand> [options]`).

| Subcommand          | Purpose                                                                                                                                                                                | Runtime    |
| :------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------- |
| `run`               | Execute a single relaxation trajectory (and optional post-relaxation rotation optimization), emitting time-series metrics, summary JSON, and final geometry.                           | Node.js    |
| `sweep`             | Execute a Cartesian grid or Latin-hypercube batch over parameters and seeds using a JSON config file and `--concurrency` worker threads.                                               | Node.js    |
| `optimize-rotation` | Load a knot JSON (or preset) and sweep/optimize $\mathrm{SO}(3)$ rotations across `timelike`, `spacelike`, `lightlike` and multiple $c$ values.                                        | Node.js    |
| `render`            | Launch headless Playwright against `index.html`, inject a saved knot JSON + params via `window.__SPACELIKE_KNOTS__`, and capture PNG snapshots of `#knot-canvas` and `#matrix-canvas`. | Playwright |
| `verify`            | Run determinism checks, invariant assertions, and Node.js-vs-Playwright numerical parity checks.                                                                                       | Hybrid     |

### 3.2 Flag Reference (Mapped to `docs/algorithm-and-math.md`)

| CLI Flag           | Symbol / Param                         | Type  | Default              | Description                                                                                      |
| :----------------- | :------------------------------------- | :---- | :------------------- | :----------------------------------------------------------------------------------------------- |
| `--knot`           | `knotType`                             | enum  | `trefoil`            | `random` \| `trefoil` \| `figure8` \| `cinquefoil` \| `unknot` (or path to `.json` points)       |
| `--n`              | $N$ (`n`)                              | int   | `64`                 | Number of knot vertices (`[16, 256]`, unbounded in CLI)                                          |
| `--control-points` | $M$ (`controlPoints`)                  | int   | `14`                 | Control points for `random` spline                                                               |
| `--metric`         | `metricMode`                           | enum  | `minkowski`          | `euclidean` \| `minkowski` \| `minkowski-x` \| `minkowski-y`                                     |
| `--c`              | $c$ (`c`)                              | float | `1.0`                | Minkowski time/space ratio                                                                       |
| `--edge-length`    | $d_0$ (`targetEdgeLength`)             | float | `0.15`               | Target adjacent edge length                                                                      |
| `--stiffness`      | $k$ (`edgeStiffness`)                  | float | `10.0`               | Edge spring stiffness                                                                            |
| `--repel`          | $r$ (`repulsionStrength`)              | float | `0.5`                | Non-adjacent repulsion strength                                                                  |
| `--cutoff`         | $r_c$ (`repulsionCutoff`)              | float | `0.5`                | Soft repulsion cutoff radius                                                                     |
| `--optimizer`      | `optimizerType`                        | enum  | `adam`               | `adam` \| `qqn` \| `lbfgs`                                                                       |
| `--lr`             | $\eta$ (`lr`)                          | float | `0.01`               | Main optimizer learning rate                                                                     |
| `--redist-lr`      | $\eta_{\text{red}}$ (`redistributeLr`) | float | `0.05`               | Frozen-spline redistribution LR (`0` disables redistribution)                                    |
| `--redist-every`   | $f_{\text{red}}$ (`redistributeEvery`) | int   | `1`                  | Redistribution cadence in steps                                                                  |
| `--entropy-weight` | $w_H$ (`entropyWeight`)                | float | `0.0`                | Distance-entropy weight (CLI supports signed $w_H \ne 0$ when `--allow-negative-entropy` is set) |
| `--entropy-tau`    | $\tau$ (`entropyTau`)                  | float | `0.1`                | Soft-histogram RBF bandwidth                                                                     |
| `--steps`          | $T$                                    | int   | `500`                | Number of `trainStep()` iterations                                                               |
| `--sample-every`   | —                                      | int   | `10`                 | Record a time-series row every $k$ steps                                                         |
| `--seed`           | —                                      | int   | `42`                 | Deterministic PRNG seed                                                                          |
| `--config`         | —                                      | path  | —                    | JSON config file (overrides defaults; CLI flags override config)                                 |
| `--concurrency`    | —                                      | int   | `4`                  | Worker threads for `sweep`                                                                       |
| `--out`            | —                                      | dir   | `./results/<run-id>` | Output directory                                                                                 |
| `--format`         | —                                      | enum  | `jsonl`              | `jsonl` \| `csv` \| `json`                                                                       |
| `--export-stl`     | —                                      | bool  | `false`              | Export final knot tube mesh as ASCII STL                                                         |
| `--headless`       | —                                      | bool  | `true`               | Playwright headless flag (`render` / `verify`)                                                   |
| `--timeout`        | —                                      | int   | `30000`              | Timeout in ms for Playwright operations                                                          |
| `--quiet`          | —                                      | bool  | `false`              | Suppress progress logs                                                                           |

### 3.3 Example `sweep` Config Schema & Exit Codes

```json
{
  "name": "entropy-optimizer-grid",
  "seeds": [1, 2, 3, 4, 5],
  "fixed": { "n": 64, "steps": 600, "sampleEvery": 20, "metric": "minkowski", "c": 1.0 },
  "grid": {
    "knot": ["unknot", "trefoil", "figure8"],
    "optimizer": ["adam", "lbfgs", "qqn"],
    "entropyWeight": [0.0, 0.5, 2.0]
  },
  "postRotate": ["timelike", "spacelike", "lightlike"]
}
```

**Exit Codes:** `0` = success; `1` = runtime/unexpected error; `2` = invalid CLI arguments or config schema; `3` = numerical divergence (`NaN`/`Infinity` in loss or coordinates); `4` = parity or invariant assertion failure (`verify`).

---

## 4. Determinism, Reproducibility & Observability

1. **Seeded PRNG Injection:** Replace all calls to `Math.random()` in `generateRandomControlPoints` and `redistributePoints` with an injected Mulberry32 generator seeded from `--seed`. In browser mode, default to `Math.random` unless `?seed=<int>` is present in `window.location.search`.
1. **Backend Determinism:** In Node.js CLI runs, explicitly call `await tf.setBackend('cpu')` by default so floating-point reductions are 100% deterministic across runs and machines. Allow `--backend wasm|tensorflow` as an opt-in speed flag, recording the active backend in `run-meta.json`.
1. **Decoupling from Wall Clock:** Never use `requestAnimationFrame` or `tf.nextFrame()` inside `KnotEngine`. Every `step()` advances state by exactly one physics update + optional redistribution update, independent of wall-clock time or FPS.
1. **Run Manifest (`run-meta.json`):** Written automatically to `--out/run-meta.json` for every `run` and `sweep`:

   ```json
   {
     "runId": "2026-12-01T19-30-00Z_trefoil_seed42",
     "gitCommit": "<sha>",
     "timestamp": "2026-12-01T19:30:00.000Z",
     "nodeVersion": "v22.x.x",
     "tfjsVersion": "4.15.0",
     "tfBackend": "cpu",
     "params": { "...": "..." },
     "wallClockMs": 1420
   }
   ```

---

## 5. Data Output Schema

### 5.1 Time-Series Rows (`timeseries.jsonl` / `.csv`)

Emitted every `--sample-every` steps (plus step `0` and final step `T`):

```json
{
  "runId": "trefoil_adam_s42",
  "seed": 42,
  "step": 100,
  "totalLoss": 0.0412,
  "edgeLoss": 0.0008,
  "repulsionLoss": 0.0404,
  "entropyLoss": 0.0,
  "entropy": 2.914,
  "minDist": 0.149,
  "maxDist": 1.182,
  "avgDist": 0.612,
  "edgeLenMean": 0.1501,
  "edgeLenStd": 0.0023,
  "fracTimelike": 0.312,
  "fracSpacelike": 0.651,
  "fracNull": 0.037,
  "stepMs": 2.4
}
```

### 5.2 Per-Run Summary (`summary.jsonl` / `.csv`)

One row per `(parameter_combo, seed)` containing all input parameters, initial and final values of every time-series metric, convergence diagnostics (`converged`, `nanDetected`, `totalWallMs`), causal-extremal rotation results (`optTimelikeFrac`, `optSpacelikeFrac`, `optLightlikeError`, optimal Euler angles), and topological diagnostics (crossing count along $X, Y, Z$ projections, writhe, and optional external `pyknotid` knot-type tag).

### 5.3 Directory Layout & `.gitignore`

```text
physics/spacelike-knots/results/<run-id>/
  run-meta.json
  timeseries.jsonl
  summary.jsonl
  final-points.json          # [[x,y,z], ...] for single runs
  final-knot.stl             # optional (--export-stl)
  renders/                   # optional (Playwright PNGs)
    knot.png
    matrix.png
```

Add `physics/spacelike-knots/results/` to `.gitignore` so batch datasets and renders are never committed to Git.

---

## 6. Implementation & Verification Checklist

### Phased Build Steps

1. **Phase A (Core Extraction & Bug Fixes):** Create `js/core/{prng,tf-adapter,knots,losses,optimizers,engine}.js`; refactor `main.js` to wrap `KnotEngine`; expose `window.__SPACELIKE_KNOTS__`; verify live browser UI manually.
1. **Phase B (MVP Single-Run CLI):** Implement `tools/cli.mjs` supporting `run` and `optimize-rotation`, writing `run-meta.json`, `timeseries.jsonl`, `summary.jsonl`, and `final-points.json`.
1. **Phase C (Parallel Sweep Runner):** Add `sweep` subcommand with JSON config loader, `worker_threads` pool (`--concurrency`), and resumable JSONL appending.
1. **Phase D (Playwright Render & Parity Harness):** Add `render` and `verify` subcommands using Playwright against a temporary local static server.

### Smoke-Test Commands & Assertions

```bash
# 1. Determinism test: identical seeds produce byte-identical timeseries.jsonl
node physics/spacelike-knots/tools/cli.mjs run --knot random --seed 42 --steps 50 --out /tmp/sk-det-1
node physics/spacelike-knots/tools/cli.mjs run --knot random --seed 42 --steps 50 --out /tmp/sk-det-2
diff -q /tmp/sk-det-1/timeseries.jsonl /tmp/sk-det-2/timeseries.jsonl

# 2. Invariant & sanity check: unknot relaxes to near-zero edgeLoss and high symmetry
node physics/spacelike-knots/tools/cli.mjs run --knot unknot --n 64 --steps 200 --out /tmp/sk-unknot

# 3. Node.js vs. Playwright parity check (max coordinate diff < 1e-4 after 20 steps)
node physics/spacelike-knots/tools/cli.mjs verify --knot trefoil --steps 20

# 4. Performance budget: 500 steps at N=64 (Adam, CPU) completes in < 10 seconds
```
