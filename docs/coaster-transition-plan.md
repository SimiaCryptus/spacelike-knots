# Spacelike Knots → Roller Coaster Sim Transition Plan

> **Purpose:** Blueprint for refocusing `games/spacelike-knots` from a research-first math lab into a playful, coaster-first 3D/VR roller coaster simulator and lightcone-alignment playground for **Cognotik Games**—while **preserving 100% of existing lab capabilities** (Minkowski causal distance matrices, polygonal IPC+CCD relaxation, entropy-extremal optimization, WebXR, and STL export).

---

## 1. Executive Summary & Core Vision

`spacelike-knots` already has a remarkably strong technical foundation: a pure-JS polygonal knot solver with IPC barriers and exact CCD crossing prevention (`js/polygonal-core.js`, `js/polygonal-ccd.js`, 22/22 unit tests passing), a Three.js + WebXR roller coaster viewer (`js/coaster-viewer.js`, `js/coaster-geometry.js`) with auto-detected underground tunnels and support pillars, a visual 3D ground-normal gizmo (`js/ground-settings-ui.js`), and a dockable/floatable workspace (`js/dock-manager.js`).

However, because the project originated on `math.cognotik.com`, its UX still puts the research lab first:

- On load, the **Roller Coaster 3D** view is hidden behind the `3D Knot` 2D canvas tab.
- The default knot is an unrelaxed random spline in Euclidean mode rather than a smooth, rideable coaster.
- The Minkowski **Time Axis** (`X`/`Y`/`Z`) and the coaster's **Ground Normal / Gravity Up** (`n̂`) are decoupled.
- The project currently scores **0 / 16** on Cognotik Games site standards (`scripts/check-game-standards.ts`).

### The Unifying Insight: Time Axis = Gravity Up (`n̂`)

Connecting the Minkowski time axis directly to the roller coaster's vertical gravity axis transforms the math into an intuitive, tactile coaster-design toy:

| Relativistic Concept | Coaster Geometry & Ride Feel (when Time = Up `n̂`) |
| :--- | :--- |
| **Lightcone slope** `atan(1/c)` | **Target track steepness / grade** (`c = 1` → classic 45° drops; `c > 1` → hypercoaster plunges; `c < 1` → sweeping hills) |
| **Timelike segment** (`c\|dt\| > dr`) | **Steep drops & vertical climbs** inside the lightcone (high speed gain, dramatic thrills) |
| **Spacelike segment** (`c\|dt\| < dr`) | **Wide horizontal turns, helices & airtime crests** outside the lightcone |
| **Lightlike / Null segment** (`c\|dt\| ≈ dr`) | **45°-class sculpted dives & climbs** riding right along the lightcone surface |
| **Timelike island in Minkowski Matrix** | **Headchopper / vertical overpass** where one track strand swoops directly over another |
| **Ground plane** `(p - p₀) · n̂ = 0` | **Surface vs. subterranean tunnel cut**—slicing the knot to create dramatic portal dives |

Nothing is removed; instead, the Minkowski distance plot becomes a **live "Coaster Causal Radar"** that visually explains *why* a track feels thrilling and *where* its overpasses and steep plunges happen.

---

## 2. Current State Audit

### 2.1 Existing Assets to Preserve & Build Upon

| Module | Current Capability | Transition Role |
| :--- | :--- | :--- |
| `js/coaster-viewer.js` | Three.js dual-rail track, spine, instanced ties, support pillars, glowing underground tunnels + portals, 3-car train + headlamp, Ride/Chase/Orbit cameras, WebXR VR | **Primary Hero Stage** — upgrade visuals, camera feel, track color-coding, sky/terrain, and causal overlays |
| `js/coaster-geometry.js` | Ground transform `(n̂, p₀, scale)`, Catmull-Rom smoothing, Bishop parallel-transport frame + banking, cyclic tunnel detection, energy-conserving speed | **Physics & Rating Engine** — add G-force vectors, force-aligned heartline banking, lift/boost zones, and ride ratings |
| `js/ground-settings-ui.js` | Interactive 3D ground-normal & 0-elevation gizmo + elevation profile scrubber | **Keep intact** — link with lightcone alignment compass and expose quick tunnel presets on main Track tab |
| `js/dock-manager.js` | Binary split-tree docking, tabs, floating windows, resize, `localStorage` persistence | **Layout Engine** — bump to `v2` default layout (Coaster-first) and add 1-click workspace presets (`Coaster`, `Split Lab`, `Classic Lab`) |
| `js/polygonal-core.js`, `js/polygonal-ccd.js`, `js/optimizer-*.js` | IPC barrier + CCD crossing-free knot relaxation, Adam / QQN / L-BFGS, entropy regularization | **Track Sculptor** — add 1-click "Auto-Relax Track" for casual players while keeping full Physics & Optimizer panel for power users |
| `main.js` (`matrix-canvas`, `knot-canvas`, `exportSTL`, `webxr.js`) | 2D knot view, Euclidean/Minkowski distance matrix, SO(3) rotation optimization, STL export | **Live Causal Radar & Lab** — add live train cursor + click-to-jump on matrix; fix known math bugs |

### 2.2 Known Math Bugs to Fix Early

Documented in `docs/algorithm-and-math.md` (§6) and directly relevant to coaster generation & alignment:

1. **`optimizeRotation('lightlike')` ignores `c`:** Currently minimizes `|dr - dt|` instead of `|dr - c * dt|`. Fixing this makes the `c` slider directly control the lightcone slope during alignment.
2. **`generateCinquefoil` closure bug:** The `(2, 5)` torus knot formula uses `2θ/5` over `θ ∈ [0, 2π)`, which fails to close smoothly at the seam (causing a sharp kink on the coaster track!). Replace with a properly closed `(2, 5)` torus knot: `r(θ) = 2 + cos(5θ)`, `x = r cos(2θ)`, `y = r sin(2θ)`, `z = -sin(5θ)`.
3. **Negative entropy weight guard:** `entropyWeight > 0` disables negative weights (`w_H < 0`); change to `entropyWeight !== 0` so players can also sculpt ultra-symmetric low-entropy tracks.

### 2.3 Cognotik Games Standards Audit (`0 / 16` Currently Passing)

Running `npx tsx scripts/check-game-standards.ts --only=spacelike-knots` from `Games/` reports 16 actionable failures:

| Category | Failing Rules | Required Remediation |
| :--- | :--- | :--- |
| **Catalog & Docs** | `entry-json`, `readme-standard` | Add `tags`, `launchLabel`, `category: "game"`, `section: "games"`, `xr` block, jargon-free `pitch`; add player-facing `COGNOTIK.md` (with `## What is this?` + GitHub feedback section) |
| **Site Shell & Nav** | `game-bar`, `no-legacy-nav`, `no-gameplay-title`, `menubar-clearance` | Run `npm run game-bar:apply`; remove `← Home` link and persistent `<h1>`; use `--cognotik-safe-left` / `--cognotik-bar-height` in header & workspace |
| **Settings & Modes** | `url-settings`, `site-theme-sync`, `site-audio-sync`, `classic-mode` | Add bidirectional `URLSearchParams` + `history.replaceState`; sync `cognotik:theme` & `cognotik:audio` (once coaster audio is added); support `?classic=1` + UI toggle for Classic Lab layout |
| **Mobile & A11y** | `viewport-dvh`, `viewport-accessible`, `safe-area-insets`, `touch-action`, `escape-handler`, `reduced-motion`, `focus-visible` | Pair `100vh` with `100dvh`; add `viewport-fit=cover`; use `env(safe-area-inset-*)`; set `touch-action: none` on canvases; bind `Escape` (pause / exit POV / close modals); add `:focus-visible` and `prefers-reduced-motion` |
| **SEO** | Stale `math.cognotik.com` tags in `index.html` | Regenerate via `npm run manifest:build && npm run seo:apply` in `Games/` |

---

## 3. UI Refocus Architecture (Coaster-First, Zero Feature Removal)

### 3.1 Workspace Layout Presets

Bump `DockManager`'s `STORAGE_KEY` to `spacelike-knots-dock-layout-v2` and expose a compact **3-mode Layout Switcher** in the top bar:

```mermaid
flowchart LR
    subgraph C["1. Coaster Mode (Default)"]
        direction LR
        C1["Track & Ride Sidebar (26%)<br/>Tabs: Track & Ride | Ground | Lab & Math"]
        C2["Roller Coaster 3D (74%)<br/>Ride POV / Chase / Orbit / Flyby<br/>+ Live Thrill HUD"]
    end
    subgraph S["2. Split Lab Mode"]
        direction LR
        S1["Sidebar (22%)"]
        S2["Roller Coaster 3D (48%)"]
        S3["Minkowski Causal Matrix (30%)<br/>+ 3D Knot Tab"]
    end
    subgraph L["3. Classic Lab Mode (?classic=1)"]
        direction LR
        L1["Controls (23%)"]
        L2["3D Knot / Coaster (42%)"]
        L3["Distance Matrix (35%)"]
    end
```

- **Coaster Mode (Default):** Opens immediately onto a pre-relaxed, visually striking roller coaster (e.g., *Subterranean Trefoil*) in **Ride POV** with the train already moving! The Minkowski Matrix and 3D Knot Wireframe remain 1 click away in the dock toolbar or via **Split Lab**.
- **Split Lab Mode:** Puts **Roller Coaster 3D** and **Minkowski Causal Matrix** side by side—the signature view for exploring how lightcone alignment shapes both the causal diagram and the physical coaster.
- **Classic Lab Mode (`?classic=1`):** Restores the original 3-column lab layout (fulfilling Cognotik's `classic-mode` standard).

### 3.2 Reorganized Control Panels (Progressive Disclosure)

Keep every existing control, organized by player intent rather than implementation layer:

1. **Panel A: `Track & Ride` (Default Active Tab)**
   - **Curated Coaster Presets** (1-click gallery):
     - *Subterranean Trefoil* — relaxed `3₁`, lightlike-aligned, mid-cut with 3 glowing tunnels
     - *Figure-8 Headchopper* — relaxed `4₁`, headchopper-aligned, high overpass density
     - *Cinquefoil Hypercoaster* — closed `(2, 5)` torus knot, tangent-null `c = 1.5` steep plunges
     - *Torus Helix (3, 4)* — smooth sweeping banked turns
     - *Random Knot Sculpt* — random spline + auto-relax for surprises
   - **One-Click Track Actions:** `Relax Track` (runs ~120 polygonal IPC+CCD steps smoothly with live visual feedback), `New Random`, `Copy / Share URL`, `Export STL`.
   - **Lightcone Alignment Deck:** Method picker + `c` (Slope/Lightcone Angle) slider + `Flip Gravity (−n̂)` + mini **Spherical Alignment Compass**.
   - **Track & Ground Quick-Controls:** Tunnel Cut quick snaps (`Above Ground`, `Half-Tunnel`, `Deep Caverns`), Track Scale, Track Color Mode (`Steel`, `Lightcone Zone`, `G-Force`, `Speed`), Banking Mode (`Smart Heartline` vs `Classic`).
   - **Ride Rating Card:** Excitement, Intensity, Peak Speed, Max/Min G-Force, Airtime, Headchoppers, Tunnels.
2. **Panel B: `Ground & Tunnel`** — Existing `GroundSettingsUI` (3D normal/origin gizmo, elevation profile scrubber, exact vector inputs, tunnel radius/scale).
3. **Panel C: `Knot & Metric`** — Existing knot topology & Minkowski metric controls (Geometry Mode, `N`, Control Points, Metric Axis, `c`, Auto-Rotate, Solid View, WebXR).
4. **Panel D: `Physics & Optimizer`** — Existing edge/bend/repulsion/CCD/Adam-QQN-LBFGS/entropy controls and math reference block.

### 3.3 Live Cross-Panel Causal Linking

Make the Minkowski Distance Matrix an active companion to the roller coaster:

- **Live Train Crosshair:** Draw a bright marker at `(i_train, i_train)` on the matrix diagonal plus subtle row/column highlight lines tracking the lead car's arc-length position in real time.
- **Overpass / Headchopper Flash:** Whenever the train passes through a cell `(i_train, j)` inside a timelike crossing island, highlight the corresponding overpass point `j` on the matrix and optionally render a glowing **causal arc** in the 3D coaster scene connecting the car to the track passing above/below it.
- **Click-to-Jump:** Clicking any cell `(i, j)` in the matrix teleports the coaster train to `i` and briefly highlights pair `(i, j)` in 3D.

---

## 4. Exploring Lightcone Alignment Methods

A central goal of this transition is turning $\mathrm{SO}(3)$ / $S^2$ lightcone alignment into an interactive playground for discovering what orientations make the most fun coasters.

### 4.1 Architectural Upgrade: Optimizing `n̂ ∈ S²` Directly

Currently, `optimizeRotation` optimizes 3 Euler angles via 100 steps of TF.js Adam on `state.points`, which is prone to local minima and unnecessarily couples rotation to the coordinate axes.

Instead, when **Time Axis ↔ Gravity Up (`n̂`)** is linked:

- The causal structure and coaster elevation depend **only on the unit vector `n̂ ∈ S²`** (2 degrees of freedom!).
- We can evaluate any candidate `n̂` in pure Float64 JS (`js/lightcone-align.js`) in microseconds:
  1. **Global Coarse Search:** Evaluate a 128-point **Fibonacci sphere** covering all of $S^2$ (guarantees finding the global basin—no local-minima traps!).
  2. **Local Refinement:** Run 20–30 steps of tangent-plane gradient descent / Nelder-Mead on $S^2$ around the top 3 Fibonacci candidates.
  3. **Smooth Animated Transition:** Slerp `state.ground.normal` from the current `n̂` to the optimal `n̂*` over ~400ms (respecting `prefers-reduced-motion`) so the player watches the coaster tilt and tunnels dynamically carve themselves in real time!

### 4.2 Taxonomy of Lightcone Alignment Methods to Implement & Compare

| Method | Objective on `n̂ ∈ S²` | Resulting Coaster Character |
| :--- | :--- | :--- |
| **1. Max Timelike** _(upgraded)_ | Minimize $\mathbb{E}[\Delta r / (c \Delta t + \epsilon)]$ | **Vertical Dive / Tower Coaster** — maximizes height differential, long plunges, and stacked overpasses |
| **2. Max Spacelike** _(upgraded)_ | Minimize $\mathbb{E}[c \Delta t / (\Delta r + \epsilon)]$ | **Wide Terrain / Twister Coaster** — flattens track horizontally into sweeping high-speed banked curves |
| **3. Max Lightlike (Pairwise)** _(fixed with `c`)_ | Minimize $\mathbb{E}[\|\Delta r - c \Delta t\|]$ | **Balanced 3D Sculpted Coaster** — global chords hug the lightcone angle $\arctan(1/c)$ |
| **4. Tangent-Null (Slope-Locked)** _(new)_ | Minimize $\frac{1}{N}\sum_i \|\,\|T_i^\perp\| - c\,|T_i \cdot \hat{n}|\,\|$ | **Relentless Grade Coaster** — aligns the *track tangent* to the lightcone slope (`c` becomes a direct steepness dial!) |
| **5. Max Headchoppers (Causal Islands)** _(new)_ | Maximize well-separated pairs with $\Delta r < R_{\text{chop}}$ and $\Delta y \in [3\text{m}, 12\text{m}]$ | **Dense Overpass / Near-Miss Coaster** — maximizes thrilling under-track swoops directly from timelike islands |
| **6. Max Airtime Crests** _(new)_ | Maximize arc-length fraction where local vertical curvature & speed yield $G_z \in [-0.8, 0.2]$ with $\max G_z \le 5.5$ | **Floater / Ejector Airtime Machine** — orients hills for weightless crest moments without brutal G-spikes |
| **7. Max Tunnel Plunges** _(new)_ | Maximize count of clean ground crossings at mid-cut `p₀` with steep entry/exit angles | **Subterranean Mine-Train** — maximizes dramatic dive-into-earth portal transitions |

### 4.3 Interactive Spherical Alignment Compass

Because the Fibonacci sphere evaluation already computes the alignment score for every direction `n̂ ∈ S²`, we can render a **live 2D spherical heatmap** (small interactive canvas in the Track & Ride / Ground panel):

- Bright hotspots show the globally optimal orientations for the currently selected alignment method.
- The current `n̂` appears as a draggable reticle; dragging across the heatmap smoothly rotates the coaster's gravity vector in real time so players can *feel* the landscape of lightcone orientations—including comparing `n̂` vs `−n̂` (which have identical pairwise causal matrices but inverted peaks and valleys!).

---

## 5. Roller Coaster Simulation & Fun-Factor Upgrades

### 5.1 Physics, G-Forces & Heartline Banking (`js/coaster-geometry.js`)

1. **Full 3-Axis G-Force Calculation:**
   - At each sample `i`, compute discrete curvature vector $\vec{\kappa}_i = \frac{\vec{T}_{i+1} - \vec{T}_{i-1}}{2 \Delta s}$ and centripetal acceleration $\vec{a}_{c,i} = v_i^2 \vec{\kappa}_i$.
   - Felt G-force vector: $\vec{G}_i = (\vec{a}_{c,i} - \vec{g}) / 9.81$, projected onto track `up` ($G_{\text{vert}}$), `right` ($G_{\text{lat}}$), and `tangent` ($G_{\text{long}}$).
   - Expose `gVert`, `gLat`, `speed`, and `slopeAngle` on every track sample for both HUD telemetry and track vertex coloring.
2. **Force-Aligned ("Zero-Lateral-G") Smart Banking:**
   - Compute desired up-vector $\vec{u}_{\text{force}} = \text{normalize}(\vec{a}_c - \vec{g})$ projected perpendicular to $\vec{T}$, smooth it along the loop with a Gaussian window to prevent snappy roll jerks, and close any remaining holonomy twist smoothly around the loop.
   - Keep a toggle between `Smart Banking` (comfortable, realistic steel coaster) and `Minimal Twist` (pure Bishop frame for geometric study).
3. **Physics Modes:**
   - **Momentum Loop (Default):** Enhanced energy conservation with smooth speed floor at the highest crest + subtle visual lift-chain / LSM boost rails on slow uphill climbs.
   - **Realistic Drag + Auto-LSM Boost:** Adds rolling friction + quadratic air drag; automatically places glowing cyan LSM booster strips in valleys whenever energy would otherwise stall, creating authentic pacing.

### 5.2 Ride Rating & Gamified Telemetry

Compute a live **Coaster Score** whenever the track or alignment changes (zero-cost pure math over track samples):

- **Excitement (0–10):** Rewards speed variety, airtime seconds (`G_vert < 0.2`), headchopper near-misses, tunnel plunges, and smooth transitions.
- **Intensity (0–10):** Scales with peak positive G (`G_vert > 3.5`), negative ejector G, inversions (`up.y < -0.5`), and steep drops.
- **Comfort / Smoothness:** Penalizes excessive lateral G (`|G_lat| > 1.5`) or extreme vertical spikes (`G_vert > 6.0`), nudging players to try **Relax Track**, **Smart Banking**, or a better **Lightcone Alignment**!

### 5.3 Visual Atmosphere & Track Styling (`js/coaster-viewer.js`)

- **Vertex-Colored Track Modes:**
  - `Steel` (theme-synced metallic cyan/slate)
  - `Lightcone Zone` (Timelike steep = crimson/amber, Null 45° = white/gold, Spacelike flat = emerald/cyan)
  - `G-Force` (Airtime = electric blue, Cruising = green, High-G = orange/red)
  - `Speed` (Cool indigo → hot magenta/gold)
- **Richer 3D Environment:**
  - Procedural gradient sky dome + horizon fog synced to the active Cognotik theme (dark cyberpunk night, crisp daylight park, sunset, etc.).
  - Ground surface with an **"X-Ray Ground"** opacity toggle (translucent in Orbit mode to admire tunnels, solid in Ride POV for immersion!).
  - Upgraded 3-car train with front cockpit/lap-bar silhouette (gives strong peripheral speed reference in Ride POV & VR) and speed-reactive headlamp + subtle tail glow.
- **Camera Suite:**
  - `Ride POV` (with optional **VR/Horizon Comfort** damping for roll)
  - `Chase` (smooth spring-damped third-person follow)
  - `Orbit` (auto-framed to track bounding sphere)
  - `Flyby / Trackside` (positions camera near the most dramatic overpass or tunnel portal and pans with the passing train)

### 5.4 Procedural Web Audio Coaster Soundscape (`js/coaster-audio.js`)

Zero external audio files—pure Web Audio API synthesis:

- **Steel Rail Rumble:** Band-pass filtered noise whose frequency and gain track `speed` and `|G_vert|`.
- **Wind Rush:** High-pass noise rising at high speeds in POV/Chase views.
- **Tunnel Acoustics:** Instant low-pass resonance + portal "whoosh" burst when `inTunnel` transitions.
- **Lift-Chain / LSM Hum:** Subtle rhythmic clack or electromagnetic hum on slow climbs.
- Fully wired to `cognotik:audio` / `cognotik:audiochange` (starts only after user interaction, honors global mute & volume).

---

## 6. Cognotik Games Site Integration Plan

### 6.1 Branding & Metadata (`entry.json` & `COGNOTIK.md`)

- **Submodule & ID:** Keep `id: "spacelike-knots"` and folder `games/spacelike-knots` for URL & git submodule stability.
- **Display Title:** **"Knot Coaster"** (`entry.json` `title`, `COGNOTIK.md` `# Knot Coaster`, and `<title>Knot Coaster</title>` in `index.html` all agree).
- **Updated `entry.json` fields:**
  - `"title": "Knot Coaster"`
  - `"category": "game"`, `"section": "games"`
  - `"tags": ["3D & Voxel", "Creative & Sandbox", "Educational"]`
  - `"readme": "COGNOTIK.md"`
  - `"launchLabel": "Open Knot Coaster"`
  - Jargon-free, tactile `pitch` focused on sculpting knotted tracks, tilting gravity/lightcones to carve underground tunnels, and riding in 3D or VR.
  - `"xr": { "tier": "native-xr", "modes": ["immersive-vr"], "inputs": ["controllers", "gaze-pinch"], "comfort": "moderate" }`
- **Documentation split:**
  - Create player-facing `COGNOTIK.md` following all 7 required sections in `Games/docs/game-standards.md` (§3), linking to `https://github.com/Simiacryptus/spacelike-knots`.
  - Keep `README.md` and `docs/` intact for developers and mathematical/research readers.

### 6.2 Shell, Theme, URL & Accessibility Integration

- **Standalone-safe helpers** (copied locally inside `games/spacelike-knots/js/` so the git submodule stays 100% standalone-hostable):
  - `js/url-settings.js`: Bidirectional `URLSearchParams` + `history.replaceState` persisting `preset`, `knot`, `align`, `c`, `cam`, `color`, `bank`, `layout`, `classic=1`, and compact ground normal/origin `gn`/`go`. Preserves site params (`theme`, `mute`, `sound`).
  - `js/theme-sync.js`: Implements the 8 Canonical Core Cognotik themes & 14 UI tokens (`--color-canvas`, `--color-surface-1`, etc.), listening to `cognotik:themechange` and `storage` (`cognotik:theme`), and updating Three.js sky/fog/ground palette live.
  - `js/audio-sync.js`: Syncs `js/coaster-audio.js` with `cognotik:audio` / `cognotik:audiochange`.
- **HTML/CSS Standards:**
  - Remove legacy `← Home` link and persistent `<h1>` from `<header>`.
  - Apply `padding-left: max(12px, var(--cognotik-safe-left, 0px))` to `<header>` and `height: calc(100vh - var(--cognotik-bar-height, 0px)); height: calc(100dvh - var(--cognotik-bar-height, 0px));` to `body`.
  - Add `viewport-fit=cover`, `env(safe-area-inset-*)`, `touch-action: none` on canvases, `:focus-visible` outlines, `@media (prefers-reduced-motion: reduce)`, and `Escape` key handling.
  - Run `npm run game-bar:apply`, `npm run manifest:build`, and `npm run seo:apply` from `Games/`.

---

## 7. Phased Implementation Roadmap

### Phase 1 — Foundation, Math Fixes & Games Standards (Target: 16/16 Compliance)
- Fix `generateCinquefoil` closure bug, `c` scaling in `optimizeRotation('lightlike')`, and negative `entropyWeight` guard.
- Add `js/url-settings.js`, `js/theme-sync.js`, `COGNOTIK.md`, and update `entry.json`.
- Update `index.html` and CSS for `<cognotik-game-bar>` clearance, `100dvh`, `viewport-fit=cover`, `safe-area-insets`, `touch-action`, `:focus-visible`, `prefers-reduced-motion`, `Escape` handler, and remove legacy nav / persistent `<h1>`.
- Add `?classic=1` support + UI toggle.
- Verify with `npx tsx scripts/check-game-standards.ts --only=spacelike-knots`.

### Phase 2 — Coaster-First UI & Cross-Panel Causal Radar
- Bump `DockManager` to `v2` with **Coaster** (default), **Split Lab**, and **Classic Lab** layout presets.
- Build the **Track & Ride** primary sidebar tab with curated coaster presets, 1-click **Relax Track**, and quick tunnel snaps.
- Default boot into a smooth, pre-relaxed coaster (e.g. *Subterranean Trefoil*) in **Ride POV** camera with the train running.
- Add live train crosshair + overpass highlight + click-to-jump on the Minkowski Distance Matrix, plus optional 3D causal arcs in `CoasterViewer`.

### Phase 3 — Lightcone Alignment Playground
- Create `js/lightcone-align.js` (pure Float64 ES module, Node-testable) implementing Fibonacci-sphere global search + $S^2$ local refinement for all 7 alignment methods (Timelike, Spacelike, Pairwise Lightlike, Tangent-Null, Max Headchoppers, Max Airtime, Max Tunnel Plunges).
- Link Time Axis ↔ Ground Normal `n̂` by default, with smooth animated slerp transitions.
- Add the interactive **Spherical Alignment Compass** heatmap canvas to explore $S^2$ orientations directly.

### Phase 4 — Coaster Physics, Scoring, Visuals & Audio Polish
- Upgrade `js/coaster-geometry.js` with 3-axis G-force computation, force-aligned Smart Banking, Auto-LSM Boost physics mode, and Ride Rating scoring (Excitement / Intensity / Airtime / Headchoppers).
- Upgrade `js/coaster-viewer.js` with vertex-colored track modes (`Steel`, `Lightcone Zone`, `G-Force`, `Speed`), theme-synced sky dome & terrain, X-Ray Ground toggle, improved train cockpit, and `Flyby` camera mode.
- Add `js/coaster-audio.js` procedural Web Audio soundscape synced to `cognotik:audio`.

### Phase 5 — Verification & Catalog Showcase
- Expand `tests/coaster.test.mjs` and add `tests/lightcone-align.test.mjs` covering G-forces, heartline banking, all 7 alignment objectives, closed Cinquefoil, and URL settings round-tripping.
- Re-run `standards:check --strict --only=spacelike-knots`, `manifest:build`, and `seo:apply`.
- Optional follow-up: create `logo.svg`, `catalog-display.js`, and a Playwright narrated demo series (`e2e/`).

---

## 8. Verification Checklist

- [ ] `node --test games/spacelike-knots/tests/*.test.mjs` — all existing (22) + new unit tests pass.
- [ ] `npx tsx scripts/check-game-standards.ts --only=spacelike-knots --strict` — **16/16 pass**.
- [ ] First-load experience opens directly onto a smooth, animated 3D roller coaster with zero layout overlap with `<cognotik-game-bar>` (both collapsed and expanded).
- [ ] Switching to **Split Lab** or **Classic Lab** (`?classic=1`) restores full Minkowski matrix, 3D knot canvas, physics/optimizer, and STL export with zero regressions.
- [ ] Sharing a URL via `<cognotik-game-bar>` reproduces the exact knot, lightcone alignment, `c`, ground cut, and camera mode.
- [ ] Theme and Audio toggles in `<cognotik-game-bar>` sync live with the UI, Three.js scene, and Web Audio soundscape.

---

## 9. Confirmed Decisions

1. **Display Title:** **Knot Coaster** (keep `id: "spacelike-knots"` and directory `games/spacelike-knots` for URL & submodule stability).
2. **Default Camera on Load:** **Ride POV** (immediate first-person roller coaster ride on load, with 1-click switching to Chase / Orbit / Flyby).
3. **Coaster Audio:** **Included** — procedural Web Audio coaster soundscape (`js/coaster-audio.js`) synced with `cognotik:audio` / `cognotik:audiochange`.
