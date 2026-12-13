/**
 * GroundSettingsUI — Dedicated Visual Editor for the Roller Coaster Ground Plane
 * (Ground-Normal Vector n and 0-Elevation Point p0) and Underground Tunnel Preview.
 *
 * Provides:
 * 1. Interactive 3D Ground-Normal & 0-Elevation Gizmo Canvas:
 *    - Drag the normal tip (or drag in Normal mode) to visually orient the ground normal vector
 *    - Drag the 0-elevation point handle (or Shift+drag / Point mode) to visually position p0 in 3D
 *    - Right-drag (or Orbit mode) to orbit the preview camera
 * 2. Interactive Elevation Profile Scrubber Canvas:
 *    - Shows signed elevation h(s) = (p(s) - p0) . n around the closed knot
 *    - Click/drag vertically to slide the 0-elevation plane along n and see tunnels update live
 * 3. Bidirectional numeric inputs & quick-snap presets
 */

import { normalizeGroundNormal, buildGroundTransform, detectTunnelIntervals } from './coaster-geometry.js';

export class GroundSettingsUI {
  /**
   * @param {Object} opts
   * @param {HTMLCanvasElement} opts.gizmoCanvas
   * @param {HTMLCanvasElement} opts.profileCanvas
   * @param {Object} opts.groundState - Mutable { normal: [x,y,z], origin: [x,y,z], scale, tunnelRadius }
   * @param {Function} opts.getPoints - Returns [[x,y,z], ...] knot coordinates
   * @param {Function} opts.onChange - Called whenever ground settings change
   * @param {Object} opts.inputs - DOM input & button references
   */
  constructor({ gizmoCanvas, profileCanvas, groundState, getPoints, onChange, inputs }) {
    this.gizmoCanvas = gizmoCanvas;
    this.gizmoCtx = gizmoCanvas.getContext('2d');
    this.profileCanvas = profileCanvas;
    this.profileCtx = profileCanvas.getContext('2d');
    this.ground = groundState;
    this.getPoints = getPoints;
    this.onChange = onChange;
    this.inputs = inputs;

    // Preview camera angles for the 3D gizmo
    this.camYaw = 0.55;
    this.camPitch = 0.35;
    this.dragMode = 'normal'; // 'normal' | 'origin' | 'orbit'

    // Cached screen coordinates of draggable handles for direct hit-testing
    this.handleOriginScreen = null;
    this.handleNormalScreen = null;

    this._bindGizmoEvents();
    this._bindProfileEvents();
    this._bindNumericAndPresets();
    this.syncInputsFromState();
  }

  _project(x, y, z, w, h, scale) {
    const cy = Math.cos(this.camYaw);
    const sy = Math.sin(this.camYaw);
    const cp = Math.cos(this.camPitch);
    const sp = Math.sin(this.camPitch);

    // Rotate Y (yaw)
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    // Rotate X (pitch)
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;

    const fov = 3.8;
    const dist = 3.8;
    const p = fov / Math.max(0.5, dist - z2);
    return {
      x: w * 0.5 + x1 * scale * p,
      y: h * 0.5 - y2 * scale * p,
      z: z2,
      scale: p,
    };
  }

  /**
   * Convert a 2D screen delta (dx, dy) into a 3D world vector in the gizmo's camera plane.
   */
  _screenDeltaToWorld(dx, dy, worldScale) {
    const cy = Math.cos(this.camYaw);
    const sy = Math.sin(this.camYaw);
    const cp = Math.cos(this.camPitch);
    const sp = Math.sin(this.camPitch);

    // Camera right vector in world space: R^T * [1, 0, 0]
    const rx = cy;
    const ry = 0;
    const rz = -sy;

    // Camera up vector in world space: R^T * [0, 1, 0]
    const ux = sy * sp;
    const uy = cp;
    const uz = cy * sp;

    const sx = dx / worldScale;
    const syScreen = -dy / worldScale;
    return [rx * sx + ux * syScreen, ry * sx + uy * syScreen, rz * sx + uz * syScreen];
  }

  _bindGizmoEvents() {
    let activeDrag = null;
    let lastX = 0;
    let lastY = 0;

    this.gizmoCanvas.addEventListener('contextmenu', (e) => e.preventDefault());

    this.gizmoCanvas.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      this.gizmoCanvas.setPointerCapture(e.pointerId);
      const rect = this.gizmoCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      lastX = e.clientX;
      lastY = e.clientY;

      if (e.button === 2) {
        activeDrag = 'orbit';
        return;
      }

      // Direct handle hit-testing takes priority
      if (this.handleNormalScreen && Math.hypot(mx - this.handleNormalScreen.x, my - this.handleNormalScreen.y) < 18) {
        activeDrag = 'normal';
      } else if (this.handleOriginScreen && Math.hypot(mx - this.handleOriginScreen.x, my - this.handleOriginScreen.y) < 18) {
        activeDrag = 'origin';
      } else if (e.shiftKey) {
        activeDrag = 'origin';
      } else {
        activeDrag = this.dragMode;
      }
    });

    this.gizmoCanvas.addEventListener('pointermove', (e) => {
      if (!activeDrag) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      const w = this.gizmoCanvas.width;
      const h = this.gizmoCanvas.height;
      const worldScale = Math.min(w, h) * 0.34;

      if (activeDrag === 'orbit') {
        this.camYaw += dx * 0.012;
        this.camPitch = Math.max(-1.45, Math.min(1.45, this.camPitch + dy * 0.012));
      } else if (activeDrag === 'normal') {
        // Rotate normal vector smoothly in the camera view plane
        const dVec = this._screenDeltaToWorld(dx, dy, worldScale * 0.75);
        const n = this.ground.normal;
        this.ground.normal = normalizeGroundNormal([n[0] + dVec[0], n[1] + dVec[1], n[2] + dVec[2]]);
        this.syncInputsFromState();
        this.onChange();
      } else if (activeDrag === 'origin') {
        // Move 0-elevation point visually in 3D camera plane
        const dVec = this._screenDeltaToWorld(dx, dy, worldScale);
        this.ground.origin = [
          Math.max(-2, Math.min(2, this.ground.origin[0] + dVec[0])),
          Math.max(-2, Math.min(2, this.ground.origin[1] + dVec[1])),
          Math.max(-2, Math.min(2, this.ground.origin[2] + dVec[2])),
        ];
        this.syncInputsFromState();
        this.onChange();
      }
      this.draw();
    });

    const endDrag = () => {
      activeDrag = null;
    };
    this.gizmoCanvas.addEventListener('pointerup', endDrag);
    this.gizmoCanvas.addEventListener('pointercancel', endDrag);
  }

  _bindProfileEvents() {
    let dragging = false;

    const setElevationFromY = (clientY) => {
      const rect = this.profileCanvas.getBoundingClientRect();
      const yPx = clientY - rect.top;
      const h = rect.height;
      const pad = 16;
      const innerH = Math.max(10, h - pad * 2);

      // Map vertical click onto the knot's projection range along the current normal
      const pts = this.getPoints();
      if (!pts || pts.length === 0) return;
      const n = normalizeGroundNormal(this.ground.normal);
      let minProj = Infinity;
      let maxProj = -Infinity;
      for (const p of pts) {
        const proj = p[0] * n[0] + p[1] * n[1] + p[2] * n[2];
        if (proj < minProj) minProj = proj;
        if (proj > maxProj) maxProj = proj;
      }
      const span = Math.max(0.2, maxProj - minProj);
      const lo = minProj - span * 0.2;
      const hi = maxProj + span * 0.2;

      const frac = 1.0 - Math.max(0, Math.min(1, (yPx - pad) / innerH));
      const targetProj = lo + frac * (hi - lo);

      // Shift origin along normal so origin . n = targetProj while preserving tangential position
      const curProj =
        this.ground.origin[0] * n[0] +
        this.ground.origin[1] * n[1] +
        this.ground.origin[2] * n[2];
      const delta = targetProj - curProj;
      this.ground.origin = [
        this.ground.origin[0] + delta * n[0],
        this.ground.origin[1] + delta * n[1],
        this.ground.origin[2] + delta * n[2],
      ];

      this.syncInputsFromState();
      this.onChange();
      this.draw();
    };

    this.profileCanvas.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      this.profileCanvas.setPointerCapture(e.pointerId);
      dragging = true;
      setElevationFromY(e.clientY);
    });
    this.profileCanvas.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      setElevationFromY(e.clientY);
    });
    const end = () => {
      dragging = false;
    };
    this.profileCanvas.addEventListener('pointerup', end);
    this.profileCanvas.addEventListener('pointercancel', end);
  }

  _bindNumericAndPresets() {
    const inp = this.inputs;

    // Mode toggle buttons for gizmo drag
    if (inp.modeBtns) {
      inp.modeBtns.forEach((btn) => {
        btn.addEventListener('click', () => {
          this.dragMode = btn.dataset.gizmoMode;
          inp.modeBtns.forEach((b) => {
            b.classList.toggle('btn-primary', b === btn);
            b.classList.toggle('btn-secondary', b !== btn);
          });
        });
      });
    }

    const bindNormalInput = () => {
      const nx = parseFloat(inp.nx.value);
      const ny = parseFloat(inp.ny.value);
      const nz = parseFloat(inp.nz.value);
      if (Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz)) {
        this.ground.normal = normalizeGroundNormal([nx, ny, nz]);
        this.syncInputsFromState();
        this.onChange();
        this.draw();
      }
    };
    [inp.nx, inp.ny, inp.nz].forEach((el) => el && el.addEventListener('change', bindNormalInput));

    const bindOriginInput = () => {
      const ox = parseFloat(inp.ox.value);
      const oy = parseFloat(inp.oy.value);
      const oz = parseFloat(inp.oz.value);
      if (Number.isFinite(ox) && Number.isFinite(oy) && Number.isFinite(oz)) {
        this.ground.origin = [ox, oy, oz];
        this.onChange();
        this.draw();
      }
    };
    [inp.ox, inp.oy, inp.oz].forEach((el) => el && el.addEventListener('change', bindOriginInput));

    // Normal presets
    if (inp.btnNormalY)
      inp.btnNormalY.addEventListener('click', () => this.setNormal([0, 1, 0]));
    if (inp.btnNormalZ)
      inp.btnNormalZ.addEventListener('click', () => this.setNormal([0, 0, 1]));
    if (inp.btnNormalX)
      inp.btnNormalX.addEventListener('click', () => this.setNormal([1, 0, 0]));
    if (inp.btnNormalFlip)
      inp.btnNormalFlip.addEventListener('click', () =>
        this.setNormal([-this.ground.normal[0], -this.ground.normal[1], -this.ground.normal[2]])
      );

    // 0-Elevation point quick snaps
    if (inp.btnOriginCenter)
      inp.btnOriginCenter.addEventListener('click', () => this.snapOrigin('center'));
    if (inp.btnOriginBottom)
      inp.btnOriginBottom.addEventListener('click', () => this.snapOrigin('bottom'));
    if (inp.btnOriginMid)
      inp.btnOriginMid.addEventListener('click', () => this.snapOrigin('mid'));
    if (inp.btnOriginZero)
      inp.btnOriginZero.addEventListener('click', () => {
        this.ground.origin = [0, 0, 0];
        this.syncInputsFromState();
        this.onChange();
        this.draw();
      });

    // Tunnel radius & scale sliders
    if (inp.tunnelRadius && inp.valTunnelRadius) {
      inp.tunnelRadius.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        this.ground.tunnelRadius = v;
        inp.valTunnelRadius.value = v;
        this.onChange();
      });
      inp.valTunnelRadius.addEventListener('change', (e) => {
        const v = parseFloat(e.target.value);
        if (Number.isFinite(v)) {
          this.ground.tunnelRadius = v;
          inp.tunnelRadius.value = v;
          this.onChange();
        }
      });
    }

    if (inp.coasterScale && inp.valCoasterScale) {
      inp.coasterScale.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        this.ground.scale = v;
        inp.valCoasterScale.value = v;
        this.onChange();
      });
      inp.valCoasterScale.addEventListener('change', (e) => {
        const v = parseFloat(e.target.value);
        if (Number.isFinite(v)) {
          this.ground.scale = v;
          inp.coasterScale.value = v;
          this.onChange();
        }
      });
    }
  }

  setNormal(n) {
    this.ground.normal = normalizeGroundNormal(n);
    this.syncInputsFromState();
    this.onChange();
    this.draw();
  }

  snapOrigin(mode) {
    const pts = this.getPoints();
    if (!pts || pts.length === 0) return;
    const n = normalizeGroundNormal(this.ground.normal);

    let cx = 0, cy = 0, cz = 0;
    let minProj = Infinity, maxProj = -Infinity;
    for (const p of pts) {
      cx += p[0]; cy += p[1]; cz += p[2];
      const proj = p[0] * n[0] + p[1] * n[1] + p[2] * n[2];
      if (proj < minProj) minProj = proj;
      if (proj > maxProj) maxProj = proj;
    }
    cx /= pts.length; cy /= pts.length; cz /= pts.length;
    const cProj = cx * n[0] + cy * n[1] + cz * n[2];

    if (mode === 'center') {
      this.ground.origin = [cx, cy, cz];
    } else if (mode === 'bottom') {
      const shift = minProj - 0.08 - cProj;
      this.ground.origin = [cx + shift * n[0], cy + shift * n[1], cz + shift * n[2]];
    } else if (mode === 'mid') {
      const target = 0.5 * (minProj + maxProj);
      const shift = target - cProj;
      this.ground.origin = [cx + shift * n[0], cy + shift * n[1], cz + shift * n[2]];
    }

    this.syncInputsFromState();
    this.onChange();
    this.draw();
  }

  syncInputsFromState() {
    const inp = this.inputs;
    const n = this.ground.normal;
    const o = this.ground.origin;
    if (inp.nx) inp.nx.value = n[0].toFixed(3);
    if (inp.ny) inp.ny.value = n[1].toFixed(3);
    if (inp.nz) inp.nz.value = n[2].toFixed(3);
    if (inp.ox) inp.ox.value = o[0].toFixed(3);
    if (inp.oy) inp.oy.value = o[1].toFixed(3);
    if (inp.oz) inp.oz.value = o[2].toFixed(3);
  }

  draw() {
    this._drawGizmo();
    this._drawElevationProfile();
  }

  _drawGizmo() {
    const canvas = this.gizmoCanvas;
    const parent = canvas.parentElement;
    if (!parent || parent.clientWidth <= 0 || parent.clientHeight <= 0) return;

    if (canvas.width !== parent.clientWidth || canvas.height !== parent.clientHeight) {
      canvas.width = parent.clientWidth;
      canvas.height = parent.clientHeight;
    }

    const ctx = this.gizmoCtx;
    const w = canvas.width;
    const h = canvas.height;
    const scale = Math.min(w, h) * 0.34;

    ctx.fillStyle = '#12151c';
    ctx.fillRect(0, 0, w, h);

    const pts = this.getPoints() || [];
    const n = normalizeGroundNormal(this.ground.normal);
    const o = this.ground.origin;
    const basis = buildGroundTransform(n, o, 1.0);

    // 1. Reference subtle sphere rings
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
    ctx.lineWidth = 1;
    const drawCircle = (getPt) => {
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) {
        const a = (i / 48) * Math.PI * 2;
        const p = getPt(a);
        const pr = this._project(p[0], p[1], p[2], w, h, scale);
        if (i === 0) ctx.moveTo(pr.x, pr.y);
        else ctx.lineTo(pr.x, pr.y);
      }
      ctx.stroke();
    };
    drawCircle((a) => [Math.cos(a), 0, Math.sin(a)]);
    drawCircle((a) => [Math.cos(a), Math.sin(a), 0]);
    drawCircle((a) => [0, Math.cos(a), Math.sin(a)]);

    // 2. Ground Plane Disc centered at 0-elevation point `o`, perpendicular to `n`
    const discR = 1.05;
    const discPts = [];
    for (let i = 0; i < 40; i++) {
      const a = (i / 40) * Math.PI * 2;
      const ca = Math.cos(a) * discR;
      const sa = Math.sin(a) * discR;
      const px = o[0] + basis.ex[0] * ca + basis.ez[0] * sa;
      const py = o[1] + basis.ex[1] * ca + basis.ez[1] * sa;
      const pz = o[2] + basis.ex[2] * ca + basis.ez[2] * sa;
      discPts.push(this._project(px, py, pz, w, h, scale));
    }
    ctx.fillStyle = 'rgba(0, 255, 157, 0.12)';
    ctx.strokeStyle = 'rgba(0, 255, 157, 0.65)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    discPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Crosshairs on ground plane through 0-elevation point
    ctx.strokeStyle = 'rgba(0, 255, 157, 0.28)';
    ctx.lineWidth = 1;
    for (const axis of [basis.ex, basis.ez]) {
      const pA = this._project(o[0] - axis[0] * discR, o[1] - axis[1] * discR, o[2] - axis[2] * discR, w, h, scale);
      const pB = this._project(o[0] + axis[0] * discR, o[1] + axis[1] * discR, o[2] + axis[2] * discR, w, h, scale);
      ctx.beginPath();
      ctx.moveTo(pA.x, pA.y);
      ctx.lineTo(pB.x, pB.y);
      ctx.stroke();
    }

    // 3. Knot curve (cyan above ground, amber underground)
    if (pts.length > 2) {
      const projPts = pts.map((p) => ({
        ...this._project(p[0], p[1], p[2], w, h, scale),
        elev: basis.signedElevation(p),
      }));

      for (let i = 0; i < projPts.length; i++) {
        const a = projPts[i];
        const b = projPts[(i + 1) % projPts.length];
        const isUnder = (a.elev + b.elev) * 0.5 < 0;
        ctx.strokeStyle = isUnder ? '#ff9900' : '#00d2ff';
        ctx.lineWidth = isUnder ? 2.5 : 2.0;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }

    // 4. 0-Elevation Point Handle (p0) & Ground Normal Arrow (p0 -> p0 + 0.72 * n)
    const pOrigin = this._project(o[0], o[1], o[2], w, h, scale);
    const arrowLen = 0.72;
    const pTip = this._project(
      o[0] + n[0] * arrowLen,
      o[1] + n[1] * arrowLen,
      o[2] + n[2] * arrowLen,
      w,
      h,
      scale
    );

    this.handleOriginScreen = pOrigin;
    this.handleNormalScreen = pTip;

    // Normal shaft
    ctx.strokeStyle = '#00ff9d';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(pOrigin.x, pOrigin.y);
    ctx.lineTo(pTip.x, pTip.y);
    ctx.stroke();

    // 0-Elevation Point circle handle
    ctx.fillStyle = '#ff00ff';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(pOrigin.x, pOrigin.y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Normal tip handle
    ctx.fillStyle = '#00ff9d';
    ctx.strokeStyle = '#0f1115';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(pTip.x, pTip.y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Labels
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillStyle = '#00ff9d';
    ctx.fillText('n̂ (Normal)', pTip.x + 9, pTip.y + 3);
    ctx.fillStyle = '#ff77ff';
    ctx.fillText('p₀ (0-Elev)', pOrigin.x + 9, pOrigin.y + 12);

    // Legend
    ctx.fillStyle = '#6b7280';
    ctx.fillText('Drag n̂ or p₀ • Right-drag orbits', 8, h - 8);
  }

  _drawElevationProfile() {
    const canvas = this.profileCanvas;
    const parent = canvas.parentElement;
    if (!parent || parent.clientWidth <= 0 || parent.clientHeight <= 0) return;

    if (canvas.width !== parent.clientWidth || canvas.height !== parent.clientHeight) {
      canvas.width = parent.clientWidth;
      canvas.height = parent.clientHeight;
    }

    const ctx = this.profileCtx;
    const w = canvas.width;
    const h = canvas.height;
    const pad = 16;

    ctx.fillStyle = '#12151c';
    ctx.fillRect(0, 0, w, h);

    const pts = this.getPoints();
    if (!pts || pts.length < 3) return;

    const n = normalizeGroundNormal(this.ground.normal);
    const o = this.ground.origin;
    const oProj = o[0] * n[0] + o[1] * n[1] + o[2] * n[2];

    const projs = pts.map((p) => p[0] * n[0] + p[1] * n[1] + p[2] * n[2]);
    let minP = Infinity;
    let maxP = -Infinity;
    for (const v of projs) {
      if (v < minP) minP = v;
      if (v > maxP) maxP = v;
    }
    const span = Math.max(0.2, maxP - minP);
    const lo = minP - span * 0.2;
    const hi = maxP + span * 0.2;

    const toY = (val) => pad + (1 - (val - lo) / (hi - lo)) * (h - pad * 2);
    const yZero = Math.max(pad, Math.min(h - pad, toY(oProj)));

    // Shade underground region (below yZero)
    ctx.fillStyle = 'rgba(255, 153, 0, 0.14)';
    ctx.fillRect(0, yZero, w, h - yZero);

    // Plot elevation curve
    const m = projs.length;
    ctx.lineWidth = 2;
    for (let i = 0; i < m; i++) {
      const x0 = (i / m) * w;
      const x1 = ((i + 1) / m) * w;
      const v0 = projs[i];
      const v1 = projs[(i + 1) % m];
      const isUnder = (v0 + v1) * 0.5 < oProj;
      ctx.strokeStyle = isUnder ? '#ff9900' : '#00d2ff';
      ctx.beginPath();
      ctx.moveTo(x0, toY(v0));
      ctx.lineTo(x1, toY(v1));
      ctx.stroke();
    }

    // Draggable 0-elevation ground line
    ctx.strokeStyle = '#00ff9d';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(0, yZero);
    ctx.lineTo(w, yZero);
    ctx.stroke();
    ctx.setLineDash([]);

    // Compute tunnel count & underground %
    const sampleStubs = projs.map((v, idx) => ({
      index: idx,
      y: v - oProj,
      pos: pts[idx],
      tangent: [1, 0, 0],
      up: n,
      right: [0, 0, 1],
    }));
    const { tunnels, undergroundFraction } = detectTunnelIntervals(sampleStubs, 0.0);

    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillStyle = '#00ff9d';
    ctx.fillText('0-Elev (drag)', 6, Math.max(12, yZero - 4));
    ctx.fillStyle = '#ffaa00';
    const summary = `Tunnels: ${tunnels.length} | Underground: ${Math.round(undergroundFraction * 100)}%`;
    ctx.fillText(summary, Math.max(6, w - ctx.measureText(summary).width - 8), h - 6);
  }
}
