/**
 * Coaster Geometry Core — Ground-Plane Transform, Banked Track Framing,
 * Automatic Underground Tunnel Detection, and Energy-Conserving Coaster Physics.
 *
 * Zero external dependencies (pure Float64 ES module), runnable in browser and Node.js.
 */

function vSub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function vAdd(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function vScale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function vDot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function vCross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function vLen(a) {
  return Math.hypot(a[0], a[1], a[2]);
}
function vNorm(a) {
  const l = vLen(a);
  return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 1, 0];
}

/**
 * Normalize a 3D ground normal vector safely (defaults to [0, 1, 0] if degenerate).
 */
export function normalizeGroundNormal(n) {
  const l = Math.hypot(n[0], n[1], n[2]);
  if (!Number.isFinite(l) || l < 1e-9) return [0, 1, 0];
  return [n[0] / l, n[1] / l, n[2] / l];
}

/**
 * Build an orthonormal basis (ex, ey, ez) where ey = normalized ground normal,
 * mapping knot coordinates p to roller-coaster world coordinates where:
 *   - p0 (0-elevation point) maps to world (0, 0, 0)
 *   - ground plane (p - p0) . n = 0 maps to world Y = 0
 *   - underground ((p - p0) . n < 0) maps to world Y < 0
 */
export function buildGroundTransform(normal, origin, scale = 24.0) {
  const ey = normalizeGroundNormal(normal);
  // Pick a stable reference axis not parallel to ey
  const ref = Math.abs(ey[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const ex = vNorm(vCross(ey, ref));
  const ez = vNorm(vCross(ex, ey));

  const toWorld = (p) => {
    const dx = p[0] - origin[0];
    const dy = p[1] - origin[1];
    const dz = p[2] - origin[2];
    return [
      (dx * ex[0] + dy * ex[1] + dz * ex[2]) * scale,
      (dx * ey[0] + dy * ey[1] + dz * ey[2]) * scale,
      (dx * ez[0] + dy * ez[1] + dz * ez[2]) * scale,
    ];
  };

  const signedElevation = (p) => {
    return (
      (p[0] - origin[0]) * ey[0] +
      (p[1] - origin[1]) * ey[1] +
      (p[2] - origin[2]) * ey[2]
    );
  };

  return { ex, ey, ez, origin: [...origin], scale, toWorld, signedElevation };
}

/**
 * Evaluate a closed Catmull-Rom spline through control points at parameter u in [0, 1).
 */
function sampleClosedCatmullRom(pts, u) {
  const n = pts.length;
  const wrapped = ((u % 1) + 1) % 1;
  const scaled = wrapped * n;
  const seg = Math.floor(scaled) % n;
  const t = scaled - Math.floor(scaled);

  const p0 = pts[(seg - 1 + n) % n];
  const p1 = pts[seg];
  const p2 = pts[(seg + 1) % n];
  const p3 = pts[(seg + 2) % n];

  const t2 = t * t;
  const t3 = t2 * t;

  const out = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const v0 = (p2[k] - p0[k]) * 0.5;
    const v1 = (p3[k] - p1[k]) * 0.5;
    out[k] =
      (2 * p1[k] - 2 * p2[k] + v0 + v1) * t3 +
      (-3 * p1[k] + 3 * p2[k] - 2 * v0 - v1) * t2 +
      v0 * t +
      p1[k];
  }
  return out;
}

/**
 * Sample a closed knot into `numSamples` world-space coaster track points with
 * smooth parallel-transported + world-up-biased banking frames (T, U, R),
 * cumulative arc lengths, and signed elevations.
 *
 * @param {Array<[number,number,number]>} knotPoints
 * @param {{ normal: [number,number,number], origin: [number,number,number], scale?: number }} ground
 * @param {{ numSamples?: number, bankStrength?: number, smoothCurve?: boolean }} [opts]
 */
export function sampleCoasterTrack(knotPoints, ground, opts = {}) {
  const n = knotPoints.length;
  if (n < 3) {
    return { samples: [], totalLength: 0, minY: 0, maxY: 0, transform: null };
  }

  const numSamples = opts.numSamples || Math.max(160, Math.min(480, n * 3));
  const bankStrength = opts.bankStrength ?? 0.35;
  const smoothCurve = opts.smoothCurve !== false;
  const transform = buildGroundTransform(ground.normal, ground.origin, ground.scale ?? 24.0);

  // 1. Sample positions in world space
  const positions = new Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    const u = i / numSamples;
    let p;
    if (smoothCurve) {
      p = sampleClosedCatmullRom(knotPoints, u);
    } else {
      const scaled = u * n;
      const seg = Math.floor(scaled) % n;
      const frac = scaled - Math.floor(scaled);
      const a = knotPoints[seg];
      const b = knotPoints[(seg + 1) % n];
      p = [
        a[0] + frac * (b[0] - a[0]),
        a[1] + frac * (b[1] - a[1]),
        a[2] + frac * (b[2] - a[2]),
      ];
    }
    positions[i] = transform.toWorld(p);
  }

  // 2. Tangents and arc length
  const tangents = new Array(numSamples);
  const cumLen = new Float64Array(numSamples + 1);
  let minY = Infinity;
  let maxY = -Infinity;

  for (let i = 0; i < numSamples; i++) {
    const prev = positions[(i - 1 + numSamples) % numSamples];
    const curr = positions[i];
    const next = positions[(i + 1) % numSamples];
    tangents[i] = vNorm(vSub(next, prev));
    cumLen[i + 1] = cumLen[i] + vLen(vSub(next, curr));
    if (curr[1] < minY) minY = curr[1];
    if (curr[1] > maxY) maxY = curr[1];
  }
  const totalLength = cumLen[numSamples];

  // 3. Parallel-transported Bishop frame with holonomy twist closure + gentle centripetal banking
  const ups = new Array(numSamples);
  const rights = new Array(numSamples);

  const worldUp = [0, 1, 0];
  let u0 = vSub(worldUp, vScale(tangents[0], vDot(worldUp, tangents[0])));
  if (vLen(u0) < 0.05) {
    u0 = vCross(tangents[0], [1, 0, 0]);
  }
  u0 = vNorm(u0);
  ups[0] = u0;

  for (let i = 1; i < numSamples; i++) {
    const prevU = ups[i - 1];
    const t = tangents[i];
    // Parallel transport previous up vector onto plane perpendicular to t
    let uProj = vSub(prevU, vScale(t, vDot(prevU, t)));
    if (vLen(uProj) < 1e-6) {
      uProj = vCross(t, [1, 0, 0]);
    }
    ups[i] = vNorm(uProj);
  }

  // Close holonomy twist smoothly around the loop
  const lastU = ups[numSamples - 1];
  const t0 = tangents[0];
  const uEnd = vNorm(vSub(lastU, vScale(t0, vDot(lastU, t0))));
  const r0 = vNorm(vCross(t0, ups[0]));
  const totalTwist = Math.atan2(vDot(uEnd, r0), vDot(uEnd, ups[0]));

  for (let i = 0; i < numSamples; i++) {
    const t = tangents[i];
    const baseU = ups[i];
    const baseR = vNorm(vCross(t, baseU));
    const twist = -totalTwist * (i / numSamples);

    // Optional centripetal banking based on lateral curvature
    let bankAngle = 0;
    if (bankStrength > 0) {
      const tPrev = tangents[(i - 1 + numSamples) % numSamples];
      const tNext = tangents[(i + 1) % numSamples];
      const dT = vSub(tNext, tPrev);
      const latCurv = vDot(dT, baseR);
      bankAngle = Math.max(-0.55, Math.min(0.55, latCurv * bankStrength * 6.0));
    }

    const angle = twist + bankAngle;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const uFinal = vNorm(vAdd(vScale(baseU, c), vScale(baseR, s)));
    const rFinal = vNorm(vCross(t, uFinal));
    ups[i] = uFinal;
    rights[i] = rFinal;
  }

  const samples = new Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    samples[i] = {
      index: i,
      s: cumLen[i],
      pos: positions[i],
      y: positions[i][1],
      tangent: tangents[i],
      up: ups[i],
      right: rights[i],
    };
  }

  return { samples, totalLength, minY, maxY, transform };
}

/**
 * Linearly interpolate a point/frame at exact crossing y = threshold between two adjacent samples.
 */
function interpolateCrossing(a, b, threshold) {
  const dy = b.y - a.y;
  const frac = Math.abs(dy) > 1e-9 ? Math.max(0, Math.min(1, (threshold - a.y) / dy)) : 0.5;
  const pos = [
    a.pos[0] + frac * (b.pos[0] - a.pos[0]),
    threshold,
    a.pos[2] + frac * (b.pos[2] - a.pos[2]),
  ];
  const tangent = vNorm([
    a.tangent[0] + frac * (b.tangent[0] - a.tangent[0]),
    a.tangent[1] + frac * (b.tangent[1] - a.tangent[1]),
    a.tangent[2] + frac * (b.tangent[2] - a.tangent[2]),
  ]);
  const up = vNorm([
    a.up[0] + frac * (b.up[0] - a.up[0]),
    a.up[1] + frac * (b.up[1] - a.up[1]),
    a.up[2] + frac * (b.up[2] - a.up[2]),
  ]);
  const right = vNorm(vCross(tangent, up));
  return { pos, tangent, up, right, y: threshold };
}

/**
 * Automatically detect all contiguous underground tunnel intervals where sample.y < threshold.
 * Properly handles cyclic wrap-around across index 0 and fully-underground closed loops.
 *
 * @param {Array} samples - Track samples from `sampleCoasterTrack`.
 * @param {number} [threshold=0.0] - Elevation threshold below which a tunnel is generated.
 * @returns {{
 *   tunnels: Array<{
 *     samples: Array,
 *     isClosedLoop: boolean,
 *     entryPortal: Object | null,
 *     exitPortal: Object | null,
 *     minY: number,
 *   }>,
 *   undergroundFraction: number
 * }}
 */
export function detectTunnelIntervals(samples, threshold = 0.0) {
  const m = samples.length;
  if (m === 0) return { tunnels: [], undergroundFraction: 0 };

  const under = new Uint8Array(m);
  let underCount = 0;
  for (let i = 0; i < m; i++) {
    if (samples[i].y < threshold) {
      under[i] = 1;
      underCount++;
    }
  }

  const undergroundFraction = underCount / m;

  if (underCount === 0) {
    return { tunnels: [], undergroundFraction: 0 };
  }

  if (underCount === m) {
    let minY = Infinity;
    for (let i = 0; i < m; i++) if (samples[i].y < minY) minY = samples[i].y;
    return {
      tunnels: [
        {
          samples: [...samples],
          isClosedLoop: true,
          entryPortal: null,
          exitPortal: null,
          minY,
        },
      ],
      undergroundFraction: 1,
    };
  }

  // Find an index that is strictly ABOVE ground to start scanning without splitting a tunnel
  let startAbove = 0;
  for (let i = 0; i < m; i++) {
    if (!under[i]) {
      startAbove = i;
      break;
    }
  }

  const tunnels = [];
  let inTunnel = false;
  let current = [];
  let entryIdx = -1;

  for (let step = 0; step <= m; step++) {
    const idx = (startAbove + step) % m;
    if (under[idx]) {
      if (!inTunnel) {
        inTunnel = true;
        current = [];
        entryIdx = idx;
      }
      current.push(samples[idx]);
    } else if (inTunnel) {
      inTunnel = false;
      const prevAbove = samples[(entryIdx - 1 + m) % m];
      const firstUnder = samples[entryIdx];
      const lastUnder = current[current.length - 1];
      const nextAbove = samples[idx];

      const entryPortal = interpolateCrossing(prevAbove, firstUnder, threshold);
      const exitPortal = interpolateCrossing(lastUnder, nextAbove, threshold);

      let minY = Infinity;
      for (const s of current) if (s.y < minY) minY = s.y;

      // Prepend entryPortal and append exitPortal so tunnel mesh meets the ground cleanly
      tunnels.push({
        samples: [entryPortal, ...current, exitPortal],
        isClosedLoop: false,
        entryPortal,
        exitPortal,
        minY,
      });
    }
  }

  return { tunnels, undergroundFraction };
}

/**
 * Sample interpolated track pose (pos, tangent, up, right, y) at arc-length distance `s`.
 */
export function evaluateTrackAtArcLength(track, s) {
  const { samples, totalLength } = track;
  const m = samples.length;
  if (m === 0 || totalLength <= 0) return null;

  const wrapped = ((s % totalLength) + totalLength) % totalLength;

  // Binary search on samples[i].s
  let lo = 0;
  let hi = m - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (samples[mid].s <= wrapped) lo = mid;
    else hi = mid - 1;
  }

  const a = samples[lo];
  const b = samples[(lo + 1) % m];
  const sNext = lo === m - 1 ? totalLength : b.s;
  const segLen = Math.max(1e-9, sNext - a.s);
  const frac = Math.max(0, Math.min(1, (wrapped - a.s) / segLen));

  const pos = [
    a.pos[0] + frac * (b.pos[0] - a.pos[0]),
    a.pos[1] + frac * (b.pos[1] - a.pos[1]),
    a.pos[2] + frac * (b.pos[2] - a.pos[2]),
  ];
  const tangent = vNorm([
    a.tangent[0] + frac * (b.tangent[0] - a.tangent[0]),
    a.tangent[1] + frac * (b.tangent[1] - a.tangent[1]),
    a.tangent[2] + frac * (b.tangent[2] - a.tangent[2]),
  ]);
  const up = vNorm([
    a.up[0] + frac * (b.up[0] - a.up[0]),
    a.up[1] + frac * (b.up[1] - a.up[1]),
    a.up[2] + frac * (b.up[2] - a.up[2]),
  ]);
  const right = vNorm(vCross(tangent, up));

  return { pos, tangent, up, right, y: pos[1] };
}

/**
 * Step energy-conserving roller coaster speed along the track.
 * v(y) = sqrt(max(vMin^2, vCrest^2 + 2 * g * (maxY - y))) * speedMultiplier
 */
export function computeCoasterSpeed(y, maxY, opts = {}) {
  const g = opts.gravity ?? 9.81;
  const vCrest = opts.minSpeed ?? 7.5; // m/s at highest crest (lift-chain / momentum floor)
  const speedScale = opts.speedScale ?? 1.0;
  const drop = Math.max(0, maxY - y);
  return Math.sqrt(vCrest * vCrest + 2 * g * drop) * speedScale;
}
