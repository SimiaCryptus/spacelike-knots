/**
 * Coaster Geometry Core — Ground-Plane Transform, Banked Track Framing,
 * Force-Aligned Heartline Banking, 3-Axis G-Forces, Automatic Underground Tunnel Detection,
 * Coaster Physics, and Ride Rating Scoring.
 *
 * Zero external dependencies (pure Float64 ES module), runnable in browser and Node.js.
 */

const G_ACCEL = 9.81;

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
 * Step energy-conserving roller coaster speed along the track.
 * v(y) = sqrt(max(vMin^2, vCrest^2 + 2 * g * (maxY - y))) * speedMultiplier
 */
export function computeCoasterSpeed(y, maxY, opts = {}) {
  const g = opts.gravity ?? G_ACCEL;
  const vCrest = opts.minSpeed ?? 7.5;
  const speedScale = opts.speedScale ?? 1.0;
  const drop = Math.max(0, maxY - y);
  return Math.sqrt(vCrest * vCrest + 2 * g * drop) * speedScale;
}

/**
 * Smooth a cyclic array of scalar angles (handling wrap-around) with a Gaussian window.
 */
function smoothCyclicScalar(arr, radius = 4) {
  const n = arr.length;
  const out = new Float64Array(n);
  const weights = [];
  let wSum = 0;
  const sigma = Math.max(1, radius * 0.5);
  for (let k = -radius; k <= radius; k++) {
    const w = Math.exp(-(k * k) / (2 * sigma * sigma));
    weights.push(w);
    wSum += w;
  }
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = -radius; k <= radius; k++) {
      acc += arr[(i + k + n) % n] * weights[k + radius];
    }
    out[i] = acc / wSum;
  }
  return out;
}

/**
 * Sample a closed knot into `numSamples` world-space coaster track points with
 * parallel-transported or force-aligned ("heartline") banking frames (T, U, R),
 * cumulative arc lengths, signed elevations, local speeds, 3-axis G-forces, and
 * lightcone slope classification.
 *
 * @param {Array<[number,number,number]>} knotPoints
 * @param {{ normal: [number,number,number], origin: [number,number,number], scale?: number }} ground
 * @param {{
 *   numSamples?: number,
 *   bankStrength?: number,
 *   bankingMode?: 'heartline' | 'minimal',
 *   smoothCurve?: boolean,
 *   c?: number,
 *   speedScale?: number,
 * }} [opts]
 */
export function sampleCoasterTrack(knotPoints, ground, opts = {}) {
  const n = knotPoints.length;
  if (n < 3) {
    return { samples: [], totalLength: 0, minY: 0, maxY: 0, transform: null };
  }

  const numSamples = opts.numSamples || Math.max(160, Math.min(480, n * 3));
  const bankStrength = opts.bankStrength ?? 0.45;
  const bankingMode = opts.bankingMode || 'heartline';
  const smoothCurve = opts.smoothCurve !== false;
  const cLight = Math.max(0.05, opts.c ?? 1.0);
  const speedScale = opts.speedScale ?? 1.0;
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

  // 2. Tangents, arc length, and elevation bounds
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
  const avgDs = Math.max(1e-5, totalLength / numSamples);

  // 3. Curvature vectors kappa_i = dT/ds and nominal speeds v_i
  const curvatures = new Array(numSamples);
  const speeds = new Float64Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    const tPrev = tangents[(i - 1 + numSamples) % numSamples];
    const tNext = tangents[(i + 1) % numSamples];
    const ds2 = Math.max(1e-5, 2 * avgDs);
    curvatures[i] = vScale(vSub(tNext, tPrev), 1 / ds2);
    speeds[i] = computeCoasterSpeed(positions[i][1], maxY, { speedScale });
  }

  // 4. Parallel-transported Bishop base frame with holonomy twist closure
  const baseUps = new Array(numSamples);
  const worldUp = [0, 1, 0];
  let u0 = vSub(worldUp, vScale(tangents[0], vDot(worldUp, tangents[0])));
  if (vLen(u0) < 0.05) {
    u0 = vCross(tangents[0], [1, 0, 0]);
  }
  baseUps[0] = vNorm(u0);

  for (let i = 1; i < numSamples; i++) {
    const prevU = baseUps[i - 1];
    const t = tangents[i];
    let uProj = vSub(prevU, vScale(t, vDot(prevU, t)));
    if (vLen(uProj) < 1e-6) {
      uProj = vCross(t, [1, 0, 0]);
    }
    baseUps[i] = vNorm(uProj);
  }

  const lastU = baseUps[numSamples - 1];
  const t0 = tangents[0];
  const uEnd = vNorm(vSub(lastU, vScale(t0, vDot(lastU, t0))));
  const r0 = vNorm(vCross(t0, baseUps[0]));
  const totalTwist = Math.atan2(vDot(uEnd, r0), vDot(uEnd, baseUps[0]));

  // Closed minimal-twist frame
  const closedUps = new Array(numSamples);
  const closedRights = new Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    const t = tangents[i];
    const bU = baseUps[i];
    const bR = vNorm(vCross(t, bU));
    const twist = -totalTwist * (i / numSamples);
    const c = Math.cos(twist);
    const s = Math.sin(twist);
    const uC = vNorm(vAdd(vScale(bU, c), vScale(bR, s)));
    closedUps[i] = uC;
    closedRights[i] = vNorm(vCross(t, uC));
  }

  // 5. Compute banking angles relative to closed minimal-twist frame
  const rawBank = new Float64Array(numSamples);
  if (bankingMode === 'heartline') {
    for (let i = 0; i < numSamples; i++) {
      const t = tangents[i];
      const v = speeds[i];
      // Net felt up-force = centripetal acceleration + upward normal against gravity
      const ac = vScale(curvatures[i], v * v);
      const forceUp = [ac[0], ac[1] + G_ACCEL, ac[2]];
      // Project perpendicular to tangent
      const fProj = vSub(forceUp, vScale(t, vDot(forceUp, t)));
      const fLen = vLen(fProj);
      if (fLen > 1.5) {
        const fDir = vScale(fProj, 1 / fLen);
        const targetAngle = Math.atan2(vDot(fDir, closedRights[i]), vDot(fDir, closedUps[i]));
        // Gentle blend toward zero-lateral-G angle (capped to avoid sudden flips on tight kinks)
        const clamped = Math.max(-1.15, Math.min(1.15, targetAngle));
        rawBank[i] = clamped * Math.min(1.0, bankStrength * 1.45);
      }
    }
  } else if (bankStrength > 0) {
    for (let i = 0; i < numSamples; i++) {
      const tPrev = tangents[(i - 1 + numSamples) % numSamples];
      const tNext = tangents[(i + 1) % numSamples];
      const dT = vSub(tNext, tPrev);
      const latCurv = vDot(dT, closedRights[i]);
      rawBank[i] = Math.max(-0.55, Math.min(0.55, latCurv * bankStrength * 6.0));
    }
  }

  const smoothBank = smoothCyclicScalar(rawBank, 5);

  const ups = new Array(numSamples);
  const rights = new Array(numSamples);
  const samples = new Array(numSamples);

  for (let i = 0; i < numSamples; i++) {
    const t = tangents[i];
    const bU = closedUps[i];
    const bR = closedRights[i];
    const angle = smoothBank[i];
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const uFinal = vNorm(vAdd(vScale(bU, cosA), vScale(bR, sinA)));
    const rFinal = vNorm(vCross(t, uFinal));
    ups[i] = uFinal;
    rights[i] = rFinal;

    // 6. Compute 3-axis G-forces in rider frame
    // Felt specific force = (a_centripetal - g_vec) / g, where g_vec = [0, -G_ACCEL, 0]
    const v = speeds[i];
    const ac = vScale(curvatures[i], v * v);
    const felt = [ac[0] / G_ACCEL, (ac[1] + G_ACCEL) / G_ACCEL, ac[2] / G_ACCEL];
    const gVert = vDot(felt, uFinal);
    const gLat = vDot(felt, rFinal);
    const gLong = vDot(felt, t);

    // 7. Local lightcone slope metric: compare horizontal tangent component vs c * |vertical|
    const tHoriz = Math.hypot(t[0], t[2]);
    const tVert = Math.abs(t[1]);
    const slopeRad = Math.atan2(tVert, Math.max(1e-6, tHoriz));
    const lightDiff = tHoriz - cLight * tVert; // >0 spacelike, <0 timelike, ~0 null
    let causalZone = 'spacelike';
    if (Math.abs(lightDiff) < 0.14) causalZone = 'null';
    else if (lightDiff < 0) causalZone = 'timelike';

    samples[i] = {
      index: i,
      s: cumLen[i],
      pos: positions[i],
      y: positions[i][1],
      tangent: t,
      up: uFinal,
      right: rFinal,
      speed: v,
      gVert,
      gLat,
      gLong,
      curvature: vLen(curvatures[i]),
      slopeRad,
      lightDiff,
      causalZone,
    };
  }

  return { samples, totalLength, minY, maxY, transform, c: cLight };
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
 * Detect dramatic vertical overpass / "headchopper" crossings where two non-adjacent
 * sections of track pass closely overhead/underneath each other in world space.
 */
export function detectHeadchoppers(samples, opts = {}) {
  const m = samples.length;
  if (m < 12) return [];
  const maxHoriz = opts.maxHoriz ?? 4.5;
  const minVert = opts.minVert ?? 2.2;
  const maxVert = opts.maxVert ?? 14.0;
  const minIndexGap = Math.max(8, Math.floor(m * 0.08));

  const candidates = [];
  for (let i = 0; i < m; i++) {
    const a = samples[i];
    for (let j = i + minIndexGap; j < m; j++) {
      if (m - (j - i) < minIndexGap) continue;
      const b = samples[j];
      const dr = Math.hypot(a.pos[0] - b.pos[0], a.pos[2] - b.pos[2]);
      if (dr > maxHoriz) continue;
      const dy = Math.abs(a.y - b.y);
      if (dy >= minVert && dy <= maxVert) {
        candidates.push({ i, j, dr, dy, score: 1 / (dr + 0.5) });
      }
    }
  }

  // Non-maximum suppression: merge nearby index pairs into distinct overpass events
  candidates.sort((a, b) => b.score - a.score);
  const selected = [];
  const mergeGap = Math.max(6, Math.floor(m * 0.06));
  const cyclicDist = (u, v) => Math.min(Math.abs(u - v), m - Math.abs(u - v));

  for (const cand of candidates) {
    const tooClose = selected.some(
      (s) =>
        (cyclicDist(s.i, cand.i) < mergeGap && cyclicDist(s.j, cand.j) < mergeGap) ||
        (cyclicDist(s.i, cand.j) < mergeGap && cyclicDist(s.j, cand.i) < mergeGap)
    );
    if (!tooClose) {
      selected.push(cand);
      if (selected.length >= 16) break;
    }
  }
  return selected;
}

/**
 * Compute RollerCoaster-style Ride Rating & Telemetry summary for a sampled track.
 */
export function computeCoasterRating(track, tunnelInfo = { tunnels: [] }, headchoppers = null) {
  const samples = track?.samples || [];
  const m = samples.length;
  if (m < 4) {
    return {
      excitement: 0,
      intensity: 0,
      comfort: 0,
      peakSpeedKmh: 0,
      maxDropM: 0,
      maxG: 1,
      minG: 1,
      maxLatG: 0,
      airtimeSec: 0,
      inversions: 0,
      headchoppers: 0,
      tunnels: 0,
      timelikePct: 0,
      nullPct: 0,
      spacelikePct: 0,
    };
  }

  let peakSpeed = 0;
  let maxG = -Infinity;
  let minG = Infinity;
  let maxLatG = 0;
  let airtimeSec = 0;
  let inversions = 0;
  let inInversion = false;
  let timelikeCount = 0;
  let nullCount = 0;
  let spacelikeCount = 0;

  const avgDs = track.totalLength / m;

  for (let i = 0; i < m; i++) {
    const s = samples[i];
    if (s.speed > peakSpeed) peakSpeed = s.speed;
    if (s.gVert > maxG) maxG = s.gVert;
    if (s.gVert < minG) minG = s.gVert;
    const absLat = Math.abs(s.gLat);
    if (absLat > maxLatG) maxLatG = absLat;

    const dt = avgDs / Math.max(2.0, s.speed);
    if (s.gVert < 0.25) airtimeSec += dt;

    if (s.up[1] < -0.55) {
      if (!inInversion) {
        inInversion = true;
        inversions++;
      }
    } else if (s.up[1] > 0.1) {
      inInversion = false;
    }

    if (s.causalZone === 'timelike') timelikeCount++;
    else if (s.causalZone === 'null') nullCount++;
    else spacelikeCount++;
  }

  const choppers = headchoppers ?? detectHeadchoppers(samples);
  const tunnelCount = tunnelInfo?.tunnels?.length || 0;
  const maxDropM = Math.max(0, track.maxY - track.minY);
  const peakSpeedKmh = peakSpeed * 3.6;

  // Excitement (0..10): speed, drops, airtime, headchoppers, tunnels, inversions
  const rawExcitement =
    2.2 +
    Math.min(2.4, (peakSpeedKmh / 110) * 2.4) +
    Math.min(1.6, (maxDropM / 35) * 1.6) +
    Math.min(1.8, airtimeSec * 0.45) +
    Math.min(1.2, choppers.length * 0.32) +
    Math.min(0.8, tunnelCount * 0.35) +
    Math.min(0.7, inversions * 0.35);

  // Intensity (0..10): G-force extremes & inversions
  const rawIntensity =
    1.5 +
    Math.min(4.0, Math.max(0, maxG - 1.0) * 0.85) +
    Math.min(2.0, Math.max(0, 0.5 - minG) * 1.4) +
    Math.min(1.5, maxLatG * 0.9) +
    Math.min(1.0, inversions * 0.35);

  // Comfort (0..10): penalize harsh lateral Gs (>1.4G) and brutal vertical Gs (>5.5G)
  const latPenalty = Math.max(0, maxLatG - 1.2) * 2.1;
  const vertPenalty = Math.max(0, maxG - 5.2) * 1.4 + Math.max(0, -minG - 1.5) * 1.8;
  const comfort = Math.max(1.0, Math.min(10.0, 9.8 - latPenalty - vertPenalty));

  // Slightly damp excitement if ride is painfully rough
  const excitement = Math.max(
    1.0,
    Math.min(10.0, rawExcitement - Math.max(0, 4.5 - comfort) * 0.45)
  );
  const intensity = Math.max(1.0, Math.min(10.0, rawIntensity));

  return {
    excitement: Number(excitement.toFixed(1)),
    intensity: Number(intensity.toFixed(1)),
    comfort: Number(comfort.toFixed(1)),
    peakSpeedKmh: Math.round(peakSpeedKmh),
    maxDropM: Number(maxDropM.toFixed(1)),
    maxG: Number(maxG.toFixed(1)),
    minG: Number(minG.toFixed(1)),
    maxLatG: Number(maxLatG.toFixed(1)),
    airtimeSec: Number(airtimeSec.toFixed(1)),
    inversions,
    headchoppers: choppers.length,
    tunnels: tunnelCount,
    timelikePct: Math.round((timelikeCount / m) * 100),
    nullPct: Math.round((nullCount / m) * 100),
    spacelikePct: Math.round((spacelikeCount / m) * 100),
  };
}

/**
 * Sample interpolated track pose (pos, tangent, up, right, y, speed, gVert, gLat, causalZone)
 * at arc-length distance `s`.
 */
export function evaluateTrackAtArcLength(track, s) {
  const { samples, totalLength } = track;
  const m = samples.length;
  if (m === 0 || totalLength <= 0) return null;

  const wrapped = ((s % totalLength) + totalLength) % totalLength;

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

  return {
    index: lo,
    u: (lo + frac) / m,
    pos,
    tangent,
    up,
    right,
    y: pos[1],
    speed: a.speed + frac * (b.speed - a.speed),
    gVert: a.gVert + frac * (b.gVert - a.gVert),
    gLat: a.gLat + frac * (b.gLat - a.gLat),
    causalZone: frac < 0.5 ? a.causalZone : b.causalZone,
  };
}
