/**
 * Lightcone Alignment Engine — Global S² Orientation Explorer for Knot Coaster.
 *
 * When the Minkowski Time Axis is unified with the Coaster's Gravity Up vector (n̂ ∈ S²),
 * choosing n̂ simultaneously defines:
 *   1. The (2+1) Minkowski causal structure (timelike / spacelike / null separations)
 *   2. The roller coaster's vertical gravity axis, slopes, overpasses, and tunnel cuts
 *
 * Pure Float64 ES module (zero dependencies), runnable in browser and Node.js.
 */

import {
  normalizeGroundNormal,
  sampleCoasterTrack,
  detectTunnelIntervals,
  detectHeadchoppers,
} from './coaster-geometry.js';

export const ALIGNMENT_METHODS = [
  {
    id: 'lightlike',
    label: 'Lightcone 45° (Pairwise Null)',
    short: 'Lightlike',
    desc: 'Aligns global chords to the lightcone slope atan(1/c) — balanced sculpted drops & climbs.',
  },
  {
    id: 'tangent-null',
    label: 'Tangent-Null (Slope-Locked)',
    short: 'Tangent-Null',
    desc: 'Locks local track tangents onto the lightcone angle — c acts as a direct steepness dial.',
  },
  {
    id: 'timelike',
    label: 'Max Timelike (Vertical Dive)',
    short: 'Max Timelike',
    desc: 'Stretches the knot vertically along gravity for towering plunges and stacked overpasses.',
  },
  {
    id: 'spacelike',
    label: 'Max Spacelike (Wide Twister)',
    short: 'Max Spacelike',
    desc: 'Flattens the knot horizontally for sweeping high-speed banked terrain turns.',
  },
  {
    id: 'headchoppers',
    label: 'Max Headchoppers (Overpasses)',
    short: 'Headchoppers',
    desc: 'Maximizes timelike crossing islands where track strands swoop directly overhead.',
  },
  {
    id: 'airtime',
    label: 'Max Airtime (Zero-G Crests)',
    short: 'Airtime',
    desc: 'Orients crests for weightless floater/ejector moments while avoiding harsh G-spikes.',
  },
  {
    id: 'tunnels',
    label: 'Max Tunnel Plunges (Mid-Cut)',
    short: 'Tunnel Plunges',
    desc: 'Maximizes clean, steep ground-plane crossings for dramatic underground cavern runs.',
  },
];

/**
 * Generate `count` approximately uniformly distributed unit vectors on S² via Fibonacci spiral.
 */
export function generateFibonacciSphere(count = 128) {
  const dirs = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (2 * (i + 0.5)) / count;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    dirs.push([Math.cos(theta) * r, y, Math.sin(theta) * r]);
  }
  return dirs;
}

/**
 * Subsample knot points to at most `maxN` points for fast pairwise evaluation.
 */
function subsamplePoints(pts, maxN = 48) {
  const n = pts.length;
  if (n <= maxN) return pts;
  const out = [];
  for (let i = 0; i < maxN; i++) {
    out.push(pts[Math.floor((i * n) / maxN)]);
  }
  return out;
}

/**
 * Evaluate a scalar score (HIGHER = BETTER) for a candidate gravity/time normal `n̂ ∈ S²`.
 *
 * @param {Array<[number,number,number]>} knotPoints
 * @param {[number,number,number]} normal
 * @param {string} method - One of ALIGNMENT_METHODS ids
 * @param {{ c?: number, scale?: number }} [opts]
 * @returns {number}
 */
export function scoreAlignment(knotPoints, normal, method, opts = {}) {
  if (!knotPoints || knotPoints.length < 4) return 0;
  const nHat = normalizeGroundNormal(normal);
  const c = Math.max(0.05, opts.c ?? 1.0);
  const scale = opts.scale ?? 24.0;
  const [nx, ny, nz] = nHat;

  if (method === 'timelike' || method === 'spacelike' || method === 'lightlike') {
    const pts = subsamplePoints(knotPoints, 48);
    const m = pts.length;
    let accum = 0;
    let count = 0;

    for (let i = 0; i < m; i++) {
      const a = pts[i];
      for (let j = i + 1; j < m; j++) {
        const b = pts[j];
        const dx = a[0] - b[0];
        const dy = a[1] - b[1];
        const dz = a[2] - b[2];
        const dtRaw = Math.abs(dx * nx + dy * ny + dz * nz);
        const dSq = dx * dx + dy * dy + dz * dz;
        const dr = Math.sqrt(Math.max(0, dSq - dtRaw * dtRaw));
        const cdt = c * dtRaw;

        if (method === 'timelike') {
          // Higher score when c*dt >> dr
          accum += cdt / (dr + cdt + 1e-4);
        } else if (method === 'spacelike') {
          // Higher score when dr >> c*dt
          accum += dr / (dr + cdt + 1e-4);
        } else {
          // Lightlike: higher score when |dr - c*dt| is small
          accum += -Math.abs(dr - cdt);
        }
        count++;
      }
    }
    return count > 0 ? accum / count : 0;
  }

  if (method === 'tangent-null') {
    const m = knotPoints.length;
    let errSum = 0;
    for (let i = 0; i < m; i++) {
      const prev = knotPoints[(i - 1 + m) % m];
      const next = knotPoints[(i + 1) % m];
      const tx = next[0] - prev[0];
      const ty = next[1] - prev[1];
      const tz = next[2] - prev[2];
      const len = Math.hypot(tx, ty, tz);
      if (len < 1e-9) continue;
      const ux = tx / len;
      const uy = ty / len;
      const uz = tz / len;
      const tVert = Math.abs(ux * nx + uy * ny + uz * nz);
      const tHoriz = Math.sqrt(Math.max(0, 1 - tVert * tVert));
      errSum += Math.abs(tHoriz - c * tVert);
    }
    return -errSum / m;
  }

  // Coaster-physics-aware methods: evaluate a lightweight track sample
  let cx = 0,
    cy = 0,
    cz = 0;
  for (const p of knotPoints) {
    cx += p[0];
    cy += p[1];
    cz += p[2];
  }
  const centroid = [cx / knotPoints.length, cy / knotPoints.length, cz / knotPoints.length];

  const track = sampleCoasterTrack(
    knotPoints,
    { normal: nHat, origin: centroid, scale },
    { numSamples: 96, bankingMode: 'heartline', c }
  );

  if (method === 'headchoppers') {
    const choppers = detectHeadchoppers(track.samples, {
      maxHoriz: 5.0,
      minVert: 2.2,
      maxVert: 16.0,
    });
    let totalScore = choppers.length * 2.0;
    for (const ch of choppers) totalScore += ch.score;
    return totalScore;
  }

  if (method === 'airtime') {
    let airScore = 0;
    let maxG = 0;
    for (const s of track.samples) {
      if (s.gVert < 0.25 && s.gVert > -1.4) {
        airScore += 1.0 + Math.max(0, 0.25 - s.gVert);
      }
      if (s.gVert > maxG) maxG = s.gVert;
    }
    const gPenalty = Math.max(0, maxG - 5.5) * 4.0;
    return airScore / track.samples.length - gPenalty;
  }

  if (method === 'tunnels') {
    const midY = 0.5 * (track.minY + track.maxY);
    const info = detectTunnelIntervals(track.samples, midY);
    let steepSum = 0;
    for (const tun of info.tunnels) {
      if (tun.entryPortal) steepSum += Math.abs(tun.entryPortal.tangent[1]);
      if (tun.exitPortal) steepSum += Math.abs(tun.exitPortal.tangent[1]);
    }
    // Reward multiple distinct tunnels + steep dramatic portal dives + balanced underground ratio
    const balance = 1.0 - Math.abs(info.undergroundFraction - 0.45);
    return info.tunnels.length * 1.8 + steepSum * 0.6 + balance * 0.5;
  }

  return 0;
}

/**
 * Find the globally optimal orientation `n̂* ∈ S²` for `method` using Fibonacci-sphere
 * coarse search followed by multi-start local tangent-plane coordinate refinement.
 *
 * @returns {{ normal: [number,number,number], score: number, method: string }}
 */
export function findOptimalAlignment(knotPoints, method = 'lightlike', opts = {}) {
  const coarseCount = opts.coarseCount ?? 96;
  const dirs = generateFibonacciSphere(coarseCount);

  const scored = dirs.map((d) => ({
    dir: d,
    score: scoreAlignment(knotPoints, d, method, opts),
  }));
  scored.sort((a, b) => b.score - a.score);

  // Refine top 3 distinct basins via shrinking tangent-plane steps on S²
  let bestDir = scored[0].dir;
  let bestScore = scored[0].score;

  const topK = scored.slice(0, 3);
  for (const seed of topK) {
    let cur = [...seed.dir];
    let curScore = seed.score;
    let step = 0.22;

    for (let iter = 0; iter < 8; iter++) {
      // Build local tangent basis (u, v) perpendicular to cur
      const ref = Math.abs(cur[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      let ux = cur[1] * ref[2] - cur[2] * ref[1];
      let uy = cur[2] * ref[0] - cur[0] * ref[2];
      let uz = cur[0] * ref[1] - cur[1] * ref[0];
      const uLen = Math.hypot(ux, uy, uz) || 1;
      ux /= uLen;
      uy /= uLen;
      uz /= uLen;

      const vx = cur[1] * uz - cur[2] * uy;
      const vy = cur[2] * ux - cur[0] * uz;
      const vz = cur[0] * uy - cur[1] * ux;

      const offsets = [
        [step, 0],
        [-step, 0],
        [0, step],
        [0, -step],
      ];

      let improved = false;
      for (const [du, dv] of offsets) {
        const cand = normalizeGroundNormal([
          cur[0] + du * ux + dv * vx,
          cur[1] + du * uy + dv * vy,
          cur[2] + du * uz + dv * vz,
        ]);
        const s = scoreAlignment(knotPoints, cand, method, opts);
        if (s > curScore + 1e-6) {
          cur = cand;
          curScore = s;
          improved = true;
        }
      }
      if (!improved) step *= 0.5;
    }

    if (curScore > bestScore) {
      bestScore = curScore;
      bestDir = cur;
    }
  }

  return { normal: bestDir, score: bestScore, method };
}

/**
 * Evaluate an equirectangular (lon × lat) grid of alignment scores over S²
 * for rendering the interactive Spherical Alignment Compass heatmap.
 */
export function evaluateAlignmentLandscape(knotPoints, method = 'lightlike', opts = {}) {
  const cols = opts.cols ?? 24;
  const rows = opts.rows ?? 12;
  const values = new Float64Array(cols * rows);
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let r = 0; r < rows; r++) {
    // Latitude phi in (+pi/2, -pi/2)
    const phi = Math.PI * (0.5 - (r + 0.5) / rows);
    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    for (let cIdx = 0; cIdx < cols; cIdx++) {
      // Longitude lambda in (-pi, +pi)
      const lam = ((cIdx + 0.5) / cols) * Math.PI * 2 - Math.PI;
      const dir = [cosPhi * Math.cos(lam), sinPhi, cosPhi * Math.sin(lam)];
      const s = scoreAlignment(knotPoints, dir, method, opts);
      values[r * cols + cIdx] = s;
      if (s < minVal) minVal = s;
      if (s > maxVal) maxVal = s;
    }
  }

  return { cols, rows, values, minVal, maxVal };
}

/**
 * Convert a unit normal [x, y, z] to equirectangular UV coordinates in [0, 1] x [0, 1].
 */
export function normalToCompassUV(normal) {
  const n = normalizeGroundNormal(normal);
  const phi = Math.asin(Math.max(-1, Math.min(1, n[1])));
  const lam = Math.atan2(n[2], n[0]);
  return {
    u: (lam + Math.PI) / (Math.PI * 2),
    v: 0.5 - phi / Math.PI,
  };
}

/**
 * Convert equirectangular UV coordinates in [0, 1] x [0, 1] to a unit normal [x, y, z].
 */
export function compassUVToNormal(u, v) {
  const lam = u * Math.PI * 2 - Math.PI;
  const phi = (0.5 - v) * Math.PI;
  const cosPhi = Math.cos(phi);
  return normalizeGroundNormal([cosPhi * Math.cos(lam), Math.sin(phi), cosPhi * Math.sin(lam)]);
}

/**
 * Spherical linear interpolation between two unit vectors on S².
 */
export function slerpNormal(a, b, t) {
  const na = normalizeGroundNormal(a);
  const nb = normalizeGroundNormal(b);
  let dot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
  dot = Math.max(-1, Math.min(1, dot));
  if (dot > 0.9995) {
    return normalizeGroundNormal([
      na[0] + t * (nb[0] - na[0]),
      na[1] + t * (nb[1] - na[1]),
      na[2] + t * (nb[2] - na[2]),
    ]);
  }
  const theta = Math.acos(dot);
  const sinT = Math.sin(theta);
  if (Math.abs(sinT) < 1e-6) return nb;
  const wA = Math.sin((1 - t) * theta) / sinT;
  const wB = Math.sin(t * theta) / sinT;
  return normalizeGroundNormal([
    na[0] * wA + nb[0] * wB,
    na[1] * wA + nb[1] * wB,
    na[2] * wA + nb[2] * wB,
  ]);
}
