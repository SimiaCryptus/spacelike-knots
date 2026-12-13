/**
 * Exact Edge-Edge Continuous Collision Detection (CCD) for Closed Polygonal Knots.
 *
 * Prevents string crossings during linear optimization steps p(alpha) = p + alpha * dp,
 * alpha in [0, 1], guaranteeing ambient isotopy preservation (zero strand pass-through).
 *
 * Combines:
 *   - Broad-phase swept-AABB spatial hashing (O(N) expected candidate pairs)
 *   - Level 1 conservative distance-bound early rejection (instant skip when d(0) > v_max)
 *   - Level 2 exact cubic coplanarity root finding (Provot 1997 / Bridson et al. 2002)
 *   - Conservative Advancement fallback for coplanar-throughout / grazing pairs
 */

import { segmentSegmentClosestPoints, findBroadPhasePairs } from './polygonal-core.js';

/**
 * Scalar triple product [a, b, c] = a . (b x c).
 */
function triple(ax, ay, az, bx, by, bz, cx, cy, cz) {
  return (
    ax * (by * cz - bz * cy) +
    ay * (bz * cx - bx * cz) +
    az * (bx * cy - by * cx)
  );
}

/**
 * Find all real roots of c3*t^3 + c2*t^2 + c1*t + c0 = 0 in [0, 1],
 * returned sorted ascending.
 */
export function solveCubicInUnitInterval(c3, c2, c1, c0) {
  const roots = [];
  const scale = Math.max(Math.abs(c3), Math.abs(c2), Math.abs(c1), Math.abs(c0));
  if (scale < 1e-18) return roots;

  const a3 = c3 / scale;
  const a2 = c2 / scale;
  const a1 = c1 / scale;
  const a0 = c0 / scale;

  const pushIfValid = (r) => {
    if (r >= -1e-9 && r <= 1.0 + 1e-9) {
      const clamped = Math.max(0.0, Math.min(1.0, r));
      roots.push(clamped);
    }
  };

  if (Math.abs(a3) < 1e-12) {
    // Quadratic or linear
    if (Math.abs(a2) < 1e-12) {
      if (Math.abs(a1) > 1e-12) {
        pushIfValid(-a0 / a1);
      }
    } else {
      const disc = a1 * a1 - 4.0 * a2 * a0;
      if (disc >= -1e-12) {
        const s = Math.sqrt(Math.max(0.0, disc));
        pushIfValid((-a1 - s) / (2.0 * a2));
        pushIfValid((-a1 + s) / (2.0 * a2));
      }
    }
    roots.sort((x, y) => x - y);
    return roots;
  }

  // Depressed cubic: t = y - b/3 where y^3 + p*y + q = 0
  const b = a2 / a3;
  const c = a1 / a3;
  const d = a0 / a3;

  const b3 = b / 3.0;
  const p = c - (b * b) / 3.0;
  const q = (2.0 * b * b * b) / 27.0 - (b * c) / 3.0 + d;

  const disc = (q * q) / 4.0 + (p * p * p) / 27.0;

  if (disc > 1e-14) {
    // One real root (Cardano)
    const sqrtD = Math.sqrt(disc);
    const u = Math.cbrt(-q * 0.5 + sqrtD);
    const v = Math.cbrt(-q * 0.5 - sqrtD);
    pushIfValid(u + v - b3);
  } else if (disc < -1e-14) {
    // Three distinct real roots (trigonometric)
    const r = Math.sqrt(Math.max(0.0, -p / 3.0));
    const cosArg = Math.max(-1.0, Math.min(1.0, (-q * 0.5) / (r * r * r)));
    const phi = Math.acos(cosArg);
    const twoR = 2.0 * r;
    pushIfValid(twoR * Math.cos(phi / 3.0) - b3);
    pushIfValid(twoR * Math.cos((phi + 2.0 * Math.PI) / 3.0) - b3);
    pushIfValid(twoR * Math.cos((phi + 4.0 * Math.PI) / 3.0) - b3);
  } else {
    // Multiple real roots
    const u = Math.cbrt(-q * 0.5);
    pushIfValid(2.0 * u - b3);
    pushIfValid(-u - b3);
  }

  // 2 iterations of Newton-Raphson polishing on each root for machine precision
  for (let k = 0; k < roots.length; k++) {
    let t = roots[k];
    for (let it = 0; it < 2; it++) {
      const val = ((a3 * t + a2) * t + a1) * t + a0;
      const deriv = (3.0 * a3 * t + 2.0 * a2) * t + a1;
      if (Math.abs(deriv) > 1e-14) {
        const next = t - val / deriv;
        if (next >= 0.0 && next <= 1.0) t = next;
      }
    }
    roots[k] = t;
  }

  roots.sort((x, y) => x - y);
  return roots;
}

/**
 * Conservative Advancement (Mirtich 1996) on [0, maxAlpha] for a single moving segment pair.
 * Provably never skips a collision (including coplanar 2D crossings).
 * Returns the earliest safe alpha <= maxAlpha.
 */
function conservativeAdvancementPair(
  a0x, a0y, a0z, da0x, da0y, da0z,
  a1x, a1y, a1z, da1x, da1y, da1z,
  b0x, b0y, b0z, db0x, db0y, db0z,
  b1x, b1y, b1z, db1x, db1y, db1z,
  vMax,
  maxAlpha,
  distTol,
  scratch
) {
  let alpha = 0.0;
  const MAX_ITERS = 48;
  for (let it = 0; it < MAX_ITERS; it++) {
    segmentSegmentClosestPoints(
      a0x + alpha * da0x, a0y + alpha * da0y, a0z + alpha * da0z,
      a1x + alpha * da1x, a1y + alpha * da1y, a1z + alpha * da1z,
      b0x + alpha * db0x, b0y + alpha * db0y, b0z + alpha * db0z,
      b1x + alpha * db1x, b1y + alpha * db1y, b1z + alpha * db1z,
      scratch
    );
    const d = Math.sqrt(scratch.distSq);
    if (d <= distTol) {
      return alpha;
    }
    const step = d / vMax;
    if (alpha + step >= maxAlpha) {
      return maxAlpha;
    }
    alpha += step;
  }
  // Conservative: if still converging near a grazing/contact point, stop at current safe alpha
  return alpha;
}

/**
 * Exact edge-edge time-of-impact for a single moving pair on [0, maxAlpha].
 * Returns earliest impact time t* in [0, maxAlpha], or maxAlpha if collision-free.
 */
export function edgeEdgeTOI(
  a0x, a0y, a0z, da0x, da0y, da0z,
  a1x, a1y, a1z, da1x, da1y, da1z,
  b0x, b0y, b0z, db0x, db0y, db0z,
  b1x, b1y, b1z, db1x, db1y, db1z,
  maxAlpha = 1.0,
  scratch = { s: 0, t: 0, dx: 0, dy: 0, dz: 0, distSq: 0 }
) {
  // Upper bound on relative approach speed of any point on e_i and any point on e_j
  const va0 = Math.sqrt(da0x * da0x + da0y * da0y + da0z * da0z);
  const va1 = Math.sqrt(da1x * da1x + da1y * da1y + da1z * da1z);
  const vb0 = Math.sqrt(db0x * db0x + db0y * db0y + db0z * db0z);
  const vb1 = Math.sqrt(db1x * db1x + db1y * db1y + db1z * db1z);
  const vMax = (va0 > va1 ? va0 : va1) + (vb0 > vb1 ? vb0 : vb1);

  if (vMax < 1e-15) return maxAlpha;

  // Level 1 conservative check at alpha = 0
  segmentSegmentClosestPoints(
    a0x, a0y, a0z, a1x, a1y, a1z,
    b0x, b0y, b0z, b1x, b1y, b1z,
    scratch
  );
  const d0 = Math.sqrt(scratch.distSq);
  if (d0 > vMax * maxAlpha) {
    return maxAlpha;
  }

  const distTol = 1e-7;
  if (d0 <= distTol) {
    return 0.0;
  }

  // Form cubic coplanarity polynomial:
  // det(u0 + t*du, w0 + t*dw, v0 + t*dv) = c3*t^3 + c2*t^2 + c1*t + c0
  const u0x = a1x - a0x, u0y = a1y - a0y, u0z = a1z - a0z;
  const dux = da1x - da0x, duy = da1y - da0y, duz = da1z - da0z;

  const w0x = b0x - a0x, w0y = b0y - a0y, w0z = b0z - a0z;
  const dwx = db0x - da0x, dwy = db0y - da0y, dwz = db0z - da0z;

  const v0x = b1x - b0x, v0y = b1y - b0y, v0z = b1z - b0z;
  const dvx = db1x - db0x, dvy = db1y - db0y, dvz = db1z - db0z;

  const c0 = triple(u0x, u0y, u0z, w0x, w0y, w0z, v0x, v0y, v0z);
  const c1 =
    triple(dux, duy, duz, w0x, w0y, w0z, v0x, v0y, v0z) +
    triple(u0x, u0y, u0z, dwx, dwy, dwz, v0x, v0y, v0z) +
    triple(u0x, u0y, u0z, w0x, w0y, w0z, dvx, dvy, dvz);
  const c2 =
    triple(dux, duy, duz, dwx, dwy, dwz, v0x, v0y, v0z) +
    triple(dux, duy, duz, w0x, w0y, w0z, dvx, dvy, dvz) +
    triple(u0x, u0y, u0z, dwx, dwy, dwz, dvx, dvy, dvz);
  const c3 = triple(dux, duy, duz, dwx, dwy, dwz, dvx, dvy, dvz);

  const coeffScale = Math.max(Math.abs(c0), Math.abs(c1), Math.abs(c2), Math.abs(c3));

  // Coplanar-throughout case (e.g. planar unknot in z=0): use exact Conservative Advancement
  if (coeffScale < 1e-12) {
    return conservativeAdvancementPair(
      a0x, a0y, a0z, da0x, da0y, da0z,
      a1x, a1y, a1z, da1x, da1y, da1z,
      b0x, b0y, b0z, db0x, db0y, db0z,
      b1x, b1y, b1z, db1x, db1y, db1z,
      vMax, maxAlpha, distTol, scratch
    );
  }

  // Non-coplanar case: solve cubic for coplanarity times in [0, 1]
  const roots = solveCubicInUnitInterval(c3, c2, c1, c0);
  const contactTol = 1e-5;

  for (let k = 0; k < roots.length; k++) {
    const r = roots[k];
    if (r > maxAlpha) break;

    segmentSegmentClosestPoints(
      a0x + r * da0x, a0y + r * da0y, a0z + r * da0z,
      a1x + r * da1x, a1y + r * da1y, a1z + r * da1z,
      b0x + r * db0x, b0y + r * db0y, b0z + r * db0z,
      b1x + r * db1x, b1y + r * db1y, b1z + r * db1z,
      scratch
    );

    if (scratch.distSq <= contactTol * contactTol) {
      return r;
    }
  }

  // Safety check at endpoint maxAlpha (catches grazing contact within distTol)
  segmentSegmentClosestPoints(
    a0x + maxAlpha * da0x, a0y + maxAlpha * da0y, a0z + maxAlpha * da0z,
    a1x + maxAlpha * da1x, a1y + maxAlpha * da1y, a1z + maxAlpha * da1z,
    b0x + maxAlpha * db0x, b0y + maxAlpha * db0y, b0z + maxAlpha * db0z,
    b1x + maxAlpha * db1x, b1y + maxAlpha * db1y, b1z + maxAlpha * db1z,
    scratch
  );
  if (scratch.distSq <= distTol * distTol) {
    return conservativeAdvancementPair(
      a0x, a0y, a0z, da0x, da0y, da0z,
      a1x, a1y, a1z, da1x, da1y, da1z,
      b0x, b0y, b0z, db0x, db0y, db0z,
      b1x, b1y, b1z, db1x, db1y, db1z,
      vMax, maxAlpha, distTol, scratch
    );
  }

  return maxAlpha;
}

/**
 * Compute the maximum crossing-free step fraction alphaMax in (0, 1]
 * for a closed polygonal knot moving from `coords` to `coords + disp`.
 *
 * @param {Float64Array|Float32Array|number[]} coords - Current flat [3*N] vertex coordinates.
 * @param {Float64Array|Float32Array|number[]} disp   - Proposed flat [3*N] vertex displacements.
 * @param {number} [safetyFactor=0.9]                 - Margin factor eta in (0, 1) applied on collision.
 * @returns {{ alphaMax: number, collided: boolean, checkedPairs: number }}
 */
export function computeMaxSafeStep(coords, disp, safetyFactor = 0.9) {
  const n = coords.length / 3;
  if (n < 4) return { alphaMax: 1.0, collided: false, checkedPairs: 0 };

  // Quick check: if displacement is zero, step is trivially safe
  let maxDispSq = 0.0;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const d2 = disp[i3] * disp[i3] + disp[i3 + 1] * disp[i3 + 1] + disp[i3 + 2] * disp[i3 + 2];
    if (d2 > maxDispSq) maxDispSq = d2;
  }
  if (maxDispSq < 1e-24) {
    return { alphaMax: 1.0, collided: false, checkedPairs: 0 };
  }

  // Broad-phase swept-AABB spatial hash
  const pairs = findBroadPhasePairs(coords, n, 1e-6, disp);
  const scratch = { s: 0, t: 0, dx: 0, dy: 0, dz: 0, distSq: 0 };

  let minTOI = 1.0;
  let collided = false;

  for (let p = 0; p < pairs.length; p += 2) {
    const i = pairs[p];
    const j = pairs[p + 1];

    const i0 = i * 3;
    const i1 = ((i + 1) % n) * 3;
    const j0 = j * 3;
    const j1 = ((j + 1) % n) * 3;

    const toi = edgeEdgeTOI(
      coords[i0], coords[i0 + 1], coords[i0 + 2], disp[i0], disp[i0 + 1], disp[i0 + 2],
      coords[i1], coords[i1 + 1], coords[i1 + 2], disp[i1], disp[i1 + 1], disp[i1 + 2],
      coords[j0], coords[j0 + 1], coords[j0 + 2], disp[j0], disp[j0 + 1], disp[j0 + 2],
      coords[j1], coords[j1 + 1], coords[j1 + 2], disp[j1], disp[j1 + 1], disp[j1 + 2],
      minTOI,
      scratch
    );

    if (toi < minTOI) {
      minTOI = toi;
      collided = true;
      if (minTOI <= 1e-12) {
        return { alphaMax: 0.0, collided: true, checkedPairs: (p >> 1) + 1 };
      }
    }
  }

  return {
    alphaMax: collided ? minTOI * safetyFactor : 1.0,
    collided,
    checkedPairs: pairs.length >> 1,
  };
}
