/**
 * Pure Polygonal Knot Core — Exact Segment-Segment Geometry, Differentiable Energies,
 * Spatial Hashing, and Discrete Differential-Geometric Invariants.
 *
 * Zero external dependencies (pure Float64 ES module), runnable in both browser and Node.js.
 * Operates on flat coordinate arrays [x0, y0, z0, x1, y1, z1, ...] of length 3 * N
 * representing a closed polygonal chain of N straight segments e_i = [p_i, p_{(i+1) mod N}].
 */

/**
 * Exact closed-form closest-point distance between two 3D line segments
 * e_i = [a0, a1] and e_j = [b0, b1].
 *
 * Solves min_{s,t in [0,1]} ||(a0 + s*(a1 - a0)) - (b0 + t*(b1 - b0))||^2
 * (Ericson, Real-Time Collision Detection, §5.1.9).
 *
 * Writes result into the reusable `out` object to avoid allocations in hot loops:
 *   out.distSq, out.s, out.t, out.dx, out.dy, out.dz  (delta = p_i(s) - p_j(t))
 */
export function segmentSegmentClosestPoints(
  ax0, ay0, az0,
  ax1, ay1, az1,
  bx0, by0, bz0,
  bx1, by1, bz1,
  out
) {
  const ux = ax1 - ax0;
  const uy = ay1 - ay0;
  const uz = az1 - az0;

  const vx = bx1 - bx0;
  const vy = by1 - by0;
  const vz = bz1 - bz0;

  const wx = ax0 - bx0;
  const wy = ay0 - by0;
  const wz = az0 - bz0;

  const a = ux * ux + uy * uy + uz * uz; // ||u||^2 >= 0
  const e = vx * vx + vy * vy + vz * vz; // ||v||^2 >= 0
  const f = vx * wx + vy * wy + vz * wz;

  const EPS = 1e-18;
  let s = 0.0;
  let t = 0.0;

  if (a <= EPS && e <= EPS) {
    // Both segments degenerate into points
    s = 0.0;
    t = 0.0;
  } else if (a <= EPS) {
    // First segment degenerates into a point
    s = 0.0;
    t = Math.max(0.0, Math.min(1.0, f / e));
  } else {
    const c = ux * wx + uy * wy + uz * wz;
    if (e <= EPS) {
      // Second segment degenerates into a point
      t = 0.0;
      s = Math.max(0.0, Math.min(1.0, -c / a));
    } else {
      // General non-degenerate case
      const b = ux * vx + uy * vy + uz * vz;
      const denom = a * e - b * b;

      if (denom > EPS * a * e) {
        s = Math.max(0.0, Math.min(1.0, (b * f - c * e) / denom));
      } else {
        // Segments are nearly parallel
        s = 0.0;
      }

      // Compute closest point on L2 to L1(s)
      const tNom = b * s + f;
      if (tNom < 0.0) {
        t = 0.0;
        s = Math.max(0.0, Math.min(1.0, -c / a));
      } else if (tNom > e) {
        t = 1.0;
        s = Math.max(0.0, Math.min(1.0, (b - c) / a));
      } else {
        t = tNom / e;
      }
    }
  }

  const dx = wx + s * ux - t * vx;
  const dy = wy + s * uy - t * vy;
  const dz = wz + s * uz - t * vz;

  out.s = s;
  out.t = t;
  out.dx = dx;
  out.dy = dy;
  out.dz = dz;
  out.distSq = dx * dx + dy * dy + dz * dz;
  return out;
}

/**
 * Helper: returns true if segment indices i and j are adjacent or identical on a cycle of length n.
 */
export function areSegmentsAdjacent(i, j, n) {
  const diff = Math.abs(i - j);
  return diff <= 1 || diff >= n - 1;
}

/**
 * Broad-phase 3D uniform spatial hash collecting candidate non-adjacent segment pairs (i < j)
 * whose AABBs (expanded by `pad` on each side) overlap.
 *
 * Returns a flat Int32Array of interleaved pair indices [i0, j0, i1, j1, ...]
 * and `pairCount` (number of pairs = pairs.length / 2).
 */
export function findBroadPhasePairs(coords, n, pad, disp = null) {
  // Compute segment AABBs and average edge length to choose a good cell size
  const minX = new Float64Array(n);
  const minY = new Float64Array(n);
  const minZ = new Float64Array(n);
  const maxX = new Float64Array(n);
  const maxY = new Float64Array(n);
  const maxZ = new Float64Array(n);

  let avgSpan = 0;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const j3 = ((i + 1) % n) * 3;

    let x0 = coords[i3], y0 = coords[i3 + 1], z0 = coords[i3 + 2];
    let x1 = coords[j3], y1 = coords[j3 + 1], z1 = coords[j3 + 2];

    let xlo = x0 < x1 ? x0 : x1;
    let xhi = x0 > x1 ? x0 : x1;
    let ylo = y0 < y1 ? y0 : y1;
    let yhi = y0 > y1 ? y0 : y1;
    let zlo = z0 < z1 ? z0 : z1;
    let zhi = z0 > z1 ? z0 : z1;

    if (disp) {
      const nx0 = x0 + disp[i3], ny0 = y0 + disp[i3 + 1], nz0 = z0 + disp[i3 + 2];
      const nx1 = x1 + disp[j3], ny1 = y1 + disp[j3 + 1], nz1 = z1 + disp[j3 + 2];
      if (nx0 < xlo) xlo = nx0; if (nx0 > xhi) xhi = nx0;
      if (nx1 < xlo) xlo = nx1; if (nx1 > xhi) xhi = nx1;
      if (ny0 < ylo) ylo = ny0; if (ny0 > yhi) yhi = ny0;
      if (ny1 < ylo) ylo = ny1; if (ny1 > yhi) yhi = ny1;
      if (nz0 < zlo) zlo = nz0; if (nz0 > zhi) zhi = nz0;
      if (nz1 < zlo) zlo = nz1; if (nz1 > zhi) zhi = nz1;
    }

    minX[i] = xlo - pad;
    minY[i] = ylo - pad;
    minZ[i] = zlo - pad;
    maxX[i] = xhi + pad;
    maxY[i] = yhi + pad;
    maxZ[i] = zhi + pad;

    avgSpan += (maxX[i] - minX[i]) + (maxY[i] - minY[i]) + (maxZ[i] - minZ[i]);
  }

  // For small N, direct AABB check is faster than building a JS Map
  if (n <= 96) {
    const out = [];
    for (let i = 0; i < n; i++) {
      const axi0 = minX[i], axi1 = maxX[i];
      const ayi0 = minY[i], ayi1 = maxY[i];
      const azi0 = minZ[i], azi1 = maxZ[i];
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        if (
          axi0 <= maxX[j] && axi1 >= minX[j] &&
          ayi0 <= maxY[j] && ayi1 >= minY[j] &&
          azi0 <= maxZ[j] && azi1 >= minZ[j]
        ) {
          out.push(i, j);
        }
      }
    }
    return out;
  }

  const cellSize = Math.max(avgSpan / (3 * n), 1e-4);
  const invCell = 1.0 / cellSize;

  // Map integer cell key -> array of segment indices
  const grid = new Map();
  const oversized = [];
  const MAX_CELLS_PER_SEG = 64;

  for (let i = 0; i < n; i++) {
    const ix0 = Math.floor(minX[i] * invCell);
    const ix1 = Math.floor(maxX[i] * invCell);
    const iy0 = Math.floor(minY[i] * invCell);
    const iy1 = Math.floor(maxY[i] * invCell);
    const iz0 = Math.floor(minZ[i] * invCell);
    const iz1 = Math.floor(maxZ[i] * invCell);

    const count = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1);
    if (count > MAX_CELLS_PER_SEG) {
      oversized.push(i);
      continue;
    }

    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        for (let iz = iz0; iz <= iz1; iz++) {
          // Hash key using string or safe BigInt-free integer packing
          const key = `${ix},${iy},${iz}`;
          let bucket = grid.get(key);
          if (!bucket) {
            bucket = [];
            grid.set(key, bucket);
          }
          bucket.push(i);
        }
      }
    }
  }

  // Deduplicate candidate pairs via a Set of packed integer keys (i * n + j)
  const seen = new Set();
  const pairs = [];

  for (const bucket of grid.values()) {
    const len = bucket.length;
    if (len < 2) continue;
    for (let a = 0; a < len; a++) {
      const sa = bucket[a];
      for (let b = a + 1; b < len; b++) {
        const sb = bucket[b];
        const i = sa < sb ? sa : sb;
        const j = sa < sb ? sb : sa;
        if (j - i <= 1 || (i === 0 && j === n - 1)) continue;
        if (
          minX[i] > maxX[j] || maxX[i] < minX[j] ||
          minY[i] > maxY[j] || maxY[i] < minY[j] ||
          minZ[i] > maxZ[j] || maxZ[i] < minZ[j]
        ) {
          continue;
        }
        const pairKey = i * n + j;
        if (!seen.has(pairKey)) {
          seen.add(pairKey);
          pairs.push(i, j);
        }
      }
    }
  }

  // Check any oversized segments against all other segments
  for (let o = 0; o < oversized.length; o++) {
    const sa = oversized[o];
    for (let sb = 0; sb < n; sb++) {
      if (sa === sb) continue;
      const i = sa < sb ? sa : sb;
      const j = sa < sb ? sb : sa;
      if (j - i <= 1 || (i === 0 && j === n - 1)) continue;
      if (
        minX[i] > maxX[j] || maxX[i] < minX[j] ||
        minY[i] > maxY[j] || maxY[i] < minY[j] ||
        minZ[i] > maxZ[j] || maxZ[i] < minZ[j]
      ) {
        continue;
      }
      const pairKey = i * n + j;
      if (!seen.has(pairKey)) {
        seen.add(pairKey);
        pairs.push(i, j);
      }
    }
  }

  return pairs;
}

/**
 * Evaluate exact composite polygonal energy and (optionally) its exact analytical gradient.
 *
 * Energy terms:
 *   E_edge    = (k_edge / N) * sum_i (ell_i - d0)^2
 *   E_bend    = (k_bend / N) * sum_i 2 * (1 - t_{i-1} . t_i) / ((ell_{i-1} + ell_i) / 2)
 *   E_barrier = (k_repel / N) * sum_{non-adj i < j} b(d(e_i, e_j) / dHat)
 *               where b(u) = -(u - 1)^2 * ln(u) for 0 < u < 1, and 0 for u >= 1.
 *
 * @param {Float64Array|Float32Array|number[]} coords - Flat [3*N] vertex coordinates.
 * @param {Object} params
 * @param {number} params.targetEdgeLength - d0
 * @param {number} params.edgeStiffness    - k_edge
 * @param {number} params.bendStiffness    - k_bend (default 0.05)
 * @param {number} params.repulsionStrength - k_repel
 * @param {number} params.repulsionCutoff  - dHat (barrier activation distance)
 * @param {boolean} [computeGrad=true]     - Whether to compute the gradient array.
 * @returns {{
 *   totalLoss: number,
 *   edgeLoss: number,
 *   bendLoss: number,
 *   barrierLoss: number,
 *   minSegDist: number,
 *   activeBarrierPairs: number,
 *   grad: Float64Array | null
 * }}
 */
export function computePolygonalEnergy(coords, params, computeGrad = true) {
  const n = coords.length / 3;
  const d0 = params.targetEdgeLength;
  const kEdge = params.edgeStiffness;
  const kBend = params.bendStiffness ?? 0.05;
  const kRepel = params.repulsionStrength;
  const dHat = Math.max(params.repulsionCutoff, 1e-6);

  const grad = computeGrad ? new Float64Array(n * 3) : null;

  // Precompute edge vectors, lengths, and unit tangents
  const ex = new Float64Array(n);
  const ey = new Float64Array(n);
  const ez = new Float64Array(n);
  const len = new Float64Array(n);
  const tx = new Float64Array(n);
  const ty = new Float64Array(n);
  const tz = new Float64Array(n);

  let edgeLossSum = 0.0;
  const invN = 1.0 / n;
  const edgeGradScale = (2.0 * kEdge) * invN;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const j = (i + 1) % n;
    const j3 = j * 3;

    const dx = coords[j3] - coords[i3];
    const dy = coords[j3 + 1] - coords[i3 + 1];
    const dz = coords[j3 + 2] - coords[i3 + 2];
    const l = Math.sqrt(dx * dx + dy * dy + dz * dz);
    const lSafe = l > 1e-12 ? l : 1e-12;
    const invL = 1.0 / lSafe;

    ex[i] = dx;
    ey[i] = dy;
    ez[i] = dz;
    len[i] = lSafe;
    tx[i] = dx * invL;
    ty[i] = dy * invL;
    tz[i] = dz * invL;

    const dev = l - d0;
    edgeLossSum += dev * dev;

    if (computeGrad) {
      const g = edgeGradScale * dev;
      const gx = g * tx[i];
      const gy = g * ty[i];
      const gz = g * tz[i];
      grad[i3] -= gx;
      grad[i3 + 1] -= gy;
      grad[i3 + 2] -= gz;
      grad[j3] += gx;
      grad[j3 + 1] += gy;
      grad[j3 + 2] += gz;
    }
  }
  const edgeLoss = kEdge * invN * edgeLossSum;

  // Discrete Euler-Bernoulli bending energy:
  // E_bend = (kBend / N) * sum_i 2 * (1 - t_{i-1} . t_i) / ((len_{i-1} + len_i) / 2)
  let bendLoss = 0.0;
  if (kBend > 0) {
    let bendSum = 0.0;
    const bendScale = kBend * invN;

    for (let i = 0; i < n; i++) {
      const prev = (i - 1 + n) % n;
      const next = (i + 1) % n;

      const ax = tx[prev], ay = ty[prev], az = tz[prev];
      const bx = tx[i], by = ty[i], bz = tz[i];
      const la = len[prev];
      const lb = len[i];
      const lBar = 0.5 * (la + lb);
      const invLBar = 1.0 / lBar;
      const invLBar2 = invLBar * invLBar;

      const c = Math.max(-1.0, Math.min(1.0, ax * bx + ay * by + az * bz));
      const oneMinusC = 1.0 - c;
      bendSum += 2.0 * oneMinusC * invLBar;

      if (computeGrad) {
        // df/da = -2/(lBar * la) * (b - c*a) - (1 - c)/(lBar^2) * a
        const ca = -2.0 * invLBar / la;
        const cb = -2.0 * invLBar / lb;
        const dl = -oneMinusC * invLBar2;

        const dfaX = bendScale * (ca * (bx - c * ax) + dl * ax);
        const dfaY = bendScale * (ca * (by - c * ay) + dl * ay);
        const dfaZ = bendScale * (ca * (bz - c * az) + dl * az);

        const dfbX = bendScale * (cb * (ax - c * bx) + dl * bx);
        const dfbY = bendScale * (cb * (ay - c * by) + dl * by);
        const dfbZ = bendScale * (cb * (az - c * bz) + dl * bz);

        const pPrev3 = prev * 3;
        const pCur3 = i * 3;
        const pNext3 = next * 3;

        // a = p_i - p_{i-1}, b = p_{i+1} - p_i
        grad[pPrev3] -= dfaX;
        grad[pPrev3 + 1] -= dfaY;
        grad[pPrev3 + 2] -= dfaZ;

        grad[pCur3] += dfaX - dfbX;
        grad[pCur3 + 1] += dfaY - dfbY;
        grad[pCur3 + 2] += dfaZ - dfbZ;

        grad[pNext3] += dfbX;
        grad[pNext3 + 1] += dfbY;
        grad[pNext3 + 2] += dfbZ;
      }
    }
    bendLoss = bendScale * bendSum;
  }

  // Exact segment-segment C^2 IPC log-barrier repulsion (compact support d < dHat)
  let barrierLoss = 0.0;
  let minSegDist = Infinity;
  let activeBarrierPairs = 0;

  if (kRepel > 0) {
    const pairs = findBroadPhasePairs(coords, n, dHat * 0.5);
    const closest = { s: 0, t: 0, dx: 0, dy: 0, dz: 0, distSq: 0 };
    const dHatSq = dHat * dHat;
    const invDHat = 1.0 / dHat;
    const barrierScale = kRepel * invN;

    for (let p = 0; p < pairs.length; p += 2) {
      const i = pairs[p];
      const j = pairs[p + 1];

      const i0 = i * 3;
      const i1 = ((i + 1) % n) * 3;
      const j0 = j * 3;
      const j1 = ((j + 1) % n) * 3;

      segmentSegmentClosestPoints(
        coords[i0], coords[i0 + 1], coords[i0 + 2],
        coords[i1], coords[i1 + 1], coords[i1 + 2],
        coords[j0], coords[j0 + 1], coords[j0 + 2],
        coords[j1], coords[j1 + 1], coords[j1 + 2],
        closest
      );

      const distSq = closest.distSq;
      if (distSq >= dHatSq) continue;

      const dist = Math.sqrt(Math.max(distSq, 1e-24));
      if (dist < minSegDist) minSegDist = dist;
      activeBarrierPairs++;

      // Dimensionless C^2 IPC barrier: b(u) = -(u - 1)^2 * ln(u), u = d / dHat in (0, 1)
      const u = Math.max(dist * invDHat, 1e-12);
      const um1 = u - 1.0;
      const lnU = Math.log(u);
      const bVal = -(um1 * um1) * lnU;
      barrierLoss += barrierScale * bVal;

      if (computeGrad) {
        // db/dd = (1 / dHat) * (-2*(u - 1)*ln(u) - (u - 1)^2 / u)  (< 0)
        const dbdd = invDHat * (-2.0 * um1 * lnU - (um1 * um1) / u);
        // grad_p = barrierScale * (db/dd) * (delta / dist) * weight
        const factor = barrierScale * (dbdd / Math.max(dist, 1e-12));
        const fx = factor * closest.dx;
        const fy = factor * closest.dy;
        const fz = factor * closest.dz;

        const wA0 = 1.0 - closest.s;
        const wA1 = closest.s;
        const wB0 = 1.0 - closest.t;
        const wB1 = closest.t;

        grad[i0] += fx * wA0;
        grad[i0 + 1] += fy * wA0;
        grad[i0 + 2] += fz * wA0;

        grad[i1] += fx * wA1;
        grad[i1 + 1] += fy * wA1;
        grad[i1 + 2] += fz * wA1;

        grad[j0] -= fx * wB0;
        grad[j0 + 1] -= fy * wB0;
        grad[j0 + 2] -= fz * wB0;

        grad[j1] -= fx * wB1;
        grad[j1 + 1] -= fy * wB1;
        grad[j1 + 2] -= fz * wB1;
      }
    }
  }

  return {
    totalLoss: edgeLoss + bendLoss + barrierLoss,
    edgeLoss,
    bendLoss,
    barrierLoss,
    minSegDist: Number.isFinite(minSegDist) ? minSegDist : dHat,
    activeBarrierPairs,
    grad,
  };
}

/**
 * Exact closed-form discrete Gauss writhe W(K) of a closed polygonal curve
 * using Klenin & Langowski (2000), Method 1a (signed solid angle of spherical quad).
 *
 * Returns a real number (0 for planar curves, ~ +/-3.4 for relaxed trefoil, ~ 0 for figure-8).
 */
export function computeDiscreteWrithe(coords) {
  const n = coords.length / 3;
  if (n < 4) return 0.0;

  let totalOmega = 0.0;

  for (let i = 0; i < n; i++) {
    const i0 = i * 3;
    const i1 = ((i + 1) % n) * 3;
    const r1x = coords[i0], r1y = coords[i0 + 1], r1z = coords[i0 + 2];
    const r2x = coords[i1], r2y = coords[i1 + 1], r2z = coords[i1 + 2];
    const r12x = r2x - r1x, r12y = r2y - r1y, r12z = r2z - r1z;

    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;

      const j0 = j * 3;
      const j1 = ((j + 1) % n) * 3;
      const r3x = coords[j0], r3y = coords[j0 + 1], r3z = coords[j0 + 2];
      const r4x = coords[j1], r4y = coords[j1 + 1], r4z = coords[j1 + 2];

      const r34x = r4x - r3x, r34y = r4y - r3y, r34z = r4z - r3z;
      const r13x = r3x - r1x, r13y = r3y - r1y, r13z = r3z - r1z;
      const r14x = r4x - r1x, r14y = r4y - r1y, r14z = r4z - r1z;
      const r24x = r4x - r2x, r24y = r4y - r2y, r24z = r4z - r2z;
      const r23x = r3x - r2x, r23y = r3y - r2y, r23z = r3z - r2z;

      // Sign = sign((r34 x r12) . r13)
      const cx = r34y * r12z - r34z * r12y;
      const cy = r34z * r12x - r34x * r12z;
      const cz = r34x * r12y - r34y * r12x;
      const det = cx * r13x + cy * r13y + cz * r13z;
      if (Math.abs(det) < 1e-15) continue;

      // Four face normals of the tetrahedron (r1, r2, r3, r4)
      let n1x = r13y * r14z - r13z * r14y;
      let n1y = r13z * r14x - r13x * r14z;
      let n1z = r13x * r14y - r13y * r14x;
      const l1 = Math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z);
      if (l1 < 1e-15) continue;
      n1x /= l1; n1y /= l1; n1z /= l1;

      let n2x = r14y * r24z - r14z * r24y;
      let n2y = r14z * r24x - r14x * r24z;
      let n2z = r14x * r24y - r14y * r24x;
      const l2 = Math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z);
      if (l2 < 1e-15) continue;
      n2x /= l2; n2y /= l2; n2z /= l2;

      let n3x = r24y * r23z - r24z * r23y;
      let n3y = r24z * r23x - r24x * r23z;
      let n3z = r24x * r23y - r24y * r23x;
      const l3 = Math.sqrt(n3x * n3x + n3y * n3y + n3z * n3z);
      if (l3 < 1e-15) continue;
      n3x /= l3; n3y /= l3; n3z /= l3;

      let n4x = r23y * r13z - r23z * r13y;
      let n4y = r23z * r13x - r23x * r13z;
      let n4z = r23x * r13y - r23y * r13x;
      const l4 = Math.sqrt(n4x * n4x + n4y * n4y + n4z * n4z);
      if (l4 < 1e-15) continue;
      n4x /= l4; n4y /= l4; n4z /= l4;

      const d12 = Math.max(-1.0, Math.min(1.0, n1x * n2x + n1y * n2y + n1z * n2z));
      const d23 = Math.max(-1.0, Math.min(1.0, n2x * n3x + n2y * n3y + n2z * n3z));
      const d34 = Math.max(-1.0, Math.min(1.0, n3x * n4x + n3y * n4y + n3z * n4z));
      const d41 = Math.max(-1.0, Math.min(1.0, n4x * n1x + n4y * n1y + n4z * n1z));

      const omegaStar = Math.asin(d12) + Math.asin(d23) + Math.asin(d34) + Math.asin(d41);
      totalOmega += det > 0 ? omegaStar : -omegaStar;
    }
  }

  return totalOmega / (2.0 * Math.PI);
}
