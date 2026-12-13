import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  segmentSegmentClosestPoints,
  findBroadPhasePairs,
  computePolygonalEnergy,
  computeDiscreteWrithe,
} from '../js/polygonal-core.js';
import {
  solveCubicInUnitInterval,
  edgeEdgeTOI,
  computeMaxSafeStep,
} from '../js/polygonal-ccd.js';

function makeTrefoil(n) {
  const coords = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = (i / n) * 2 * Math.PI;
    coords[i * 3] = 0.25 * (Math.sin(t) + 2 * Math.sin(2 * t));
    coords[i * 3 + 1] = 0.25 * (Math.cos(t) - 2 * Math.cos(2 * t));
    coords[i * 3 + 2] = 0.25 * -Math.sin(3 * t);
  }
  return coords;
}

function makeUnknot(n) {
  const coords = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = (i / n) * 2 * Math.PI;
    coords[i * 3] = 0.6 * Math.cos(t);
    coords[i * 3 + 1] = 0.6 * Math.sin(t);
    coords[i * 3 + 2] = 0;
  }
  return coords;
}

function makeFigure8(n) {
  const coords = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = (i / n) * 2 * Math.PI;
    coords[i * 3] = 0.2 * (2 + Math.cos(2 * t)) * Math.cos(3 * t);
    coords[i * 3 + 1] = 0.2 * (2 + Math.cos(2 * t)) * Math.sin(3 * t);
    coords[i * 3 + 2] = 0.2 * Math.sin(4 * t);
  }
  return coords;
}

describe('Polygonal Core — Segment Distance', () => {
  it('computes exact distance for perpendicular skew segments', () => {
    const out = {};
    // Segment A: (-1, 0, 0) -> (1, 0, 0); Segment B: (0, -1, 0.5) -> (0, 1, 0.5)
    segmentSegmentClosestPoints(-1, 0, 0, 1, 0, 0, 0, -1, 0.5, 0, 1, 0.5, out);
    assert.ok(Math.abs(Math.sqrt(out.distSq) - 0.5) < 1e-12);
    assert.ok(Math.abs(out.s - 0.5) < 1e-12);
    assert.ok(Math.abs(out.t - 0.5) < 1e-12);
  });

  it('computes exact distance for parallel offset segments', () => {
    const out = {};
    segmentSegmentClosestPoints(0, 0, 0, 2, 0, 0, 1, 3, 0, 3, 3, 0, out);
    assert.ok(Math.abs(Math.sqrt(out.distSq) - 3.0) < 1e-12);
  });

  it('computes zero distance for intersecting segments', () => {
    const out = {};
    segmentSegmentClosestPoints(-1, -1, 0, 1, 1, 0, -1, 1, 0, 1, -1, 0, out);
    assert.ok(out.distSq < 1e-18);
  });
});

describe('Polygonal Core — Analytical Gradients vs Finite Differences', () => {
  const verifyGradients = (name, coords, params) => {
    const res = computePolygonalEnergy(coords, params, true);
    const eps = 1e-6;
    let maxRelErr = 0;
    let maxAbsErr = 0;

    const perturbed = new Float64Array(coords);
    for (let k = 0; k < coords.length; k++) {
      const orig = coords[k];
      perturbed[k] = orig + eps;
      const ePlus = computePolygonalEnergy(perturbed, params, false).totalLoss;
      perturbed[k] = orig - eps;
      const eMinus = computePolygonalEnergy(perturbed, params, false).totalLoss;
      perturbed[k] = orig;

      const fd = (ePlus - eMinus) / (2 * eps);
      const ana = res.grad[k];
      const absErr = Math.abs(ana - fd);
      const relErr = absErr / Math.max(1e-6, Math.abs(fd), Math.abs(ana));
      if (absErr > maxAbsErr) maxAbsErr = absErr;
      if (relErr > maxRelErr) maxRelErr = relErr;
    }

    assert.ok(
      maxRelErr < 1e-4 || maxAbsErr < 1e-6,
      `${name}: gradient mismatch maxRelErr=${maxRelErr}, maxAbsErr=${maxAbsErr}`
    );
  };

  it('matches finite differences for E_edge alone', () => {
    verifyGradients('E_edge', makeTrefoil(32), {
      targetEdgeLength: 0.15,
      edgeStiffness: 10.0,
      bendStiffness: 0.0,
      repulsionStrength: 0.0,
      repulsionCutoff: 0.5,
    });
  });

  it('matches finite differences for E_bend alone', () => {
    verifyGradients('E_bend', makeTrefoil(32), {
      targetEdgeLength: 0.15,
      edgeStiffness: 0.0,
      bendStiffness: 0.5,
      repulsionStrength: 0.0,
      repulsionCutoff: 0.5,
    });
  });

  it('matches finite differences for C^2 IPC E_barrier alone', () => {
    verifyGradients('E_barrier', makeTrefoil(32), {
      targetEdgeLength: 0.15,
      edgeStiffness: 0.0,
      bendStiffness: 0.0,
      repulsionStrength: 1.0,
      repulsionCutoff: 0.6,
    });
  });

  it('matches finite differences for full composite energy', () => {
    verifyGradients('Composite', makeTrefoil(48), {
      targetEdgeLength: 0.12,
      edgeStiffness: 10.0,
      bendStiffness: 0.2,
      repulsionStrength: 0.8,
      repulsionCutoff: 0.5,
    });
  });
});

describe('Polygonal Core — Spatial Hash Completeness', () => {
  it('finds 100% of active pairs within dHat at N=256', () => {
    const n = 256;
    const coords = makeTrefoil(n);
    const dHat = 0.25;
    const dHatSq = dHat * dHat;

    // Spatial hash pairs
    const bpPairs = findBroadPhasePairs(coords, n, dHat * 0.5);
    const bpSet = new Set();
    for (let p = 0; p < bpPairs.length; p += 2) {
      bpSet.add(bpPairs[p] * n + bpPairs[p + 1]);
    }

    // Exhaustive brute-force check
    const scratch = {};
    let activeCount = 0;
    for (let i = 0; i < n; i++) {
      const i0 = i * 3;
      const i1 = ((i + 1) % n) * 3;
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        const j0 = j * 3;
        const j1 = ((j + 1) % n) * 3;
        segmentSegmentClosestPoints(
          coords[i0], coords[i0 + 1], coords[i0 + 2],
          coords[i1], coords[i1 + 1], coords[i1 + 2],
          coords[j0], coords[j0 + 1], coords[j0 + 2],
          coords[j1], coords[j1 + 1], coords[j1 + 2],
          scratch
        );
        if (scratch.distSq < dHatSq) {
          activeCount++;
          assert.ok(
            bpSet.has(i * n + j),
            `Spatial hash missed active pair (${i}, ${j}) at dist=${Math.sqrt(scratch.distSq)}`
          );
        }
      }
    }
    assert.ok(activeCount > 0, 'Expected active pairs within dHat');
  });
});

describe('Polygonal CCD — Exact Crossing Prevention', () => {
  it('solves cubic roots in [0, 1] accurately', () => {
    // (t - 0.2)(t - 0.5)(t - 0.8) = t^3 - 1.5t^2 + 0.66t - 0.08
    const roots = solveCubicInUnitInterval(1, -1.5, 0.66, -0.08);
    assert.equal(roots.length, 3);
    assert.ok(Math.abs(roots[0] - 0.2) < 1e-9);
    assert.ok(Math.abs(roots[1] - 0.5) < 1e-9);
    assert.ok(Math.abs(roots[2] - 0.8) < 1e-9);
  });

  it('detects exact 3D head-on segment crossing at t = 0.5', () => {
    // Seg A on z = 0 moving +z by 1.0; Seg B fixed on z = 0.5
    const toi = edgeEdgeTOI(
      -1, 0, 0, 0, 0, 1,
      1, 0, 0, 0, 0, 1,
      0, -1, 0.5, 0, 0, 0,
      0, 1, 0.5, 0, 0, 0
    );
    assert.ok(Math.abs(toi - 0.5) < 1e-5, `Expected TOI ~0.5, got ${toi}`);
  });

  it('allows non-colliding skew segments with TOI = 1.0', () => {
    const toi = edgeEdgeTOI(
      -1, 0, 0, 0, 0, 0.2,
      1, 0, 0, 0, 0, 0.2,
      0, -1, 0.5, 0, 0, 0,
      0, 1, 0.5, 0, 0, 0
    );
    assert.equal(toi, 1.0);
  });

  it('detects coplanar 2D segment crossing (planar unknot case)', () => {
    // Both segments in z = 0: Seg A at y = 0 moving +y by 1.0; Seg B fixed at y = 0.5
    const toi = edgeEdgeTOI(
      -1, 0, 0, 0, 1, 0,
      1, 0, 0, 0, 1, 0,
      -1, 0.5, 0, 0, 0, 0,
      1, 0.5, 0, 0, 0, 0
    );
    assert.ok(toi <= 0.5 + 1e-5 && toi >= 0.49, `Expected coplanar TOI ~0.5, got ${toi}`);
  });

  it('clamps aggressive trefoil inversion step to prevent strand pass-through', () => {
    const n = 64;
    const coords = makeTrefoil(n);
    // Aggressive displacement that tries to invert z -> -z (forcing all 3 crossings to pass through!)
    const disp = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      disp[i * 3 + 2] = -2.0 * coords[i * 3 + 2];
    }

    const { alphaMax, collided } = computeMaxSafeStep(coords, disp, 0.9);
    assert.equal(collided, true, 'Expected CCD to detect trefoil crossing inversion');
    assert.ok(alphaMax > 0 && alphaMax < 0.5, `Expected alphaMax in (0, 0.5), got ${alphaMax}`);

    // Verify clamped configuration keeps same writhe sign (no crossing occurred)
    const w0 = computeDiscreteWrithe(coords);
    const clamped = new Float64Array(n * 3);
    for (let k = 0; k < coords.length; k++) {
      clamped[k] = coords[k] + alphaMax * disp[k];
    }
    const w1 = computeDiscreteWrithe(clamped);
    assert.ok(Math.sign(w0) === Math.sign(w1), `Writhe sign flipped: ${w0} -> ${w1}`);
  });
});

describe('Polygonal Core — Discrete Gauss Writhe & High-N Performance', () => {
  it('computes exact writhe for unknot, trefoil, mirror trefoil, and figure-8', () => {
    const wUnknot = computeDiscreteWrithe(makeUnknot(64));
    assert.ok(Math.abs(wUnknot) < 1e-12, `Unknot writhe should be 0, got ${wUnknot}`);

    const trefoil = makeTrefoil(64);
    const wTrefoil = computeDiscreteWrithe(trefoil);
    assert.ok(Math.abs(wTrefoil) > 2.5, `Trefoil |writhe| should be > 2.5, got ${wTrefoil}`);

    // Mirror image negates writhe
    const mirror = new Float64Array(trefoil);
    for (let i = 0; i < 64; i++) mirror[i * 3 + 2] *= -1;
    const wMirror = computeDiscreteWrithe(mirror);
    assert.ok(Math.abs(wTrefoil + wMirror) < 1e-10, `Mirror writhe mismatch: ${wTrefoil} vs ${wMirror}`);

    const fig8 = makeFigure8(64);
    const wFig8 = computeDiscreteWrithe(fig8);
    assert.ok(Math.abs(wFig8) < 0.2, `Figure-8 parametric |writhe| should be small (<0.2), got ${wFig8}`);
    const mirrorFig8 = new Float64Array(fig8);
    for (let i = 0; i < 64; i++) mirrorFig8[i * 3 + 2] *= -1;
    const wMirrorFig8 = computeDiscreteWrithe(mirrorFig8);
    assert.ok(Math.abs(wFig8 + wMirrorFig8) < 1e-10, 'Mirror figure-8 should negate writhe');
  });

  it('scales cleanly to N=1024 segments in real-time (< 50 ms per step)', () => {
    const n = 1024;
    const coords = makeTrefoil(n);
    const params = {
      targetEdgeLength: 0.015,
      edgeStiffness: 10.0,
      bendStiffness: 0.05,
      repulsionStrength: 0.5,
      repulsionCutoff: 0.08,
    };

    const t0 = performance.now();
    const res = computePolygonalEnergy(coords, params, true);
    const disp = new Float64Array(n * 3);
    for (let k = 0; k < disp.length; k++) disp[k] = -0.001 * res.grad[k];
    const ccd = computeMaxSafeStep(coords, disp, 0.9);
    const elapsedMs = performance.now() - t0;

    assert.ok(Number.isFinite(res.totalLoss));
    assert.ok(ccd.alphaMax > 0 && ccd.alphaMax <= 1.0);
    assert.ok(elapsedMs < 50, `Expected N=1024 step < 50ms, took ${elapsedMs.toFixed(2)}ms`);
  });
});
