import test from 'node:test';
import assert from 'node:assert/strict';
import {
  sampleCoasterTrack,
  detectTunnelIntervals,
  detectHeadchoppers,
  computeCoasterRating,
} from '../js/coaster-geometry.js';
import {
  ALIGNMENT_METHODS,
  generateFibonacciSphere,
  scoreAlignment,
  findOptimalAlignment,
  evaluateAlignmentLandscape,
  normalToCompassUV,
  compassUVToNormal,
  slerpNormal,
} from '../js/lightcone-align.js';

function makeTrefoil(n = 64) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * Math.PI * 2;
    pts.push([
      (Math.sin(t) + 2 * Math.sin(2 * t)) * 0.25,
      (Math.cos(t) - 2 * Math.cos(2 * t)) * 0.25,
      -Math.sin(3 * t) * 0.25,
    ]);
  }
  return pts;
}

function makePlanarUnknot(n = 64) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * Math.PI * 2;
    pts.push([0.6 * Math.cos(t), 0.6 * Math.sin(t), 0]);
  }
  return pts;
}

test('Lightcone Alignment — Fibonacci sphere & compass UV round-trip', () => {
  const dirs = generateFibonacciSphere(64);
  assert.equal(dirs.length, 64);
  for (const d of dirs) {
    const len = Math.hypot(d[0], d[1], d[2]);
    assert.ok(Math.abs(len - 1) < 1e-9);
  }

  const orig = [0.3, 0.7, -0.64807407];
  const uv = normalToCompassUV(orig);
  const back = compassUVToNormal(uv.u, uv.v);
  assert.ok(Math.abs(back[0] - orig[0]) < 1e-5);
  assert.ok(Math.abs(back[1] - orig[1]) < 1e-5);
  assert.ok(Math.abs(back[2] - orig[2]) < 1e-5);

  const mid = slerpNormal([0, 1, 0], [1, 0, 0], 0.5);
  assert.ok(Math.abs(mid[0] - Math.SQRT1_2) < 1e-5);
  assert.ok(Math.abs(mid[1] - Math.SQRT1_2) < 1e-5);
});

test('Lightcone Alignment — Planar unknot max-spacelike aligns normal to Z axis', () => {
  const unknot = makePlanarUnknot(48);
  const res = findOptimalAlignment(unknot, 'spacelike', { c: 1.0, coarseCount: 64 });
  assert.ok(
    Math.abs(res.normal[2]) > 0.95,
    `Expected normal near +/-Z for planar XY unknot, got ${res.normal}`
  );
  assert.ok(res.score > 0.98, `Expected spacelike score ~1.0, got ${res.score}`);
});

test('Lightcone Alignment — All 7 methods return finite unit normals & landscape', () => {
  const trefoil = makeTrefoil(48);
  for (const m of ALIGNMENT_METHODS) {
    const res = findOptimalAlignment(trefoil, m.id, { c: 1.0, coarseCount: 48 });
    const len = Math.hypot(res.normal[0], res.normal[1], res.normal[2]);
    assert.ok(Math.abs(len - 1) < 1e-6, `${m.id} normal not unit length`);
    assert.ok(Number.isFinite(res.score), `${m.id} score not finite`);
  }

  const land = evaluateAlignmentLandscape(trefoil, 'lightlike', { c: 1.0, cols: 12, rows: 6 });
  assert.equal(land.values.length, 72);
  assert.ok(land.maxVal >= land.minVal);
});

test('Coaster Physics — G-forces, heartline banking, headchoppers & ride rating', () => {
  const trefoil = makeTrefoil(64);
  const track = sampleCoasterTrack(
    trefoil,
    { normal: [0, 0, 1], origin: [0, 0, 0], scale: 24 },
    { numSamples: 192, bankingMode: 'heartline', c: 1.0 }
  );

  assert.equal(track.samples.length, 192);
  for (const s of track.samples) {
    assert.ok(Number.isFinite(s.gVert) && Number.isFinite(s.gLat));
    assert.ok(['timelike', 'null', 'spacelike'].includes(s.causalZone));
  }

  const tunnelInfo = detectTunnelIntervals(track.samples, 0.0);
  const choppers = detectHeadchoppers(track.samples);
  const rating = computeCoasterRating(track, tunnelInfo, choppers);

  assert.ok(rating.excitement >= 1 && rating.excitement <= 10);
  assert.ok(rating.intensity >= 1 && rating.intensity <= 10);
  assert.ok(rating.comfort >= 1 && rating.comfort <= 10);
  assert.ok(rating.peakSpeedKmh > 25);
  assert.equal(rating.tunnels, 3);
  assert.ok(scoreAlignment(trefoil, [0, 0, 1], 'lightlike', { c: 1.0 }) <= 0);
});
