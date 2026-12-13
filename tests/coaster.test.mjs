import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  normalizeGroundNormal,
  buildGroundTransform,
  sampleCoasterTrack,
  detectTunnelIntervals,
  evaluateTrackAtArcLength,
  computeCoasterSpeed,
} from '../js/coaster-geometry.js';

function makeTrefoilList(n) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * 2 * Math.PI;
    pts.push([
      0.25 * (Math.sin(t) + 2 * Math.sin(2 * t)),
      0.25 * (Math.cos(t) - 2 * Math.cos(2 * t)),
      0.25 * -Math.sin(3 * t),
    ]);
  }
  return pts;
}

describe('Coaster Geometry — Ground Transform & Framing', () => {
  it('maps 0-elevation point to (0,0,0) and aligns normal to +Y', () => {
    const n = normalizeGroundNormal([1, 2, -1]);
    const p0 = [0.3, -0.4, 0.5];
    const tf = buildGroundTransform(n, p0, 10.0);

    const w0 = tf.toWorld(p0);
    assert.ok(Math.hypot(w0[0], w0[1], w0[2]) < 1e-12);

    // Point displaced by +0.5 along normal should have world Y = +5.0
    const pUp = [p0[0] + 0.5 * n[0], p0[1] + 0.5 * n[1], p0[2] + 0.5 * n[2]];
    const wUp = tf.toWorld(pUp);
    assert.ok(Math.abs(wUp[1] - 5.0) < 1e-10);
    assert.ok(Math.abs(wUp[0]) < 1e-10 && Math.abs(wUp[2]) < 1e-10);

    // Point displaced by -0.2 along normal should be underground (Y = -2.0)
    const pDown = [p0[0] - 0.2 * n[0], p0[1] - 0.2 * n[1], p0[2] - 0.2 * n[2]];
    const wDown = tf.toWorld(pDown);
    assert.ok(Math.abs(wDown[1] + 2.0) < 1e-10);
  });

  it('produces orthonormal right-handed frames around the closed trefoil', () => {
    const pts = makeTrefoilList(64);
    const track = sampleCoasterTrack(pts, { normal: [0, 0, 1], origin: [0, 0, 0], scale: 20 });
    assert.ok(track.samples.length >= 160);
    assert.ok(track.totalLength > 10);

    for (const s of track.samples) {
      const tLen = Math.hypot(...s.tangent);
      const uLen = Math.hypot(...s.up);
      const rLen = Math.hypot(...s.right);
      assert.ok(Math.abs(tLen - 1) < 1e-6);
      assert.ok(Math.abs(uLen - 1) < 1e-6);
      assert.ok(Math.abs(rLen - 1) < 1e-6);
      const tu = s.tangent[0] * s.up[0] + s.tangent[1] * s.up[1] + s.tangent[2] * s.up[2];
      assert.ok(Math.abs(tu) < 1e-6);
    }
  });
});

describe('Coaster Geometry — Auto Tunnel Detection', () => {
  it('detects 3 tunnels for a trefoil sliced through z = 0 (sin 3t has 3 negative lobes)', () => {
    const pts = makeTrefoilList(96);
    // With normal = +Z and origin = (0,0,0), elevation is -0.25 * sin(3t), which dips below 0 three times
    const track = sampleCoasterTrack(pts, { normal: [0, 0, 1], origin: [0, 0, 0], scale: 24 });
    const { tunnels, undergroundFraction } = detectTunnelIntervals(track.samples, 0.0);

    assert.equal(tunnels.length, 3, `Expected 3 tunnels for trefoil z-cut, got ${tunnels.length}`);
    assert.ok(Math.abs(undergroundFraction - 0.5) < 0.05);
    for (const tun of tunnels) {
      assert.equal(tun.isClosedLoop, false);
      assert.ok(tun.entryPortal && Math.abs(tun.entryPortal.y) < 1e-9);
      assert.ok(tun.exitPortal && Math.abs(tun.exitPortal.y) < 1e-9);
    }
  });

  it('returns 0 tunnels when entire knot is above ground', () => {
    const pts = makeTrefoilList(64);
    const track = sampleCoasterTrack(pts, { normal: [0, 1, 0], origin: [0, -5, 0], scale: 24 });
    const { tunnels, undergroundFraction } = detectTunnelIntervals(track.samples, 0.0);
    assert.equal(tunnels.length, 0);
    assert.equal(undergroundFraction, 0);
  });

  it('returns 1 closed-loop tunnel when entire knot is underground', () => {
    const pts = makeTrefoilList(64);
    const track = sampleCoasterTrack(pts, { normal: [0, 1, 0], origin: [0, 5, 0], scale: 24 });
    const { tunnels, undergroundFraction } = detectTunnelIntervals(track.samples, 0.0);
    assert.equal(tunnels.length, 1);
    assert.equal(tunnels[0].isClosedLoop, true);
    assert.equal(undergroundFraction, 1);
  });

  it('handles wrap-around tunnel cleanly across index 0', () => {
    // Make a circle in XY centered at (0, 0, 0) with normal = +X:
    // index 0 is at (+0.6, 0), index n/2 is at (-0.6, 0). Flip normal to -X so index 0 is underground!
    const pts = [];
    for (let i = 0; i < 64; i++) {
      const t = (i / 64) * Math.PI * 2;
      pts.push([0.6 * Math.cos(t), 0.6 * Math.sin(t), 0]);
    }
    const track = sampleCoasterTrack(pts, { normal: [-1, 0, 0], origin: [0, 0, 0], scale: 20 });
    const { tunnels } = detectTunnelIntervals(track.samples, 0.0);
    // Should merge wrap-around into exactly 1 continuous tunnel, not 2 split pieces!
    assert.equal(tunnels.length, 1);
    assert.equal(tunnels[0].isClosedLoop, false);
  });

  it('evaluates arc-length poses and energy-conserving speeds smoothly', () => {
    const pts = makeTrefoilList(64);
    const track = sampleCoasterTrack(pts, { normal: [0, 1, 0], origin: [0, 0, 0], scale: 24 });
    const pStart = evaluateTrackAtArcLength(track, 0);
    const pWrap = evaluateTrackAtArcLength(track, track.totalLength);
    assert.ok(Math.hypot(pStart.pos[0] - pWrap.pos[0], pStart.pos[1] - pWrap.pos[1], pStart.pos[2] - pWrap.pos[2]) < 1e-6);

    const vHigh = computeCoasterSpeed(track.maxY, track.maxY);
    const vLow = computeCoasterSpeed(track.minY, track.maxY);
    assert.ok(vLow > vHigh, 'Coaster should move faster at lower elevation');
  });
});
