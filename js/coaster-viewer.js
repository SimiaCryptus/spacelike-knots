/**
 * Three.js + WebXR Roller Coaster Simulation Viewer for Knot Coaster.
 *
 * Renders the live knot curve as a full-scale dual-rail steel roller coaster with:
 * - Custom ground plane aligned to the user's Ground Normal & 0-Elevation Point
 * - Vertex-colored track modes: Steel, Lightcone Zone, G-Force Heat, Speed Heat
 * - Auto-generated underground tunnels with glowing interior ribs & entry/exit portals
 * - Above-ground support pillars & procedural theme-synced sky dome
 * - Force-aligned heartline banking & 3-axis G-force telemetry + Ride Rating
 * - Ride POV (default) / Chase / Orbit / Flyby cameras + immersive WebXR VR
 * - Optional 3D causal overpass arcs connecting headchopper / hovered matrix pairs
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  sampleCoasterTrack,
  detectTunnelIntervals,
  detectHeadchoppers,
  computeCoasterRating,
  evaluateTrackAtArcLength,
  computeCoasterSpeed,
} from './coaster-geometry.js';

function disposeObject3D(obj) {
  obj.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
  });
}

function getSampleRailColor(sample, colorMode, baseRailHex, minSpeed, maxSpeed) {
  const c = new THREE.Color();
  if (colorMode === 'lightcone') {
    if (sample.causalZone === 'timelike') {
      c.setHex(0xff3b5c); // Steep dive/climb inside lightcone
    } else if (sample.causalZone === 'null') {
      c.setHex(0xffd166); // Right on the lightcone (~45 deg)
    } else {
      c.setHex(0x00e699); // Sweeping spacelike turn
    }
    return c;
  }
  if (colorMode === 'gforce') {
    const g = sample.gVert;
    if (g < 0.25) c.setHex(0x38bdf8); // Airtime!
    else if (g < 2.2) c.setHex(0x22c55e); // Smooth cruising
    else if (g < 3.8) c.setHex(0xfacc15); // Thrilling G
    else c.setHex(0xff3b4a); // Intense high-G
    return c;
  }
  if (colorMode === 'speed') {
    const t = Math.max(0, Math.min(1, (sample.speed - minSpeed) / Math.max(1, maxSpeed - minSpeed)));
    c.setHSL(0.62 - t * 0.56, 0.92, 0.56);
    return c;
  }
  c.setHex(baseRailHex);
  return c;
}

/**
 * Build a smooth closed or open tube BufferGeometry along a list of track samples,
 * with optional per-sample vertex colors.
 */
function buildTubeGeometry(
  samples,
  radius,
  radialSegs,
  isClosed,
  offsetR = 0,
  offsetU = 0,
  colorFn = null
) {
  const count = samples.length;
  if (count < 2) return null;

  const ringCount = isClosed ? count + 1 : count;
  const vertsPerRing = radialSegs + 1;
  const positions = new Float32Array(ringCount * vertsPerRing * 3);
  const normals = new Float32Array(ringCount * vertsPerRing * 3);
  const uvs = new Float32Array(ringCount * vertsPerRing * 2);
  const colors = colorFn ? new Float32Array(ringCount * vertsPerRing * 3) : null;

  for (let i = 0; i < ringCount; i++) {
    const s = samples[i % count];
    const cx = s.pos[0] + s.right[0] * offsetR + s.up[0] * offsetU;
    const cy = s.pos[1] + s.right[1] * offsetR + s.up[1] * offsetU;
    const cz = s.pos[2] + s.right[2] * offsetR + s.up[2] * offsetU;

    const vCoord = i / (ringCount - 1);
    const col = colorFn ? colorFn(s) : null;

    for (let j = 0; j <= radialSegs; j++) {
      const theta = (j / radialSegs) * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      const nx = s.right[0] * cosT + s.up[0] * sinT;
      const ny = s.right[1] * cosT + s.up[1] * sinT;
      const nz = s.right[2] * cosT + s.up[2] * sinT;

      const idx = i * vertsPerRing + j;
      positions[idx * 3] = cx + nx * radius;
      positions[idx * 3 + 1] = cy + ny * radius;
      positions[idx * 3 + 2] = cz + nz * radius;

      normals[idx * 3] = nx;
      normals[idx * 3 + 1] = ny;
      normals[idx * 3 + 2] = nz;

      uvs[idx * 2] = j / radialSegs;
      uvs[idx * 2 + 1] = vCoord;

      if (colors && col) {
        colors[idx * 3] = col.r;
        colors[idx * 3 + 1] = col.g;
        colors[idx * 3 + 2] = col.b;
      }
    }
  }

  const indices = [];
  for (let i = 0; i < ringCount - 1; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * vertsPerRing + j;
      const b = (i + 1) * vertsPerRing + j;
      const c = (i + 1) * vertsPerRing + (j + 1);
      const d = i * vertsPerRing + (j + 1);
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  if (colors) {
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }
  geom.setIndex(indices);
  return geom;
}

export class CoasterViewer {
  /**
   * @param {Object} opts
   * @param {HTMLElement} opts.container
   * @param {Function} opts.getPoints - Returns [[x,y,z], ...]
   * @param {Function} opts.getGround - Returns { normal, origin, scale, tunnelRadius }
   * @param {Function} [opts.getParams] - Returns { c, colorMode, bankingMode, showCausalArcs, xrayGround }
   * @param {Function} [opts.onStats] - Callback with live telemetry & rating
   * @param {Function} [opts.onTrackRebuilt] - Callback({ track, tunnelInfo, headchoppers, rating })
   * @param {Function} [opts.onXRChange] - Callback(isPresenting: boolean)
   */
  constructor(opts) {
    this.container = opts.container;
    this.getPoints = opts.getPoints;
    this.getGround = opts.getGround;
    this.getParams = opts.getParams || (() => ({}));
    this.onStats = opts.onStats || null;
    this.onTrackRebuilt = opts.onTrackRebuilt || null;
    this.onXRChange = opts.onXRChange || null;

    this.cameraMode = opts.initialCameraMode || 'ride'; // 'ride' | 'chase' | 'orbit' | 'flyby'
    this.isPlaying = true;
    this.speedScale = 1.0;
    this.arcS = 0;
    this.lastTime = performance.now();

    this.sceneColors = {
      skyTop: 0x060913,
      skyHorizon: 0x121d33,
      fog: 0x0d1424,
      ground: 0x16241d,
      gridMain: 0x00d2ff,
      gridSub: 0x1e332c,
      rail: 0x00d2ff,
      spine: 0x3b485e,
      hemiSky: 0x8ecae6,
      hemiGround: 0x1b263b,
    };

    this.track = null;
    this.tunnelInfo = { tunnels: [], undergroundFraction: 0 };
    this.headchoppers = [];
    this.rating = null;
    this.flybyPos = new THREE.Vector3(18, 12, 18);
    this.dirty = true;
    this.xrSession = null;
    this.xrSupported = false;

    this._initScene();
    this._initTrain();
    this._checkXRSupport();
    this.setCameraMode(this.cameraMode);

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(this.container);
    this.resize();

    this.renderer.setAnimationLoop((time) => this._tick(time));
  }

  _initScene() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.sceneColors.fog);
    this.scene.fog = new THREE.FogExp2(this.sceneColors.fog, 0.0048);

    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);

    this.camera = new THREE.PerspectiveCamera(68, w / h, 0.1, 700);
    this.camera.position.set(28, 20, 32);

    this.xrRig = new THREE.Group();
    this.xrRig.add(this.camera);
    this.scene.add(this.xrRig);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.xr.enabled = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;

    this.container.innerHTML = '';
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.target.set(0, 4, 0);

    // Procedural Gradient Sky Dome
    this.skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        topColor: { value: new THREE.Color(this.sceneColors.skyTop) },
        horizonColor: { value: new THREE.Color(this.sceneColors.skyHorizon) },
      },
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 topColor;
        uniform vec3 horizonColor;
        varying vec3 vWorldPos;
        void main() {
          float h = normalize(vWorldPos).y;
          float t = pow(max(0.0, h), 0.6);
          gl_FragColor = vec4(mix(horizonColor, topColor, t), 1.0);
        }
      `,
    });
    this.skyDome = new THREE.Mesh(new THREE.SphereGeometry(420, 24, 16), this.skyMat);
    this.scene.add(this.skyDome);

    // Lighting
    this.hemiLight = new THREE.HemisphereLight(
      this.sceneColors.hemiSky,
      this.sceneColors.hemiGround,
      0.95
    );
    this.scene.add(this.hemiLight);

    const sun = new THREE.DirectionalLight(0xffffff, 1.35);
    sun.position.set(45, 70, 35);
    this.scene.add(sun);

    const rim = new THREE.DirectionalLight(0x00d2ff, 0.45);
    rim.position.set(-40, 20, -35);
    this.scene.add(rim);

    // Ground plane (Y = 0)
    this.groundGroup = new THREE.Group();

    this.groundMat = new THREE.MeshStandardMaterial({
      color: this.sceneColors.ground,
      roughness: 0.92,
      metalness: 0.05,
      transparent: true,
      opacity: 0.88,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const groundMesh = new THREE.Mesh(new THREE.CircleGeometry(180, 64), this.groundMat);
    groundMesh.rotation.x = -Math.PI / 2;
    this.groundGroup.add(groundMesh);

    this.gridHelper = new THREE.GridHelper(
      180,
      45,
      this.sceneColors.gridMain,
      this.sceneColors.gridSub
    );
    this.gridHelper.position.y = 0.02;
    this.gridHelper.material.opacity = 0.32;
    this.gridHelper.material.transparent = true;
    this.groundGroup.add(this.gridHelper);

    const originRing = new THREE.Mesh(
      new THREE.RingGeometry(0.45, 0.7, 32),
      new THREE.MeshBasicMaterial({ color: 0x00ff9d, side: THREE.DoubleSide })
    );
    originRing.rotation.x = -Math.PI / 2;
    originRing.position.y = 0.04;
    this.groundGroup.add(originRing);

    const normalArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(0, 0, 0),
      3.5,
      0x00ff9d,
      0.8,
      0.45
    );
    this.groundGroup.add(normalArrow);

    this.scene.add(this.groundGroup);

    this.trackGroup = new THREE.Group();
    this.scene.add(this.trackGroup);
  }

  _initTrain() {
    this.trainGroup = new THREE.Group();
    this.cars = [];

    const bodyGeom = new THREE.BoxGeometry(1.15, 0.52, 1.9);
    const noseGeom = new THREE.BoxGeometry(0.98, 0.36, 0.62);
    const barGeom = new THREE.TorusGeometry(0.48, 0.045, 8, 16, Math.PI);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0xff3b6b,
      roughness: 0.28,
      metalness: 0.65,
    });
    const trimMat = new THREE.MeshStandardMaterial({
      color: 0x00d2ff,
      emissive: 0x004466,
      roughness: 0.22,
      metalness: 0.82,
    });
    const barMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.35,
      metalness: 0.8,
    });

    for (let c = 0; c < 3; c++) {
      const car = new THREE.Group();
      const body = new THREE.Mesh(bodyGeom, bodyMat);
      body.position.y = 0.38;
      car.add(body);

      if (c === 0) {
        const nose = new THREE.Mesh(noseGeom, trimMat);
        nose.position.set(0, 0.34, 1.12);
        car.add(nose);

        // Front cockpit lap-bar arch for strong peripheral speed reference in Ride POV
        const cockpitBar = new THREE.Mesh(barGeom, barMat);
        cockpitBar.position.set(0, 0.66, 0.72);
        car.add(cockpitBar);

        const headlamp = new THREE.PointLight(0xfff1cc, 22, 34, 1.35);
        headlamp.position.set(0, 0.78, 1.55);
        car.add(headlamp);
      }

      this.cars.push(car);
      this.trainGroup.add(car);
    }

    this.scene.add(this.trainGroup);
  }

  applySceneTheme(sceneColors) {
    if (!sceneColors) return;
    this.sceneColors = { ...this.sceneColors, ...sceneColors };
    if (this.scene) {
      this.scene.background = new THREE.Color(this.sceneColors.fog);
      this.scene.fog = new THREE.FogExp2(this.sceneColors.fog, 0.0048);
    }
    if (this.skyMat) {
      this.skyMat.uniforms.topColor.value.setHex(this.sceneColors.skyTop);
      this.skyMat.uniforms.horizonColor.value.setHex(this.sceneColors.skyHorizon);
    }
    if (this.hemiLight) {
      this.hemiLight.color.setHex(this.sceneColors.hemiSky);
      this.hemiLight.groundColor.setHex(this.sceneColors.hemiGround);
    }
    if (this.groundMat) {
      this.groundMat.color.setHex(this.sceneColors.ground);
    }
    this.markDirty();
  }

  async _checkXRSupport() {
    if (!('xr' in navigator)) {
      this.xrSupported = false;
      return;
    }
    try {
      this.xrSupported = await navigator.xr.isSessionSupported('immersive-vr');
    } catch {
      this.xrSupported = false;
    }
  }

  async toggleXR() {
    if (this.xrSession) {
      await this.xrSession.end();
      return;
    }
    if (!('xr' in navigator)) {
      throw new Error('WebXR not supported in this browser.');
    }
    const session = await navigator.xr.requestSession('immersive-vr', {
      optionalFeatures: ['local-floor', 'bounded-floor'],
    });
    this.xrSession = session;
    session.addEventListener('end', () => {
      this.xrSession = null;
      this.xrRig.position.set(0, 0, 0);
      this.xrRig.quaternion.identity();
      if (this.onXRChange) this.onXRChange(false);
    });
    await this.renderer.xr.setSession(session);
    this.setCameraMode('ride');
    if (this.onXRChange) this.onXRChange(true);
  }

  setCameraMode(mode) {
    this.cameraMode = mode;
    const params = this.getParams();
    const xray = params.xrayGround ?? mode === 'orbit';
    if (this.groundMat) {
      this.groundMat.opacity = xray ? 0.62 : 0.96;
      this.groundMat.depthWrite = !xray;
    }

    if (mode === 'orbit') {
      this.xrRig.position.set(0, 0, 0);
      this.xrRig.quaternion.identity();
      this.controls.enabled = true;
      this.trainGroup.visible = true;
    } else {
      this.controls.enabled = false;
      this.trainGroup.visible = true;
    }
  }

  setPlaying(playing) {
    this.isPlaying = playing;
  }

  setSpeedScale(scale) {
    this.speedScale = scale;
  }

  jumpToNormalizedU(u) {
    if (!this.track || this.track.totalLength <= 0) return;
    const clamped = ((u % 1) + 1) % 1;
    this.arcS = clamped * this.track.totalLength;
  }

  markDirty() {
    this.dirty = true;
  }

  resize() {
    if (!this.container || !this.renderer) return;
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w <= 0 || h <= 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  rebuildTrack() {
    this.dirty = false;
    const pts = this.getPoints();
    if (!pts || pts.length < 3) return;

    while (this.trackGroup.children.length > 0) {
      const child = this.trackGroup.children[0];
      this.trackGroup.remove(child);
      disposeObject3D(child);
    }

    const ground = this.getGround();
    const params = this.getParams();
    const tunnelRadius = ground.tunnelRadius ?? 2.6;
    const colorMode = params.colorMode || 'lightcone';
    const bankingMode = params.bankingMode || 'heartline';
    const cLight = params.c ?? 1.0;

    this.track = sampleCoasterTrack(pts, ground, {
      numSamples: Math.max(180, Math.min(420, pts.length * 3)),
      bankStrength: 0.45,
      bankingMode,
      smoothCurve: true,
      c: cLight,
      speedScale: this.speedScale,
    });

    if (this.track.samples.length < 4) return;

    const samples = this.track.samples;
    const gauge = 0.52;

    let minSpd = Infinity;
    let maxSpd = -Infinity;
    for (const s of samples) {
      if (s.speed < minSpd) minSpd = s.speed;
      if (s.speed > maxSpd) maxSpd = s.speed;
    }

    const useVertexColors = colorMode !== 'steel';
    const colorFn = useVertexColors
      ? (s) => getSampleRailColor(s, colorMode, this.sceneColors.rail, minSpd, maxSpd)
      : null;

    // 1. Left Rail, Right Rail, and Center Spine
    const railMat = new THREE.MeshStandardMaterial({
      color: useVertexColors ? 0xffffff : this.sceneColors.rail,
      vertexColors: useVertexColors,
      roughness: 0.28,
      metalness: 0.72,
    });
    const spineMat = new THREE.MeshStandardMaterial({
      color: this.sceneColors.spine,
      roughness: 0.55,
      metalness: 0.65,
    });

    const leftGeom = buildTubeGeometry(samples, 0.085, 8, true, -gauge, 0, colorFn);
    const rightGeom = buildTubeGeometry(samples, 0.085, 8, true, gauge, 0, colorFn);
    const spineGeom = buildTubeGeometry(samples, 0.14, 8, true, 0, -0.34, null);

    if (leftGeom) this.trackGroup.add(new THREE.Mesh(leftGeom, railMat));
    if (rightGeom) this.trackGroup.add(new THREE.Mesh(rightGeom, railMat));
    if (spineGeom) this.trackGroup.add(new THREE.Mesh(spineGeom, spineMat));

    // 2. Instanced Cross-Ties (Sleepers)
    const tieStep = Math.max(1, Math.floor(samples.length / 180));
    const tieCount = Math.ceil(samples.length / tieStep);
    const tieGeom = new THREE.BoxGeometry(gauge * 2.25, 0.09, 0.14);
    const tieMat = new THREE.MeshStandardMaterial({
      color: 0x2a3444,
      roughness: 0.6,
      metalness: 0.5,
    });
    const tieInst = new THREE.InstancedMesh(tieGeom, tieMat, tieCount);
    const dummy = new THREE.Matrix4();
    const basis = new THREE.Matrix4();
    const posVec = new THREE.Vector3();
    const rVec = new THREE.Vector3();
    const uVec = new THREE.Vector3();
    const tVec = new THREE.Vector3();

    let tieIdx = 0;
    for (let i = 0; i < samples.length && tieIdx < tieCount; i += tieStep) {
      const s = samples[i];
      rVec.set(s.right[0], s.right[1], s.right[2]);
      uVec.set(s.up[0], s.up[1], s.up[2]);
      tVec.set(s.tangent[0], s.tangent[1], s.tangent[2]);
      basis.makeBasis(rVec, uVec, tVec);
      posVec.set(
        s.pos[0] - s.up[0] * 0.12,
        s.pos[1] - s.up[1] * 0.12,
        s.pos[2] - s.up[2] * 0.12
      );
      dummy.copy(basis).setPosition(posVec);
      tieInst.setMatrixAt(tieIdx++, dummy);
    }
    tieInst.count = tieIdx;
    tieInst.instanceMatrix.needsUpdate = true;
    this.trackGroup.add(tieInst);

    // 3. Above-Ground Support Pillars
    const pillarSamples = [];
    const pillarStride = Math.max(6, Math.floor(samples.length / 32));
    for (let i = 0; i < samples.length; i += pillarStride) {
      if (samples[i].y > 0.7) pillarSamples.push(samples[i]);
    }
    if (pillarSamples.length > 0) {
      const pillarGeom = new THREE.CylinderGeometry(0.14, 0.22, 1, 8);
      const pillarMat = new THREE.MeshStandardMaterial({
        color: 0x475569,
        roughness: 0.65,
        metalness: 0.55,
      });
      const pillarInst = new THREE.InstancedMesh(pillarGeom, pillarMat, pillarSamples.length);
      const scaleVec = new THREE.Vector3();
      const quat = new THREE.Quaternion();

      pillarSamples.forEach((s, idx) => {
        const h = Math.max(0.2, s.y - 0.35);
        posVec.set(s.pos[0], h * 0.5, s.pos[2]);
        scaleVec.set(1, h, 1);
        dummy.compose(posVec, quat, scaleVec);
        pillarInst.setMatrixAt(idx, dummy);
      });
      pillarInst.instanceMatrix.needsUpdate = true;
      this.trackGroup.add(pillarInst);
    }

    // 4. Auto-Generated Underground Tunnels + Interior Light Ribs + Ground Portals
    this.tunnelInfo = detectTunnelIntervals(samples, 0.0);

    if (this.tunnelInfo.tunnels.length > 0) {
      const tunnelMat = new THREE.MeshStandardMaterial({
        color: 0x2c241d,
        roughness: 0.9,
        metalness: 0.12,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
      });

      const ribGeom = new THREE.TorusGeometry(tunnelRadius * 0.94, 0.08, 8, 24);
      const ribMat = new THREE.MeshStandardMaterial({
        color: 0xffaa00,
        emissive: 0xff7700,
        emissiveIntensity: 0.9,
        roughness: 0.3,
      });

      const portalGeom = new THREE.TorusGeometry(tunnelRadius * 1.04, 0.22, 12, 28);
      const portalMat = new THREE.MeshStandardMaterial({
        color: 0x94a3b8,
        emissive: 0x00d2ff,
        emissiveIntensity: 0.4,
        roughness: 0.5,
        metalness: 0.4,
      });

      for (const tunnel of this.tunnelInfo.tunnels) {
        if (tunnel.samples.length < 2) continue;

        const tubeGeom = buildTubeGeometry(
          tunnel.samples,
          tunnelRadius,
          18,
          tunnel.isClosedLoop,
          0,
          0.45
        );
        if (tubeGeom) {
          this.trackGroup.add(new THREE.Mesh(tubeGeom, tunnelMat));
        }

        const ribStride = Math.max(3, Math.floor(tunnel.samples.length / 18));
        const ribIndices = [];
        for (let i = 1; i < tunnel.samples.length - 1; i += ribStride) {
          ribIndices.push(i);
        }
        if (ribIndices.length > 0) {
          const ribInst = new THREE.InstancedMesh(ribGeom, ribMat, ribIndices.length);
          ribIndices.forEach((si, idx) => {
            const s = tunnel.samples[si];
            rVec.set(s.right[0], s.right[1], s.right[2]);
            uVec.set(s.up[0], s.up[1], s.up[2]);
            tVec.set(s.tangent[0], s.tangent[1], s.tangent[2]);
            basis.makeBasis(rVec, uVec, tVec);
            posVec.set(
              s.pos[0] + s.up[0] * 0.45,
              s.pos[1] + s.up[1] * 0.45,
              s.pos[2] + s.up[2] * 0.45
            );
            dummy.copy(basis).setPosition(posVec);
            ribInst.setMatrixAt(idx, dummy);
          });
          ribInst.instanceMatrix.needsUpdate = true;
          this.trackGroup.add(ribInst);
        }

        for (const portal of [tunnel.entryPortal, tunnel.exitPortal]) {
          if (!portal) continue;
          const mesh = new THREE.Mesh(portalGeom, portalMat);
          rVec.set(portal.right[0], portal.right[1], portal.right[2]);
          uVec.set(portal.up[0], portal.up[1], portal.up[2]);
          tVec.set(portal.tangent[0], portal.tangent[1], portal.tangent[2]);
          basis.makeBasis(rVec, uVec, tVec);
          mesh.quaternion.setFromRotationMatrix(basis);
          mesh.position.set(
            portal.pos[0] + portal.up[0] * 0.45,
            portal.pos[1] + portal.up[1] * 0.45,
            portal.pos[2] + portal.up[2] * 0.45
          );
          this.trackGroup.add(mesh);
        }
      }
    }

    // 5. Headchoppers & Optional 3D Causal Overpass Arcs
    this.headchoppers = detectHeadchoppers(samples);
    this.rating = computeCoasterRating(this.track, this.tunnelInfo, this.headchoppers);

    if (params.showCausalArcs && this.headchoppers.length > 0) {
      const arcMat = new THREE.LineBasicMaterial({
        color: 0xff3b8d,
        transparent: true,
        opacity: 0.72,
      });
      for (const ch of this.headchoppers.slice(0, 8)) {
        const a = samples[ch.i].pos;
        const b = samples[ch.j].pos;
        const pts3 = [new THREE.Vector3(a[0], a[1], a[2]), new THREE.Vector3(b[0], b[1], b[2])];
        const lineGeom = new THREE.BufferGeometry().setFromPoints(pts3);
        this.trackGroup.add(new THREE.Line(lineGeom, arcMat));
      }
    }

    // Pick a cinematic Flyby camera vantage near the top headchopper or first tunnel portal
    if (this.headchoppers.length > 0) {
      const p = samples[this.headchoppers[0].i].pos;
      this.flybyPos.set(p[0] + 9, Math.max(4, p[1] + 5), p[2] + 9);
    } else if (this.tunnelInfo.tunnels.length > 0 && this.tunnelInfo.tunnels[0].entryPortal) {
      const p = this.tunnelInfo.tunnels[0].entryPortal.pos;
      this.flybyPos.set(p[0] + 8, 5.5, p[2] + 8);
    } else {
      const p = samples[0].pos;
      this.flybyPos.set(p[0] + 12, Math.max(6, p[1] + 6), p[2] + 12);
    }

    if (this.onTrackRebuilt) {
      this.onTrackRebuilt({
        track: this.track,
        tunnelInfo: this.tunnelInfo,
        headchoppers: this.headchoppers,
        rating: this.rating,
      });
    }
  }

  _poseObjectOnTrack(obj, pose, upOffset = 0) {
    const r = new THREE.Vector3(pose.right[0], pose.right[1], pose.right[2]);
    const u = new THREE.Vector3(pose.up[0], pose.up[1], pose.up[2]);
    const t = new THREE.Vector3(pose.tangent[0], pose.tangent[1], pose.tangent[2]);
    const m = new THREE.Matrix4().makeBasis(r, u, t);
    obj.quaternion.setFromRotationMatrix(m);
    obj.position.set(
      pose.pos[0] + pose.up[0] * upOffset,
      pose.pos[1] + pose.up[1] * upOffset,
      pose.pos[2] + pose.up[2] * upOffset
    );
  }

  _tick(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;

    if (this.dirty) {
      this.rebuildTrack();
    }

    if (this.track && this.track.totalLength > 0) {
      const leadPose = evaluateTrackAtArcLength(this.track, this.arcS);
      if (leadPose) {
        const speed = computeCoasterSpeed(leadPose.y, this.track.maxY, {
          speedScale: this.speedScale,
        });

        if (this.isPlaying) {
          this.arcS = (this.arcS + speed * dt) % this.track.totalLength;
        }

        const carSpacing = 2.15;
        for (let c = 0; c < this.cars.length; c++) {
          const carPose = evaluateTrackAtArcLength(this.track, this.arcS - c * carSpacing);
          if (carPose) {
            this._poseObjectOnTrack(this.cars[c], carPose, 0.05);
          }
        }

        const inTunnel = leadPose.y < 0;

        if (this.cameraMode === 'ride') {
          const ridePose = evaluateTrackAtArcLength(this.track, this.arcS);
          if (ridePose) {
            if (this.xrSession) {
              this._poseObjectOnTrack(this.xrRig, ridePose, 1.15);
            } else {
              this.xrRig.position.set(0, 0, 0);
              this.xrRig.quaternion.identity();
              const eyePos = new THREE.Vector3(
                ridePose.pos[0] + ridePose.up[0] * 1.18,
                ridePose.pos[1] + ridePose.up[1] * 1.18,
                ridePose.pos[2] + ridePose.up[2] * 1.18
              );
              const lookAhead = evaluateTrackAtArcLength(this.track, this.arcS + 4.2) || ridePose;
              const targetPos = new THREE.Vector3(
                lookAhead.pos[0] + lookAhead.up[0] * 0.9,
                lookAhead.pos[1] + lookAhead.up[1] * 0.9,
                lookAhead.pos[2] + lookAhead.up[2] * 0.9
              );
              this.camera.position.copy(eyePos);
              this.camera.up.set(ridePose.up[0], ridePose.up[1], ridePose.up[2]);
              this.camera.lookAt(targetPos);
            }
          }
        } else if (this.cameraMode === 'chase') {
          const chasePose = evaluateTrackAtArcLength(this.track, this.arcS - 8.5) || leadPose;
          const camPos = new THREE.Vector3(
            chasePose.pos[0] + chasePose.up[0] * 3.6,
            chasePose.pos[1] + chasePose.up[1] * 3.6,
            chasePose.pos[2] + chasePose.up[2] * 3.6
          );
          const targetPos = new THREE.Vector3(
            leadPose.pos[0] + leadPose.up[0] * 0.8,
            leadPose.pos[1] + leadPose.up[1] * 0.8,
            leadPose.pos[2] + leadPose.up[2] * 0.8
          );
          this.camera.position.lerp(camPos, 0.14);
          this.camera.up.set(0, 1, 0);
          this.camera.lookAt(targetPos);
        } else if (this.cameraMode === 'flyby') {
          this.camera.position.lerp(this.flybyPos, 0.08);
          this.camera.up.set(0, 1, 0);
          this.camera.lookAt(leadPose.pos[0], leadPose.pos[1] + 0.6, leadPose.pos[2]);
        } else {
          this.controls.update();
        }

        if (this.onStats) {
          this.onStats({
            speedKmh: speed * 3.6,
            elevation: leadPose.y,
            gVert: leadPose.gVert,
            gLat: leadPose.gLat,
            causalZone: leadPose.causalZone,
            inTunnel,
            tunnelCount: this.tunnelInfo.tunnels.length,
            undergroundPct: Math.round(this.tunnelInfo.undergroundFraction * 100),
            trainU: leadPose.u,
            rating: this.rating,
          });
        }
      }
    }

    if (this.xrSession || (this.container.clientWidth > 0 && this.container.clientHeight > 0)) {
      this.renderer.render(this.scene, this.camera);
    }
  }
}
