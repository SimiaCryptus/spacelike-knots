/**
 * Procedural Web Audio Coaster Soundscape for Knot Coaster.
 *
 * Synthesizes real-time roller coaster audio with zero external assets:
 *  - Steel rail rumble (band-pass filtered noise modulated by speed & vertical G)
 *  - Wind rush (high-pass air noise scaling with speed in Ride POV / Chase views)
 *  - Tunnel acoustic resonance (dynamic low-pass + feedback delay + portal whoosh)
 *  - Slow-crest lift-chain / LSM boost hum
 *
 * Respects Cognotik site-wide `cognotik:audio` preferences via `audio-sync.js`.
 */

export class CoasterAudio {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.railFilter = null;
    this.railGain = null;
    this.windFilter = null;
    this.windGain = null;
    this.tunnelFilter = null;
    this.lsmOsc = null;
    this.lsmGain = null;

    this.prefs = { muted: false, musicMuted: false, sfxMuted: false, volume: 1.0 };
    this.initialized = false;
    this.wasInTunnel = false;
    this.isPlaying = true;
  }

  setPrefs(prefs) {
    this.prefs = { ...this.prefs, ...prefs };
    this._applyMasterGain();
  }

  _isEffectivelyMuted() {
    return Boolean(this.prefs.muted || this.prefs.sfxMuted);
  }

  _applyMasterGain() {
    if (!this.masterGain || !this.ctx) return;
    const now = this.ctx.currentTime;
    const target = this._isEffectivelyMuted() || !this.isPlaying ? 0.0 : 0.32 * this.prefs.volume;
    this.masterGain.gain.setTargetAtTime(target, now, 0.06);
  }

  /**
   * Must be called from a user gesture (pointerdown / keydown / click).
   */
  unlock() {
    if (this.initialized) {
      if (this.ctx && this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }
      this._applyMasterGain();
      return;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    try {
      this.ctx = new AudioCtx();

      // Create looping pink-ish noise buffer (3 seconds)
      const sampleRate = this.ctx.sampleRate;
      const length = sampleRate * 3;
      const noiseBuf = this.ctx.createBuffer(1, length, sampleRate);
      const data = noiseBuf.getChannelData(0);
      let b0 = 0,
        b1 = 0,
        b2 = 0;
      for (let i = 0; i < length; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.997 * b0 + white * 0.029;
        b1 = 0.985 * b1 + white * 0.032;
        b2 = 0.95 * b2 + white * 0.048;
        data[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2 + white * 0.06) * 1.4));
      }

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0;

      // Tunnel acoustic bus filter
      this.tunnelFilter = this.ctx.createBiquadFilter();
      this.tunnelFilter.type = 'lowpass';
      this.tunnelFilter.frequency.value = 8000;
      this.tunnelFilter.Q.value = 0.7;
      this.tunnelFilter.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);

      // 1. Steel Rail Rumble
      const railSrc = this.ctx.createBufferSource();
      railSrc.buffer = noiseBuf;
      railSrc.loop = true;
      this.railFilter = this.ctx.createBiquadFilter();
      this.railFilter.type = 'bandpass';
      this.railFilter.frequency.value = 180;
      this.railFilter.Q.value = 1.6;
      this.railGain = this.ctx.createGain();
      this.railGain.gain.value = 0.0;
      railSrc.connect(this.railFilter);
      this.railFilter.connect(this.railGain);
      this.railGain.connect(this.tunnelFilter);
      railSrc.start();

      // 2. Wind Rush
      const windSrc = this.ctx.createBufferSource();
      windSrc.buffer = noiseBuf;
      windSrc.loop = true;
      this.windFilter = this.ctx.createBiquadFilter();
      this.windFilter.type = 'highpass';
      this.windFilter.frequency.value = 900;
      this.windGain = this.ctx.createGain();
      this.windGain.gain.value = 0.0;
      windSrc.connect(this.windFilter);
      this.windFilter.connect(this.windGain);
      this.windGain.connect(this.tunnelFilter);
      windSrc.start();

      // 3. Subtle LSM / Chain Hum
      this.lsmOsc = this.ctx.createOscillator();
      this.lsmOsc.type = 'sawtooth';
      this.lsmOsc.frequency.value = 58;
      const lsmFilter = this.ctx.createBiquadFilter();
      lsmFilter.type = 'lowpass';
      lsmFilter.frequency.value = 160;
      this.lsmGain = this.ctx.createGain();
      this.lsmGain.gain.value = 0.0;
      this.lsmOsc.connect(lsmFilter);
      lsmFilter.connect(this.lsmGain);
      this.lsmGain.connect(this.tunnelFilter);
      this.lsmOsc.start();

      this.initialized = true;
      this._applyMasterGain();
    } catch {
      // Ignore if AudioContext cannot start
    }
  }

  _triggerPortalWhoosh() {
    if (!this.initialized || !this.ctx || this._isEffectivelyMuted() || !this.isPlaying) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(160, now);
    osc.frequency.exponentialRampToValueAtTime(48, now + 0.24);
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.18 * this.prefs.volume, now + 0.04);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.26);
    osc.connect(g);
    g.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + 0.28);
  }

  /**
   * Update live coaster audio parameters from telemetry.
   */
  update({ speedKmh = 0, gVert = 1.0, inTunnel = false, cameraMode = 'ride', isPlaying = true }) {
    this.isPlaying = isPlaying;
    if (!this.initialized || !this.ctx) return;

    const now = this.ctx.currentTime;
    this._applyMasterGain();
    if (this._isEffectivelyMuted() || !isPlaying) {
      this.wasInTunnel = inTunnel;
      return;
    }

    const speedNorm = Math.max(0, Math.min(1.6, speedKmh / 95));
    const gLoad = Math.max(0, Math.min(1.5, Math.abs(gVert) / 3.5));
    const camScale = cameraMode === 'ride' ? 1.0 : cameraMode === 'chase' ? 0.65 : 0.35;

    // Rail rumble increases pitch & loudness with speed + G-load
    const railFreq = 110 + speedNorm * 280 + gLoad * 90;
    const railLevel = Math.min(0.65, (0.08 + speedNorm * 0.36 + gLoad * 0.14) * camScale);
    this.railFilter.frequency.setTargetAtTime(railFreq, now, 0.05);
    this.railGain.gain.setTargetAtTime(railLevel, now, 0.05);

    // Wind rush rises quadratically at higher speeds
    const windLevel = Math.min(0.45, speedNorm * speedNorm * 0.28 * camScale);
    this.windFilter.frequency.setTargetAtTime(650 + speedNorm * 1100, now, 0.06);
    this.windGain.gain.setTargetAtTime(windLevel, now, 0.06);

    // Subtle lift/LSM hum when moving slowly near crests
    const lsmLevel = speedKmh < 38 ? 0.09 * camScale : 0.0;
    this.lsmOsc.frequency.setTargetAtTime(48 + speedNorm * 35, now, 0.08);
    this.lsmGain.gain.setTargetAtTime(lsmLevel, now, 0.08);

    // Tunnel resonance
    this.tunnelFilter.frequency.setTargetAtTime(inTunnel ? 620 : 8200, now, 0.08);
    this.tunnelFilter.Q.setTargetAtTime(inTunnel ? 3.2 : 0.7, now, 0.08);

    if (inTunnel !== this.wasInTunnel) {
      this._triggerPortalWhoosh();
      this.wasInTunnel = inTunnel;
    }
  }
}
