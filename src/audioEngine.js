import {
  MIDI_MIN,
  MIDI_MAX,
  GUITAR_OPEN_STRINGS,
  BASS_OPEN_STRINGS,
  assignFret,
  createEmptyNotes,
  drumTypeToMidi
} from './instruments.js';
import { parseSoundFont2, Sf2Player } from './sf2Player.js';

const SF2_INST_CONFIG = {
  piano:    { bank: 0,   prog: 0,  gain: 0.60 },
  guitar:   { bank: 0,   prog: 29, gain: 0.80 },
  bass:     { bank: 0,   prog: 33, gain: 0.56 },
  vocals:   { bank: 0,   prog: 52, gain: 0.54 },
  strings:  { bank: 0,   prog: 48, gain: 0.36 },
  brass:    { bank: 0,   prog: 61, gain: 0.54 },
  woodwind: { bank: 0,   prog: 73, gain: 0.50 },
  synth:    { bank: 0,   prog: 81, gain: 0.36 },
  drums:    { bank: 128, prog: 0,  gain: 0.90 }
};

export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.masterLimiter = null;
    this.masterVolume = 0.82;
    this.masterMuted = false;
    this.synthDryBus = null;
    this.synthComp = null;
    this.reverbSend = null;
    this.reverbNode = null;
    this.instChannels = null;
    this.instFxInputs = null; // Shared global per-instrument FX chains (1 WaveShaper/Filter bank total!)
    this.drumFxInputs = null; // Shared global drum noise filters (snare / hihat / crash / click)
    this.pianoWave = null;
    this.stringsWave = null;
    this.synthWave = null;
    this.brassWave = null;
    this.noiseBuffer = null;
    this.streamAnalyser = null;
    this.videoSourceNode = null;

    // Real-time & Offline WebAudio SoundFont2 (.sf2) fallback engine + RustySynth per-track stems
    this.sf2Player = null;
    this.useSf2 = true;
    this.sf2StemBuffers = null; // { piano, guitar, bass, vocals, strings, brass, woodwind, synth, drums }
    this.sf2StemNodes = null;   // { [instId]: { src, gain } }

    // Polyphony cap & release-first voice stealing (64 PC / 28 Mobile — kept at 28 on mobile until measured!)
    const ua = typeof navigator !== 'undefined' ? (navigator.userAgent || '') : '';
    const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua) || (typeof window !== 'undefined' && window.innerWidth <= 900 && 'ontouchstart' in window);
    this.isMobile = isMobile;
    this.maxVoices = isMobile ? 28 : 64;
    this.activeVoices = [];
    this.voiceDiag = {
      startedAtMs: Date.now(),
      totalVoicesStarted: 0,
      peakActiveVoices: 0,
      totalSteals: 0,
      sustainedSteals: 0,
      releaseSteals: 0,
      stealsByInst: {},
      perSecond: new Map(), // songSecInt -> { sec, activePeak, activeSum, samples, stealsTotal, stealsSustained, stealsRelease, stealsByInst }
      currentSongTimeFn: null
    };

    // Single AudioBuffer playback (browser audio decode OR Rust SF2 WAV)
    this.audioBuffer = null;
    this.audioSource = null;

    // True 6-stem playback (Tauri AI / Rust Fast DSP WAV stems)
    this.stemBuffers = null; // { drums, bass, guitar, piano, vocals, other }
    this.stemNodes = null;   // { [stemName]: { src, gain } }

    this.playbackRate = 1.0;
    this.startOffset = 0;
    this.startCtxTime = 0;

    this.guitarTone = 'crunch'; // 'clean' | 'crunch' | 'high_gain'
    this.bassTone = 'finger';   // 'finger' | 'picked' | 'drive'
    this.guitarAmp = null;
    this.bassAmp = null;
    this.guitarWave = null;
    this.bassWave = null;
    this.guitarCurve = this._makeTubeCurve(5.5, 0.16);
  }

  _buildReverbImpulse(ctx, seconds = 1.65, decay = 2.8) {
    const sr = ctx.sampleRate;
    const len = Math.floor(sr * seconds);
    const preDelay = Math.floor(sr * 0.018);
    const buf = ctx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let lp = 0;
      for (let i = preDelay; i < len; i++) {
        const t = (i - preDelay) / Math.max(1, len - preDelay);
        const env = Math.pow(1 - t, decay);
        const white = Math.random() * 2 - 1;
        // Progressive high-frequency air damping for natural hall tail
        const alpha = 0.55 - 0.35 * t;
        lp = lp + alpha * (white - lp);
        data[i] = lp * env * 0.65;
      }
    }
    return buf;
  }

  /**
   * Procedural Stereo 4x12 Guitar Speaker Cabinet Impulse Response (Celestion V30-inspired).
   * Eliminates fizzy digital buzz above 4.8 kHz while adding authentic closed-back 115 Hz thump,
   * 1.85 kHz vocal midrange bite, and subtle stereo dual-mic (SM57 L + Ribbon R) depth!
   */
  _buildGuitarCabImpulse(ctx) {
    const sr = ctx.sampleRate;
    const len = Math.max(512, Math.floor(sr * 0.032)); // 32 ms tight cab IR
    const buf = ctx.createBuffer(2, len, sr);
    const biquad = (x, b0, b1, b2, a1, a2) => {
      const y = new Float32Array(x.length);
      let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      for (let i = 0; i < x.length; i++) {
        const xi = x[i];
        const yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = xi; y2 = y1; y1 = yi;
        y[i] = yi;
      }
      return y;
    };
    const makePeaking = (fc, q, gainDb) => {
      const A = Math.pow(10, gainDb / 40);
      const w0 = (2 * Math.PI * fc) / sr;
      const alpha = Math.sin(w0) / (2 * q);
      const cosw = Math.cos(w0);
      const a0 = 1 + alpha / A;
      return [(1 + alpha * A) / a0, (-2 * cosw) / a0, (1 - alpha * A) / a0, (-2 * cosw) / a0, (1 - alpha / A) / a0];
    };
    const makeLP = (fc, q) => {
      const w0 = (2 * Math.PI * fc) / sr;
      const alpha = Math.sin(w0) / (2 * q);
      const cosw = Math.cos(w0);
      const a0 = 1 + alpha;
      return [((1 - cosw) / 2) / a0, (1 - cosw) / a0, ((1 - cosw) / 2) / a0, (-2 * cosw) / a0, (1 - alpha) / a0];
    };
    const makeHP = (fc, q) => {
      const w0 = (2 * Math.PI * fc) / sr;
      const alpha = Math.sin(w0) / (2 * q);
      const cosw = Math.cos(w0);
      const a0 = 1 + alpha;
      return [((1 + cosw) / 2) / a0, -(1 + cosw) / a0, ((1 + cosw) / 2) / a0, (-2 * cosw) / a0, (1 - alpha) / a0];
    };

    const tapsL = [[0, 1.0], [0.0012, -0.34], [0.0029, 0.24], [0.0053, -0.15], [0.0091, 0.09], [0.0148, -0.05]];
    const tapsR = [[0.0005, 0.96], [0.0019, -0.30], [0.0038, 0.22], [0.0067, -0.14], [0.0112, 0.08], [0.0175, -0.04]];

    for (let ch = 0; ch < 2; ch++) {
      let ir = new Float32Array(len);
      const taps = ch === 0 ? tapsL : tapsR;
      for (const [sec, amp] of taps) {
        const idx = Math.min(len - 1, Math.floor(sec * sr));
        ir[idx] += amp;
      }
      // Subtle cabinet wood damping tail
      let seed = ch === 0 ? 1337 : 7331;
      for (let i = Math.floor(sr * 0.002); i < len; i++) {
        seed = (seed * 16807) % 2147483647;
        const n = (seed / 1073741823.5) - 1;
        const decay = Math.exp(-i / (sr * 0.0065));
        ir[i] += n * 0.045 * decay;
      }
      // Shape speaker cone response (calibrated against real recorded rock/metal stems!):
      // HP 85Hz -> Closed-back 4x12 Thump 115Hz -> Fat 3rd/4th-harmonic Mid Growl 560Hz & 960Hz
      // -> Gentle Presence 2.0kHz (no nasal +8dB spike!) -> Steep 12" Paper-Cone Roll-off above 3.6kHz
      ir = biquad(ir, ...makeHP(85, 0.78));
      ir = biquad(ir, ...makePeaking(115, 1.4, 3.6));
      ir = biquad(ir, ...makePeaking(560, 0.95, 3.4));
      ir = biquad(ir, ...makePeaking(960, 1.15, 2.2));
      ir = biquad(ir, ...makePeaking(ch === 0 ? 2050 : 1780, 1.3, ch === 0 ? 1.5 : 0.8));
      ir = biquad(ir, ...makeLP(ch === 0 ? 3750 : 3350, 0.85));
      ir = biquad(ir, ...makeLP(4800, 0.72));

      // Normalize IR RMS energy so ConvolverNode preserves unity loudness
      let sumSq = 0;
      for (let i = 0; i < len; i++) sumSq += ir[i] * ir[i];
      const norm = 1.0 / Math.max(0.15, Math.sqrt(sumSq));
      const dst = buf.getChannelData(ch);
      for (let i = 0; i < len; i++) dst[i] = ir[i] * norm * 0.80;
    }
    return buf;
  }

  _buildGuitarWave(ctx) {
    // Authentic humbucker electric guitar string spectrum: thick 1st-4th harmonics, natural roll-off above 6th
    const real = new Float32Array([0, 0, 0.08, -0.05, 0.04, 0, -0.02, 0, 0.01, 0, 0]);
    const imag = new Float32Array([0, 1.0, 0.90, 0.84, 0.72, 0.48, 0.34, 0.22, 0.14, 0.09, 0.05]);
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  _buildBassWave(ctx) {
    // Deep electric bass fundamental + punchy 2nd/3rd/5th string overtones
    const real = new Float32Array([0, 0, 0.04, 0, -0.02, 0, 0.015, 0, 0]);
    const imag = new Float32Array([0, 1.0, 0.66, 0.42, 0.25, 0.19, 0.12, 0.08, 0.05]);
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  _buildPianoWave(ctx) {
    // Rich concert-grand harmonic profile (fundamental + balanced upper partials)
    const real = new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const imag = new Float32Array([0, 1.0, 0.54, 0.30, 0.21, 0.13, 0.09, 0.06, 0.04, 0.025, 0.015]);
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  _buildStringsWave(ctx) {
    // Warm bowed ensemble harmonic profile (single oscillator sounds rich without 3x node overhead!)
    const real = new Float32Array([0, 0, 0.08, 0, 0.05, 0, 0.03, 0, 0.02, 0]);
    const imag = new Float32Array([0, 1.0, 0.62, 0.44, 0.31, 0.22, 0.16, 0.11, 0.08, 0.05]);
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  _buildSynthWave(ctx) {
    // Bright EDM lead/supersaw harmonic spectrum in a single lightweight OscillatorNode
    const real = new Float32Array([0, 0, 0.12, -0.08, 0.06, -0.04, 0.03, 0, 0.02, 0, 0.01, 0, 0.01]);
    const imag = new Float32Array([0, 1.0, 0.72, 0.56, 0.44, 0.35, 0.28, 0.22, 0.17, 0.13, 0.10, 0.07, 0.05]);
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  _buildBrassWave(ctx) {
    // Punchy brass horn profile with strong 2nd–5th overtones
    const real = new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const imag = new Float32Array([0, 0.85, 1.0, 0.78, 0.52, 0.34, 0.20, 0.12, 0.06]);
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  _makeTubeCurve(drive = 5.5, asym = 0.16) {
    const n = 512;
    const curve = new Float32Array(n);
    const offset = Math.tanh(drive * asym);
    const norm = Math.max(0.05, Math.abs(Math.tanh(drive * (1 + asym)) - offset));
    for (let i = 0; i < n; i++) {
      const x = (i * 2) / (n - 1) - 1;
      curve[i] = Math.max(-1, Math.min(1, (Math.tanh(drive * (x + asym)) - offset) / norm));
    }
    return curve;
  }

  _applyGuitarPresetToAmp(amp, presetId) {
    if (!amp) return;
    const p = presetId === 'clean' || presetId === 'high_gain' ? presetId : 'crunch';
    // NOTE: gCabConv.normalize = false (eliminates W3C -24.6 dB attenuation on 32ms IR!).
    // outGain values empirically calibrated to -17 dBFS RMS with ample compressor headroom.
    if (p === 'clean') {
      amp.preGain.gain.value = 1.35;
      amp.shaper1.curve = this._makeTubeCurve(1.4, 0.07);
      amp.stageDrive.gain.value = 0.85;
      amp.shaper2.curve = this._makeTubeCurve(1.2, 0.05);
      amp.hp.frequency.value = 95;
      amp.bodyEq.gain.value = 0.6;
      amp.midEq.frequency.value = 660;
      amp.midEq.gain.value = 1.4;
      amp.presEq.gain.value = 1.8;
      amp.cabLp.frequency.value = 5000;
      amp.doubleGain.gain.value = 0.18;
      amp.outGain.gain.value = 0.115;
    } else if (p === 'high_gain') {
      amp.preGain.gain.value = 5.2;
      amp.shaper1.curve = this._makeTubeCurve(7.2, 0.18);
      amp.stageDrive.gain.value = 2.1;
      amp.shaper2.curve = this._makeTubeCurve(5.8, -0.14);
      amp.hp.frequency.value = 122;
      amp.bodyEq.gain.value = 0.6;
      amp.midEq.frequency.value = 680;
      amp.midEq.gain.value = 4.2;
      amp.presEq.gain.value = 2.0;
      amp.cabLp.frequency.value = 3900;
      amp.doubleGain.gain.value = 0.36;
      amp.outGain.gain.value = 0.062;
    } else {
      amp.preGain.gain.value = 3.6;
      amp.shaper1.curve = this._makeTubeCurve(4.8, 0.16);
      amp.stageDrive.gain.value = 1.55;
      amp.shaper2.curve = this._makeTubeCurve(3.4, -0.10);
      amp.hp.frequency.value = 115;
      amp.bodyEq.gain.value = 0.6;
      amp.midEq.frequency.value = 660;
      amp.midEq.gain.value = 4.0;
      amp.presEq.gain.value = 1.6;
      amp.cabLp.frequency.value = 4000;
      amp.doubleGain.gain.value = 0.32;
      amp.outGain.gain.value = 0.068;
    }
  }

  _applyBassPresetToAmp(amp, presetId) {
    if (!amp) return;
    const p = presetId === 'picked' || presetId === 'drive' ? presetId : 'finger';
    // Calibrated for 4th-order Linkwitz-Riley (0-deg in-phase) 140 Hz crossover!
    if (p === 'picked') {
      amp.subGain.gain.value = 0.68;
      amp.preGain.gain.value = 2.8;
      amp.shaper.curve = this._makeTubeCurve(3.2, 0.14);
      amp.clankEq.frequency.value = 1250;
      amp.clankEq.gain.value = 3.8;
      amp.lp.frequency.value = 2400;
      amp.gritOutGain.gain.value = 0.28;
    } else if (p === 'drive') {
      amp.subGain.gain.value = 0.72;
      amp.preGain.gain.value = 4.5;
      amp.shaper.curve = this._makeTubeCurve(5.8, 0.18);
      amp.clankEq.frequency.value = 1400;
      amp.clankEq.gain.value = 4.2;
      amp.lp.frequency.value = 3000;
      amp.gritOutGain.gain.value = 0.28;
    } else {
      amp.subGain.gain.value = 0.72;
      amp.preGain.gain.value = 2.0;
      amp.shaper.curve = this._makeTubeCurve(1.8, 0.08);
      amp.clankEq.frequency.value = 920;
      amp.clankEq.gain.value = 1.8;
      amp.lp.frequency.value = 1450;
      amp.gritOutGain.gain.value = 0.25;
    }
  }

  setGuitarTone(presetId) {
    const p = presetId === 'clean' || presetId === 'high_gain' ? presetId : 'crunch';
    this.guitarTone = p;
    if (this.guitarAmp) this._applyGuitarPresetToAmp(this.guitarAmp, p);
  }

  setBassTone(presetId) {
    const p = presetId === 'picked' || presetId === 'drive' ? presetId : 'finger';
    this.bassTone = p;
    if (this.bassAmp) this._applyBassPresetToAmp(this.bassAmp, p);
  }

  setMasterVolume(vol) {
    const clamped = Math.max(0, Math.min(1.25, Number.isFinite(Number(vol)) ? Number(vol) : 0.82));
    this.masterVolume = clamped;
    this._applyMasterGain();
    return clamped;
  }

  getMasterVolume() {
    return this.masterVolume;
  }

  setMasterMuted(muted) {
    this.masterMuted = !!muted;
    this._applyMasterGain();
    return this.masterMuted;
  }

  _applyMasterGain() {
    if (!this.masterGain || !this.ctx) return;
    const target = this.masterMuted ? 0.0 : this.masterVolume;
    const now = this.ctx.currentTime;
    try {
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(target, now, 0.015);
    } catch (_) {
      this.masterGain.gain.value = target;
    }
  }

  loadSf2FromArrayBuffer(arrayBuffer, meta = {}) {
    const parsed = parseSoundFont2(arrayBuffer);
    this.sf2Player = new Sf2Player(parsed, meta);
    return {
      name: parsed.name,
      presetCount: parsed.presetCount,
      sampleCount: parsed.sampleCount,
      byteLength: parsed.byteLength,
      meta: this.sf2Player.meta
    };
  }

  clearSf2() {
    this.sf2Player = null;
  }

  setUseSf2(enabled) {
    this.useSf2 = !!enabled;
  }

  hasActiveSf2() {
    return !!(this.useSf2 && this.sf2Player);
  }

  getActiveSf2Meta() {
    return this.sf2Player ? this.sf2Player.meta : null;
  }

  /**
   * Builds the complete 9-instrument studio mixing & amp graph (used identically by BOTH
   * real-time AudioContext playback AND OfflineAudioContext WAV export!).
   */
  _createStudioSynthGraph(ctx, masterDest) {
    // Studio Synth Bus: empirically calibrated across rock + ballad mixes (~ -17 dBFS RMS, clean headroom)
    const synthDryBus = ctx.createGain();
    synthDryBus.gain.value = 0.84;

    const synthBodyEq = ctx.createBiquadFilter();
    synthBodyEq.type = 'lowshelf';
    synthBodyEq.frequency.value = 95;
    synthBodyEq.gain.value = 1.0;

    const synthAirEq = ctx.createBiquadFilter();
    synthAirEq.type = 'highshelf';
    synthAirEq.frequency.value = 5500;
    synthAirEq.gain.value = 1.2;

    const synthComp = ctx.createDynamicsCompressor();
    synthComp.threshold.value = -14;
    synthComp.knee.value = 14;
    synthComp.ratio.value = 2.8;
    synthComp.attack.value = 0.008;
    synthComp.release.value = 0.16;

    synthDryBus.connect(synthBodyEq);
    synthBodyEq.connect(synthAirEq);
    synthAirEq.connect(synthComp);
    synthComp.connect(masterDest);

    // Lush Stereo Algorithmic Hall Reverb Send (high-passed @ 260 Hz so bass never muddies!)
    const reverbSend = ctx.createGain();
    reverbSend.gain.value = 1.0;
    const reverbNode = ctx.createConvolver();
    reverbNode.buffer = this._buildReverbImpulse(ctx, 1.55, 2.75);
    const revHp = ctx.createBiquadFilter();
    revHp.type = 'highpass';
    revHp.frequency.value = 260;
    const revReturn = ctx.createGain();
    revReturn.gain.value = 0.20;
    reverbSend.connect(reverbNode);
    reverbNode.connect(revHp);
    revHp.connect(revReturn);
    revReturn.connect(synthComp);

    // Pre-built per-instrument stereo pan & reverb send strips
    const stripSpecs = {
      piano:    { pan: -0.08, wet: 0.30 },
      guitar:   { pan: -0.26, wet: 0.22 },
      bass:     { pan:  0.00, wet: 0.04 },
      vocals:   { pan:  0.00, wet: 0.38 },
      strings:  { pan:  0.34, wet: 0.52 },
      brass:    { pan:  0.22, wet: 0.32 },
      woodwind: { pan: -0.22, wet: 0.42 },
      synth:    { pan:  0.26, wet: 0.36 },
      drums:    { pan:  0.00, wet: 0.14 }
    };
    const instChannels = {};
    for (const [id, spec] of Object.entries(stripSpecs)) {
      const input = ctx.createGain();
      input.gain.value = 1.0;
      if (typeof ctx.createStereoPanner === 'function') {
        const pan = ctx.createStereoPanner();
        pan.pan.value = spec.pan;
        input.connect(pan);
        pan.connect(synthDryBus);
      } else {
        input.connect(synthDryBus);
      }
      if (spec.wet > 0) {
        const wet = ctx.createGain();
        wet.gain.value = spec.wet;
        input.connect(wet);
        wet.connect(reverbSend);
      }
      instChannels[id] = input;
    }

    // GLOBAL SHARED PER-INSTRUMENT EFFECT BUSES (each created ONCE — near-zero mobile CPU!)
    const instFxInputs = {};
    const extraInputs = {};

    // 1. Piano: concert-grand wooden body warmth (240 Hz) + gentle hammer knock transient bus
    const pianoBody = ctx.createBiquadFilter();
    pianoBody.type = 'peaking';
    pianoBody.frequency.value = 240;
    pianoBody.Q.value = 1.0;
    pianoBody.gain.value = 2.4;
    const pianoLp = ctx.createBiquadFilter();
    pianoLp.type = 'lowpass';
    pianoLp.frequency.value = 6200;
    pianoLp.Q.value = 0.7;
    pianoBody.connect(pianoLp);
    pianoLp.connect(instChannels.piano);
    instFxInputs.piano = pianoBody;

    const pianoHammerFilter = ctx.createBiquadFilter();
    pianoHammerFilter.type = 'bandpass';
    pianoHammerFilter.frequency.value = 980;
    pianoHammerFilter.Q.value = 1.4;
    pianoHammerFilter.connect(pianoBody);
    extraInputs.pianoHammer = pianoHammerFilter;

    // 2. Guitar: True Dual-Stage Asymmetric Tube Amp -> Calibrated 4x12 Cab IR -> Stereo Double-Tracking
    const gPreGain = ctx.createGain();
    const gShaper1 = ctx.createWaveShaper();
    gShaper1.oversample = '2x';
    const gInterMid = ctx.createBiquadFilter();
    gInterMid.type = 'peaking';
    gInterMid.frequency.value = 660;
    gInterMid.Q.value = 0.9;
    gInterMid.gain.value = 3.2;
    const gStageDrive = ctx.createGain();
    const gShaper2 = ctx.createWaveShaper();
    gShaper2.oversample = '2x';
    const gHp = ctx.createBiquadFilter();
    gHp.type = 'highpass';
    gHp.Q.value = 0.78;
    const gBodyEq = ctx.createBiquadFilter();
    gBodyEq.type = 'lowshelf';
    gBodyEq.frequency.value = 135;
    const gMidEq = ctx.createBiquadFilter();
    gMidEq.type = 'peaking';
    gMidEq.frequency.value = 640;
    gMidEq.Q.value = 1.0;
    const gPresEq = ctx.createBiquadFilter();
    gPresEq.type = 'peaking';
    gPresEq.frequency.value = 2350;
    gPresEq.Q.value = 1.1;
    const gCabConv = ctx.createConvolver();
    // CRITICAL: disable W3C ConvolverNode auto-normalize (which attenuates a 32ms IR by -24.6 dB!)
    gCabConv.normalize = false;
    gCabConv.buffer = this._buildGuitarCabImpulse(ctx);
    const gCabLp = ctx.createBiquadFilter();
    gCabLp.type = 'lowpass';
    gCabLp.Q.value = 0.78;
    const gOutGain = ctx.createGain();
    const gDoubleDelay = ctx.createDelay(0.03);
    gDoubleDelay.delayTime.value = 0.0115;
    const gDoubleGain = ctx.createGain();

    const gPickFilter = ctx.createBiquadFilter();
    gPickFilter.type = 'bandpass';
    gPickFilter.frequency.value = 2600;
    gPickFilter.Q.value = 1.5;
    gPickFilter.connect(gPreGain);

    gPreGain.connect(gShaper1);
    gShaper1.connect(gInterMid);
    gInterMid.connect(gStageDrive);
    gStageDrive.connect(gShaper2);
    gShaper2.connect(gHp);
    gHp.connect(gBodyEq);
    gBodyEq.connect(gMidEq);
    gMidEq.connect(gPresEq);
    gPresEq.connect(gCabConv);
    gCabConv.connect(gCabLp);
    gCabLp.connect(gOutGain);
    gOutGain.connect(instChannels.guitar);

    // Stereo Double-Track micro-delayed cabinet width
    gOutGain.connect(gDoubleDelay);
    gDoubleDelay.connect(gDoubleGain);
    if (typeof ctx.createStereoPanner === 'function') {
      const gDoublePan = ctx.createStereoPanner();
      gDoublePan.pan.value = 0.56;
      gDoubleGain.connect(gDoublePan);
      gDoublePan.connect(synthDryBus);
    } else {
      gDoubleGain.connect(instChannels.guitar);
    }

    const guitarAmp = {
      preGain: gPreGain,
      shaper1: gShaper1,
      stageDrive: gStageDrive,
      shaper2: gShaper2,
      hp: gHp,
      bodyEq: gBodyEq,
      midEq: gMidEq,
      presEq: gPresEq,
      cabLp: gCabLp,
      outGain: gOutGain,
      doubleGain: gDoubleGain,
      pickInput: gPickFilter
    };
    this._applyGuitarPresetToAmp(guitarAmp, this.guitarTone);
    instFxInputs.guitar = gPreGain;

    // 3. Bass: True 4th-Order Linkwitz-Riley Parallel Bi-Amp (0-deg in-phase @ 140 Hz — zero sub cancellation!)
    const bInput = ctx.createGain();
    bInput.gain.value = 1.0;

    // Clean Sub Fundamental Path (2x cascaded 12 dB/oct LP @ 140 Hz, Q=0.7071 -> LR4)
    const bSubLp1 = ctx.createBiquadFilter();
    bSubLp1.type = 'lowpass';
    bSubLp1.frequency.value = 140;
    bSubLp1.Q.value = 0.7071;
    const bSubLp2 = ctx.createBiquadFilter();
    bSubLp2.type = 'lowpass';
    bSubLp2.frequency.value = 140;
    bSubLp2.Q.value = 0.7071;
    const bSubGain = ctx.createGain();
    bInput.connect(bSubLp1);
    bSubLp1.connect(bSubLp2);
    bSubLp2.connect(bSubGain);
    bSubGain.connect(instChannels.bass);

    // Saturated Mid/Clank Path (2x cascaded 12 dB/oct HP @ 140 Hz, Q=0.7071 -> LR4 in-phase with Sub!)
    const bMidHp1 = ctx.createBiquadFilter();
    bMidHp1.type = 'highpass';
    bMidHp1.frequency.value = 140;
    bMidHp1.Q.value = 0.7071;
    const bMidHp2 = ctx.createBiquadFilter();
    bMidHp2.type = 'highpass';
    bMidHp2.frequency.value = 140;
    bMidHp2.Q.value = 0.7071;
    const bPreGain = ctx.createGain();
    const bShaper = ctx.createWaveShaper();
    bShaper.oversample = '2x';
    const bClankEq = ctx.createBiquadFilter();
    bClankEq.type = 'peaking';
    bClankEq.Q.value = 1.3;
    const bLp = ctx.createBiquadFilter();
    bLp.type = 'lowpass';
    bLp.Q.value = 0.85;
    const bGritOutGain = ctx.createGain();

    bInput.connect(bMidHp1);
    bMidHp1.connect(bMidHp2);
    bMidHp2.connect(bPreGain);
    bPreGain.connect(bShaper);
    bShaper.connect(bClankEq);
    bClankEq.connect(bLp);
    bLp.connect(bGritOutGain);
    bGritOutGain.connect(instChannels.bass);

    const bassAmp = {
      subGain: bSubGain,
      preGain: bPreGain,
      shaper: bShaper,
      clankEq: bClankEq,
      lp: bLp,
      gritOutGain: bGritOutGain
    };
    this._applyBassPresetToAmp(bassAmp, this.bassTone);
    instFxInputs.bass = bInput;

    // 4. Vocals: Warm Chest Fundamental Path (LP 420 Hz) + Natural Vowel Formant Bank (no telephone thinness!)
    const vocalIn = ctx.createGain();
    vocalIn.gain.value = 1.0;
    const vChestLp = ctx.createBiquadFilter();
    vChestLp.type = 'lowpass';
    vChestLp.frequency.value = 420;
    const vChestGain = ctx.createGain();
    vChestGain.gain.value = 0.62;
    vocalIn.connect(vChestLp);
    vChestLp.connect(vChestGain);
    vChestGain.connect(instChannels.vocals);
    for (const [freq, q, g] of [[580, 2.2, 0.90], [1160, 2.4, 0.78], [2600, 2.3, 0.56]]) {
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.value = freq;
      bp.Q.value = q;
      const fg = ctx.createGain();
      fg.gain.value = g;
      vocalIn.connect(bp);
      bp.connect(fg);
      fg.connect(instChannels.vocals);
    }
    instFxInputs.vocals = vocalIn;

    // 5. Strings: Warm Bowed Cinematic Ensemble (LP 2850 Hz avoids harsh 80s organ spikes!)
    const strHp = ctx.createBiquadFilter();
    strHp.type = 'highpass';
    strHp.frequency.value = 185;
    const strLp = ctx.createBiquadFilter();
    strLp.type = 'lowpass';
    strLp.frequency.value = 2850;
    strLp.Q.value = 0.65;
    strHp.connect(strLp);
    strLp.connect(instChannels.strings);

    const strDelL = ctx.createDelay(0.05);
    strDelL.delayTime.value = 0.013;
    const strDelR = ctx.createDelay(0.05);
    strDelR.delayTime.value = 0.021;
    const strLfo = ctx.createOscillator();
    strLfo.type = 'sine';
    strLfo.frequency.value = 0.52;
    const strDepthL = ctx.createGain();
    strDepthL.gain.value = 0.0022;
    const strDepthR = ctx.createGain();
    strDepthR.gain.value = -0.0022;
    strLfo.connect(strDepthL);
    strLfo.connect(strDepthR);
    strDepthL.connect(strDelL.delayTime);
    strDepthR.connect(strDelR.delayTime);
    strLfo.start(0);

    const strWetL = ctx.createGain();
    strWetL.gain.value = 0.22;
    const strWetR = ctx.createGain();
    strWetR.gain.value = 0.22;
    strLp.connect(strDelL);
    strLp.connect(strDelR);
    strDelL.connect(strWetL);
    strDelR.connect(strWetR);
    if (typeof ctx.createStereoPanner === 'function') {
      const spL = ctx.createStereoPanner();
      spL.pan.value = -0.45;
      const spR = ctx.createStereoPanner();
      spR.pan.value = 0.65;
      strWetL.connect(spL);
      strWetR.connect(spR);
      spL.connect(synthDryBus);
      spR.connect(synthDryBus);
    } else {
      strWetL.connect(instChannels.strings);
      strWetR.connect(instChannels.strings);
    }
    instFxInputs.strings = strHp;

    // 6. Brass: Warm Horn Mid-Resonance + Subtle Tube Saturation (real brassy sheen!)
    const brassMid = ctx.createBiquadFilter();
    brassMid.type = 'peaking';
    brassMid.frequency.value = 680;
    brassMid.Q.value = 1.1;
    brassMid.gain.value = 2.8;
    const brassWarm = ctx.createWaveShaper();
    brassWarm.curve = this._makeTubeCurve(1.9, 0.09);
    const brassLp = ctx.createBiquadFilter();
    brassLp.type = 'lowpass';
    brassLp.frequency.value = 3900;
    brassLp.Q.value = 1.35;
    brassMid.connect(brassWarm);
    brassWarm.connect(brassLp);
    brassLp.connect(instChannels.brass);
    instFxInputs.brass = brassMid;

    // 7. Woodwind: Airy Flute Filter + Subtle Breath-Air Filter Bus
    const wwLp = ctx.createBiquadFilter();
    wwLp.type = 'lowpass';
    wwLp.frequency.value = 4800;
    wwLp.connect(instChannels.woodwind);
    instFxInputs.woodwind = wwLp;

    const wwAirFilter = ctx.createBiquadFilter();
    wwAirFilter.type = 'bandpass';
    wwAirFilter.frequency.value = 2750;
    wwAirFilter.Q.value = 2.0;
    wwAirFilter.connect(wwLp);
    extraInputs.woodwindAir = wwAirFilter;

    // 8. Synth: Controlled Smooth Lead/Pad Filter (avoids blaring accordion chords on rock drops!)
    const synLp = ctx.createBiquadFilter();
    synLp.type = 'lowpass';
    synLp.frequency.value = 3400;
    synLp.Q.value = 0.9;
    synLp.connect(instChannels.synth);
    const synDel = ctx.createDelay(0.03);
    synDel.delayTime.value = 0.0085;
    const synWet = ctx.createGain();
    synWet.gain.value = 0.18;
    synLp.connect(synDel);
    synDel.connect(synWet);
    if (typeof ctx.createStereoPanner === 'function') {
      const synPan = ctx.createStereoPanner();
      synPan.pan.value = -0.42;
      synWet.connect(synPan);
      synPan.connect(synthDryBus);
    } else {
      synWet.connect(instChannels.synth);
    }
    instFxInputs.synth = synLp;

    // 9. Drums: Kick Beater Click + Warm Saturation, Snare Crack, Metallic Cymbal Resonance
    const kickDrive = ctx.createWaveShaper();
    kickDrive.curve = this._makeTubeCurve(1.8, 0.05);
    kickDrive.connect(instChannels.drums);

    const kickClickBp = ctx.createBiquadFilter();
    kickClickBp.type = 'bandpass';
    kickClickBp.frequency.value = 2400;
    kickClickBp.Q.value = 1.5;
    kickClickBp.connect(instChannels.drums);

    const snareHp = ctx.createBiquadFilter();
    snareHp.type = 'highpass';
    snareHp.frequency.value = 1450;
    const snareBody = ctx.createBiquadFilter();
    snareBody.type = 'peaking';
    snareBody.frequency.value = 2600;
    snareBody.Q.value = 1.2;
    snareBody.gain.value = 3.2;
    const snareShelf = ctx.createBiquadFilter();
    snareShelf.type = 'highshelf';
    snareShelf.frequency.value = 5200;
    snareShelf.gain.value = 3.5;
    snareHp.connect(snareBody);
    snareBody.connect(snareShelf);
    snareShelf.connect(instChannels.drums);

    const cymbalMetal = ctx.createBiquadFilter();
    cymbalMetal.type = 'peaking';
    cymbalMetal.frequency.value = 7600;
    cymbalMetal.Q.value = 2.2;
    cymbalMetal.gain.value = 4.2;
    cymbalMetal.connect(instChannels.drums);

    const hatHp = ctx.createBiquadFilter();
    hatHp.type = 'highpass';
    hatHp.frequency.value = 7400;
    hatHp.connect(cymbalMetal);

    const rideHp = ctx.createBiquadFilter();
    rideHp.type = 'highpass';
    rideHp.frequency.value = 5400;
    rideHp.connect(cymbalMetal);

    const crashHp = ctx.createBiquadFilter();
    crashHp.type = 'highpass';
    crashHp.frequency.value = 3900;
    crashHp.connect(cymbalMetal);

    const drumFxInputs = {
      kick: kickDrive,
      kickClick: kickClickBp,
      snare: snareHp,
      hihat: hatHp,
      ride: rideHp,
      crash: crashHp,
      direct: instChannels.drums
    };

    const waves = {
      piano: this._buildPianoWave(ctx),
      guitar: this._buildGuitarWave(ctx),
      bass: this._buildBassWave(ctx),
      strings: this._buildStringsWave(ctx),
      synth: this._buildSynthWave(ctx),
      brass: this._buildBrassWave(ctx)
    };

    const len = ctx.sampleRate;
    const noiseBuffer = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = noiseBuffer.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;

    return {
      synthDryBus,
      synthComp,
      reverbSend,
      reverbNode,
      instChannels,
      instFxInputs,
      extraInputs,
      drumFxInputs,
      guitarAmp,
      bassAmp,
      waves,
      noiseBuffer
    };
  }

  ensureCtx() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();

      // Master bus + gentle transparent safety limiter (AI stems connect directly here — 0 coloration!)
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.masterMuted ? 0.0 : this.masterVolume;
      this.masterLimiter = this.ctx.createDynamicsCompressor();
      this.masterLimiter.threshold.value = -2.5;
      this.masterLimiter.knee.value = 8;
      this.masterLimiter.ratio.value = 4.0;
      this.masterLimiter.attack.value = 0.004;
      this.masterLimiter.release.value = 0.12;
      this.masterGain.connect(this.masterLimiter);
      this.masterLimiter.connect(this.ctx.destination);

      const g = this._createStudioSynthGraph(this.ctx, this.masterGain);
      this.liveGraph = g;
      this.synthDryBus = g.synthDryBus;
      this.synthComp = g.synthComp;
      this.reverbSend = g.reverbSend;
      this.reverbNode = g.reverbNode;
      this.instChannels = g.instChannels;
      this.instFxInputs = g.instFxInputs;
      this.drumFxInputs = g.drumFxInputs;
      this.guitarAmp = g.guitarAmp;
      this.bassAmp = g.bassAmp;
      this.pianoWave = g.waves.piano;
      this.guitarWave = g.waves.guitar;
      this.bassWave = g.waves.bass;
      this.stringsWave = g.waves.strings;
      this.synthWave = g.waves.synth;
      this.brassWave = g.waves.brass;
      this.noiseBuffer = g.noiseBuffer;
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  _instOut(id) {
    return (this.instFxInputs && this.instFxInputs[id]) || (this.instChannels && this.instChannels[id]) || this.masterGain;
  }

  getCompressorReductionDb() {
    return this.synthComp && Number.isFinite(this.synthComp.reduction) ? this.synthComp.reduction : 0;
  }

  setSongTimeProvider(fn) {
    this.voiceDiag.currentSongTimeFn = typeof fn === 'function' ? fn : null;
  }

  resetVoiceDiagnostics() {
    this.voiceDiag.startedAtMs = Date.now();
    this.voiceDiag.totalVoicesStarted = 0;
    this.voiceDiag.peakActiveVoices = 0;
    this.voiceDiag.totalSteals = 0;
    this.voiceDiag.sustainedSteals = 0;
    this.voiceDiag.releaseSteals = 0;
    this.voiceDiag.stealsByInst = {};
    this.voiceDiag.perSecond.clear();
  }

  _getVoiceDiagBucket(songSec) {
    const key = Math.max(0, Math.floor(Number.isFinite(songSec) ? songSec : 0));
    let b = this.voiceDiag.perSecond.get(key);
    if (!b) {
      b = {
        sec: key,
        activePeak: 0,
        activeSum: 0,
        samples: 0,
        stealsTotal: 0,
        stealsSustained: 0,
        stealsRelease: 0,
        stealsByInst: {}
      };
      this.voiceDiag.perSecond.set(key, b);
      // Keep bounded to most recent 600 song seconds
      if (this.voiceDiag.perSecond.size > 600) {
        const oldestKey = this.voiceDiag.perSecond.keys().next().value;
        this.voiceDiag.perSecond.delete(oldestKey);
      }
    }
    return b;
  }

  getVoiceDiagnostics(windowStartSec = null, windowEndSec = null) {
    const ctx = this.ctx;
    const baseLatencyMs = ctx && Number.isFinite(ctx.baseLatency) ? Number((ctx.baseLatency * 1000).toFixed(2)) : null;
    const outputLatencyMs = ctx && Number.isFinite(ctx.outputLatency) ? Number((ctx.outputLatency * 1000).toFixed(2)) : null;
    const rows = Array.from(this.voiceDiag.perSecond.values())
      .filter((b) => (windowStartSec === null || b.sec >= windowStartSec) && (windowEndSec === null || b.sec <= windowEndSec))
      .sort((a, b) => a.sec - b.sec)
      .map((b) => ({
        sec: b.sec,
        activePeak: b.activePeak,
        activeAvg: b.samples > 0 ? Number((b.activeSum / b.samples).toFixed(2)) : 0,
        stealsTotal: b.stealsTotal,
        stealsSustained: b.stealsSustained,
        stealsRelease: b.stealsRelease,
        stealsByInst: { ...b.stealsByInst }
      }));
    return {
      isMobile: this.isMobile,
      maxVoices: this.maxVoices,
      currentActiveVoices: this.activeVoices.length,
      peakActiveVoices: this.voiceDiag.peakActiveVoices,
      totalVoicesStarted: this.voiceDiag.totalVoicesStarted,
      totalSteals: this.voiceDiag.totalSteals,
      sustainedSteals: this.voiceDiag.sustainedSteals,
      releaseSteals: this.voiceDiag.releaseSteals,
      stealsByInst: { ...this.voiceDiag.stealsByInst },
      sampleRate: ctx ? ctx.sampleRate : null,
      audioState: ctx ? ctx.state : 'uninitialized',
      baseLatencyMs,
      outputLatencyMs,
      perSecond: rows
    };
  }

  /**
   * Registers an active synth voice with release-first voice stealing (never prematurely steals
   * a held long note when already-releasing voices are available), per-second steal/voice
   * telemetry (sustained vs release-tail), de-clicked fade-out, and explicit `.disconnect()`.
   */
  _registerVoice(src, gain, stopAt, extraNodes = null, noteOffAt = stopAt, instId = 'unknown') {
    const ctx = this.ctx;
    const now = ctx ? ctx.currentTime : 0;
    const songSec = this.voiceDiag.currentSongTimeFn ? this.voiceDiag.currentSongTimeFn() : 0;
    const bucket = this._getVoiceDiagBucket(songSec);

    // Purge already-finished entries first
    for (let i = this.activeVoices.length - 1; i >= 0; i--) {
      if (this.activeVoices[i].stopAt <= now) {
        this.activeVoices.splice(i, 1);
      }
    }

    // Voice stealing: prefer voices already past noteOffAt (in release tail), else oldest
    while (this.activeVoices.length >= this.maxVoices) {
      let stealIdx = this.activeVoices.findIndex((v) => v.noteOffAt <= now);
      const isReleaseTail = stealIdx !== -1;
      if (stealIdx === -1) stealIdx = 0;
      const [victim] = this.activeVoices.splice(stealIdx, 1);
      if (victim) {
        this.voiceDiag.totalSteals++;
        bucket.stealsTotal++;
        if (isReleaseTail) {
          this.voiceDiag.releaseSteals++;
          bucket.stealsRelease++;
        } else {
          this.voiceDiag.sustainedSteals++;
          bucket.stealsSustained++;
        }
        const vInst = victim.instId || 'unknown';
        this.voiceDiag.stealsByInst[vInst] = (this.voiceDiag.stealsByInst[vInst] || 0) + 1;
        bucket.stealsByInst[vInst] = (bucket.stealsByInst[vInst] || 0) + 1;
        victim.steal();
      }
    }

    let cleaned = false;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      try { src.onended = null; } catch (_) {}
      try { src.disconnect(); } catch (_) {}
      try { gain.disconnect(); } catch (_) {}
      if (extraNodes) {
        for (let i = 0; i < extraNodes.length; i++) {
          try { extraNodes[i].disconnect(); } catch (_) {}
        }
      }
      const idx = this.activeVoices.indexOf(entry);
      if (idx !== -1) this.activeVoices.splice(idx, 1);
    };

    const entry = {
      instId,
      stopAt,
      noteOffAt,
      steal: () => {
        if (cleaned) return;
        const t = this.ctx ? this.ctx.currentTime : 0;
        try {
          // De-click hold: NEVER snap gain back to an earlier scheduled automation point!
          if (typeof gain.gain.cancelAndHoldAtTime === 'function') {
            gain.gain.cancelAndHoldAtTime(t);
          } else {
            const curVal = Math.max(0.0001, Number.isFinite(gain.gain.value) ? gain.gain.value : 0.0001);
            gain.gain.cancelScheduledValues(t);
            gain.gain.setValueAtTime(curVal, t);
          }
          gain.gain.linearRampToValueAtTime(0.0001, t + 0.012);
          src.stop(t + 0.022);
        } catch (_) {
          cleanup();
        }
      }
    };

    src.onended = cleanup;
    this.activeVoices.push(entry);
    this.voiceDiag.totalVoicesStarted++;
    const curActive = this.activeVoices.length;
    if (curActive > this.voiceDiag.peakActiveVoices) this.voiceDiag.peakActiveVoices = curActive;
    if (curActive > bucket.activePeak) bucket.activePeak = curActive;
    bucket.activeSum += curActive;
    bucket.samples++;
  }

  stopAllSynthVoices() {
    const voices = this.activeVoices.splice(0, this.activeVoices.length);
    for (let i = 0; i < voices.length; i++) {
      voices[i].steal();
    }
  }

  _makeDistortionCurve(amount) {
    const n = 256;
    const curve = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = (i * 2) / n - 1;
      curve[i] = ((3 + amount) * x * 20 * (Math.PI / 180)) / (Math.PI + amount * Math.abs(x));
    }
    return curve;
  }

  _midiToFreq(midi) {
    return 440 * Math.pow(2, (midi - 69) / 12);
  }

  attachVideoElement(videoEl) {
    const ctx = this.ensureCtx();
    if (!this.videoSourceNode) {
      this.videoSourceNode = ctx.createMediaElementSource(videoEl);
      this.streamAnalyser = ctx.createAnalyser();
      this.streamAnalyser.fftSize = 1024;
      this.videoSourceNode.connect(this.streamAnalyser);
      this.streamAnalyser.connect(this.masterGain);
    }
    return this.streamAnalyser;
  }

  stopAllExternal(hiddenVideo) {
    this.stopAllSynthVoices();
    if (this.audioSource) {
      try { this.audioSource.stop(); } catch (_) {}
      try { this.audioSource.disconnect(); } catch (_) {}
      this.audioSource = null;
    }
    if (this.stemNodes) {
      for (const node of Object.values(this.stemNodes)) {
        try { node.src.stop(); } catch (_) {}
        try { node.src.disconnect(); } catch (_) {}
        try { node.gain.disconnect(); } catch (_) {}
      }
      this.stemNodes = null;
    }
    if (this.sf2StemNodes) {
      for (const node of Object.values(this.sf2StemNodes)) {
        try { node.src.stop(); } catch (_) {}
        try { node.src.disconnect(); } catch (_) {}
        try { node.gain.disconnect(); } catch (_) {}
      }
      this.sf2StemNodes = null;
    }
    if (hiddenVideo && !hiddenVideo.paused) {
      hiddenVideo.pause();
    }
  }

  /**
   * Explicitly stops all active sources and drops all decoded PCM AudioBuffers before switching
   * or importing a new song, preventing Android WebView OOM crashes (reclaims hundreds of MB).
   */
  releaseAudioBuffers(hiddenVideo) {
    this.stopAllExternal(hiddenVideo);
    if (this.stemBuffers) {
      for (const key of Object.keys(this.stemBuffers)) {
        this.stemBuffers[key] = null;
      }
      this.stemBuffers = null;
    }
    this.releaseSf2StemBuffers();
    this.audioBuffer = null;
  }

  releaseSf2StemBuffers(onlyInstId = null) {
    if (!this.sf2StemBuffers) return;
    if (onlyInstId) {
      this.sf2StemBuffers[onlyInstId] = null;
      if (this.sf2StemNodes && this.sf2StemNodes[onlyInstId]) {
        try { this.sf2StemNodes[onlyInstId].src.stop(); } catch (_) {}
        try { this.sf2StemNodes[onlyInstId].src.disconnect(); } catch (_) {}
        try { this.sf2StemNodes[onlyInstId].gain.disconnect(); } catch (_) {}
        delete this.sf2StemNodes[onlyInstId];
      }
      return;
    }
    for (const key of Object.keys(this.sf2StemBuffers)) {
      this.sf2StemBuffers[key] = null;
    }
    this.sf2StemBuffers = null;
  }

  setSf2StemBuffer(instId, audioBuffer) {
    if (!this.sf2StemBuffers) this.sf2StemBuffers = {};
    this.sf2StemBuffers[instId] = audioBuffer;
  }

  hasSf2StemBuffer(instId) {
    return !!(this.sf2StemBuffers && this.sf2StemBuffers[instId]);
  }

  /**
   * Resolves the authoritative single audio source for a logical instrument track:
   * - `'stem'`: physical separated AI/DSP stem (only when `sourceMode === 'tauriStems'`)
   * - `'sf2'`: RustySynth per-track SF2 stem (or WebAudio SF2 fallback if stem not rendered)
   * - `'synth'`: built-in lightweight WebAudio synthesizer
   */
  getEffectiveTrackSource(instId, state) {
    const requested = (state && state.trackSources && state.trackSources[instId]) || null;
    if (state && state.sourceMode === 'tauriStems') {
      if (requested === 'stem' || requested === 'sf2' || requested === 'synth') {
        return requested;
      }
      if (state.mixMode === 'synth') return (this.sf2StemBuffers || this.hasActiveSf2()) ? 'sf2' : 'synth';
      return 'stem';
    }
    if (requested === 'sf2' || requested === 'synth') return requested;
    return (this.sf2StemBuffers || this.hasActiveSf2()) ? 'sf2' : 'synth';
  }

  /**
   * Returns true if the AudioClockScheduler should fire real-time notes for `instId`.
   * Guarantees ZERO accidental stacking of physical stem + synth, and ZERO stacking of
   * pre-rendered RustySynth SF2 track stem + real-time WebAudio notes!
   */
  shouldScheduleNoteForTrack(instId, state) {
    if (!state) return false;
    if (state.sourceMode === 'audioBuffer' || state.sourceMode === 'videoStream') return false;
    const isDrumSolo = typeof state.solo === 'string' && state.solo.startsWith('drum:');
    const audible = state.solo
      ? (isDrumSolo ? instId === 'drums' : state.solo === instId)
      : !(state.mute && state.mute[instId]);
    if (!audible) return false;

    const src = this.getEffectiveTrackSource(instId, state);
    if (src === 'stem') {
      // Only allow hybrid synth layer when user explicitly picked legacy hybrid mode
      return state.sourceMode === 'tauriStems' && state.mixMode === 'hybrid';
    }
    if (src === 'sf2') {
      // If RustySynth pre-rendered WAV stem for this track is loaded, it plays via sf2StemNodes (0 real-time note scheduling!)
      if (this.hasSf2StemBuffer(instId)) return false;
      // Otherwise fall back to real-time WebAudio SF2 / lightweight synth
      return true;
    }
    return src === 'synth';
  }

  /**
   * Starts physical AI stems AND pre-rendered RustySynth SF2 per-track stems synchronized
   * on the exact same AudioContext anchor timestamp; returns `anchorCtxTime`.
   */
  startExternal(sourceMode, offset, playbackRate, state, hiddenVideo) {
    this.stopAllExternal(hiddenVideo);
    this.playbackRate = playbackRate;
    const safeOffset = Math.max(0, offset);
    const ctx = this.ensureCtx();
    const anchorNow = ctx.currentTime + 0.025;
    this.startOffset = safeOffset;
    this.startCtxTime = anchorNow;

    if (sourceMode === 'tauriStems' && this.stemBuffers) {
      const nodes = {};
      for (const [stemKey, buf] of Object.entries(this.stemBuffers)) {
        if (!buf) continue;
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.playbackRate.setValueAtTime(playbackRate, anchorNow);
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(this._computeStemGain(stemKey, state), anchorNow);
        src.connect(gain);
        gain.connect(this.masterGain);
        if (safeOffset < buf.duration) {
          src.start(anchorNow, safeOffset);
        }
        nodes[stemKey] = { src, gain };
      }
      this.stemNodes = nodes;
    } else if (sourceMode === 'audioBuffer' && this.audioBuffer) {
      const src = ctx.createBufferSource();
      src.buffer = this.audioBuffer;
      src.playbackRate.setValueAtTime(playbackRate, anchorNow);
      src.connect(this.masterGain);
      if (safeOffset < this.audioBuffer.duration) {
        src.start(anchorNow, safeOffset);
      }
      this.audioSource = src;
    } else if (sourceMode === 'videoStream' && hiddenVideo) {
      hiddenVideo.playbackRate = playbackRate;
      hiddenVideo.currentTime = safeOffset;
      hiddenVideo.play().catch(() => {});
    }

    // Start pre-rendered RustySynth SF2 per-track stems locked to the exact same `anchorNow`!
    if ((sourceMode === 'tauriStems' || sourceMode === 'synth') && this.sf2StemBuffers) {
      const sf2Nodes = {};
      for (const [instId, buf] of Object.entries(this.sf2StemBuffers)) {
        if (!buf) continue;
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.playbackRate.setValueAtTime(playbackRate, anchorNow);
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(this._computeSf2StemGain(instId, state), anchorNow);
        src.connect(gain);
        gain.connect(this.masterGain);
        if (safeOffset < buf.duration) {
          src.start(anchorNow, safeOffset);
        }
        sf2Nodes[instId] = { src, gain };
      }
      this.sf2StemNodes = sf2Nodes;
    }

    return anchorNow;
  }

  getExternalPlaybackTime(sourceMode, hiddenVideo, fallbackTime) {
    if (sourceMode === 'videoStream' && hiddenVideo) {
      return hiddenVideo.currentTime || 0;
    }
    if (this.ctx) {
      const elapsed = Math.max(0, this.ctx.currentTime - this.startCtxTime);
      return this.startOffset + elapsed * this.playbackRate;
    }
    return fallbackTime;
  }

  _computeSf2StemGain(instId, state) {
    if (!state) return 0;
    if (this.getEffectiveTrackSource(instId, state) !== 'sf2') return 0;
    const isDrumSolo = typeof state.solo === 'string' && state.solo.startsWith('drum:');
    const audible = state.solo
      ? (isDrumSolo ? instId === 'drums' : state.solo === instId)
      : !(state.mute && state.mute[instId]);
    if (!audible) return 0;
    return state.volumes && state.volumes[instId] !== undefined ? state.volumes[instId] : 1.0;
  }

  _computeStemGain(stemKey, state) {
    if (!state || state.sourceMode !== 'tauriStems') return 0;
    const isDrumSolo = typeof state.solo === 'string' && state.solo.startsWith('drum:');
    const isAudible = (id) => {
      if (state.solo) {
        if (isDrumSolo) return id === 'drums';
        return state.solo === id;
      }
      return !(state.mute && state.mute[id]);
    };
    const vol = (id) => (state.volumes && state.volumes[id] !== undefined ? state.volumes[id] : 1.0);
    const mixScale = state.mixMode === 'hybrid' ? 0.85 : 1.0;

    // Physical DrumSep kit sub-stems: kick / snare / hihat / drums_other
    if (stemKey === 'kick' || stemKey === 'snare' || stemKey === 'hihat' || stemKey === 'drums_other') {
      if (this.getEffectiveTrackSource('drums', state) !== 'stem') return 0;
      const subMute = (state.drumSubMute && state.drumSubMute[stemKey]) || false;
      let audible;
      if (state.solo) {
        if (state.solo === 'drums') audible = !subMute;
        else if (isDrumSolo) audible = state.solo === `drum:${stemKey}`;
        else audible = false;
      } else {
        audible = !(state.mute && state.mute.drums) && !subMute;
      }
      return audible ? vol('drums') * mixScale : 0;
    }

    // Shared physical `other` stem: strings / brass / woodwind / synth share ONE physical audio track.
    // Play it AT MOST ONCE using the max volume of audible tracks routed to `'stem'`, and NEVER when
    // all populated tracks in this group are routed to `'sf2'` or `'synth'`!
    if (stemKey === 'other') {
      if (isDrumSolo) return 0;
      const subIds = ['strings', 'brass', 'woodwind', 'synth'];
      const populated = subIds.filter((id) => state.notes && Array.isArray(state.notes[id]) && state.notes[id].length > 0);
      const effectiveIds = populated.length > 0 ? populated : ['synth'];
      let maxVol = 0;
      let anyStemAudible = false;
      for (const id of effectiveIds) {
        if (this.getEffectiveTrackSource(id, state) === 'stem' && isAudible(id)) {
          anyStemAudible = true;
          const v = vol(id);
          if (v > maxVol) maxVol = v;
        }
      }
      return anyStemAudible ? maxVol * mixScale : 0;
    }

    if (this.getEffectiveTrackSource(stemKey, state) !== 'stem') return 0;
    return isAudible(stemKey) ? vol(stemKey) * mixScale : 0;
  }

  /**
   * Live real-time Mute / Solo / Volume / Source update on BOTH AI stems & RustySynth SF2 track stems
   * with zero re-rendering and zero glitching!
   */
  updateLiveStemGains(state) {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    if (this.stemNodes) {
      for (const [stemKey, node] of Object.entries(this.stemNodes)) {
        const target = this._computeStemGain(stemKey, state);
        node.gain.gain.cancelScheduledValues(now);
        node.gain.gain.setTargetAtTime(target, now, 0.018);
      }
    }
    if (this.sf2StemNodes) {
      for (const [instId, node] of Object.entries(this.sf2StemNodes)) {
        const target = this._computeSf2StemGain(instId, state);
        node.gain.gain.cancelScheduledValues(now);
        node.gain.gain.setTargetAtTime(target, now, 0.018);
      }
    }
  }

  /**
   * RipX-style instant single-note original-audio harmonic audition (works 100% offline on Android & PC!).
   * Slices the target note's exact time span from its real separated stem and isolates its
   * fundamental + 2nd..4th harmonics through a narrow comb-bandpass bank.
   */
  auditionNoteFromStem(instId, note) {
    const stemMap = {
      piano: 'piano',
      guitar: 'guitar',
      bass: 'bass',
      vocals: 'vocals',
      strings: 'other',
      brass: 'other',
      woodwind: 'other',
      synth: 'other',
      drums: 'drums'
    };
    let stemKey = stemMap[instId] || 'other';
    if (instId === 'drums' && this.stemBuffers) {
      const t = note.type || '';
      if ((t === 'kick' || t === 'snare' || t === 'hihat') && this.stemBuffers[t]) {
        stemKey = t;
      } else if (this.stemBuffers.drums_other) {
        stemKey = 'drums_other';
      }
    }
    const buf = this.stemBuffers && this.stemBuffers[stemKey];
    if (!buf) {
      // Fallback to upgraded studio synth on pure MIDI / Demo songs
      this.playNote(instId, note, 1.0);
      return false;
    }

    const ctx = this.ensureCtx();
    const now = ctx.currentTime + 0.008;
    const startSec = Math.max(0, Math.min(buf.duration - 0.05, Number(note.time || 0)));
    const dur = Math.max(0.14, Math.min(2.2, Number(note.duration || 0.35), buf.duration - startSec));

    const src = ctx.createBufferSource();
    src.buffer = buf;

    const env = ctx.createGain();
    const fade = Math.min(0.018, dur * 0.25);
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(1.05, now + fade);
    env.gain.setValueAtTime(1.0, now + Math.max(fade, dur - fade));
    env.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.03);

    const cleanupNodes = [env];
    if (instId === 'drums') {
      src.connect(env);
      env.connect(this.masterGain);
    } else {
      const f0 = this._midiToFreq(note.midi || 60);
      const combSum = ctx.createGain();
      combSum.gain.value = 1.0;
      cleanupNodes.push(combSum);

      // Isolate fundamental + harmonics 2..8 (up to 5.5 kHz) so distorted electric guitar,
      // vocals & synths keep their full upper-harmonic crunch & brilliance during RipX audition!
      const isRichTimbre = instId === 'guitar' || instId === 'synth' || instId === 'vocals' || instId === 'brass';
      const harmonicWeights = isRichTimbre
        ? [1.0, 0.80, 0.68, 0.54, 0.38, 0.28, 0.20, 0.14]
        : [1.0, 0.74, 0.50, 0.34, 0.22, 0.14];
      for (let h = 0; h < harmonicWeights.length; h++) {
        const fh = f0 * (h + 1);
        if (fh > 6500) break;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = fh;
        bp.Q.value = h === 0 ? 10.0 : (h <= 3 ? 12.0 : 14.0);
        const hg = ctx.createGain();
        hg.gain.value = harmonicWeights[h] * 1.25;
        src.connect(bp);
        bp.connect(hg);
        hg.connect(combSum);
        cleanupNodes.push(bp, hg);
      }

      // Natural stem context preserves pick transients, distorted grit & realistic air
      const dryTap = ctx.createGain();
      dryTap.gain.value = isRichTimbre ? 0.36 : 0.24;
      src.connect(dryTap);
      dryTap.connect(combSum);
      cleanupNodes.push(dryTap);

      combSum.connect(env);
      env.connect(this.masterGain);
    }

    src.onended = () => {
      try { src.disconnect(); } catch (_) {}
      for (let i = 0; i < cleanupNodes.length; i++) {
        try { cleanupNodes[i].disconnect(); } catch (_) {}
      }
    };
    src.start(now, startSec, dur + 0.04);
    return true;
  }

  // ===========================================================================
  // STUDIO 9-INSTRUMENT WEB AUDIO SYNTHESIZER (WITH PITCH-CURVE BENDS & IR AMP)
  // Live voices feed into shared global per-instrument FX chains with voice-stealing;
  // OfflineAudioContext WAV export shares the exact same voice scheduler!
  // ===========================================================================
  _applyPitchCurve(osc, baseMidi, startAt, dur, pitchCurve, rate = 1.0, vibratoCents = 0) {
    const safeRate = Math.max(0.25, Number(rate) || 1.0);
    let appliedCurve = false;
    if (Array.isArray(pitchCurve) && pitchCurve.length >= 2) {
      let maxAbs = 0;
      for (let i = 0; i < pitchCurve.length; i++) {
        const pt = pitchCurve[i];
        if (pt && pt.length >= 2 && Number.isFinite(pt[1])) {
          const a = Math.abs(pt[1]);
          if (a > maxAbs) maxAbs = a;
        }
      }
      if (maxAbs >= 0.05) {
        appliedCurve = true;
        let prevT = startAt;
        for (let i = 0; i < pitchCurve.length; i++) {
          const pt = pitchCurve[i];
          if (!pt || pt.length < 2) continue;
          const dt = Math.max(0, Number(pt[0]) || 0) / safeRate;
          const off = Math.max(-12, Math.min(12, Number(pt[1]) || 0));
          const t = startAt + Math.min(dur, dt);
          const hz = Math.max(24, Math.min(14000, this._midiToFreq(baseMidi + off)));
          if (i === 0 && dt <= 0.015) {
            osc.frequency.setValueAtTime(hz, startAt);
          } else if (t > prevT + 0.004) {
            osc.frequency.linearRampToValueAtTime(hz, t);
            prevT = t;
          }
        }
      }
    }
    // Zero-node natural vibrato on sustained notes that lack an external transcribed bend curve
    if (!appliedCurve && vibratoCents > 0 && dur >= 0.48) {
      const vibRate = 5.2;
      const delaySec = 0.16;
      const stepSec = 0.048;
      let prevT = startAt + delaySec;
      osc.frequency.setValueAtTime(this._midiToFreq(baseMidi), prevT);
      for (let dt = delaySec + stepSec; dt < dur - 0.03; dt += stepSec) {
        const depth = Math.min(1.0, (dt - delaySec) / 0.25) * (vibratoCents / 100.0);
        const offSemi = Math.sin(2 * Math.PI * vibRate * (dt - delaySec)) * depth;
        osc.frequency.linearRampToValueAtTime(this._midiToFreq(baseMidi + offSemi), startAt + dt);
      }
    }
  }

  /**
   * Sanitizes erratic SFX/drum-fill pitch curves (especially cached pre-v2.6 synth partials
   * where sub-bass impacts/noise bursts produced wild zig-zag laser glides!).
   * Preserves genuine smooth sirens, guitar bends, and vocal slides 100%.
   */
  _sanitizePitchCurve(instId, baseMidi, dur, curve) {
    if (!Array.isArray(curve) || curve.length < 2) {
      return { curve: null, gainMul: 1.0 };
    }
    const offs = [];
    for (let i = 0; i < curve.length; i++) {
      const pt = curve[i];
      if (pt && pt.length >= 2 && Number.isFinite(Number(pt[1]))) {
        offs.push(Number(pt[1]));
      }
    }
    if (offs.length < 2) return { curve: null, gainMul: 1.0 };
    const lo = Math.min(...offs);
    const hi = Math.max(...offs);
    const span = hi - lo;
    let totalPath = 0;
    let maxStep = 0;
    let reversals = 0;
    let lastDir = 0;
    for (let i = 1; i < offs.length; i++) {
      const dp = offs[i] - offs[i - 1];
      const adp = Math.abs(dp);
      totalPath += adp;
      if (adp > maxStep) maxStep = adp;
      if (adp >= 0.35) {
        const dir = dp > 0 ? 1 : -1;
        if (lastDir !== 0 && dir !== lastDir) reversals++;
        lastDir = dir;
      }
    }
    if (instId === 'synth') {
      const isLowRumbleSweep = (baseMidi + lo < 48) && span >= 1.2;
      const isChaoticZigZag = span >= 1.4 && (maxStep > 3.0 || totalPath > span * 2.25 + 0.8 || reversals > Math.max(2, Math.floor(dur * 2.4)));
      if (isLowRumbleSweep || isChaoticZigZag) {
        // Neutralize cached sub-boom/SFX noise laser artifact cleanly
        return { curve: null, gainMul: 0.22 };
      }
    } else if (maxStep > 4.5 && span > 6.0) {
      // Clamp sudden tracking octave glitches on melodic tracks
      return { curve: null, gainMul: 0.85 };
    }
    return { curve, gainMul: 1.0 };
  }

  _sf2ProgramForInst(instId, overrideProgram = null) {
    if (Number.isInteger(overrideProgram) && overrideProgram >= 0 && overrideProgram <= 127) {
      return overrideProgram;
    }
    if (instId === 'guitar') {
      return this.guitarTone === 'clean' ? 27 : (this.guitarTone === 'high_gain' ? 30 : 29);
    }
    if (instId === 'bass') {
      return this.bassTone === 'picked' ? 34 : (this.bassTone === 'drive' ? 38 : 33);
    }
    return (SF2_INST_CONFIG[instId] && SF2_INST_CONFIG[instId].prog) ?? 0;
  }

  _scheduleNoteOnGraph(ctx, graph, instId, note, volume, startAt, rate = 1.0, isOffline = false, opts = {}) {
    const vel = Math.max(0.01, Math.min(1.3, (note.velocity || 0.7) * Math.max(0, Math.min(1.5, volume))));
    if (vel <= 0.01) return;
    const safeRate = Math.max(0.25, Number(rate) || 1.0);
    const register = (src, gain, stopAt, extra = null, noteOffAt = stopAt) => {
      if (!isOffline) this._registerVoice(src, gain, stopAt, extra, noteOffAt, instId);
    };

    const rawDur = (Number(note.duration) || (instId === 'drums' ? 0.24 : 0.36)) / safeRate;
    const midi = instId === 'drums'
      ? Number(note.midi || drumTypeToMidi(note.type || 'hihat') || 42)
      : Number(note.midi || 60);

    const sanitized = instId === 'drums'
      ? { curve: null, gainMul: 1.0 }
      : this._sanitizePitchCurve(instId, midi, rawDur, note.pitch_curve || null);
    const curve = sanitized.curve;
    const effVel = vel * sanitized.gainMul;
    if (effVel <= 0.012) return;

    // Optional real-time WebAudio SF2 path (bypassed when caller explicitly requests lightweight `'synth'`!)
    const allowWebSf2 = opts.forceBuiltinSynth ? false : (this.useSf2 && this.sf2Player);
    if (allowWebSf2 && graph.instChannels && graph.instChannels[instId]) {
      const cfg = SF2_INST_CONFIG[instId] || SF2_INST_CONFIG.piano;
      const isDrum = instId === 'drums';
      const prog = this._sf2ProgramForInst(instId, opts.program ?? null);
      // No artificial 4.2s cap: preserve 6s/12s+ sustained notes faithfully up to 60s!
      const dur = isDrum ? Math.max(0.10, rawDur) : Math.min(Math.max(rawDur, 0.05), 60.0);
      const ok = this.sf2Player.scheduleNote(ctx, graph.instChannels[instId], {
        bank: cfg.bank,
        program: prog,
        midi,
        velocity: Math.min(1.15, effVel),
        startAt,
        duration: dur,
        gainScale: cfg.gain,
        pitchCurve: curve,
        playbackRate: safeRate,
        registerVoice: register,
        isOffline,
        isDrum
      });
      if (ok) return;
    }

    const allowExtraVoice = isOffline || (!this.isMobile && this.activeVoices.length < this.maxVoices - 6);
    const allowTransient = isOffline || (this.activeVoices.length < this.maxVoices - 4 && effVel >= 0.28);

    if (instId === 'drums') {
      const type = note.type || 'hihat';
      const fx = graph.drumFxInputs;
      const v = Math.max(0.15, effVel);
      if (type === 'kick') {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const stopAt = startAt + 0.32;
        osc.type = 'sine';
        osc.frequency.setValueAtTime(160, startAt);
        osc.frequency.exponentialRampToValueAtTime(44, startAt + 0.105);
        gain.gain.setValueAtTime(0.76 * v, startAt);
        gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
        osc.connect(gain);
        gain.connect(fx.kick || fx.direct);
        register(osc, gain, stopAt);
        osc.start(startAt);
        osc.stop(stopAt);

        // Beater click transient makes kicks audible & punchy even on phone speakers!
        if (allowTransient && fx.kickClick) {
          const click = ctx.createBufferSource();
          click.buffer = graph.noiseBuffer;
          const cg = ctx.createGain();
          const cStop = startAt + 0.016;
          cg.gain.setValueAtTime(0.28 * v, startAt);
          cg.gain.exponentialRampToValueAtTime(0.0001, cStop);
          click.connect(cg);
          cg.connect(fx.kickClick);
          register(click, cg, cStop + 0.004);
          click.start(startAt);
          click.stop(cStop + 0.004);
        }
      } else if (type === 'tom_low' || type === 'tom_high') {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const stopAt = startAt + 0.26;
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(type === 'tom_high' ? 245 : 162, startAt);
        osc.frequency.exponentialRampToValueAtTime(type === 'tom_high' ? 128 : 80, startAt + 0.16);
        gain.gain.setValueAtTime(0.42 * v, startAt);
        gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
        osc.connect(gain);
        gain.connect(fx.direct);
        register(osc, gain, stopAt);
        osc.start(startAt);
        osc.stop(stopAt);
      } else if (type === 'snare') {
        const noise = ctx.createBufferSource();
        noise.buffer = graph.noiseBuffer;
        const ng = ctx.createGain();
        const stopAt = startAt + 0.20;
        ng.gain.setValueAtTime(0.42 * v, startAt);
        ng.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
        noise.connect(ng);
        ng.connect(fx.snare);
        register(noise, ng, stopAt);
        noise.start(startAt);
        noise.stop(stopAt);

        const osc = ctx.createOscillator();
        const og = ctx.createGain();
        const oStop = startAt + 0.14;
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(220, startAt);
        osc.frequency.exponentialRampToValueAtTime(132, startAt + 0.065);
        og.gain.setValueAtTime(0.32 * v, startAt);
        og.gain.exponentialRampToValueAtTime(0.0001, oStop - 0.01);
        osc.connect(og);
        og.connect(fx.direct);
        register(osc, og, oStop);
        osc.start(startAt);
        osc.stop(oStop);
      } else {
        const noise = ctx.createBufferSource();
        noise.buffer = graph.noiseBuffer;
        const dur = type === 'crash' ? 0.92 : type === 'ride' ? 0.42 : 0.085;
        const stopAt = startAt + dur + 0.02;
        const ng = ctx.createGain();
        ng.gain.setValueAtTime((type === 'crash' ? 0.30 : type === 'ride' ? 0.20 : 0.17) * v, startAt);
        ng.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
        noise.connect(ng);
        ng.connect(type === 'crash' ? fx.crash : type === 'ride' ? fx.ride : fx.hihat);
        register(noise, ng, stopAt);
        noise.start(startAt);
        noise.stop(stopAt);
      }
      return;
    }

    const freq = this._midiToFreq(midi);
    const v = Math.max(0.12, effVel);
    const dest = (graph.instFxInputs && graph.instFxInputs[instId]) || graph.instChannels[instId];

    // All melodic instruments below separate natural instrument decay from explicit note-off release
    // at `noteOffAt = startAt + dur` — NEVER prematurely truncating 6s/12s+ long notes!
    if (instId === 'piano') {
      const dur = Math.min(Math.max(rawDur, 0.05), 60.0);
      const osc = ctx.createOscillator();
      if (graph.waves.piano) osc.setPeriodicWave(graph.waves.piano);
      else osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, startAt);

      const gain = ctx.createGain();
      const peak = 0.25 * v;
      // Natural string decay time constant by register (bass strings ring longer than treble)
      const natTau = midi < 52 ? 3.8 : (midi > 76 ? 1.3 : 2.3);
      const noteOffAt = startAt + dur;
      const releaseSec = 0.16;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const levelAtOff = Math.max(0.002, peak * Math.exp(-dur / natTau));

      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + 0.004);
      gain.gain.setTargetAtTime(0.0005, startAt + 0.004, natTau);
      gain.gain.setValueAtTime(levelAtOff, noteOffAt);
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);

      // Subtle wooden felt-hammer strike transient
      if (allowTransient && graph.extraInputs && graph.extraInputs.pianoHammer) {
        const ham = ctx.createBufferSource();
        ham.buffer = graph.noiseBuffer;
        const hg = ctx.createGain();
        const hEnd = startAt + 0.015;
        hg.gain.setValueAtTime(0.09 * v, startAt);
        hg.gain.exponentialRampToValueAtTime(0.0001, hEnd);
        ham.connect(hg);
        hg.connect(graph.extraInputs.pianoHammer);
        register(ham, hg, hEnd + 0.004, null, hEnd);
        ham.start(startAt);
        ham.stop(hEnd + 0.004);
      }
    } else if (instId === 'guitar') {
      const dur = Math.min(Math.max(rawDur, 0.06), 60.0);
      const isHighGain = this.guitarTone === 'high_gain';
      const isCrunch = this.guitarTone === 'crunch';
      const peak = (isHighGain ? 0.44 : (isCrunch ? 0.38 : 0.24)) * v;
      const sustainRatio = isHighGain ? 0.88 : (isCrunch ? 0.78 : 0.46);
      const natTau = isHighGain ? 5.5 : (isCrunch ? 3.8 : 2.2);
      const noteOffAt = startAt + dur;
      const releaseSec = 0.14;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const heldEnd = Math.max(0.002, peak * sustainRatio * Math.exp(-Math.max(0, dur - 0.25) / natTau));

      const osc = ctx.createOscillator();
      if (graph.waves.guitar) osc.setPeriodicWave(graph.waves.guitar);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate, isHighGain || isCrunch ? 10 : 5);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + 0.004);
      const decayPt = startAt + Math.min(0.26, dur * 0.45);
      gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * sustainRatio), decayPt);
      gain.gain.exponentialRampToValueAtTime(heldEnd, Math.max(decayPt + 0.01, noteOffAt));
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);

      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);

      if (allowExtraVoice && (isHighGain || isCrunch)) {
        const osc2 = ctx.createOscillator();
        if (graph.waves.guitar) osc2.setPeriodicWave(graph.waves.guitar);
        else osc2.type = 'sawtooth';
        osc2.detune.setValueAtTime(isHighGain ? 8.5 : 6.5, startAt);
        osc2.frequency.setValueAtTime(freq, startAt);
        this._applyPitchCurve(osc2, midi, startAt, dur, curve, safeRate, 10);

        const g2 = ctx.createGain();
        const pk2 = peak * (isHighGain ? 0.65 : 0.52);
        const heldEnd2 = Math.max(0.002, pk2 * sustainRatio * Math.exp(-Math.max(0, dur - 0.25) / natTau));
        g2.gain.setValueAtTime(0.0001, startAt);
        g2.gain.linearRampToValueAtTime(pk2, startAt + 0.007);
        g2.gain.exponentialRampToValueAtTime(Math.max(0.0002, pk2 * sustainRatio), decayPt + 0.005);
        g2.gain.exponentialRampToValueAtTime(heldEnd2, Math.max(decayPt + 0.015, noteOffAt));
        g2.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
        osc2.connect(g2);
        g2.connect(dest);
        register(osc2, g2, stopAt, null, noteOffAt);
        osc2.start(startAt);
        osc2.stop(stopAt);
      }

      if (allowTransient && graph.guitarAmp && graph.guitarAmp.pickInput) {
        const pick = ctx.createBufferSource();
        pick.buffer = graph.noiseBuffer;
        const pg = ctx.createGain();
        const pickAmp = (this.guitarTone === 'clean' ? 0.10 : 0.18) * v;
        const pickEnd = startAt + 0.017;
        pg.gain.setValueAtTime(pickAmp, startAt);
        pg.gain.exponentialRampToValueAtTime(0.0001, pickEnd);
        pick.connect(pg);
        pg.connect(graph.guitarAmp.pickInput);
        register(pick, pg, pickEnd + 0.005, null, pickEnd);
        pick.start(startAt);
        pick.stop(pickEnd + 0.005);
      }
    } else if (instId === 'bass') {
      const dur = Math.min(Math.max(rawDur, 0.06), 60.0);
      const osc = ctx.createOscillator();
      if (graph.waves.bass) osc.setPeriodicWave(graph.waves.bass);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate, 0);

      const gain = ctx.createGain();
      const peak = 0.25 * v;
      const noteOffAt = startAt + dur;
      const releaseSec = 0.10;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const natEnd = Math.max(0.003, peak * 0.76 * Math.exp(-Math.max(0, dur - 0.18) / 3.2));
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + (this.bassTone === 'picked' ? 0.004 : 0.008));
      const midPt = startAt + Math.min(0.20, dur * 0.45);
      gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.76), midPt);
      gain.gain.exponentialRampToValueAtTime(natEnd, Math.max(midPt + 0.01, noteOffAt));
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);

      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'vocals') {
      const dur = Math.min(Math.max(rawDur, 0.08), 60.0);
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate, 12);

      const gain = ctx.createGain();
      const peak = 0.24 * v;
      const noteOffAt = startAt + dur;
      const releaseSec = 0.16;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const atkEnd = startAt + Math.min(0.055, dur * 0.24);
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, atkEnd);
      gain.gain.setValueAtTime(peak * 0.88, Math.max(atkEnd + 0.005, noteOffAt));
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'strings') {
      const dur = Math.min(Math.max(rawDur, 0.10), 60.0);
      const osc = ctx.createOscillator();
      if (graph.waves.strings) osc.setPeriodicWave(graph.waves.strings);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate, 8);

      const gain = ctx.createGain();
      const peak = 0.11 * v;
      const noteOffAt = startAt + dur;
      const releaseSec = 0.26;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const atkEnd = startAt + Math.min(0.12, dur * 0.30);
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, atkEnd);
      gain.gain.setValueAtTime(peak * 0.88, Math.max(atkEnd + 0.005, noteOffAt));
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'brass') {
      const dur = Math.min(Math.max(rawDur, 0.08), 60.0);
      const osc = ctx.createOscillator();
      if (graph.waves.brass) osc.setPeriodicWave(graph.waves.brass);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate, 7);

      const gain = ctx.createGain();
      const peak = 0.20 * v;
      const noteOffAt = startAt + dur;
      const releaseSec = 0.14;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const atkEnd = startAt + Math.min(0.028, dur * 0.25);
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, atkEnd);
      gain.gain.setValueAtTime(peak * 0.88, Math.max(atkEnd + 0.005, noteOffAt));
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'woodwind') {
      const dur = Math.min(Math.max(rawDur, 0.08), 60.0);
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate, 9);

      const gain = ctx.createGain();
      const peak = 0.19 * v;
      const noteOffAt = startAt + dur;
      const releaseSec = 0.14;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const atkEnd = startAt + Math.min(0.038, dur * 0.28);
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, atkEnd);
      gain.gain.setValueAtTime(peak * 0.86, Math.max(atkEnd + 0.005, noteOffAt));
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);

      if (allowTransient && graph.extraInputs && graph.extraInputs.woodwindAir) {
        const air = ctx.createBufferSource();
        air.buffer = graph.noiseBuffer;
        const ag = ctx.createGain();
        const aEnd = startAt + Math.min(0.18, dur * 0.5);
        ag.gain.setValueAtTime(0.0001, startAt);
        ag.gain.linearRampToValueAtTime(0.038 * v, startAt + 0.025);
        ag.gain.exponentialRampToValueAtTime(0.0001, aEnd);
        air.connect(ag);
        ag.connect(graph.extraInputs.woodwindAir);
        register(air, ag, aEnd + 0.005, null, aEnd);
        air.start(startAt);
        air.stop(aEnd + 0.005);
      }
    } else if (instId === 'synth') {
      const dur = Math.min(Math.max(rawDur, 0.06), 60.0);
      const osc = ctx.createOscillator();
      if (graph.waves.synth) osc.setPeriodicWave(graph.waves.synth);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate, 0);

      const gain = ctx.createGain();
      const peak = 0.11 * v;
      const noteOffAt = startAt + dur;
      const releaseSec = 0.16;
      const stopAt = noteOffAt + releaseSec + 0.02;
      const atkEnd = startAt + Math.min(0.008, dur * 0.2);
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, atkEnd);
      gain.gain.setValueAtTime(peak * 0.78, Math.max(atkEnd + 0.005, noteOffAt));
      gain.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt, null, noteOffAt);
      osc.start(startAt);
      osc.stop(stopAt);

      if (allowExtraVoice) {
        const osc2 = ctx.createOscillator();
        if (graph.waves.synth) osc2.setPeriodicWave(graph.waves.synth);
        else osc2.type = 'sawtooth';
        osc2.detune.setValueAtTime(-9.5, startAt);
        osc2.frequency.setValueAtTime(freq, startAt);
        this._applyPitchCurve(osc2, midi, startAt, dur, curve, safeRate, 0);
        const g2 = ctx.createGain();
        const pk2 = peak * 0.45;
        g2.gain.setValueAtTime(0.0001, startAt);
        g2.gain.linearRampToValueAtTime(pk2, atkEnd + 0.002);
        g2.gain.setValueAtTime(pk2 * 0.78, Math.max(atkEnd + 0.008, noteOffAt));
        g2.gain.exponentialRampToValueAtTime(0.0001, noteOffAt + releaseSec);
        osc2.connect(g2);
        g2.connect(dest);
        register(osc2, g2, stopAt, null, noteOffAt);
        osc2.start(startAt);
        osc2.stop(stopAt);
      }
    }
  }

  playNote(instId, note, volume = 1.0, opts = {}) {
    const ctx = this.ensureCtx();
    this._scheduleNoteOnGraph(ctx, this.liveGraph, instId, note, volume, ctx.currentTime, this.playbackRate, false, opts);
  }

  playNoteAt(instId, note, volume = 1.0, startAt = null, rate = 1.0, opts = {}) {
    const ctx = this.ensureCtx();
    const when = startAt !== null ? Math.max(ctx.currentTime + 0.001, startAt) : ctx.currentTime;
    this._scheduleNoteOnGraph(ctx, this.liveGraph, instId, note, volume, when, rate, false, opts);
  }

  playPiano(midi, duration = 0.5, velocity = 0.7, pitchCurve = null) {
    this.playNote('piano', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playGuitar(midi, duration = 0.4, velocity = 0.65, pitchCurve = null) {
    this.playNote('guitar', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playBass(midi, duration = 0.45, velocity = 0.8, pitchCurve = null) {
    this.playNote('bass', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playVocals(midi, duration = 0.65, velocity = 0.7, pitchCurve = null) {
    this.playNote('vocals', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playStrings(midi, duration = 0.8, velocity = 0.55, pitchCurve = null) {
    this.playNote('strings', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playBrass(midi, duration = 0.5, velocity = 0.72, pitchCurve = null) {
    this.playNote('brass', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playWoodwind(midi, duration = 0.55, velocity = 0.65, pitchCurve = null) {
    this.playNote('woodwind', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playSynth(midi, duration = 0.4, velocity = 0.6, pitchCurve = null) {
    this.playNote('synth', { midi, duration, velocity, pitch_curve: pitchCurve }, 1.0);
  }

  playDrum(type, velocity = 0.8) {
    this.playNote('drums', { type, velocity }, 1.0);
  }

  /**
   * Renders the current active mix (Stems / Hybrid / 9-Instrument Studio Synth / AudioBuffer)
   * honoring all live Mute / Solo / 9-instrument Volume Sliders / Tone Presets / Pitch Curves
   * into a shareable 16-bit 44.1 kHz Stereo PCM WAV Uint8Array!
   */
  async renderMixdownToWavBytes(state, isTrackAudibleFn, onProgress = null) {
    const OfflineAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OfflineAC) {
      throw new Error('当前环境不支持 OfflineAudioContext 离线音频导出');
    }
    const sr = 44100;
    const dur = Math.max(1.5, Math.min(600, Number(state.duration) || 30));
    const totalSamples = Math.ceil((dur + 1.5) * sr);
    if (onProgress) onProgress(0.15, '正在构建离线混音与箱体效果链...');

    const offCtx = new OfflineAC(2, totalSamples, sr);
    const masterGain = offCtx.createGain();
    masterGain.gain.value = this.masterMuted ? 0.0 : this.masterVolume;
    const limiter = offCtx.createDynamicsCompressor();
    limiter.threshold.value = -2.0;
    limiter.knee.value = 6;
    limiter.ratio.value = 4.5;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.12;
    masterGain.connect(limiter);
    limiter.connect(offCtx.destination);

    // 1. Physical AI/DSP stems (honors per-track `'stem'` routing + shared `other` deduplication!)
    if (state.sourceMode === 'tauriStems' && this.stemBuffers) {
      const hasSubKit = !!(
        state.hasDrumSubStems &&
        state.drumSubStemsLoaded &&
        this.stemBuffers.kick &&
        this.stemBuffers.snare &&
        this.stemBuffers.hihat
      );
      for (const [stemKey, buf] of Object.entries(this.stemBuffers)) {
        if (!buf) continue;
        if (hasSubKit && stemKey === 'drums') continue;
        const gVal = this._computeStemGain(stemKey, state);
        if (gVal <= 0.001) continue;
        const src = offCtx.createBufferSource();
        src.buffer = buf;
        const gain = offCtx.createGain();
        gain.gain.value = gVal;
        src.connect(gain);
        gain.connect(masterGain);
        src.start(0);
      }
    } else if (state.sourceMode === 'audioBuffer' && this.audioBuffer) {
      const src = offCtx.createBufferSource();
      src.buffer = this.audioBuffer;
      src.connect(masterGain);
      src.start(0);
    }

    // 2. Pre-rendered RustySynth SF2 per-track stems (honors per-track `'sf2'` routing!)
    if (this.sf2StemBuffers) {
      for (const [instId, buf] of Object.entries(this.sf2StemBuffers)) {
        if (!buf) continue;
        const gVal = this._computeSf2StemGain(instId, state);
        if (gVal <= 0.001) continue;
        const src = offCtx.createBufferSource();
        src.buffer = buf;
        const gain = offCtx.createGain();
        gain.gain.value = gVal;
        src.connect(gain);
        gain.connect(masterGain);
        src.start(0);
      }
    }

    // 3. Per-track WebAudio synth (or WebAudio SF2 fallback for `'sf2'` tracks without a pre-rendered stem)
    const instIds = ['piano', 'guitar', 'bass', 'vocals', 'strings', 'brass', 'woodwind', 'synth', 'drums'];
    const scheduledTracks = instIds.filter((id) => this.shouldScheduleNoteForTrack(id, state));
    if (scheduledTracks.length > 0) {
      const graph = this._createStudioSynthGraph(offCtx, masterGain);
      for (const id of scheduledTracks) {
        if (isTrackAudibleFn && !isTrackAudibleFn(id)) continue;
        const effSrc = this.getEffectiveTrackSource(id, state);
        const gainScale = (effSrc === 'stem' && state.mixMode === 'hybrid') ? 0.38 : 1.0;
        const arr = (state.notes && state.notes[id]) || [];
        const vol = (state.volumes && state.volumes[id] !== undefined ? state.volumes[id] : 1.0) * gainScale;
        if (vol <= 0.005) continue;
        const progOverride = state.trackPrograms && state.trackPrograms[id] !== undefined ? state.trackPrograms[id] : null;
        for (let i = 0; i < arr.length; i++) {
          const n = arr[i];
          if (id === 'drums') {
            const piece = n.type === 'kick' ? 'kick' : (n.type === 'snare' ? 'snare' : 'hihat');
            if (state.drumSubMute && state.drumSubMute[piece]) continue;
            if (typeof state.solo === 'string' && state.solo.startsWith('drum:') && state.solo !== `drum:${piece}`) continue;
          }
          const t0 = Math.max(0, Number(n.time) || 0);
          if (t0 > dur + 0.5) continue;
          this._scheduleNoteOnGraph(offCtx, graph, id, n, vol, t0, 1.0, true, {
            forceBuiltinSynth: effSrc === 'synth',
            program: progOverride
          });
        }
      }
    }

    if (onProgress) onProgress(0.45, '正在离线高速渲染立体声母带 WAV...');
    const rendered = await offCtx.startRendering();
    if (onProgress) onProgress(0.88, '正在封装 16-bit 立体声 WAV 文件...');
    return this._encodeStereoWav16(rendered);
  }

  /**
   * Pre-renders an exact time window `[startSec, endSec]` using the EXACT same score,
   * instrument mix, and built-in/SF2 voice graph as real-time playback (for direct A/B
   * mobile noise/voice-steal comparison, e.g. Nevada 2:23-2:33!).
   */
  async renderSegmentToWavBytes(state, isTrackAudibleFn, startSec = 143, endSec = 153, onProgress = null) {
    const OfflineAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OfflineAC) {
      throw new Error('当前环境不支持 OfflineAudioContext 离线音频导出');
    }
    const sr = 44100;
    const tStart = Math.max(0, Number(startSec) || 0);
    const tEnd = Math.max(tStart + 1.0, Math.min((Number(state.duration) || 30) + 1.0, Number(endSec) || (tStart + 10.0)));
    const segDur = tEnd - tStart;
    const totalSamples = Math.ceil((segDur + 0.8) * sr);
    if (onProgress) onProgress(0.15, `正在离线预渲染片段 ${tStart.toFixed(1)}s–${tEnd.toFixed(1)}s...`);

    const offCtx = new OfflineAC(2, totalSamples, sr);
    const masterGain = offCtx.createGain();
    masterGain.gain.value = this.masterMuted ? 0.0 : this.masterVolume;
    const limiter = offCtx.createDynamicsCompressor();
    limiter.threshold.value = -2.0;
    limiter.knee.value = 6;
    limiter.ratio.value = 4.5;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.12;
    masterGain.connect(limiter);
    limiter.connect(offCtx.destination);

    const instIds = ['piano', 'guitar', 'bass', 'vocals', 'strings', 'brass', 'woodwind', 'synth', 'drums'];
    const graph = this._createStudioSynthGraph(offCtx, masterGain);
    for (const id of instIds) {
      if (isTrackAudibleFn && !isTrackAudibleFn(id)) continue;
      const effSrc = this.getEffectiveTrackSource(id, state);
      const arr = (state.notes && state.notes[id]) || [];
      const vol = state.volumes && state.volumes[id] !== undefined ? state.volumes[id] : 1.0;
      if (vol <= 0.005) continue;
      const progOverride = state.trackPrograms && state.trackPrograms[id] !== undefined ? state.trackPrograms[id] : null;
      for (let i = 0; i < arr.length; i++) {
        const n = arr[i];
        const nt0 = Math.max(0, Number(n.time) || 0);
        const ndur = Math.max(0.04, Number(n.duration) || 0.2);
        if (nt0 + ndur < tStart || nt0 > tEnd) continue;
        let relStart = nt0 - tStart;
        let effDur = ndur;
        if (relStart < 0) {
          effDur = ndur + relStart;
          relStart = 0;
        }
        if (effDur < 0.03) continue;
        this._scheduleNoteOnGraph(offCtx, graph, id, { ...n, duration: effDur }, vol, relStart, 1.0, true, {
          forceBuiltinSynth: effSrc === 'synth' || !this.hasActiveSf2(),
          program: progOverride
        });
      }
    }

    if (onProgress) onProgress(0.55, '正在渲染离线参考片段（无声部抢占 / 无缓冲欠载）...');
    const rendered = await offCtx.startRendering();
    if (onProgress) onProgress(0.90, '正在封装片段 WAV...');
    return this._encodeStereoWav16(rendered);
  }

  _encodeStereoWav16(audioBuffer) {
    const numCh = Math.min(2, audioBuffer.numberOfChannels);
    const sr = audioBuffer.sampleRate;
    const len = audioBuffer.length;
    const ch0 = audioBuffer.getChannelData(0);
    const ch1 = numCh > 1 ? audioBuffer.getChannelData(1) : ch0;

    // Gentle peak normalization to -0.8 dBFS (0.912) if clipping or too quiet
    let peak = 0;
    for (let i = 0; i < len; i++) {
      const a0 = Math.abs(ch0[i]);
      const a1 = Math.abs(ch1[i]);
      if (a0 > peak) peak = a0;
      if (a1 > peak) peak = a1;
    }
    const scale = peak > 1e-4 ? (peak > 0.91 ? 0.912 / peak : (peak < 0.45 ? Math.min(2.2, 0.85 / peak) : 1.0)) : 1.0;

    const dataBytes = len * 2 * 2; // stereo 16-bit
    const buf = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buf);
    const writeStr = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + dataBytes, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);       // PCM fmt chunk size
    view.setUint16(20, 1, true);        // PCM format
    view.setUint16(22, 2, true);        // stereo
    view.setUint32(24, sr, true);       // sample rate
    view.setUint32(28, sr * 4, true);   // byte rate
    view.setUint16(32, 4, true);        // block align
    view.setUint16(34, 16, true);       // bits per sample
    writeStr(36, 'data');
    view.setUint32(40, dataBytes, true);

    let off = 44;
    for (let i = 0; i < len; i++) {
      const sL = Math.max(-1, Math.min(1, ch0[i] * scale));
      const sR = Math.max(-1, Math.min(1, ch1[i] * scale));
      view.setInt16(off, sL < 0 ? sL * 32768 : sL * 32767, true);
      view.setInt16(off + 2, sR < 0 ? sR * 32768 : sR * 32767, true);
      off += 4;
    }
    return new Uint8Array(buf);
  }
}

// =============================================================================
// BROWSER-MODE LOCAL 9-INSTRUMENT FFT ANALYZER FALLBACK
// =============================================================================
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1;
      let curIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

export async function analyzeAudioBufferLocal(audioBuffer, onProgress) {
  const sr = audioBuffer.sampleRate;
  const ch0 = audioBuffer.getChannelData(0);
  const ch1 = audioBuffer.numberOfChannels > 1 ? audioBuffer.getChannelData(1) : null;
  const fftSize = 4096;
  const hopSize = 2048;
  const totalFrames = Math.max(1, Math.floor((ch0.length - fftSize) / hopSize));
  const hann = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));

  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const halfBins = fftSize >> 1;
  const binHz = sr / fftSize;

  const notes = createEmptyNotes();
  const buckets = ['piano', 'guitar', 'bass', 'vocals', 'strings', 'brass', 'woodwind', 'synth'];
  const active = Object.fromEntries(buckets.map((b) => [b, new Map()]));

  let prevKick = 0, prevTom = 0, prevSnare = 0, prevRide = 0, prevHat = 0;
  let lastKickT = -1, lastTomT = -1, lastSnareT = -1, lastRideT = -1, lastHatT = -1;
  const kickMax = Math.floor(130 / binHz);
  const tomMax = Math.floor(210 / binHz);
  const snareMax = Math.floor(900 / binHz);
  const rideMin = Math.floor(3400 / binHz);
  const hatMin = Math.floor(6400 / binHz);

  const prevMags = new Float32Array(halfBins);
  const chunkFrames = 90;

  for (let fStart = 0; fStart < totalFrames; fStart += chunkFrames) {
    const fEnd = Math.min(totalFrames, fStart + chunkFrames);
    for (let f = fStart; f < fEnd; f++) {
      const offset = f * hopSize;
      const t = offset / sr;
      for (let i = 0; i < fftSize; i++) {
        const s = ch1 ? (ch0[offset + i] + ch1[offset + i]) * 0.5 : ch0[offset + i];
        re[i] = s * hann[i];
        im[i] = 0;
      }
      fftRadix2(re, im);

      const mags = new Float32Array(halfBins);
      let kickE = 0, tomE = 0, snareE = 0, rideE = 0, hatE = 0, totalE = 0;
      for (let b = 1; b < halfBins; b++) {
        const m = Math.hypot(re[b], im[b]);
        mags[b] = m;
        totalE += m;
        if (b <= kickMax) kickE += m;
        else if (b <= tomMax) tomE += m;
        else if (b <= snareMax) snareE += m;
        else if (b >= hatMin) hatE += m;
        else if (b >= rideMin) rideE += m;
      }

      const kf = Math.max(0, kickE - prevKick);
      const tf = Math.max(0, tomE - prevTom);
      const sf = Math.max(0, snareE - prevSnare);
      const rf = Math.max(0, rideE - prevRide);
      const hf = Math.max(0, hatE - prevHat);
      prevKick = prevKick * 0.65 + kickE * 0.35;
      prevTom = prevTom * 0.65 + tomE * 0.35;
      prevSnare = prevSnare * 0.65 + snareE * 0.35;
      prevRide = prevRide * 0.65 + rideE * 0.35;
      prevHat = prevHat * 0.65 + hatE * 0.35;

      if (kf > 28 && kickE > 42 && t - lastKickT > 0.15) {
        notes.drums.push({ type: 'kick', midi: drumTypeToMidi('kick'), time: t, duration: 0.18, velocity: Math.min(1, kf / 90), played: false });
        lastKickT = t;
      }
      if (tf > 22 && tf > kf * 0.8 && t - lastTomT > 0.19) {
        const tt = tomE > kickE ? 'tom_high' : 'tom_low';
        notes.drums.push({ type: tt, midi: drumTypeToMidi(tt), time: t, duration: 0.2, velocity: Math.min(1, tf / 75), played: false });
        lastTomT = t;
      }
      if (sf > 24 && snareE > 36 && t - lastSnareT > 0.15) {
        notes.drums.push({ type: 'snare', midi: drumTypeToMidi('snare'), time: t, duration: 0.16, velocity: Math.min(1, sf / 85), played: false });
        lastSnareT = t;
      }
      if (hf > 16 && hatE > 24 && t - lastHatT > 0.11) {
        const dt = hf > 44 ? 'crash' : 'hihat';
        notes.drums.push({ type: dt, midi: drumTypeToMidi(dt), time: t, duration: dt === 'crash' ? 0.34 : 0.1, velocity: Math.min(1, hf / 60), played: false });
        lastHatT = t;
      } else if (rf > 22 && t - lastRideT > 0.15) {
        notes.drums.push({ type: 'ride', midi: drumTypeToMidi('ride'), time: t, duration: 0.22, velocity: Math.min(1, rf / 65), played: false });
        lastRideT = t;
      }

      const avgMag = totalE / halfBins;
      const thresh = Math.max(avgMag * 4.0, 9.0);
      const candidates = [];
      for (let b = 2; b < halfBins - 2; b++) {
        const m = mags[b];
        if (m > thresh && m > mags[b - 1] && m > mags[b + 1]) {
          const freq = b * binHz;
          if (freq < 40 || freq > 3400) continue;
          const midi = Math.round(69 + 12 * Math.log2(freq / 440));
          if (midi >= 28 && midi <= 96) candidates.push({ midi, mag: m, bin: b, freq });
        }
      }

      candidates.sort((a, b) => b.mag - a.mag);
      const kept = [];
      const usedMidi = new Set();
      for (const c of candidates) {
        if (usedMidi.has(c.midi)) continue;
        const ghost = kept.some((k) => (c.midi === k.midi + 12 || c.midi === k.midi + 19) && c.mag < k.mag * 0.72);
        if (ghost) continue;
        kept.push(c);
        usedMidi.add(c.midi);
        if (kept.length >= 8) break;
      }

      const frameSets = Object.fromEntries(buckets.map((b) => [b, new Set()]));
      const sampleHarm = (freq) => {
        const bin = Math.round(freq / binHz);
        if (bin < 1 || bin + 1 >= halfBins) return 0;
        return Math.max(mags[bin - 1], mags[bin], mags[bin + 1]);
      };

      for (let idx = 0; idx < kept.length; idx++) {
        const k = kept[idx];
        const vel = Math.min(1, k.mag / (thresh * 3.0));
        const h2 = sampleHarm(k.freq * 2);
        const h3 = sampleHarm(k.freq * 3);
        const harmRatio = (h2 + h3) / (k.mag + 1e-5);
        const flux = Math.max(0, k.mag - prevMags[k.bin]) / (k.mag + 1e-5);

        let bucket = 'piano';
        if (k.midi <= 44) bucket = 'bass';
        else if (k.midi >= 74 && harmRatio < 0.40) bucket = 'woodwind';
        else if (k.midi >= 52 && k.midi <= 78 && harmRatio > 0.78 && flux > 0.35) bucket = 'brass';
        else if (k.midi >= 56 && k.midi <= 76 && idx === 0 && flux < 0.38) bucket = 'vocals';
        else if (k.midi <= 62 && idx % 2 === 1) bucket = 'guitar';
        else if (k.midi >= 76 && flux > 0.42) bucket = 'synth';
        else if (k.midi >= 60 && flux < 0.28) bucket = 'strings';

        frameSets[bucket].add(k.midi);
        if (!active[bucket].has(k.midi)) active[bucket].set(k.midi, { start: t, vel });
      }

      for (const bucket of buckets) {
        for (const [m, info] of active[bucket].entries()) {
          if (!frameSets[bucket].has(m)) {
            const dur = t - info.start;
            if (dur >= 0.075) {
              const clamped = Math.min(dur, 2.8);
              if (bucket === 'piano') {
                notes.piano.push({ midi: Math.max(MIDI_MIN, Math.min(MIDI_MAX, m)), time: info.start, duration: clamped, velocity: info.vel, played: false });
              } else if (bucket === 'guitar') {
                const gp = assignFret(m, GUITAR_OPEN_STRINGS);
                notes.guitar.push({ midi: m, string: gp.string, fret: gp.fret, time: info.start, duration: clamped, velocity: info.vel, played: false });
              } else if (bucket === 'bass') {
                const bp = assignFret(m, BASS_OPEN_STRINGS);
                notes.bass.push({ midi: m, string: bp.string, fret: bp.fret, time: info.start, duration: clamped, velocity: info.vel, played: false });
              } else {
                notes[bucket].push({ midi: m, time: info.start, duration: clamped, velocity: info.vel, played: false });
              }
            }
            active[bucket].delete(m);
          }
        }
      }

      prevMags.set(mags);
    }

    if (onProgress) onProgress(Math.min(0.99, fEnd / totalFrames));
    await new Promise((r) => setTimeout(r, 0));
  }

  return { ...notes, bpm: 120, duration: audioBuffer.duration };
}
