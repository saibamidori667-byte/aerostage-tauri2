import {
  MIDI_MIN,
  MIDI_MAX,
  GUITAR_OPEN_STRINGS,
  BASS_OPEN_STRINGS,
  assignFret,
  createEmptyNotes,
  drumTypeToMidi
} from './instruments.js';

export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.masterLimiter = null;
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

    // Polyphony cap & voice stealing (32 PC / 18 Mobile) prevents node explosion & GC stutters
    const ua = typeof navigator !== 'undefined' ? (navigator.userAgent || '') : '';
    const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua) || (typeof window !== 'undefined' && window.innerWidth <= 900 && 'ontouchstart' in window);
    this.maxVoices = isMobile ? 18 : 32;
    this.activeVoices = [];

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
      // Shape speaker cone response: HP 85Hz -> Thump 118Hz -> Mid scoop 460Hz -> Bite 1.95kHz -> Steep Cone LP
      ir = biquad(ir, ...makeHP(85, 0.78));
      ir = biquad(ir, ...makePeaking(118, 1.5, 4.2));
      ir = biquad(ir, ...makePeaking(460, 1.1, -2.6));
      ir = biquad(ir, ...makePeaking(ch === 0 ? 2050 : 1720, 1.35, ch === 0 ? 4.8 : 3.4));
      ir = biquad(ir, ...makeLP(ch === 0 ? 4450 : 3950, 0.85));
      ir = biquad(ir, ...makeLP(5600, 0.72));

      // Normalize IR RMS energy so ConvolverNode preserves unity loudness
      let sumSq = 0;
      for (let i = 0; i < len; i++) sumSq += ir[i] * ir[i];
      const norm = 1.0 / Math.max(0.15, Math.sqrt(sumSq));
      const dst = buf.getChannelData(ch);
      for (let i = 0; i < len; i++) dst[i] = ir[i] * norm * 0.78;
    }
    return buf;
  }

  _buildGuitarWave(ctx) {
    // Rich steel-string electric guitar harmonic profile (strong 1st–12th partials, pick brightness)
    const real = new Float32Array([0, 0, 0.05, 0, -0.04, 0, 0.03, 0, -0.02, 0, 0.015, 0, -0.01]);
    const imag = new Float32Array([0, 1.0, 0.86, 0.68, 0.54, 0.42, 0.32, 0.24, 0.18, 0.14, 0.10, 0.075, 0.05]);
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
    if (p === 'clean') {
      amp.preGain.gain.value = 1.05;
      amp.shaper.curve = this._makeTubeCurve(1.45, 0.08);
      amp.hp.frequency.value = 90;
      amp.bodyEq.gain.value = 1.6;
      amp.midEq.gain.value = 0.6;
      amp.presEq.gain.value = 2.6;
      amp.doubleGain.gain.value = 0.16;
      amp.outGain.gain.value = 1.05;
    } else if (p === 'high_gain') {
      amp.preGain.gain.value = 2.65;
      amp.shaper.curve = this._makeTubeCurve(14.0, 0.22);
      amp.hp.frequency.value = 128;
      amp.bodyEq.gain.value = 2.4;
      amp.midEq.gain.value = -2.2;
      amp.presEq.gain.value = 4.6;
      amp.doubleGain.gain.value = 0.44;
      amp.outGain.gain.value = 0.78;
    } else {
      // Classic Marshall Crunch
      amp.preGain.gain.value = 1.65;
      amp.shaper.curve = this._makeTubeCurve(5.5, 0.16);
      amp.hp.frequency.value = 108;
      amp.bodyEq.gain.value = 2.0;
      amp.midEq.gain.value = 2.4;
      amp.presEq.gain.value = 3.2;
      amp.doubleGain.gain.value = 0.30;
      amp.outGain.gain.value = 0.90;
    }
  }

  _applyBassPresetToAmp(amp, presetId) {
    if (!amp) return;
    const p = presetId === 'picked' || presetId === 'drive' ? presetId : 'finger';
    if (p === 'picked') {
      amp.preGain.gain.value = 1.45;
      amp.shaper.curve = this._makeTubeCurve(3.4, 0.12);
      amp.subBoost.gain.value = 3.2;
      amp.clankEq.frequency.value = 1350;
      amp.clankEq.gain.value = 5.2;
      amp.lp.frequency.value = 2500;
      amp.outGain.gain.value = 0.92;
    } else if (p === 'drive') {
      amp.preGain.gain.value = 2.20;
      amp.shaper.curve = this._makeTubeCurve(8.8, 0.20);
      amp.subBoost.gain.value = 4.2;
      amp.clankEq.frequency.value = 1650;
      amp.clankEq.gain.value = 6.0;
      amp.lp.frequency.value = 3400;
      amp.outGain.gain.value = 0.80;
    } else {
      // Warm Round Fingerstyle Ampeg SVT
      amp.preGain.gain.value = 1.15;
      amp.shaper.curve = this._makeTubeCurve(1.65, 0.08);
      amp.subBoost.gain.value = 3.8;
      amp.clankEq.frequency.value = 1100;
      amp.clankEq.gain.value = 1.2;
      amp.lp.frequency.value = 1180;
      amp.outGain.gain.value = 1.00;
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

  /**
   * Builds the complete 9-instrument studio mixing & amp graph (used identically by BOTH
   * real-time AudioContext playback AND OfflineAudioContext WAV export!).
   */
  _createStudioSynthGraph(ctx, masterDest) {
    // Studio Synth Bus: Warmth Low-Shelf + Crisp Air High-Shelf + Glue Compressor
    const synthDryBus = ctx.createGain();
    synthDryBus.gain.value = 1.0;

    const synthBodyEq = ctx.createBiquadFilter();
    synthBodyEq.type = 'lowshelf';
    synthBodyEq.frequency.value = 135;
    synthBodyEq.gain.value = 1.8;

    const synthAirEq = ctx.createBiquadFilter();
    synthAirEq.type = 'highshelf';
    synthAirEq.frequency.value = 4600;
    synthAirEq.gain.value = 3.2;

    const synthComp = ctx.createDynamicsCompressor();
    synthComp.threshold.value = -14;
    synthComp.knee.value = 14;
    synthComp.ratio.value = 3.2;
    synthComp.attack.value = 0.006;
    synthComp.release.value = 0.16;

    synthDryBus.connect(synthBodyEq);
    synthBodyEq.connect(synthAirEq);
    synthAirEq.connect(synthComp);
    synthComp.connect(masterDest);

    // Lush Stereo Algorithmic Hall Reverb Send (high-passed @ 230 Hz so bass never muddies!)
    const reverbSend = ctx.createGain();
    reverbSend.gain.value = 1.0;
    const reverbNode = ctx.createConvolver();
    reverbNode.buffer = this._buildReverbImpulse(ctx, 1.55, 2.75);
    const revHp = ctx.createBiquadFilter();
    revHp.type = 'highpass';
    revHp.frequency.value = 230;
    const revReturn = ctx.createGain();
    revReturn.gain.value = 0.25;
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

    // GLOBAL SHARED PER-INSTRUMENT EFFECT BUSES
    const instFxInputs = {};

    // Piano shared tone bus
    const pianoLp = ctx.createBiquadFilter();
    pianoLp.type = 'lowpass';
    pianoLp.frequency.value = 6400;
    pianoLp.Q.value = 0.7;
    pianoLp.connect(instChannels.piano);
    instFxInputs.piano = pianoLp;

    // Guitar Studio Tube Amp + 4x12 Cabinet IR + Stereo Double-Tracking
    const gPreGain = ctx.createGain();
    const gShaper = ctx.createWaveShaper();
    gShaper.oversample = '2x';
    const gHp = ctx.createBiquadFilter();
    gHp.type = 'highpass';
    gHp.Q.value = 0.75;
    const gBodyEq = ctx.createBiquadFilter();
    gBodyEq.type = 'lowshelf';
    gBodyEq.frequency.value = 135;
    const gMidEq = ctx.createBiquadFilter();
    gMidEq.type = 'peaking';
    gMidEq.frequency.value = 820;
    gMidEq.Q.value = 1.1;
    const gPresEq = ctx.createBiquadFilter();
    gPresEq.type = 'peaking';
    gPresEq.frequency.value = 2650;
    gPresEq.Q.value = 1.2;
    const gCabConv = ctx.createConvolver();
    gCabConv.buffer = this._buildGuitarCabImpulse(ctx);
    const gOutGain = ctx.createGain();
    const gDoubleDelay = ctx.createDelay(0.03);
    gDoubleDelay.delayTime.value = 0.0095;
    const gDoubleGain = ctx.createGain();

    const gPickFilter = ctx.createBiquadFilter();
    gPickFilter.type = 'bandpass';
    gPickFilter.frequency.value = 3100;
    gPickFilter.Q.value = 1.6;
    gPickFilter.connect(gPreGain);

    gPreGain.connect(gShaper);
    gShaper.connect(gHp);
    gHp.connect(gBodyEq);
    gBodyEq.connect(gMidEq);
    gMidEq.connect(gPresEq);
    gPresEq.connect(gCabConv);
    gCabConv.connect(gOutGain);
    gOutGain.connect(instChannels.guitar);

    // Stereo Double-Track micro-delayed cabinet width
    gOutGain.connect(gDoubleDelay);
    gDoubleDelay.connect(gDoubleGain);
    if (typeof ctx.createStereoPanner === 'function') {
      const gDoublePan = ctx.createStereoPanner();
      gDoublePan.pan.value = 0.48;
      gDoubleGain.connect(gDoublePan);
      gDoublePan.connect(synthDryBus);
    } else {
      gDoubleGain.connect(instChannels.guitar);
    }

    const guitarAmp = {
      preGain: gPreGain,
      shaper: gShaper,
      hp: gHp,
      bodyEq: gBodyEq,
      midEq: gMidEq,
      presEq: gPresEq,
      outGain: gOutGain,
      doubleGain: gDoubleGain,
      pickInput: gPickFilter
    };
    this._applyGuitarPresetToAmp(guitarAmp, this.guitarTone);
    instFxInputs.guitar = gPreGain;

    // Bass Studio Amp (Sub Weight + Tube Drive + Pick Clank EQ + Lowpass)
    const bPreGain = ctx.createGain();
    const bShaper = ctx.createWaveShaper();
    bShaper.oversample = '2x';
    const bSubBoost = ctx.createBiquadFilter();
    bSubBoost.type = 'peaking';
    bSubBoost.frequency.value = 82;
    bSubBoost.Q.value = 1.1;
    const bClankEq = ctx.createBiquadFilter();
    bClankEq.type = 'peaking';
    bClankEq.Q.value = 1.4;
    const bLp = ctx.createBiquadFilter();
    bLp.type = 'lowpass';
    bLp.Q.value = 0.9;
    const bOutGain = ctx.createGain();

    bPreGain.connect(bShaper);
    bShaper.connect(bSubBoost);
    bSubBoost.connect(bClankEq);
    bClankEq.connect(bLp);
    bLp.connect(bOutGain);
    bOutGain.connect(instChannels.bass);

    const bassAmp = {
      preGain: bPreGain,
      shaper: bShaper,
      subBoost: bSubBoost,
      clankEq: bClankEq,
      lp: bLp,
      outGain: bOutGain
    };
    this._applyBassPresetToAmp(bassAmp, this.bassTone);
    instFxInputs.bass = bPreGain;

    // Vocals shared parallel 3-formant filter bank
    const vocalIn = ctx.createGain();
    vocalIn.gain.value = 1.0;
    for (const [freq, q, g] of [[690, 3.0, 1.0], [1280, 3.5, 0.9], [2800, 3.0, 0.75]]) {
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

    // Strings shared silky HP -> LP bus
    const strHp = ctx.createBiquadFilter();
    strHp.type = 'highpass';
    strHp.frequency.value = 180;
    const strLp = ctx.createBiquadFilter();
    strLp.type = 'lowpass';
    strLp.frequency.value = 5600;
    strHp.connect(strLp);
    strLp.connect(instChannels.strings);
    instFxInputs.strings = strHp;

    // Brass shared punchy horn filter bus
    const brassLp = ctx.createBiquadFilter();
    brassLp.type = 'lowpass';
    brassLp.frequency.value = 4200;
    brassLp.Q.value = 1.5;
    brassLp.connect(instChannels.brass);
    instFxInputs.brass = brassLp;

    // Woodwind shared airy flute filter bus
    const wwLp = ctx.createBiquadFilter();
    wwLp.type = 'lowpass';
    wwLp.frequency.value = 5200;
    wwLp.connect(instChannels.woodwind);
    instFxInputs.woodwind = wwLp;

    // Synth shared crisp EDM filter bus
    const synLp = ctx.createBiquadFilter();
    synLp.type = 'lowpass';
    synLp.frequency.value = 7800;
    synLp.Q.value = 1.25;
    synLp.connect(instChannels.synth);
    instFxInputs.synth = synLp;

    // Shared drum noise filters
    const snareHp = ctx.createBiquadFilter();
    snareHp.type = 'highpass';
    snareHp.frequency.value = 1650;
    const snareShelf = ctx.createBiquadFilter();
    snareShelf.type = 'highshelf';
    snareShelf.frequency.value = 5000;
    snareShelf.gain.value = 4.2;
    snareHp.connect(snareShelf);
    snareShelf.connect(instChannels.drums);

    const hatHp = ctx.createBiquadFilter();
    hatHp.type = 'highpass';
    hatHp.frequency.value = 7800;
    hatHp.connect(instChannels.drums);

    const rideHp = ctx.createBiquadFilter();
    rideHp.type = 'highpass';
    rideHp.frequency.value = 5600;
    rideHp.connect(instChannels.drums);

    const crashHp = ctx.createBiquadFilter();
    crashHp.type = 'highpass';
    crashHp.frequency.value = 4100;
    crashHp.connect(instChannels.drums);

    const drumFxInputs = {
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
      this.masterGain.gain.value = 0.86;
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

  /**
   * Registers an active synth voice with automatic voice-stealing (PC <= 32, Mobile <= 18)
   * and guarantees explicit `.disconnect()` on `onended` to eliminate WebAudio node leaks & GC lag.
   */
  _registerVoice(src, gain, stopAt, extraNodes = null) {
    const ctx = this.ctx;
    const now = ctx ? ctx.currentTime : 0;

    // Purge already-finished entries first
    while (this.activeVoices.length > 0 && this.activeVoices[0].stopAt <= now) {
      this.activeVoices.shift();
    }

    // Voice stealing: gracefully silence & release the oldest active voice when at cap
    while (this.activeVoices.length >= this.maxVoices) {
      const oldest = this.activeVoices.shift();
      if (oldest) oldest.steal();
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
      stopAt,
      steal: () => {
        if (cleaned) return;
        const t = this.ctx ? this.ctx.currentTime : 0;
        try {
          gain.gain.cancelScheduledValues(t);
          gain.gain.setTargetAtTime(0.0001, t, 0.004);
          src.stop(t + 0.018);
        } catch (_) {
          cleanup();
        }
      }
    };

    src.onended = cleanup;
    this.activeVoices.push(entry);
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
    this.audioBuffer = null;
  }

  /**
   * Starts multi-stem, single-buffer, or video audio synchronized at `offset` with `playbackRate`.
   */
  startExternal(sourceMode, offset, playbackRate, state, hiddenVideo) {
    this.stopAllExternal(hiddenVideo);
    this.playbackRate = playbackRate;
    const safeOffset = Math.max(0, offset);

    if (sourceMode === 'tauriStems' && this.stemBuffers) {
      if (state.mixMode === 'synth') {
        this.startOffset = safeOffset;
        this.startCtxTime = this.ensureCtx().currentTime;
        return;
      }
      const ctx = this.ensureCtx();
      const now = ctx.currentTime + 0.02;
      const nodes = {};
      for (const [stemKey, buf] of Object.entries(this.stemBuffers)) {
        if (!buf) continue;
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.playbackRate.setValueAtTime(playbackRate, now);
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(this._computeStemGain(stemKey, state), now);
        src.connect(gain);
        gain.connect(this.masterGain);
        if (safeOffset < buf.duration) {
          src.start(now, safeOffset);
        }
        nodes[stemKey] = { src, gain };
      }
      this.stemNodes = nodes;
      this.startOffset = safeOffset;
      this.startCtxTime = now;
    } else if (sourceMode === 'audioBuffer' && this.audioBuffer) {
      const ctx = this.ensureCtx();
      const now = ctx.currentTime + 0.015;
      const src = ctx.createBufferSource();
      src.buffer = this.audioBuffer;
      src.playbackRate.setValueAtTime(playbackRate, now);
      src.connect(this.masterGain);
      if (safeOffset < this.audioBuffer.duration) {
        src.start(now, safeOffset);
      }
      this.audioSource = src;
      this.startOffset = safeOffset;
      this.startCtxTime = now;
    } else if (sourceMode === 'videoStream' && hiddenVideo) {
      this.ensureCtx();
      hiddenVideo.playbackRate = playbackRate;
      hiddenVideo.currentTime = safeOffset;
      hiddenVideo.play().catch(() => {});
    }
  }

  getExternalPlaybackTime(sourceMode, hiddenVideo, fallbackTime) {
    if (sourceMode === 'videoStream' && hiddenVideo) {
      return hiddenVideo.currentTime || 0;
    }
    if ((sourceMode === 'tauriStems' || sourceMode === 'audioBuffer') && this.ctx) {
      const elapsed = Math.max(0, this.ctx.currentTime - this.startCtxTime);
      return this.startOffset + elapsed * this.playbackRate;
    }
    return fallbackTime;
  }

  _computeStemGain(stemKey, state) {
    const isDrumSolo = typeof state.solo === 'string' && state.solo.startsWith('drum:');
    const isAudible = (id) => {
      if (state.solo) {
        if (isDrumSolo) return id === 'drums';
        return state.solo === id;
      }
      return !state.mute[id];
    };
    const vol = (id) => (state.volumes[id] ?? 1.0);
    const mixScale = state.mixMode === 'hybrid' ? 0.85 : 1.0;

    // Physical DrumSep kit sub-stems: kick / snare / hihat / drums_other
    if (stemKey === 'kick' || stemKey === 'snare' || stemKey === 'hihat' || stemKey === 'drums_other') {
      const subMute = (state.drumSubMute && state.drumSubMute[stemKey]) || false;
      let audible;
      if (state.solo) {
        if (state.solo === 'drums') audible = !subMute;
        else if (isDrumSolo) audible = state.solo === `drum:${stemKey}`;
        else audible = false;
      } else {
        audible = !state.mute.drums && !subMute;
      }
      return audible ? vol('drums') * mixScale : 0;
    }

    if (stemKey === 'other') {
      if (isDrumSolo) return 0;
      const subIds = ['strings', 'brass', 'woodwind', 'synth'];
      // Ignore empty 0-note sub-tracks (e.g. brass=0, woodwind=0) so they NEVER hold the shared
      // physical `other` stem audible after the user mutes active tracks like synth & strings!
      const populated = subIds.filter((id) => state.notes && Array.isArray(state.notes[id]) && state.notes[id].length > 0);
      const effectiveIds = populated.length > 0 ? populated : ['synth'];
      let activeVolSum = 0;
      let activeCount = 0;
      for (const id of effectiveIds) {
        if (isAudible(id)) {
          activeVolSum += vol(id);
          activeCount++;
        }
      }
      if (activeCount === 0) return 0;
      return (activeVolSum / activeCount) * (0.55 + 0.45 * (activeCount / effectiveIds.length)) * mixScale;
    }
    return isAudible(stemKey) ? vol(stemKey) * mixScale : 0;
  }

  /**
   * Live real-time Mute / Solo / Volume update on active 6-stem GainNodes with zero glitching!
   */
  updateLiveStemGains(state) {
    if (!this.stemNodes || !this.ctx) return;
    const now = this.ctx.currentTime;
    for (const [stemKey, node] of Object.entries(this.stemNodes)) {
      const target = state.mixMode === 'synth' ? 0 : this._computeStemGain(stemKey, state);
      node.gain.gain.cancelScheduledValues(now);
      node.gain.gain.setTargetAtTime(target, now, 0.02);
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

      // Isolate fundamental + harmonics 2..4 so you hear the original instrument's real timbre
      const harmonicWeights = [1.0, 0.72, 0.45, 0.28];
      for (let h = 0; h < harmonicWeights.length; h++) {
        const fh = f0 * (h + 1);
        if (fh > 11000) break;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = fh;
        bp.Q.value = h === 0 ? 11.0 : 14.0;
        const hg = ctx.createGain();
        hg.gain.value = harmonicWeights[h] * 1.45;
        src.connect(bp);
        bp.connect(hg);
        hg.connect(combSum);
        cleanupNodes.push(bp, hg);
      }

      // Subtle 22% natural stem context keeps transient attack & air realistic
      const dryTap = ctx.createGain();
      dryTap.gain.value = 0.22;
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
  _applyPitchCurve(osc, baseMidi, startAt, dur, pitchCurve, rate = 1.0) {
    if (!Array.isArray(pitchCurve) || pitchCurve.length < 2) return;
    const safeRate = Math.max(0.25, Number(rate) || 1.0);
    let maxAbs = 0;
    for (let i = 0; i < pitchCurve.length; i++) {
      const pt = pitchCurve[i];
      if (pt && pt.length >= 2 && Number.isFinite(pt[1])) {
        const a = Math.abs(pt[1]);
        if (a > maxAbs) maxAbs = a;
      }
    }
    if (maxAbs < 0.05) return;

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

  _scheduleNoteOnGraph(ctx, graph, instId, note, volume, startAt, rate = 1.0, isOffline = false) {
    const vel = Math.max(0.01, Math.min(1.3, (note.velocity || 0.7) * Math.max(0, Math.min(1.5, volume))));
    if (vel <= 0.01) return;
    const safeRate = Math.max(0.25, Number(rate) || 1.0);
    const register = (src, gain, stopAt, extra = null) => {
      if (!isOffline) this._registerVoice(src, gain, stopAt, extra);
    };

    if (instId === 'drums') {
      const type = note.type || 'hihat';
      const fx = graph.drumFxInputs;
      const v = Math.max(0.15, vel);
      if (type === 'kick') {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const stopAt = startAt + 0.28;
        osc.type = 'sine';
        osc.frequency.setValueAtTime(160, startAt);
        osc.frequency.exponentialRampToValueAtTime(44, startAt + 0.10);
        gain.gain.setValueAtTime(0.58 * v, startAt);
        gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
        osc.connect(gain);
        gain.connect(fx.direct);
        register(osc, gain, stopAt);
        osc.start(startAt);
        osc.stop(stopAt);
      } else if (type === 'tom_low' || type === 'tom_high') {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const stopAt = startAt + 0.26;
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(type === 'tom_high' ? 245 : 162, startAt);
        osc.frequency.exponentialRampToValueAtTime(type === 'tom_high' ? 128 : 80, startAt + 0.16);
        gain.gain.setValueAtTime(0.38 * v, startAt);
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
        const stopAt = startAt + 0.16;
        ng.gain.setValueAtTime(0.30 * v, startAt);
        ng.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
        noise.connect(ng);
        ng.connect(fx.snare);
        register(noise, ng, stopAt);
        noise.start(startAt);
        noise.stop(stopAt);

        const osc = ctx.createOscillator();
        const og = ctx.createGain();
        const oStop = startAt + 0.12;
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(220, startAt);
        osc.frequency.exponentialRampToValueAtTime(125, startAt + 0.07);
        og.gain.setValueAtTime(0.24 * v, startAt);
        og.gain.exponentialRampToValueAtTime(0.0001, oStop - 0.01);
        osc.connect(og);
        og.connect(fx.direct);
        register(osc, og, oStop);
        osc.start(startAt);
        osc.stop(oStop);
      } else {
        const noise = ctx.createBufferSource();
        noise.buffer = graph.noiseBuffer;
        const dur = type === 'crash' ? 0.52 : type === 'ride' ? 0.28 : 0.068;
        const stopAt = startAt + dur + 0.02;
        const ng = ctx.createGain();
        ng.gain.setValueAtTime((type === 'crash' ? 0.22 : type === 'ride' ? 0.15 : 0.13) * v, startAt);
        ng.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
        noise.connect(ng);
        ng.connect(type === 'crash' ? fx.crash : type === 'ride' ? fx.ride : fx.hihat);
        register(noise, ng, stopAt);
        noise.start(startAt);
        noise.stop(stopAt);
      }
      return;
    }

    const midi = Number(note.midi || 60);
    const freq = this._midiToFreq(midi);
    const rawDur = (Number(note.duration) || 0.36) / safeRate;
    const v = Math.max(0.12, vel);
    const dest = (graph.instFxInputs && graph.instFxInputs[instId]) || graph.instChannels[instId];
    const curve = note.pitch_curve || null;

    if (instId === 'piano') {
      const dur = Math.min(Math.max(rawDur, 0.05), 3.0);
      const osc = ctx.createOscillator();
      if (graph.waves.piano) osc.setPeriodicWave(graph.waves.piano);
      else osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, startAt);

      const gain = ctx.createGain();
      const peak = 0.25 * v;
      const stopAt = startAt + dur + 0.16;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + 0.005);
      gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.44), startAt + Math.min(0.24, dur * 0.45));
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'guitar') {
      const dur = Math.min(Math.max(rawDur, 0.08), 2.8);
      const osc = ctx.createOscillator();
      if (graph.waves.guitar) osc.setPeriodicWave(graph.waves.guitar);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate);

      const gain = ctx.createGain();
      const peak = 0.20 * v;
      const sustainRatio = this.guitarTone === 'high_gain' ? 0.80 : (this.guitarTone === 'crunch' ? 0.66 : 0.46);
      const stopAt = startAt + dur + 0.16;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + 0.004);
      gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * sustainRatio), startAt + Math.min(0.32, dur * 0.55));
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);

      // Authentic plectrum/pick attack transient burst (skipped under heavy mobile load)
      const allowPick = isOffline || (this.activeVoices.length < this.maxVoices - 4 && v >= 0.35);
      if (allowPick && graph.guitarAmp && graph.guitarAmp.pickInput) {
        const pick = ctx.createBufferSource();
        pick.buffer = graph.noiseBuffer;
        const pg = ctx.createGain();
        const pickAmp = (this.guitarTone === 'clean' ? 0.09 : 0.14) * v;
        const pickEnd = startAt + 0.018;
        pg.gain.setValueAtTime(pickAmp, startAt);
        pg.gain.exponentialRampToValueAtTime(0.0001, pickEnd);
        pick.connect(pg);
        pg.connect(graph.guitarAmp.pickInput);
        register(pick, pg, pickEnd + 0.005);
        pick.start(startAt);
        pick.stop(pickEnd + 0.005);
      }
    } else if (instId === 'bass') {
      const dur = Math.min(Math.max(rawDur, 0.09), 2.8);
      const osc = ctx.createOscillator();
      if (graph.waves.bass) osc.setPeriodicWave(graph.waves.bass);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate);

      const gain = ctx.createGain();
      const peak = 0.32 * v;
      const stopAt = startAt + dur + 0.12;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + (this.bassTone === 'picked' ? 0.004 : 0.008));
      gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.68), startAt + dur * 0.68);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'vocals') {
      const dur = Math.min(Math.max(rawDur, 0.14), 3.4);
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate);

      const gain = ctx.createGain();
      const peak = 0.24 * v;
      const stopAt = startAt + dur + 0.16;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + Math.min(0.055, dur * 0.24));
      gain.gain.setValueAtTime(peak * 0.86, startAt + dur * 0.76);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'strings') {
      const dur = Math.min(Math.max(rawDur, 0.18), 4.5);
      const osc = ctx.createOscillator();
      if (graph.waves.strings) osc.setPeriodicWave(graph.waves.strings);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate);

      const gain = ctx.createGain();
      const peak = 0.16 * v;
      const stopAt = startAt + dur + 0.26;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + Math.min(0.12, dur * 0.30));
      gain.gain.setValueAtTime(peak * 0.86, startAt + dur * 0.76);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'brass') {
      const dur = Math.min(Math.max(rawDur, 0.12), 2.5);
      const osc = ctx.createOscillator();
      if (graph.waves.brass) osc.setPeriodicWave(graph.waves.brass);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate);

      const gain = ctx.createGain();
      const peak = 0.19 * v;
      const stopAt = startAt + dur + 0.14;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + 0.024);
      gain.gain.setValueAtTime(peak * 0.84, startAt + dur * 0.72);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'woodwind') {
      const dur = Math.min(Math.max(rawDur, 0.12), 2.6);
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate);

      const gain = ctx.createGain();
      const peak = 0.20 * v;
      const stopAt = startAt + dur + 0.14;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + 0.038);
      gain.gain.setValueAtTime(peak * 0.84, startAt + dur * 0.74);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);
    } else if (instId === 'synth') {
      const dur = Math.min(Math.max(rawDur, 0.09), 3.0);
      const osc = ctx.createOscillator();
      if (graph.waves.synth) osc.setPeriodicWave(graph.waves.synth);
      else osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, startAt);
      this._applyPitchCurve(osc, midi, startAt, dur, curve, safeRate);

      const gain = ctx.createGain();
      const peak = 0.17 * v;
      const stopAt = startAt + dur + 0.14;
      gain.gain.setValueAtTime(0.0001, startAt);
      gain.gain.linearRampToValueAtTime(peak, startAt + 0.006);
      gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.62), startAt + dur * 0.55);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);
      osc.connect(gain);
      gain.connect(dest);
      register(osc, gain, stopAt);
      osc.start(startAt);
      osc.stop(stopAt);
    }
  }

  playNote(instId, note, volume = 1.0) {
    const ctx = this.ensureCtx();
    this._scheduleNoteOnGraph(ctx, this.liveGraph, instId, note, volume, ctx.currentTime, this.playbackRate, false);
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
    masterGain.gain.value = 0.90;
    const limiter = offCtx.createDynamicsCompressor();
    limiter.threshold.value = -2.0;
    limiter.knee.value = 6;
    limiter.ratio.value = 4.5;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.12;
    masterGain.connect(limiter);
    limiter.connect(offCtx.destination);

    const useStems = state.sourceMode === 'tauriStems' && this.stemBuffers && state.mixMode !== 'synth';
    const useSynth = state.sourceMode === 'synth'
      || (state.sourceMode === 'tauriStems' && (state.mixMode === 'synth' || state.mixMode === 'hybrid'));

    if (useStems) {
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

    if (useSynth) {
      const graph = this._createStudioSynthGraph(offCtx, masterGain);
      const gainScale = (state.sourceMode === 'tauriStems' && state.mixMode === 'hybrid') ? 0.38 : 1.0;
      const instIds = ['piano', 'guitar', 'bass', 'vocals', 'strings', 'brass', 'woodwind', 'synth', 'drums'];
      for (const id of instIds) {
        if (isTrackAudibleFn && !isTrackAudibleFn(id)) continue;
        const arr = (state.notes && state.notes[id]) || [];
        const vol = (state.volumes && state.volumes[id] !== undefined ? state.volumes[id] : 1.0) * gainScale;
        if (vol <= 0.005) continue;
        for (let i = 0; i < arr.length; i++) {
          const n = arr[i];
          if (id === 'drums') {
            const piece = n.type === 'kick' ? 'kick' : (n.type === 'snare' ? 'snare' : 'hihat');
            if (state.drumSubMute && state.drumSubMute[piece]) continue;
            if (typeof state.solo === 'string' && state.solo.startsWith('drum:') && state.solo !== `drum:${piece}`) continue;
          }
          const t0 = Math.max(0, Number(n.time) || 0);
          if (t0 > dur + 0.5) continue;
          this._scheduleNoteOnGraph(offCtx, graph, id, n, vol, t0, 1.0, true);
        }
      }
    }

    if (onProgress) onProgress(0.45, '正在离线高速渲染立体声母带 WAV...');
    const rendered = await offCtx.startRendering();
    if (onProgress) onProgress(0.88, '正在封装 16-bit 立体声 WAV 文件...');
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
