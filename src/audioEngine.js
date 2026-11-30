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

    this.guitarCurve = this._makeDistortionCurve(18);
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

      // Studio Synth Bus: Warmth Low-Shelf + Crisp Air High-Shelf + Glue Compressor
      this.synthDryBus = this.ctx.createGain();
      this.synthDryBus.gain.value = 1.0;

      const synthBodyEq = this.ctx.createBiquadFilter();
      synthBodyEq.type = 'lowshelf';
      synthBodyEq.frequency.value = 135;
      synthBodyEq.gain.value = 1.8;

      const synthAirEq = this.ctx.createBiquadFilter();
      synthAirEq.type = 'highshelf';
      synthAirEq.frequency.value = 4600;
      synthAirEq.gain.value = 3.4;

      this.synthComp = this.ctx.createDynamicsCompressor();
      this.synthComp.threshold.value = -14;
      this.synthComp.knee.value = 14;
      this.synthComp.ratio.value = 3.2;
      this.synthComp.attack.value = 0.006;
      this.synthComp.release.value = 0.16;

      this.synthDryBus.connect(synthBodyEq);
      synthBodyEq.connect(synthAirEq);
      synthAirEq.connect(this.synthComp);
      this.synthComp.connect(this.masterGain);

      // Lush Stereo Algorithmic Hall Reverb Send (high-passed @ 230 Hz so bass never muddies!)
      this.reverbSend = this.ctx.createGain();
      this.reverbSend.gain.value = 1.0;
      this.reverbNode = this.ctx.createConvolver();
      this.reverbNode.buffer = this._buildReverbImpulse(this.ctx, 1.55, 2.75);
      const revHp = this.ctx.createBiquadFilter();
      revHp.type = 'highpass';
      revHp.frequency.value = 230;
      const revReturn = this.ctx.createGain();
      revReturn.gain.value = 0.26;
      this.reverbSend.connect(this.reverbNode);
      this.reverbNode.connect(revHp);
      revHp.connect(revReturn);
      revReturn.connect(this.synthComp);

      // Pre-built per-instrument stereo pan & reverb send strips
      const stripSpecs = {
        piano:    { pan: -0.08, wet: 0.30 },
        guitar:   { pan: -0.34, wet: 0.22 },
        bass:     { pan:  0.00, wet: 0.04 },
        vocals:   { pan:  0.00, wet: 0.38 },
        strings:  { pan:  0.34, wet: 0.52 },
        brass:    { pan:  0.22, wet: 0.32 },
        woodwind: { pan: -0.22, wet: 0.42 },
        synth:    { pan:  0.26, wet: 0.36 },
        drums:    { pan:  0.00, wet: 0.14 }
      };
      this.instChannels = {};
      for (const [id, spec] of Object.entries(stripSpecs)) {
        const input = this.ctx.createGain();
        input.gain.value = 1.0;
        if (typeof this.ctx.createStereoPanner === 'function') {
          const pan = this.ctx.createStereoPanner();
          pan.pan.value = spec.pan;
          input.connect(pan);
          pan.connect(this.synthDryBus);
        } else {
          input.connect(this.synthDryBus);
        }
        if (spec.wet > 0) {
          const wet = this.ctx.createGain();
          wet.gain.value = spec.wet;
          input.connect(wet);
          wet.connect(this.reverbSend);
        }
        this.instChannels[id] = input;
      }

      // GLOBAL SHARED PER-INSTRUMENT EFFECT BUSES (each created ONCE — single notes only allocate 1 Osc + 1 Gain!)
      this.instFxInputs = {};

      // Piano shared tone bus
      const pianoLp = this.ctx.createBiquadFilter();
      pianoLp.type = 'lowpass';
      pianoLp.frequency.value = 6400;
      pianoLp.Q.value = 0.7;
      pianoLp.connect(this.instChannels.piano);
      this.instFxInputs.piano = pianoLp;

      // Guitar shared tube overdrive + cabinet EQ (1 WaveShaper + 3 filters globally!)
      const gShaper = this.ctx.createWaveShaper();
      gShaper.curve = this.guitarCurve;
      const gHp = this.ctx.createBiquadFilter();
      gHp.type = 'highpass';
      gHp.frequency.value = 115;
      const gPres = this.ctx.createBiquadFilter();
      gPres.type = 'peaking';
      gPres.frequency.value = 2700;
      gPres.Q.value = 1.1;
      gPres.gain.value = 3.4;
      const gLp = this.ctx.createBiquadFilter();
      gLp.type = 'lowpass';
      gLp.frequency.value = 4800;
      gShaper.connect(gHp);
      gHp.connect(gPres);
      gPres.connect(gLp);
      gLp.connect(this.instChannels.guitar);
      this.instFxInputs.guitar = gShaper;

      // Bass shared warm lowpass bus
      const bassLp = this.ctx.createBiquadFilter();
      bassLp.type = 'lowpass';
      bassLp.frequency.value = 1150;
      bassLp.Q.value = 1.1;
      bassLp.connect(this.instChannels.bass);
      this.instFxInputs.bass = bassLp;

      // Vocals shared parallel 3-formant filter bank
      const vocalIn = this.ctx.createGain();
      vocalIn.gain.value = 1.0;
      for (const [freq, q, g] of [[690, 3.0, 1.0], [1280, 3.5, 0.9], [2800, 3.0, 0.75]]) {
        const bp = this.ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = freq;
        bp.Q.value = q;
        const fg = this.ctx.createGain();
        fg.gain.value = g;
        vocalIn.connect(bp);
        bp.connect(fg);
        fg.connect(this.instChannels.vocals);
      }
      this.instFxInputs.vocals = vocalIn;

      // Strings shared silky HP -> LP bus
      const strHp = this.ctx.createBiquadFilter();
      strHp.type = 'highpass';
      strHp.frequency.value = 180;
      const strLp = this.ctx.createBiquadFilter();
      strLp.type = 'lowpass';
      strLp.frequency.value = 5600;
      strHp.connect(strLp);
      strLp.connect(this.instChannels.strings);
      this.instFxInputs.strings = strHp;

      // Brass shared punchy horn filter bus
      const brassLp = this.ctx.createBiquadFilter();
      brassLp.type = 'lowpass';
      brassLp.frequency.value = 4200;
      brassLp.Q.value = 1.5;
      brassLp.connect(this.instChannels.brass);
      this.instFxInputs.brass = brassLp;

      // Woodwind shared airy flute filter bus
      const wwLp = this.ctx.createBiquadFilter();
      wwLp.type = 'lowpass';
      wwLp.frequency.value = 5200;
      wwLp.connect(this.instChannels.woodwind);
      this.instFxInputs.woodwind = wwLp;

      // Synth shared crisp EDM filter bus
      const synLp = this.ctx.createBiquadFilter();
      synLp.type = 'lowpass';
      synLp.frequency.value = 7800;
      synLp.Q.value = 1.25;
      synLp.connect(this.instChannels.synth);
      this.instFxInputs.synth = synLp;

      // Shared drum noise filters (so drum hits never allocate BiquadFilters per hit!)
      const snareHp = this.ctx.createBiquadFilter();
      snareHp.type = 'highpass';
      snareHp.frequency.value = 1650;
      const snareShelf = this.ctx.createBiquadFilter();
      snareShelf.type = 'highshelf';
      snareShelf.frequency.value = 5000;
      snareShelf.gain.value = 4.2;
      snareHp.connect(snareShelf);
      snareShelf.connect(this.instChannels.drums);

      const hatHp = this.ctx.createBiquadFilter();
      hatHp.type = 'highpass';
      hatHp.frequency.value = 7800;
      hatHp.connect(this.instChannels.drums);

      const rideHp = this.ctx.createBiquadFilter();
      rideHp.type = 'highpass';
      rideHp.frequency.value = 5600;
      rideHp.connect(this.instChannels.drums);

      const crashHp = this.ctx.createBiquadFilter();
      crashHp.type = 'highpass';
      crashHp.frequency.value = 4100;
      crashHp.connect(this.instChannels.drums);

      this.drumFxInputs = {
        snare: snareHp,
        hihat: hatHp,
        ride: rideHp,
        crash: crashHp,
        direct: this.instChannels.drums
      };

      this.pianoWave = this._buildPianoWave(this.ctx);
      this.stringsWave = this._buildStringsWave(this.ctx);
      this.synthWave = this._buildSynthWave(this.ctx);
      this.brassWave = this._buildBrassWave(this.ctx);

      const len = this.ctx.sampleRate;
      this.noiseBuffer = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const data = this.noiseBuffer.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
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
  // ULTRA-LIGHTWEIGHT 9-INSTRUMENT WEB AUDIO SYNTHESIZER
  // Every note spawns ONLY 1 Oscillator/BufferSource + 1 GainNode feeding into
  // global shared per-instrument FX buses, with voice-stealing & strict disconnect().
  // ===========================================================================
  playNote(instId, note, volume = 1.0) {
    const vel = (note.velocity || 0.7) * Math.max(0, Math.min(1.5, volume));
    if (vel <= 0.01) return;
    switch (instId) {
      case 'piano':    this.playPiano(note.midi, note.duration, vel); break;
      case 'guitar':   this.playGuitar(note.midi, note.duration, vel); break;
      case 'bass':     this.playBass(note.midi, note.duration, vel); break;
      case 'vocals':   this.playVocals(note.midi, note.duration, vel); break;
      case 'strings':  this.playStrings(note.midi, note.duration, vel); break;
      case 'brass':    this.playBrass(note.midi, note.duration, vel); break;
      case 'woodwind': this.playWoodwind(note.midi, note.duration, vel); break;
      case 'synth':    this.playSynth(note.midi, note.duration, vel); break;
      case 'drums':    this.playDrum(note.type, vel); break;
    }
  }

  playPiano(midi, duration = 0.5, velocity = 0.7) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.35, 0.06), 2.4);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('piano');

    const osc = ctx.createOscillator();
    if (this.pianoWave) osc.setPeriodicWave(this.pianoWave);
    else osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.25 * vel;
    const stopAt = now + dur + 0.16;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.005);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.44), now + Math.min(0.24, dur * 0.45));
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playGuitar(midi, duration = 0.4, velocity = 0.65) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.36, 0.10), 1.8);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('guitar');

    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.16 * vel;
    const stopAt = now + dur + 0.14;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.005);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.56), now + dur * 0.55);
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playBass(midi, duration = 0.45, velocity = 0.8) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.42, 0.12), 2.0);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('bass');

    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.30 * vel;
    const stopAt = now + dur + 0.12;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.009);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.65), now + dur * 0.68);
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playVocals(midi, duration = 0.65, velocity = 0.7) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.55, 0.16), 2.4);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('vocals');

    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.24 * vel;
    const stopAt = now + dur + 0.16;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + Math.min(0.055, dur * 0.24));
    gain.gain.setValueAtTime(peak * 0.86, now + dur * 0.76);
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playStrings(midi, duration = 0.8, velocity = 0.55) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.75, 0.20), 3.0);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('strings');

    const osc = ctx.createOscillator();
    if (this.stringsWave) osc.setPeriodicWave(this.stringsWave);
    else osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.16 * vel;
    const stopAt = now + dur + 0.26;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + Math.min(0.12, dur * 0.30));
    gain.gain.setValueAtTime(peak * 0.86, now + dur * 0.76);
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playBrass(midi, duration = 0.5, velocity = 0.72) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.45, 0.14), 2.0);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('brass');

    const osc = ctx.createOscillator();
    if (this.brassWave) osc.setPeriodicWave(this.brassWave);
    else osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.19 * vel;
    const stopAt = now + dur + 0.14;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.024);
    gain.gain.setValueAtTime(peak * 0.84, now + dur * 0.72);
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playWoodwind(midi, duration = 0.55, velocity = 0.65) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.50, 0.14), 2.2);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('woodwind');

    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.20 * vel;
    const stopAt = now + dur + 0.14;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.038);
    gain.gain.setValueAtTime(peak * 0.84, now + dur * 0.74);
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playSynth(midi, duration = 0.4, velocity = 0.6) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.34, 0.10), 2.0);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('synth');

    const osc = ctx.createOscillator();
    if (this.synthWave) osc.setPeriodicWave(this.synthWave);
    else osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);

    const gain = ctx.createGain();
    const peak = 0.16 * vel;
    const stopAt = now + dur + 0.14;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak * 0.58), now + dur * 0.55);
    gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.02);

    osc.connect(gain);
    gain.connect(dest);
    this._registerVoice(osc, gain, stopAt);
    osc.start(now);
    osc.stop(stopAt);
  }

  playDrum(type, velocity = 0.8) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const vel = Math.max(0.15, Math.min(1.3, velocity));
    const fx = this.drumFxInputs;

    if (type === 'kick') {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const stopAt = now + 0.28;
      osc.type = 'sine';
      osc.frequency.setValueAtTime(160, now);
      osc.frequency.exponentialRampToValueAtTime(44, now + 0.10);
      gain.gain.setValueAtTime(0.58 * vel, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
      osc.connect(gain);
      gain.connect(fx.direct);
      this._registerVoice(osc, gain, stopAt);
      osc.start(now);
      osc.stop(stopAt);
    } else if (type === 'tom_low' || type === 'tom_high') {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const stopAt = now + 0.26;
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(type === 'tom_high' ? 245 : 162, now);
      osc.frequency.exponentialRampToValueAtTime(type === 'tom_high' ? 128 : 80, now + 0.16);
      gain.gain.setValueAtTime(0.38 * vel, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
      osc.connect(gain);
      gain.connect(fx.direct);
      this._registerVoice(osc, gain, stopAt);
      osc.start(now);
      osc.stop(stopAt);
    } else if (type === 'snare') {
      const noise = ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;
      const ng = ctx.createGain();
      const stopAt = now + 0.16;
      ng.gain.setValueAtTime(0.30 * vel, now);
      ng.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
      noise.connect(ng);
      ng.connect(fx.snare);
      this._registerVoice(noise, ng, stopAt);
      noise.start(now);
      noise.stop(stopAt);

      const osc = ctx.createOscillator();
      const og = ctx.createGain();
      const oStop = now + 0.12;
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(220, now);
      osc.frequency.exponentialRampToValueAtTime(125, now + 0.07);
      og.gain.setValueAtTime(0.24 * vel, now);
      og.gain.exponentialRampToValueAtTime(0.0001, oStop - 0.01);
      osc.connect(og);
      og.connect(fx.direct);
      this._registerVoice(osc, og, oStop);
      osc.start(now);
      osc.stop(oStop);
    } else {
      const noise = ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;
      const dur = type === 'crash' ? 0.52 : type === 'ride' ? 0.28 : 0.068;
      const stopAt = now + dur + 0.02;
      const ng = ctx.createGain();
      ng.gain.setValueAtTime((type === 'crash' ? 0.22 : type === 'ride' ? 0.15 : 0.13) * vel, now);
      ng.gain.exponentialRampToValueAtTime(0.0001, stopAt - 0.01);
      noise.connect(ng);
      ng.connect(type === 'crash' ? fx.crash : type === 'ride' ? fx.ride : fx.hihat);
      this._registerVoice(noise, ng, stopAt);
      noise.start(now);
      noise.stop(stopAt);
    }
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
