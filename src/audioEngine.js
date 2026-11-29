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
    this.pianoWave = null;
    this.noiseBuffer = null;
    this.streamAnalyser = null;
    this.videoSourceNode = null;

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
      this.reverbNode.buffer = this._buildReverbImpulse(this.ctx, 1.65, 2.75);
      const revHp = this.ctx.createBiquadFilter();
      revHp.type = 'highpass';
      revHp.frequency.value = 230;
      const revReturn = this.ctx.createGain();
      revReturn.gain.value = 0.28;
      this.reverbSend.connect(this.reverbNode);
      this.reverbNode.connect(revHp);
      revHp.connect(revReturn);
      revReturn.connect(this.synthComp);

      // Pre-built per-instrument stereo pan & reverb send strips (zero extra nodes per note!)
      const stripSpecs = {
        piano:    { pan: -0.08, wet: 0.32 },
        guitar:   { pan: -0.34, wet: 0.24 },
        bass:     { pan:  0.00, wet: 0.04 },
        vocals:   { pan:  0.00, wet: 0.40 },
        strings:  { pan:  0.34, wet: 0.54 },
        brass:    { pan:  0.22, wet: 0.34 },
        woodwind: { pan: -0.22, wet: 0.44 },
        synth:    { pan:  0.26, wet: 0.38 },
        drums:    { pan:  0.00, wet: 0.15 }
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

      this.pianoWave = this._buildPianoWave(this.ctx);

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
    return (this.instChannels && this.instChannels[id]) || this.masterGain;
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
      let activeVolSum = 0;
      let activeCount = 0;
      for (const id of subIds) {
        if (isAudible(id)) {
          activeVolSum += vol(id);
          activeCount++;
        }
      }
      if (activeCount === 0) return 0;
      return (activeVolSum / activeCount) * (0.55 + 0.45 * (activeCount / subIds.length)) * mixScale;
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

    if (instId === 'drums') {
      src.connect(env);
      env.connect(this.masterGain);
    } else {
      const f0 = this._midiToFreq(note.midi || 60);
      const combSum = ctx.createGain();
      combSum.gain.value = 1.0;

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
      }

      // Subtle 22% natural stem context keeps transient attack & air realistic
      const dryTap = ctx.createGain();
      dryTap.gain.value = 0.22;
      src.connect(dryTap);
      dryTap.connect(combSum);

      combSum.connect(env);
      env.connect(this.masterGain);
    }

    src.start(now, startSec, dur + 0.04);
    return true;
  }

  // ===========================================================================
  // 9-INSTRUMENT WEB AUDIO SYNTHESIZER (ZERO EXTERNAL SAMPLES)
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
    const dur = Math.min(Math.max(duration || 0.42, 0.14), 2.8);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('piano');

    // Dual detuned concert-grand strings with rich harmonic PeriodicWave
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    if (this.pianoWave) {
      osc1.setPeriodicWave(this.pianoWave);
      osc2.setPeriodicWave(this.pianoWave);
    } else {
      osc1.type = 'triangle';
      osc2.type = 'sawtooth';
    }
    osc1.frequency.setValueAtTime(freq, now);
    osc2.frequency.setValueAtTime(freq * 1.0014, now); // +2.4 cents natural unison shimmer

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    const openHz = Math.min(13500, Math.max(2400, freq * (5.5 + 7.5 * vel)));
    const tailHz = Math.min(openHz * 0.7, Math.max(900, freq * 2.4));
    filter.frequency.setValueAtTime(openHz, now);
    filter.frequency.exponentialRampToValueAtTime(tailHz, now + dur * 0.85 + 0.12);

    const gain = ctx.createGain();
    const peak = 0.22 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(peak * 0.46, now + Math.min(0.28, dur * 0.45));
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.24);

    const g2 = ctx.createGain();
    g2.gain.value = 0.55;
    osc1.connect(filter);
    osc2.connect(g2);
    g2.connect(filter);
    filter.connect(gain);
    gain.connect(dest);

    // Crisp felt-hammer percussive attack transient (adds bright acoustic clarity)
    const hammer = ctx.createBufferSource();
    hammer.buffer = this.noiseBuffer;
    const hbp = ctx.createBiquadFilter();
    hbp.type = 'bandpass';
    hbp.frequency.value = Math.min(5200, Math.max(1800, freq * 5.2));
    hbp.Q.value = 2.2;
    const hg = ctx.createGain();
    hg.gain.setValueAtTime(0.048 * vel, now);
    hg.gain.exponentialRampToValueAtTime(0.0001, now + 0.018);
    hammer.connect(hbp);
    hbp.connect(hg);
    hg.connect(dest);

    osc1.start(now);
    osc2.start(now);
    hammer.start(now);
    osc1.stop(now + dur + 0.28);
    osc2.stop(now + dur + 0.28);
    hammer.stop(now + 0.025);
  }

  playGuitar(midi, duration = 0.4, velocity = 0.65) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.4, 0.14), 2.0);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('guitar');

    // Double-tracked slight-detuned saw oscillators -> tube overdrive -> wide bright amp cabinet
    const o1 = ctx.createOscillator();
    const o2 = ctx.createOscillator();
    o1.type = 'sawtooth';
    o2.type = 'sawtooth';
    o1.frequency.setValueAtTime(freq, now);
    o2.frequency.setValueAtTime(freq * 1.0024, now);

    const shaper = ctx.createWaveShaper();
    shaper.curve = this.guitarCurve;

    const cabHp = ctx.createBiquadFilter();
    cabHp.type = 'highpass';
    cabHp.frequency.value = 115;

    const cabPresence = ctx.createBiquadFilter();
    cabPresence.type = 'peaking';
    cabPresence.frequency.value = 2700;
    cabPresence.Q.value = 1.1;
    cabPresence.gain.value = 3.8;

    const cabLp = ctx.createBiquadFilter();
    cabLp.type = 'lowpass';
    cabLp.frequency.setValueAtTime(Math.min(7200, Math.max(3800, freq * 9.0)), now);
    cabLp.frequency.exponentialRampToValueAtTime(Math.min(5400, Math.max(2200, freq * 4.5)), now + dur);

    const gain = ctx.createGain();
    const peak = 0.135 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(peak * 0.56, now + dur * 0.55);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.14);

    o1.connect(shaper);
    o2.connect(shaper);
    shaper.connect(cabHp);
    cabHp.connect(cabPresence);
    cabPresence.connect(cabLp);
    cabLp.connect(gain);
    gain.connect(dest);

    // Subtle pick transient click for crisp riff articulation
    const pick = ctx.createBufferSource();
    pick.buffer = this.noiseBuffer;
    const pbp = ctx.createBiquadFilter();
    pbp.type = 'bandpass';
    pbp.frequency.value = 3600;
    pbp.Q.value = 1.8;
    const pg = ctx.createGain();
    pg.gain.setValueAtTime(0.032 * vel, now);
    pg.gain.exponentialRampToValueAtTime(0.0001, now + 0.012);
    pick.connect(pbp);
    pbp.connect(pg);
    pg.connect(dest);

    o1.start(now);
    o2.start(now);
    pick.start(now);
    o1.stop(now + dur + 0.18);
    o2.stop(now + dur + 0.18);
    pick.stop(now + 0.02);
  }

  playBass(midi, duration = 0.45, velocity = 0.8) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.45, 0.16), 2.2);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('bass');

    // Layer 1: tight fundamental sine sub + Layer 2: articulate sawtooth finger/pick harmonics
    const sub = ctx.createOscillator();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(freq, now);

    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.Q.value = 1.2;
    lp.frequency.setValueAtTime(Math.min(2400, Math.max(950, freq * 9.0)), now);
    lp.frequency.exponentialRampToValueAtTime(Math.max(380, freq * 2.4), now + dur * 0.8);

    const subGain = ctx.createGain();
    subGain.gain.value = 0.65;
    const oscGain = ctx.createGain();
    oscGain.gain.value = 0.45;

    const gain = ctx.createGain();
    const peak = 0.28 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.010);
    gain.gain.exponentialRampToValueAtTime(peak * 0.62, now + dur * 0.68);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.12);

    sub.connect(subGain);
    subGain.connect(gain);
    osc.connect(lp);
    lp.connect(oscGain);
    oscGain.connect(gain);
    gain.connect(dest);

    sub.start(now);
    osc.start(now);
    sub.stop(now + dur + 0.16);
    osc.stop(now + dur + 0.16);
  }

  playVocals(midi, duration = 0.65, velocity = 0.7) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.6, 0.2), 2.8);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('vocals');

    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);
    const o2 = ctx.createOscillator();
    o2.type = 'triangle';
    o2.frequency.setValueAtTime(freq * 1.002, now);

    // Gentle expressive vibrato LFO
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.frequency.value = 5.3;
    lfoGain.gain.setValueAtTime(0.0, now);
    lfoGain.gain.linearRampToValueAtTime(freq * 0.0065, now + Math.min(0.18, dur * 0.4));
    lfo.connect(lfoGain);
    lfoGain.connect(osc.frequency);
    lfoGain.connect(o2.frequency);

    // 3 vowel formants including bright 2800 Hz "singer's formant" for airy clarity
    const f1 = ctx.createBiquadFilter();
    f1.type = 'bandpass'; f1.frequency.value = 690; f1.Q.value = 3.2;
    const f2 = ctx.createBiquadFilter();
    f2.type = 'bandpass'; f2.frequency.value = 1280; f2.Q.value = 3.8;
    const f3 = ctx.createBiquadFilter();
    f3.type = 'bandpass'; f3.frequency.value = 2800; f3.Q.value = 3.2;

    const gain = ctx.createGain();
    const peak = 0.19 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + Math.min(0.065, dur * 0.25));
    gain.gain.setValueAtTime(peak * 0.86, now + dur * 0.76);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.18);

    osc.connect(f1); osc.connect(f2); osc.connect(f3);
    o2.connect(f1);  o2.connect(f2);
    f1.connect(gain); f2.connect(gain); f3.connect(gain);
    gain.connect(dest);

    lfo.start(now);
    osc.start(now);
    o2.start(now);
    lfo.stop(now + dur + 0.22);
    osc.stop(now + dur + 0.22);
    o2.stop(now + dur + 0.22);
  }

  playStrings(midi, duration = 0.8, velocity = 0.55) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.8, 0.25), 3.4);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('strings');

    // Lush 3-voice detuned silky string ensemble with airy highs up to 6800 Hz
    const detunes = [0.996, 1.0, 1.0042];
    const oscs = detunes.map((d) => {
      const o = ctx.createOscillator();
      o.type = 'sawtooth';
      o.frequency.setValueAtTime(freq * d, now);
      return o;
    });

    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 180;

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(3600, now);
    lp.frequency.linearRampToValueAtTime(Math.min(7200, Math.max(4600, freq * 8)), now + Math.min(0.28, dur * 0.45));

    const gain = ctx.createGain();
    const peak = 0.095 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + Math.min(0.13, dur * 0.32));
    gain.gain.setValueAtTime(peak * 0.88, now + dur * 0.78);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.32);

    oscs.forEach((o) => o.connect(hp));
    hp.connect(lp);
    lp.connect(gain);
    gain.connect(dest);

    oscs.forEach((o) => {
      o.start(now);
      o.stop(now + dur + 0.36);
    });
  }

  playBrass(midi, duration = 0.5, velocity = 0.72) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.45, 0.15), 2.2);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('brass');

    const o1 = ctx.createOscillator();
    const o2 = ctx.createOscillator();
    o1.type = 'sawtooth';
    o2.type = 'sawtooth';
    o1.frequency.setValueAtTime(freq, now);
    o2.frequency.setValueAtTime(freq * 1.0028, now);

    // Bright punchy horn swell up to 7500 Hz
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.Q.value = 1.8;
    lp.frequency.setValueAtTime(Math.max(600, freq * 1.8), now);
    lp.frequency.linearRampToValueAtTime(Math.min(7600, freq * 8.5), now + 0.055);
    lp.frequency.exponentialRampToValueAtTime(Math.max(950, freq * 3.4), now + dur);

    const gain = ctx.createGain();
    const peak = 0.145 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.028);
    gain.gain.setValueAtTime(peak * 0.84, now + dur * 0.72);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.14);

    o1.connect(lp);
    o2.connect(lp);
    lp.connect(gain);
    gain.connect(dest);
    o1.start(now);
    o2.start(now);
    o1.stop(now + dur + 0.18);
    o2.stop(now + dur + 0.18);
  }

  playWoodwind(midi, duration = 0.55, velocity = 0.65) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.5, 0.16), 2.4);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('woodwind');

    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, now);

    const o2 = ctx.createOscillator();
    o2.type = 'triangle';
    o2.frequency.setValueAtTime(freq * 2, now);
    const g2 = ctx.createGain();
    g2.gain.value = 0.16;

    // Airy flute embouchure chiff
    const breath = ctx.createBufferSource();
    breath.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = Math.min(6800, Math.max(3000, freq * 3.2));
    bp.Q.value = 3.2;
    const bg = ctx.createGain();
    bg.gain.setValueAtTime(0.042 * vel, now);
    bg.gain.exponentialRampToValueAtTime(0.0001, now + 0.095);

    const gain = ctx.createGain();
    const peak = 0.175 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.045);
    gain.gain.setValueAtTime(peak * 0.85, now + dur * 0.74);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.16);

    osc.connect(gain);
    o2.connect(g2);
    g2.connect(gain);
    breath.connect(bp);
    bp.connect(bg);
    bg.connect(dest);
    gain.connect(dest);

    osc.start(now);
    o2.start(now);
    breath.start(now);
    osc.stop(now + dur + 0.2);
    o2.stop(now + dur + 0.2);
    breath.stop(now + 0.12);
  }

  playSynth(midi, duration = 0.4, velocity = 0.6) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.36, 0.12), 2.2);
    const vel = Math.max(0.12, Math.min(1.3, velocity));
    const dest = this._instOut('synth');

    // Bright 3-voice EDM SuperSaw lead/pluck (crisp highs up to 11.5 kHz!)
    const detunes = [0.9942, 1.0, 1.0058];
    const oscs = detunes.map((d) => {
      const o = ctx.createOscillator();
      o.type = 'sawtooth';
      o.frequency.setValueAtTime(freq * d, now);
      return o;
    });

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.Q.value = 1.6;
    const startHz = Math.min(11500, Math.max(3600, freq * (8 + 6 * vel)));
    const endHz = Math.min(startHz * 0.75, Math.max(1500, freq * 3.0));
    lp.frequency.setValueAtTime(startHz, now);
    lp.frequency.exponentialRampToValueAtTime(endHz, now + dur * 0.85 + 0.08);

    const gain = ctx.createGain();
    const peak = 0.095 * vel;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.007);
    gain.gain.exponentialRampToValueAtTime(peak * 0.58, now + dur * 0.55);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.16);

    oscs.forEach((o) => o.connect(lp));
    lp.connect(gain);
    gain.connect(dest);
    oscs.forEach((o) => {
      o.start(now);
      o.stop(now + dur + 0.2);
    });
  }

  playDrum(type, velocity = 0.8) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const vel = Math.max(0.15, Math.min(1.3, velocity));
    const dest = this._instOut('drums');

    if (type === 'kick') {
      // Deep punchy sine drop + crisp beater click transient
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(158, now);
      osc.frequency.exponentialRampToValueAtTime(44, now + 0.11);
      gain.gain.setValueAtTime(0.56 * vel, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.28);
      osc.connect(gain);
      gain.connect(dest);
      osc.start(now);
      osc.stop(now + 0.30);

      const click = ctx.createBufferSource();
      click.buffer = this.noiseBuffer;
      const cbp = ctx.createBiquadFilter();
      cbp.type = 'bandpass';
      cbp.frequency.value = 2600;
      cbp.Q.value = 1.5;
      const cg = ctx.createGain();
      cg.gain.setValueAtTime(0.16 * vel, now);
      cg.gain.exponentialRampToValueAtTime(0.0001, now + 0.014);
      click.connect(cbp);
      cbp.connect(cg);
      cg.connect(dest);
      click.start(now);
      click.stop(now + 0.02);
    } else if (type === 'tom_low' || type === 'tom_high') {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      const startF = type === 'tom_high' ? 245 : 162;
      const endF = type === 'tom_high' ? 128 : 80;
      osc.frequency.setValueAtTime(startF, now);
      osc.frequency.exponentialRampToValueAtTime(endF, now + 0.17);
      gain.gain.setValueAtTime(0.38 * vel, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.27);
      osc.connect(gain);
      gain.connect(dest);
      osc.start(now);
      osc.stop(now + 0.29);
    } else if (type === 'snare') {
      // Crisp bright snare wires (high-passed air + mid crack) + warm shell body
      const noise = ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = 1600;
      const shelf = ctx.createBiquadFilter();
      shelf.type = 'highshelf';
      shelf.frequency.value = 5000;
      shelf.gain.value = 4.5;
      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.28 * vel, now);
      ng.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);
      noise.connect(hp);
      hp.connect(shelf);
      shelf.connect(ng);
      ng.connect(dest);
      noise.start(now);
      noise.stop(now + 0.18);

      const osc = ctx.createOscillator();
      const og = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(220, now);
      osc.frequency.exponentialRampToValueAtTime(125, now + 0.075);
      og.gain.setValueAtTime(0.24 * vel, now);
      og.gain.exponentialRampToValueAtTime(0.0001, now + 0.12);
      osc.connect(og);
      og.connect(dest);
      osc.start(now);
      osc.stop(now + 0.14);
    } else {
      // Crisp airy cymbals (hihat / ride / crash) with bright top sheen
      const noise = ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = type === 'crash' ? 4200 : type === 'ride' ? 5800 : 8200;
      const dur = type === 'crash' ? 0.58 : type === 'ride' ? 0.30 : 0.072;
      const ng = ctx.createGain();
      ng.gain.setValueAtTime((type === 'crash' ? 0.22 : type === 'ride' ? 0.15 : 0.13) * vel, now);
      ng.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      noise.connect(hp);
      hp.connect(ng);
      ng.connect(dest);
      noise.start(now);
      noise.stop(now + dur + 0.04);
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
