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

    this.guitarCurve = this._makeDistortionCurve(26);
  }

  ensureCtx() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.78;
      this.masterGain.connect(this.ctx.destination);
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
    const isAudible = (id) => (state.solo ? state.solo === id : !state.mute[id]);
    const vol = (id) => (state.volumes[id] ?? 1.0);
    const mixScale = state.mixMode === 'hybrid' ? 0.82 : 1.0;

    if (stemKey === 'other') {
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
    const dur = Math.min(Math.max(duration || 0.4, 0.12), 2.4);
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = 'triangle';
    osc2.type = 'sine';
    osc1.frequency.setValueAtTime(freq, now);
    osc2.frequency.setValueAtTime(freq * 2, now);
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(Math.min(freq * 6, 8000), now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(freq * 1.4, 300), now + dur);
    const gain = ctx.createGain();
    const peak = 0.21 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(peak * 0.35, now + dur * 0.55);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.16);
    const g2 = ctx.createGain();
    g2.gain.value = 0.2;
    osc1.connect(filter);
    osc2.connect(g2);
    g2.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);
    osc1.start(now);
    osc2.start(now);
    osc1.stop(now + dur + 0.2);
    osc2.stop(now + dur + 0.2);
  }

  playGuitar(midi, duration = 0.4, velocity = 0.65) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.4, 0.14), 1.8);
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);
    const shaper = ctx.createWaveShaper();
    shaper.curve = this.guitarCurve;
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(Math.min(freq * 3.5, 3200), now);
    filter.Q.value = 1.6;
    const gain = ctx.createGain();
    const peak = 0.13 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.008);
    gain.gain.exponentialRampToValueAtTime(peak * 0.42, now + dur * 0.6);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.1);
    osc.connect(shaper);
    shaper.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + dur + 0.14);
  }

  playBass(midi, duration = 0.45, velocity = 0.8) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.45, 0.15), 2.0);
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(Math.min(freq * 4.5, 900), now);
    lp.frequency.exponentialRampToValueAtTime(Math.max(freq * 1.5, 140), now + dur);
    const gain = ctx.createGain();
    const peak = 0.27 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(peak * 0.55, now + dur * 0.7);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.1);
    osc.connect(lp);
    lp.connect(gain);
    gain.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + dur + 0.14);
  }

  playVocals(midi, duration = 0.65, velocity = 0.7) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.6, 0.2), 2.8);
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(freq, now);
    // Gentle vocal vibrato LFO
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.frequency.value = 5.4;
    lfoGain.gain.value = freq * 0.007;
    lfo.connect(lfoGain);
    lfoGain.connect(osc.frequency);

    // Dual vowel formant bandpass filters ("Ah/Oo")
    const f1 = ctx.createBiquadFilter();
    f1.type = 'bandpass';
    f1.frequency.value = 720;
    f1.Q.value = 4.2;
    const f2 = ctx.createBiquadFilter();
    f2.type = 'bandpass';
    f2.frequency.value = 1280;
    f2.Q.value = 5.0;

    const gain = ctx.createGain();
    const peak = 0.18 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + Math.min(0.09, dur * 0.3));
    gain.gain.setValueAtTime(peak * 0.85, now + dur * 0.75);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.18);

    osc.connect(f1);
    osc.connect(f2);
    f1.connect(gain);
    f2.connect(gain);
    gain.connect(this.masterGain);

    lfo.start(now);
    osc.start(now);
    lfo.stop(now + dur + 0.22);
    osc.stop(now + dur + 0.22);
  }

  playStrings(midi, duration = 0.8, velocity = 0.55) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.8, 0.25), 3.0);
    const o1 = ctx.createOscillator();
    const o2 = ctx.createOscillator();
    o1.type = 'sawtooth';
    o2.type = 'sawtooth';
    o1.frequency.setValueAtTime(freq, now);
    o2.frequency.setValueAtTime(freq * 1.004, now);
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(2200, now);
    const gain = ctx.createGain();
    const peak = 0.10 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + Math.min(0.14, dur * 0.35));
    gain.gain.setValueAtTime(peak * 0.85, now + dur * 0.75);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.25);
    o1.connect(lp);
    o2.connect(lp);
    lp.connect(gain);
    gain.connect(this.masterGain);
    o1.start(now);
    o2.start(now);
    o1.stop(now + dur + 0.28);
    o2.stop(now + dur + 0.28);
  }

  playBrass(midi, duration = 0.5, velocity = 0.72) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.45, 0.15), 2.2);
    const o1 = ctx.createOscillator();
    const o2 = ctx.createOscillator();
    o1.type = 'sawtooth';
    o2.type = 'sawtooth';
    o1.frequency.setValueAtTime(freq, now);
    o2.frequency.setValueAtTime(freq * 1.0025, now);

    // Classic brass filter swell
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.Q.value = 2.0;
    lp.frequency.setValueAtTime(Math.max(400, freq * 1.4), now);
    lp.frequency.linearRampToValueAtTime(Math.min(4800, freq * 6.5), now + 0.065);
    lp.frequency.exponentialRampToValueAtTime(Math.max(550, freq * 2.8), now + dur);

    const gain = ctx.createGain();
    const peak = 0.14 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.035);
    gain.gain.setValueAtTime(peak * 0.82, now + dur * 0.72);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.12);

    o1.connect(lp);
    o2.connect(lp);
    lp.connect(gain);
    gain.connect(this.masterGain);
    o1.start(now);
    o2.start(now);
    o1.stop(now + dur + 0.16);
    o2.stop(now + dur + 0.16);
  }

  playWoodwind(midi, duration = 0.55, velocity = 0.65) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.5, 0.16), 2.4);
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, now);

    const o2 = ctx.createOscillator();
    o2.type = 'triangle';
    o2.frequency.setValueAtTime(freq * 2, now);
    const g2 = ctx.createGain();
    g2.gain.value = 0.12;

    // Soft breathy chiff noise
    const breath = ctx.createBufferSource();
    breath.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = Math.min(5500, freq * 2.5);
    bp.Q.value = 4.0;
    const bg = ctx.createGain();
    bg.gain.setValueAtTime(0.035 * velocity, now);
    bg.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);

    const gain = ctx.createGain();
    const peak = 0.17 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.055);
    gain.gain.setValueAtTime(peak * 0.84, now + dur * 0.72);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.14);

    osc.connect(gain);
    o2.connect(g2);
    g2.connect(gain);
    breath.connect(bp);
    bp.connect(bg);
    bg.connect(this.masterGain);
    gain.connect(this.masterGain);

    osc.start(now);
    o2.start(now);
    breath.start(now);
    osc.stop(now + dur + 0.18);
    o2.stop(now + dur + 0.18);
    breath.stop(now + 0.12);
  }

  playSynth(midi, duration = 0.4, velocity = 0.6) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    const freq = this._midiToFreq(midi);
    const dur = Math.min(Math.max(duration || 0.4, 0.12), 2.0);
    const osc = ctx.createOscillator();
    osc.type = 'square';
    osc.frequency.setValueAtTime(freq, now);
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.Q.value = 3.2;
    lp.frequency.setValueAtTime(Math.min(freq * 5, 5200), now);
    lp.frequency.exponentialRampToValueAtTime(Math.max(freq * 1.5, 400), now + dur);
    const gain = ctx.createGain();
    const peak = 0.095 * velocity;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.12);
    osc.connect(lp);
    lp.connect(gain);
    gain.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + dur + 0.15);
  }

  playDrum(type, velocity = 0.8) {
    const ctx = this.ensureCtx();
    const now = ctx.currentTime;
    if (type === 'kick') {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(148, now);
      osc.frequency.exponentialRampToValueAtTime(42, now + 0.12);
      gain.gain.setValueAtTime(0.5 * velocity, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.26);
      osc.connect(gain);
      gain.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.28);
    } else if (type === 'tom_low' || type === 'tom_high') {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      const startF = type === 'tom_high' ? 235 : 155;
      const endF = type === 'tom_high' ? 128 : 82;
      osc.frequency.setValueAtTime(startF, now);
      osc.frequency.exponentialRampToValueAtTime(endF, now + 0.18);
      gain.gain.setValueAtTime(0.36 * velocity, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.26);
      osc.connect(gain);
      gain.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.28);
    } else if (type === 'snare') {
      const noise = ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = 1100;
      const ng = ctx.createGain();
      ng.gain.setValueAtTime(0.25 * velocity, now);
      ng.gain.exponentialRampToValueAtTime(0.0001, now + 0.15);
      noise.connect(hp);
      hp.connect(ng);
      ng.connect(this.masterGain);
      noise.start(now);
      noise.stop(now + 0.17);
      const osc = ctx.createOscillator();
      const og = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(210, now);
      osc.frequency.exponentialRampToValueAtTime(115, now + 0.08);
      og.gain.setValueAtTime(0.2 * velocity, now);
      og.gain.exponentialRampToValueAtTime(0.0001, now + 0.12);
      osc.connect(og);
      og.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.14);
    } else {
      const noise = ctx.createBufferSource();
      noise.buffer = this.noiseBuffer;
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = type === 'crash' ? 3800 : type === 'ride' ? 5400 : 7500;
      const dur = type === 'crash' ? 0.52 : type === 'ride' ? 0.28 : 0.065;
      const ng = ctx.createGain();
      ng.gain.setValueAtTime((type === 'crash' ? 0.21 : type === 'ride' ? 0.14 : 0.12) * velocity, now);
      ng.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      noise.connect(hp);
      hp.connect(ng);
      ng.connect(this.masterGain);
      noise.start(now);
      noise.stop(now + dur + 0.03);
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
