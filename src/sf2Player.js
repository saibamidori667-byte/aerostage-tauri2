/**
 * AeroStage 3D — Zero-Dependency Real-Time & Offline WebAudio SoundFont2 (.sf2) Engine
 *
 * Parses standard SoundFont 2.01/2.04 RIFF ('sfbk') banks directly from an ArrayBuffer,
 * lazily materializes per-sample AudioBuffers per AudioContext/OfflineAudioContext (tiny RAM!),
 * and renders genuine multi-sampled GM instruments + percussion with:
 *   - Full preset & instrument global/local zone merging (keyRange, velRange, stereo pairs)
 *   - Looping (continuous / loop-until-release), ADSR volume envelopes & lowpass filter
 *   - Hardware-accelerated real-time Pitch Bend (`detune` automation)
 *   - Percussion exclusiveClass choke (Closed Hi-Hat cleanly chokes Open Hi-Hat)
 *   - Full crash/ride natural one-shot ring-out (no premature drum cutoffs!)
 */

const GEN_START_ADDR_OFFSET = 0;
const GEN_END_ADDR_OFFSET = 1;
const GEN_STARTLOOP_ADDR_OFFSET = 2;
const GEN_ENDLOOP_ADDR_OFFSET = 3;
const GEN_START_ADDR_COARSE = 4;
const GEN_INITIAL_FILTER_FC = 8;
const GEN_INITIAL_FILTER_Q = 9;
const GEN_END_ADDR_COARSE = 12;
const GEN_PAN = 17;
const GEN_DELAY_VOL_ENV = 33;
const GEN_ATTACK_VOL_ENV = 34;
const GEN_HOLD_VOL_ENV = 35;
const GEN_DECAY_VOL_ENV = 36;
const GEN_SUSTAIN_VOL_ENV = 37;
const GEN_RELEASE_VOL_ENV = 38;
const GEN_INSTRUMENT = 41;
const GEN_KEY_RANGE = 43;
const GEN_VEL_RANGE = 44;
const GEN_STARTLOOP_ADDR_COARSE = 45;
const GEN_INITIAL_ATTENUATION = 48;
const GEN_ENDLOOP_ADDR_COARSE = 50;
const GEN_COARSE_TUNE = 51;
const GEN_FINE_TUNE = 52;
const GEN_SAMPLE_ID = 53;
const GEN_SAMPLE_MODES = 54;
const GEN_SCALE_TUNING = 56;
const GEN_EXCLUSIVE_CLASS = 57;
const GEN_OVERRIDING_ROOT_KEY = 58;

const ADDITIVE_GENS = new Set([
  GEN_START_ADDR_OFFSET,
  GEN_END_ADDR_OFFSET,
  GEN_STARTLOOP_ADDR_OFFSET,
  GEN_ENDLOOP_ADDR_OFFSET,
  GEN_START_ADDR_COARSE,
  GEN_INITIAL_FILTER_FC,
  GEN_INITIAL_FILTER_Q,
  GEN_END_ADDR_COARSE,
  GEN_PAN,
  GEN_DELAY_VOL_ENV,
  GEN_ATTACK_VOL_ENV,
  GEN_HOLD_VOL_ENV,
  GEN_DECAY_VOL_ENV,
  GEN_SUSTAIN_VOL_ENV,
  GEN_RELEASE_VOL_ENV,
  GEN_STARTLOOP_ADDR_COARSE,
  GEN_INITIAL_ATTENUATION,
  GEN_ENDLOOP_ADDR_COARSE,
  GEN_COARSE_TUNE,
  GEN_FINE_TUNE,
  GEN_SCALE_TUNING
]);

function readFourCC(dv, offset) {
  return String.fromCharCode(
    dv.getUint8(offset),
    dv.getUint8(offset + 1),
    dv.getUint8(offset + 2),
    dv.getUint8(offset + 3)
  );
}

function readCString(bytes, start, maxLen) {
  let end = start;
  const limit = Math.min(bytes.length, start + maxLen);
  while (end < limit && bytes[end] !== 0) end++;
  let out = '';
  for (let i = start; i < end; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out.trim();
}

function tc2sec(tc, minSec = 0.001, maxSec = 8.0) {
  if (tc === undefined || tc <= -12000) return minSec;
  const s = Math.pow(2, tc / 1200);
  if (!Number.isFinite(s)) return minSec;
  return Math.max(minSec, Math.min(maxSec, s));
}

function centsToHz(cents) {
  if (cents === undefined) return 19912;
  const hz = 8.176 * Math.pow(2, cents / 1200);
  return Math.max(60, Math.min(19912, Number.isFinite(hz) ? hz : 19912));
}

function parseGenMap(gens, startIdx, endIdx) {
  const map = {};
  for (let i = startIdx; i < endIdx; i++) {
    const g = gens[i];
    if (!g) continue;
    map[g.oper] = g.amount;
  }
  return map;
}

function rangeContains(rawRange, val) {
  if (rawRange === undefined) return true;
  const lo = rawRange & 0xff;
  const hi = (rawRange >> 8) & 0xff;
  return val >= lo && val <= hi;
}

/**
 * Parses a SoundFont2 binary ArrayBuffer into a compact in-memory representation.
 * Keeps `smpl` as a zero-copy Int16Array view (no full Float32 upfront explosion!).
 */
export function parseSoundFont2(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 64) {
    throw new Error('SF2 文件为空或损坏');
  }
  const dv = new DataView(arrayBuffer);
  const bytes = new Uint8Array(arrayBuffer);
  if (readFourCC(dv, 0) !== 'RIFF' || readFourCC(dv, 8) !== 'sfbk') {
    throw new Error('无效的 SoundFont2 文件头（缺少 RIFF/sfbk 标识）');
  }

  let bankName = 'SoundFont2';
  let smplOffset = 0;
  let smplLength = 0;
  const pdtaChunks = {};

  let pos = 12;
  const fileEnd = Math.min(arrayBuffer.byteLength, 8 + dv.getUint32(4, true));
  while (pos + 8 <= fileEnd) {
    const id = readFourCC(dv, pos);
    const size = dv.getUint32(pos + 4, true);
    const bodyStart = pos + 8;
    const bodyEnd = Math.min(fileEnd, bodyStart + size);

    if (id === 'LIST' && bodyStart + 4 <= bodyEnd) {
      const listType = readFourCC(dv, bodyStart);
      let sub = bodyStart + 4;
      while (sub + 8 <= bodyEnd) {
        const subId = readFourCC(dv, sub);
        const subSize = dv.getUint32(sub + 4, true);
        const subBody = sub + 8;
        const subEnd = Math.min(bodyEnd, subBody + subSize);

        if (listType === 'INFO' && subId === 'INAM') {
          const nm = readCString(bytes, subBody, subSize);
          if (nm) bankName = nm;
        } else if (listType === 'sdta' && subId === 'smpl') {
          smplOffset = subBody;
          smplLength = subEnd - subBody;
        } else if (listType === 'pdta') {
          pdtaChunks[subId] = { offset: subBody, size: subEnd - subBody };
        }
        sub = subBody + subSize + (subSize & 1);
      }
    }
    pos = bodyStart + size + (size & 1);
  }

  if (smplLength < 4 || !pdtaChunks.phdr || !pdtaChunks.inst || !pdtaChunks.shdr) {
    throw new Error('SF2 缺少必需的 sdta/pdta 数据块');
  }

  // Zero-copy Int16 PCM sample view (copy only if odd-aligned)
  const sampleCount = smplLength >> 1;
  const smpl = (smplOffset & 1) === 0
    ? new Int16Array(arrayBuffer, smplOffset, sampleCount)
    : new Int16Array(arrayBuffer.slice(smplOffset, smplOffset + sampleCount * 2));

  // Parse phdr (38 bytes each)
  const phdrC = pdtaChunks.phdr;
  const phdrCount = Math.floor(phdrC.size / 38);
  const phdr = [];
  for (let i = 0; i < phdrCount; i++) {
    const o = phdrC.offset + i * 38;
    phdr.push({
      name: readCString(bytes, o, 20),
      preset: dv.getUint16(o + 20, true),
      bank: dv.getUint16(o + 22, true),
      bagIdx: dv.getUint16(o + 24, true)
    });
  }

  // Parse pbag (4 bytes each)
  const pbagC = pdtaChunks.pbag;
  const pbagCount = Math.floor(pbagC.size / 4);
  const pbag = [];
  for (let i = 0; i < pbagCount; i++) {
    const o = pbagC.offset + i * 4;
    pbag.push({ genIdx: dv.getUint16(o, true), modIdx: dv.getUint16(o + 2, true) });
  }

  // Parse pgen (4 bytes each)
  const pgenC = pdtaChunks.pgen;
  const pgenCount = Math.floor(pgenC.size / 4);
  const pgen = [];
  for (let i = 0; i < pgenCount; i++) {
    const o = pgenC.offset + i * 4;
    const oper = dv.getUint16(o, true);
    const amount = (oper === GEN_KEY_RANGE || oper === GEN_VEL_RANGE || oper === GEN_INSTRUMENT || oper === GEN_SAMPLE_ID || oper === GEN_SAMPLE_MODES || oper === GEN_EXCLUSIVE_CLASS)
      ? dv.getUint16(o + 2, true)
      : dv.getInt16(o + 2, true);
    pgen.push({ oper, amount });
  }

  // Parse inst (22 bytes each)
  const instC = pdtaChunks.inst;
  const instCount = Math.floor(instC.size / 22);
  const inst = [];
  for (let i = 0; i < instCount; i++) {
    const o = instC.offset + i * 22;
    inst.push({
      name: readCString(bytes, o, 20),
      bagIdx: dv.getUint16(o + 20, true)
    });
  }

  // Parse ibag (4 bytes each)
  const ibagC = pdtaChunks.ibag;
  const ibagCount = Math.floor(ibagC.size / 4);
  const ibag = [];
  for (let i = 0; i < ibagCount; i++) {
    const o = ibagC.offset + i * 4;
    ibag.push({ genIdx: dv.getUint16(o, true), modIdx: dv.getUint16(o + 2, true) });
  }

  // Parse igen (4 bytes each)
  const igenC = pdtaChunks.igen;
  const igenCount = Math.floor(igenC.size / 4);
  const igen = [];
  for (let i = 0; i < igenCount; i++) {
    const o = igenC.offset + i * 4;
    const oper = dv.getUint16(o, true);
    const amount = (oper === GEN_KEY_RANGE || oper === GEN_VEL_RANGE || oper === GEN_INSTRUMENT || oper === GEN_SAMPLE_ID || oper === GEN_SAMPLE_MODES || oper === GEN_EXCLUSIVE_CLASS)
      ? dv.getUint16(o + 2, true)
      : dv.getInt16(o + 2, true);
    igen.push({ oper, amount });
  }

  // Parse shdr (46 bytes each)
  const shdrC = pdtaChunks.shdr;
  const shdrCount = Math.floor(shdrC.size / 46);
  const shdr = [];
  for (let i = 0; i < shdrCount; i++) {
    const o = shdrC.offset + i * 46;
    shdr.push({
      name: readCString(bytes, o, 20),
      start: dv.getUint32(o + 20, true),
      end: dv.getUint32(o + 24, true),
      startLoop: dv.getUint32(o + 28, true),
      endLoop: dv.getUint32(o + 32, true),
      sampleRate: dv.getUint32(o + 36, true) || 44100,
      originalPitch: dv.getUint8(o + 40),
      pitchCorrection: dv.getInt8(o + 41),
      sampleLink: dv.getUint16(o + 42, true),
      sampleType: dv.getUint16(o + 44, true)
    });
  }

  // Pre-build structured instruments (with merged global zone defaults)
  const instruments = [];
  const validInstCount = Math.max(0, inst.length - 1);
  for (let i = 0; i < validInstCount; i++) {
    const bStart = inst[i].bagIdx;
    const bEnd = inst[i + 1] ? inst[i + 1].bagIdx : ibag.length;
    let globalGens = {};
    const zones = [];
    for (let b = bStart; b < bEnd; b++) {
      const gStart = ibag[b].genIdx;
      const gEnd = ibag[b + 1] ? ibag[b + 1].genIdx : igen.length;
      const gMap = parseGenMap(igen, gStart, gEnd);
      if (b === bStart && gMap[GEN_SAMPLE_ID] === undefined) {
        globalGens = gMap;
      } else if (gMap[GEN_SAMPLE_ID] !== undefined) {
        zones.push(Object.assign({}, globalGens, gMap));
      }
    }
    instruments.push({ name: inst[i].name, zones });
  }

  // Pre-build preset lookup table keyed by `${bank}:${preset}`
  const presetMap = new Map();
  const validPresetCount = Math.max(0, phdr.length - 1);
  for (let i = 0; i < validPresetCount; i++) {
    const p = phdr[i];
    const bStart = p.bagIdx;
    const bEnd = phdr[i + 1] ? phdr[i + 1].bagIdx : pbag.length;
    let globalGens = {};
    const zones = [];
    for (let b = bStart; b < bEnd; b++) {
      const gStart = pbag[b].genIdx;
      const gEnd = pbag[b + 1] ? pbag[b + 1].genIdx : pgen.length;
      const gMap = parseGenMap(pgen, gStart, gEnd);
      if (b === bStart && gMap[GEN_INSTRUMENT] === undefined) {
        globalGens = gMap;
      } else if (gMap[GEN_INSTRUMENT] !== undefined) {
        zones.push(Object.assign({}, globalGens, gMap));
      }
    }
    const key = `${p.bank}:${p.preset}`;
    if (!presetMap.has(key)) {
      presetMap.set(key, { name: p.name, bank: p.bank, preset: p.preset, zones });
    }
  }

  return {
    name: bankName,
    byteLength: arrayBuffer.byteLength,
    smpl,
    shdr,
    instruments,
    presetMap,
    presetCount: presetMap.size,
    sampleCount: Math.max(0, shdr.length - 1)
  };
}

/**
 * Fallback GM program chains so even compact SF2 banks with partial presets always find a close match.
 */
const GM_PROGRAM_FALLBACKS = {
  27: [27, 26, 28, 25, 24, 0],     // Clean Electric Guitar
  29: [29, 30, 27, 28, 26, 0],     // Overdriven Guitar
  30: [30, 29, 27, 28, 0],         // Distortion Guitar
  33: [33, 34, 32, 35, 38, 0],     // Fingered Electric Bass
  34: [34, 33, 32, 38, 0],         // Picked Electric Bass
  38: [38, 39, 34, 33, 0],         // Synth / Drive Bass
  48: [48, 49, 50, 51, 40, 0],     // String Ensemble
  52: [52, 53, 54, 48, 0],         // Choir / Vocals
  61: [61, 62, 56, 60, 0],         // Brass Section
  73: [73, 72, 74, 75, 0],         // Flute / Woodwind
  81: [81, 80, 82, 87, 48, 0],     // Sawtooth Lead Synth
  0:  [0, 1, 2, 4]                 // Acoustic Grand Piano
};

export class Sf2Player {
  constructor(parsedBank, meta = {}) {
    this.bank = parsedBank;
    this.meta = Object.assign({
      id: meta.id || parsedBank.name,
      name: meta.name || parsedBank.name,
      sizeBytes: parsedBank.byteLength
    }, meta);
    // WeakMap<BaseAudioContext, Map<string, AudioBuffer>> — auto-GC'd when OfflineAudioContext finishes!
    this.ctxBufferCache = new WeakMap();
    // Active exclusive-class drum voices (e.g. hi-hat choke) for live playback
    this.exclusiveVoices = new Map();
  }

  _resolvePreset(bankNum, program) {
    const map = this.bank.presetMap;
    if (bankNum === 128) {
      return map.get(`128:${program}`) || map.get('128:0') || map.get('128:8') || map.get('128:16') || null;
    }
    const direct = map.get(`${bankNum}:${program}`);
    if (direct) return direct;
    const fallbacks = GM_PROGRAM_FALLBACKS[program] || [program, 0];
    for (const p of fallbacks) {
      const hit = map.get(`0:${p}`);
      if (hit) return hit;
    }
    return map.get('0:0') || map.values().next().value || null;
  }

  getMatchingZones(bankNum, program, midi, vel127) {
    const preset = this._resolvePreset(bankNum, program);
    if (!preset) return [];
    const matched = [];
    for (let pzIdx = 0; pzIdx < preset.zones.length; pzIdx++) {
      const pz = preset.zones[pzIdx];
      if (!rangeContains(pz[GEN_KEY_RANGE], midi)) continue;
      if (!rangeContains(pz[GEN_VEL_RANGE], vel127)) continue;
      const instObj = this.bank.instruments[pz[GEN_INSTRUMENT]];
      if (!instObj) continue;

      for (let izIdx = 0; izIdx < instObj.zones.length; izIdx++) {
        const iz = instObj.zones[izIdx];
        if (!rangeContains(iz[GEN_KEY_RANGE], midi)) continue;
        if (!rangeContains(iz[GEN_VEL_RANGE], vel127)) continue;
        const sampleId = iz[GEN_SAMPLE_ID];
        const sh = this.bank.shdr[sampleId];
        if (!sh || sh.end <= sh.start + 4) continue;

        // Combine instrument zone base + preset zone additive offsets
        const merged = Object.assign({}, iz);
        for (const [kStr, pv] of Object.entries(pz)) {
          const k = Number(kStr);
          if (ADDITIVE_GENS.has(k)) {
            const base = merged[k] !== undefined ? merged[k] : (k === GEN_SCALE_TUNING ? 100 : (k === GEN_INITIAL_FILTER_FC ? 13500 : 0));
            merged[k] = base + pv;
          }
        }
        matched.push({ sampleId, shdr: sh, gens: merged });
      }
    }
    return matched;
  }

  _getSampleBuffer(ctx, sampleId, shdr, gens) {
    let cache = this.ctxBufferCache.get(ctx);
    if (!cache) {
      cache = new Map();
      this.ctxBufferCache.set(ctx, cache);
    }
    const smplLen = this.bank.smpl.length;
    const startOff = (gens[GEN_START_ADDR_OFFSET] || 0) + (gens[GEN_START_ADDR_COARSE] || 0) * 32768;
    const endOff = (gens[GEN_END_ADDR_OFFSET] || 0) + (gens[GEN_END_ADDR_COARSE] || 0) * 32768;
    const start = Math.max(0, Math.min(smplLen - 2, shdr.start + startOff));
    const end = Math.max(start + 2, Math.min(smplLen, shdr.end + endOff));
    const len = end - start;
    const sr = Math.max(8000, Math.min(96000, shdr.sampleRate || 44100));
    const key = `${sampleId}:${start}:${end}`;

    let buf = cache.get(key);
    if (!buf) {
      buf = ctx.createBuffer(1, len, sr);
      const out = buf.getChannelData(0);
      const smpl = this.bank.smpl;
      const inv = 1.0 / 32768.0;
      for (let i = 0; i < len; i++) {
        out[i] = smpl[start + i] * inv;
      }
      cache.set(key, buf);
    }
    return { buf, start, end, sr };
  }

  /**
   * Schedules a single sampled SF2 note onto any AudioContext or OfflineAudioContext.
   * Returns true if at least one sample zone was triggered.
   */
  scheduleNote(ctx, destNode, opts) {
    const {
      bank = 0,
      program = 0,
      midi = 60,
      velocity = 0.8,
      startAt = 0,
      duration = 0.4,
      gainScale = 1.0,
      pitchCurve = null,
      playbackRate = 1.0,
      registerVoice = null,
      isOffline = false,
      isDrum = false
    } = opts;

    const clampedMidi = Math.max(0, Math.min(127, Math.round(midi)));
    const vel127 = Math.max(1, Math.min(127, Math.round(Math.max(0.08, Math.min(1.0, velocity)) * 127)));
    let zones = this.getMatchingZones(bank, program, clampedMidi, vel127);

    // For drums, if an uncommon GM drum note is missing in a compact SF2, map to closest standard drum
    if (zones.length === 0 && isDrum) {
      const drumFallback = clampedMidi <= 37 ? 36 : clampedMidi <= 40 ? 38 : clampedMidi <= 46 ? 42 : clampedMidi <= 50 ? 45 : 49;
      zones = this.getMatchingZones(128, 0, drumFallback, vel127);
    }
    if (zones.length === 0) return false;

    // Limit polyphony layers per note on mobile/busy mixes (preserve stereo pairs = 2 zones!)
    const maxZones = isOffline ? 4 : 2;
    const selectedZones = zones.length > maxZones ? zones.slice(0, maxZones) : zones;
    const layerNorm = selectedZones.length > 2 ? (1.0 / Math.sqrt(selectedZones.length / 2)) : 1.0;

    // SF2 natural velocity gain (concave curve)
    const velGain = Math.pow(Math.max(0.06, Math.min(1.25, velocity)), 1.32);

    let scheduled = 0;
    for (let zi = 0; zi < selectedZones.length; zi++) {
      const z = selectedZones[zi];
      const g = z.gens;
      const sh = z.shdr;
      const { buf, start, end, sr } = this._getSampleBuffer(ctx, z.sampleId, sh, g);

      // Hi-hat exclusive class choke in real-time playback
      const exclClass = g[GEN_EXCLUSIVE_CLASS] || 0;
      if (!isOffline && isDrum && exclClass > 0) {
        const prev = this.exclusiveVoices.get(exclClass);
        if (prev && prev.length > 0) {
          for (let k = 0; k < prev.length; k++) {
            try {
              prev[k].choke(startAt);
            } catch (_) {}
          }
          prev.length = 0;
        }
      }

      const src = ctx.createBufferSource();
      src.buffer = buf;

      // Pitch calculation (rootKey, scaleTuning, coarseTune, fineTune, pitchCorrection)
      const ovRoot = g[GEN_OVERRIDING_ROOT_KEY];
      const rootKey = (ovRoot !== undefined && ovRoot >= 0 && ovRoot <= 127)
        ? ovRoot
        : (sh.originalPitch === 255 ? 60 : sh.originalPitch);
      const scaleTuning = g[GEN_SCALE_TUNING] !== undefined ? g[GEN_SCALE_TUNING] : 100;
      const coarseTune = g[GEN_COARSE_TUNE] || 0;
      const fineTune = g[GEN_FINE_TUNE] || 0;
      const totalCents = (clampedMidi - rootKey) * scaleTuning + coarseTune * 100 + fineTune + (sh.pitchCorrection || 0);
      const baseRate = Math.max(0.06, Math.min(16.0, Math.pow(2, totalCents / 1200)));
      src.playbackRate.setValueAtTime(baseRate, startAt);

      // Smooth real-time Pitch Bend via AudioBufferSourceNode.detune (cents)
      if (!isDrum && Array.isArray(pitchCurve) && pitchCurve.length >= 2) {
        const safeRate = Math.max(0.25, Number(playbackRate) || 1.0);
        let prevT = startAt;
        for (let i = 0; i < pitchCurve.length; i++) {
          const pt = pitchCurve[i];
          if (!pt || pt.length < 2 || !Number.isFinite(pt[1])) continue;
          const dt = Math.max(0, Number(pt[0]) || 0) / safeRate;
          const offCents = Math.max(-1200, Math.min(1200, Number(pt[1]) * 100));
          const t = startAt + Math.min(duration, dt);
          if (i === 0 && dt <= 0.015) {
            src.detune.setValueAtTime(offCents, startAt);
          } else if (t > prevT + 0.005) {
            src.detune.linearRampToValueAtTime(offCents, t);
            prevT = t;
          }
        }
      }

      // Loop setup (mode 1 = continuous loop, mode 3 = loop until release)
      const sampleMode = (g[GEN_SAMPLE_MODES] || 0) & 3;
      const loopStartOff = (g[GEN_STARTLOOP_ADDR_OFFSET] || 0) + (g[GEN_STARTLOOP_ADDR_COARSE] || 0) * 32768;
      const loopEndOff = (g[GEN_ENDLOOP_ADDR_OFFSET] || 0) + (g[GEN_ENDLOOP_ADDR_COARSE] || 0) * 32768;
      const absLoopStart = sh.startLoop + loopStartOff;
      const absLoopEnd = sh.endLoop + loopEndOff;
      const hasLoop = !isDrum
        && (sampleMode === 1 || sampleMode === 3)
        && absLoopEnd > absLoopStart + 16
        && absLoopStart >= start
        && absLoopEnd <= end;

      if (hasLoop) {
        src.loop = true;
        src.loopStart = (absLoopStart - start) / sr;
        src.loopEnd = (absLoopEnd - start) / sr;
      }

      // Volume Envelope (SF2 timecents + FluidSynth/EMU 0.04 dB/cB attenuation standard)
      const attenCb = Math.max(0, g[GEN_INITIAL_ATTENUATION] || 0);
      const attenGain = Math.pow(10, -(attenCb * 0.04) / 20);
      const peakGain = Math.max(0.0005, Math.min(1.4, velGain * attenGain * gainScale * layerNorm));

      const delaySec = tc2sec(g[GEN_DELAY_VOL_ENV], 0, 0.25);
      const attackSec = tc2sec(g[GEN_ATTACK_VOL_ENV], 0.002, isDrum ? 0.02 : 0.65);
      const holdSec = tc2sec(g[GEN_HOLD_VOL_ENV], 0, 1.5);
      const decaySec = tc2sec(g[GEN_DECAY_VOL_ENV], 0.015, 6.0);
      const sustainCb = Math.max(0, Math.min(1000, g[GEN_SUSTAIN_VOL_ENV] || 0));
      const sustainRatio = Math.max(0.001, Math.pow(10, -(sustainCb / 10) / 20));
      const releaseSec = tc2sec(g[GEN_RELEASE_VOL_ENV], isDrum ? 0.06 : 0.045, isDrum ? 1.8 : 1.4);

      const sampleDurSec = buf.duration / baseRate;
      const noteStart = startAt + delaySec;

      // Drums ring naturally to their true sample length (especially crash/ride cymbals!)
      const holdDur = isDrum
        ? Math.min(Math.max(duration, sampleDurSec), 2.4)
        : Math.max(0.04, duration);
      const releaseAt = noteStart + holdDur;
      const stopAt = hasLoop
        ? releaseAt + releaseSec + 0.02
        : Math.min(noteStart + sampleDurSec + 0.02, releaseAt + releaseSec + 0.02);

      const envGain = ctx.createGain();
      if (isDrum) {
        // Punchy immediate transient for drums + smooth tail fade
        envGain.gain.setValueAtTime(peakGain, noteStart);
        if (stopAt > releaseAt + 0.02) {
          envGain.gain.setValueAtTime(peakGain, Math.max(noteStart + 0.005, releaseAt));
          envGain.gain.exponentialRampToValueAtTime(0.0001, Math.max(releaseAt + 0.015, stopAt - 0.005));
        } else {
          envGain.gain.setValueAtTime(peakGain, Math.max(noteStart + 0.005, stopAt - 0.018));
          envGain.gain.exponentialRampToValueAtTime(0.0001, Math.max(noteStart + 0.012, stopAt - 0.003));
        }
      } else {
        const atkEnd = noteStart + Math.min(attackSec, holdDur * 0.6);
        const holdEnd = Math.min(releaseAt, atkEnd + holdSec);
        const decayEnd = Math.min(releaseAt, holdEnd + decaySec);
        const sustainLevel = Math.max(0.0002, peakGain * sustainRatio);
        envGain.gain.setValueAtTime(0.0001, noteStart);
        envGain.gain.linearRampToValueAtTime(peakGain, atkEnd);
        if (holdEnd > atkEnd + 0.002) {
          envGain.gain.setValueAtTime(peakGain, holdEnd);
        }
        if (decayEnd > holdEnd + 0.005 && sustainRatio < 0.99) {
          // Interpolate where exponential decay sits at releaseAt if note ends mid-decay
          const frac = Math.min(1.0, (decayEnd - holdEnd) / Math.max(0.01, decaySec));
          const levelAtDecayEnd = Math.max(0.0002, peakGain * Math.pow(sustainRatio, frac));
          envGain.gain.exponentialRampToValueAtTime(levelAtDecayEnd, decayEnd);
          if (releaseAt > decayEnd + 0.004) {
            envGain.gain.setValueAtTime(levelAtDecayEnd, releaseAt);
          }
        } else {
          envGain.gain.setValueAtTime(peakGain, Math.max(atkEnd, releaseAt));
        }
        envGain.gain.exponentialRampToValueAtTime(0.0001, Math.max(releaseAt + 0.02, stopAt - 0.005));
      }

      // Optional lowpass filter + stereo panner (allocated ONLY when actually needed!)
      const extraNodes = [];
      let chain = src;

      const fcHz = centsToHz(g[GEN_INITIAL_FILTER_FC]);
      if (fcHz < 13500) {
        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.setValueAtTime(fcHz, startAt);
        const qCb = Math.max(0, g[GEN_INITIAL_FILTER_Q] || 0);
        lp.Q.setValueAtTime(Math.min(10, 0.707 + (qCb / 10) * 0.25), startAt);
        chain.connect(lp);
        chain = lp;
        extraNodes.push(lp);
      }

      chain.connect(envGain);
      chain = envGain;

      const panVal = Math.max(-1, Math.min(1, (g[GEN_PAN] || 0) / 500));
      if (Math.abs(panVal) > 0.04 && typeof ctx.createStereoPanner === 'function') {
        const panner = ctx.createStereoPanner();
        panner.pan.setValueAtTime(panVal, startAt);
        chain.connect(panner);
        panner.connect(destNode);
        extraNodes.push(panner);
      } else {
        chain.connect(destNode);
      }

      if (registerVoice) {
        registerVoice(src, envGain, stopAt, extraNodes.length > 0 ? extraNodes : null);
      }
      if (!isOffline && isDrum && exclClass > 0) {
        let list = this.exclusiveVoices.get(exclClass);
        if (!list) {
          list = [];
          this.exclusiveVoices.set(exclClass, list);
        }
        list.push({
          choke: (t) => {
            try {
              envGain.gain.cancelScheduledValues(t);
              envGain.gain.setTargetAtTime(0.0001, t, 0.006);
              src.stop(t + 0.025);
            } catch (_) {}
          }
        });
      }

      src.start(noteStart);
      src.stop(Math.max(noteStart + 0.02, stopAt));
      scheduled++;
    }
    return scheduled > 0;
  }
}
