export const MIDI_MIN = 36; // C2
export const MIDI_MAX = 96; // C7 (61 keys)
export const BLACK_NOTE_SET = new Set([1, 3, 6, 8, 10]);
export const GUITAR_OPEN_STRINGS = [40, 45, 50, 55, 59, 64]; // Standard E: E2 A2 D3 G3 B3 E4
export const BASS_OPEN_STRINGS = [28, 33, 38, 43];           // Standard E: E1 A1 D2 G2

export const GUITAR_TONE_PRESETS = {
  clean:     { id: 'clean',     label: '清音 Clean',      gmProgram: 27 },
  crunch:    { id: 'crunch',    label: '摇滚过载 Crunch', gmProgram: 29 },
  high_gain: { id: 'high_gain', label: '重型失真 Metal',  gmProgram: 30 }
};

export const BASS_TONE_PRESETS = {
  finger: { id: 'finger', label: '手指温暖 Finger', gmProgram: 33 },
  picked: { id: 'picked', label: '拨片颗粒 Picked', gmProgram: 34 },
  drive:  { id: 'drive',  label: '失真/电音 Drive', gmProgram: 38 }
};

/**
 * Automatically selects appropriate guitar/bass string tuning (Standard E / Drop D / Drop C# / Drop C / Low-B)
 * based on the lowest active note in the track so drop-tuned riffs fret accurately instead of clamping!
 */
export function selectOpenStringsForNotes(notes, kind = 'guitar') {
  const base = kind === 'bass' ? BASS_OPEN_STRINGS : GUITAR_OPEN_STRINGS;
  if (!Array.isArray(notes) || notes.length === 0) return base;
  let minMidi = 127;
  for (let i = 0; i < notes.length; i++) {
    const m = notes[i] && Number(notes[i].midi);
    if (Number.isFinite(m) && m < minMidi) minMidi = m;
  }
  if (kind === 'guitar') {
    if (minMidi >= 40) return GUITAR_OPEN_STRINGS;
    if (minMidi >= 38) return [38, 45, 50, 55, 59, 64]; // Drop D
    if (minMidi >= 37) return [37, 44, 49, 54, 58, 63]; // Drop C#
    return [35, 40, 45, 50, 55, 59];                    // 7-string / Drop B low extension
  }
  if (minMidi >= 28) return BASS_OPEN_STRINGS;
  if (minMidi >= 26) return [26, 33, 38, 43];           // Drop D Bass
  return [23, 28, 33, 38];                              // 5-string Low-B Bass extension
}

export const INSTRUMENTS = [
  { id: 'piano',    name: '钢琴',   short: '钢', color: '#38bdf8', glow: '#7dd3fc', hex: 0x38bdf8, stem: 'piano',  minMidi: 36, maxMidi: 96, gmProgram: 0 },
  { id: 'guitar',   name: '电吉他', short: '吉', color: '#e879f9', glow: '#f5d0fe', hex: 0xe879f9, stem: 'guitar', minMidi: 40, maxMidi: 84, gmProgram: 29 },
  { id: 'bass',     name: '贝斯',   short: '贝', color: '#fbbf24', glow: '#fde68a', hex: 0xfbbf24, stem: 'bass',   minMidi: 28, maxMidi: 60, gmProgram: 33 },
  { id: 'vocals',   name: '人声',   short: '声', color: '#a78bfa', glow: '#ddd6fe', hex: 0xa78bfa, stem: 'vocals', minMidi: 48, maxMidi: 88, gmProgram: 52 },
  { id: 'strings',  name: '弦乐',   short: '弦', color: '#34d399', glow: '#a7f3d0', hex: 0x34d399, stem: 'other',  minMidi: 45, maxMidi: 92, gmProgram: 48 },
  { id: 'brass',    name: '铜管',   short: '管', color: '#facc15', glow: '#fef08a', hex: 0xfacc15, stem: 'other',  minMidi: 50, maxMidi: 84, gmProgram: 61 },
  { id: 'woodwind', name: '木管',   short: '笛', color: '#2dd4bf', glow: '#99f6e4', hex: 0x2dd4bf, stem: 'other',  minMidi: 60, maxMidi: 96, gmProgram: 73 },
  { id: 'synth',    name: '合成器', short: '合', color: '#fb7185', glow: '#fecdd3', hex: 0xfb7185, stem: 'other',  minMidi: 48, maxMidi: 96, gmProgram: 81 },
  { id: 'drums',    name: '架子鼓', short: '鼓', color: '#fb923c', glow: '#fed7aa', hex: 0xfb923c, stem: 'drums',  minMidi: 35, maxMidi: 56, gmProgram: -1 }
];

export const INSTRUMENT_MAP = Object.fromEntries(INSTRUMENTS.map((i) => [i.id, i]));

export const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

export function midiToName(m) {
  const n = NOTE_NAMES[((m % 12) + 12) % 12];
  const oct = Math.floor(m / 12) - 1;
  return `${n}${oct}`;
}

export function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r < 10 ? '0' : ''}${r}`;
}

export function createEmptyNotes() {
  return {
    piano: [],
    guitar: [],
    bass: [],
    vocals: [],
    strings: [],
    brass: [],
    woodwind: [],
    synth: [],
    drums: []
  };
}

export function assignFret(midi, openStrings) {
  let bestString = 0;
  let bestFret = 0;
  let bestScore = 999;
  for (let s = 0; s < openStrings.length; s++) {
    const fret = midi - openStrings[s];
    if (fret >= 0 && fret <= 18) {
      const score = Math.abs(fret - 5) + s * 0.2;
      if (score < bestScore) {
        bestScore = score;
        bestString = s;
        bestFret = fret;
      }
    }
  }
  return { string: bestString, fret: Math.max(0, Math.min(18, bestFret)) };
}

export function drumTypeToMidi(type) {
  switch (type) {
    case 'kick': return 36;
    case 'snare': return 38;
    case 'hihat': return 42;
    case 'tom_low': return 43;
    case 'tom_high': return 48;
    case 'crash': return 49;
    case 'ride': return 51;
    default: return 42;
  }
}

export function drumMidiToType(midi) {
  if (midi === 35 || midi === 36) return 'kick';
  if (midi === 37 || midi === 38 || midi === 39 || midi === 40) return 'snare';
  if (midi === 41 || midi === 43 || midi === 45) return 'tom_low';
  if (midi === 47 || midi === 48 || midi === 50) return 'tom_high';
  if (midi === 51 || midi === 53 || midi === 59) return 'ride';
  if (midi === 49 || midi === 52 || midi === 55 || midi === 57) return 'crash';
  return 'hihat';
}

const CHORD_TEMPLATES = [
  { suffix: '',     intervals: [0, 4, 7] },
  { suffix: 'm',    intervals: [0, 3, 7] },
  { suffix: 'maj7', intervals: [0, 4, 7, 11] },
  { suffix: 'm7',   intervals: [0, 3, 7, 10] },
  { suffix: '7',    intervals: [0, 4, 7, 10] },
  { suffix: 'sus4', intervals: [0, 5, 7] },
  { suffix: 'sus2', intervals: [0, 2, 7] },
  { suffix: 'dim',  intervals: [0, 3, 6] },
  { suffix: 'aug',  intervals: [0, 4, 8] }
];

const HARMONIC_WEIGHTS = {
  bass: 2.2,
  piano: 1.5,
  strings: 1.3,
  guitar: 1.2,
  brass: 1.0,
  synth: 0.9,
  vocals: 0.7,
  woodwind: 0.7
};

const MAX_END_CACHE = new WeakMap();

export function buildNoteMaxEndIndex(notes) {
  if (!Array.isArray(notes) || notes.length === 0) return null;
  const cached = MAX_END_CACHE.get(notes);
  if (cached && cached.length === notes.length) return cached;
  const maxEnds = new Float32Array(notes.length);
  let curMax = -Infinity;
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const end = (n.time || 0) + (n.duration || n.d || 0.25);
    if (end > curMax) curMax = end;
    maxEnds[i] = curMax;
  }
  MAX_END_CACHE.set(notes, maxEnds);
  return maxEnds;
}

export function lowerBoundByMaxEnd(notes, targetTime) {
  if (!Array.isArray(notes) || notes.length === 0) return 0;
  const maxEnds = buildNoteMaxEndIndex(notes);
  let lo = 0;
  let hi = notes.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (maxEnds[mid] < targetTime) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * Estimates the currently sounding musical chord at timestamp `t` across harmonic tracks.
 */
export function detectChordAtTime(notesByInst, t) {
  const pcWeights = new Float32Array(12);
  let bassPc = -1;
  let bassLowest = 128;
  let totalActive = 0;

  for (const [id, weight] of Object.entries(HARMONIC_WEIGHTS)) {
    const arr = notesByInst[id];
    if (!arr || arr.length === 0) continue;
    const startIdx = lowerBoundByMaxEnd(arr, t - 0.05);
    for (let i = startIdx; i < arr.length; i++) {
      const n = arr[i];
      if (n.time > t + 0.05) break;
      if (t >= n.time - 0.03 && t <= n.time + (n.duration || 0.2) + 0.04) {
        const pc = ((n.midi % 12) + 12) % 12;
        pcWeights[pc] += weight * (0.6 + (n.velocity || 0.7) * 0.4);
        totalActive++;
        if (n.midi < bassLowest) {
          bassLowest = n.midi;
          bassPc = pc;
        }
      }
    }
  }

  if (totalActive < 2) return '--';

  let bestName = '--';
  let bestScore = -1;
  for (let root = 0; root < 12; root++) {
    if (pcWeights[root] < 0.2) continue;
    for (const tpl of CHORD_TEMPLATES) {
      let score = 0;
      let matched = 0;
      for (const iv of tpl.intervals) {
        const w = pcWeights[(root + iv) % 12];
        if (w > 0.1) {
          score += w;
          matched++;
        } else {
          score -= 0.45;
        }
      }
      if (matched < 2) continue;
      if (root === bassPc) score += 0.9;
      if (tpl.intervals.length === 3) score += 0.12; // Slight preference for clean triads when tied
      if (score > bestScore) {
        bestScore = score;
        bestName = `${NOTE_NAMES[root]}${tpl.suffix}`;
      }
    }
  }
  return bestScore > 1.2 ? bestName : '--';
}

export function buildDemoSong(id) {
  const notes = createEmptyNotes();

  if (id === 'cyber_rock') {
    const bpm = 124;
    const beat = 60 / bpm;
    const step = beat / 2;
    const chords = [
      { root: 45, bassRoot: 33, piano: [57, 60, 64, 69], str: [69, 72], brass: [64, 69], vocal: [72, 71, 69, 64], flute: [81, 84, 83, 81], synth: [81, 79, 76, 79] },
      { root: 41, bassRoot: 29, piano: [53, 57, 60, 65], str: [65, 69], brass: [60, 65], vocal: [69, 69, 67, 65], flute: [77, 81, 79, 77], synth: [77, 76, 72, 76] },
      { root: 48, bassRoot: 36, piano: [60, 64, 67, 72], str: [67, 72], brass: [64, 67], vocal: [72, 74, 76, 72], flute: [84, 83, 79, 84], synth: [79, 84, 83, 79] },
      { root: 43, bassRoot: 31, piano: [55, 59, 62, 67], str: [67, 71], brass: [62, 67], vocal: [71, 69, 67, 62], flute: [79, 83, 86, 83], synth: [79, 74, 76, 74] }
    ];
    const totalBars = 12;
    for (let bar = 0; bar < totalBars; bar++) {
      const c = chords[bar % 4];
      const barTime = 0.25 + bar * 4 * beat;

      for (let i = 0; i < 8; i++) {
        notes.piano.push({ midi: c.piano[i % 4], time: barTime + i * step, duration: step * 0.9, velocity: 0.68, played: false });
      }
      [0, 1.5, 3, 4, 5.5, 6.5].forEach((rs) => {
        const t = barTime + rs * step;
        const gRoot = c.root + 12;
        [gRoot, gRoot + 7].forEach((m) => {
          const pos = assignFret(m, GUITAR_OPEN_STRINGS);
          notes.guitar.push({ midi: m, string: pos.string, fret: pos.fret, time: t, duration: step * 0.85, velocity: 0.72, played: false });
        });
      });
      for (let i = 0; i < 4; i++) {
        const bm = i === 3 ? c.bassRoot + 7 : c.bassRoot;
        const bpos = assignFret(bm, BASS_OPEN_STRINGS);
        notes.bass.push({ midi: bm, string: bpos.string, fret: bpos.fret, time: barTime + i * beat, duration: beat * 0.85, velocity: 0.86, played: false });
      }
      if (bar >= 1) {
        c.vocal.forEach((vm, idx) => {
          notes.vocals.push({ midi: vm, time: barTime + idx * beat + step * 0.25, duration: beat * 0.8, velocity: 0.78, played: false });
        });
        c.str.forEach((sm) => {
          notes.strings.push({ midi: sm, time: barTime, duration: beat * 3.8, velocity: 0.58, played: false });
        });
      }
      if (bar >= 2) {
        // Punchy brass stabs on beat 1 & upbeat of 3
        [0, 2.5].forEach((bOff) => {
          c.brass.forEach((bm) => {
            notes.brass.push({ midi: bm, time: barTime + bOff * beat, duration: step * 0.95, velocity: 0.8, played: false });
          });
        });
        c.synth.forEach((lm, idx) => {
          notes.synth.push({ midi: lm, time: barTime + idx * beat, duration: beat * 0.72, velocity: 0.74, played: false });
        });
      }
      if (bar >= 4 && bar % 2 === 0) {
        c.flute.forEach((fm, idx) => {
          notes.woodwind.push({ midi: fm, time: barTime + idx * beat, duration: beat * 0.82, velocity: 0.65, played: false });
        });
      }

      for (let i = 0; i < 8; i++) {
        const t = barTime + i * step;
        if (i === 0 && bar % 4 === 0) {
          notes.drums.push({ type: 'crash', midi: drumTypeToMidi('crash'), time: t, duration: 0.36, velocity: 0.9, played: false });
        }
        const cym = bar >= 6 ? 'ride' : 'hihat';
        notes.drums.push({ type: cym, midi: drumTypeToMidi(cym), time: t, duration: 0.14, velocity: i % 2 === 0 ? 0.72 : 0.44, played: false });
        if (i === 0 || i === 4 || (bar % 2 === 1 && i === 5)) {
          notes.drums.push({ type: 'kick', midi: drumTypeToMidi('kick'), time: t, duration: 0.2, velocity: 0.95, played: false });
        }
        if (i === 2 || i === 6) {
          notes.drums.push({ type: 'snare', midi: drumTypeToMidi('snare'), time: t, duration: 0.18, velocity: 0.88, played: false });
        }
        if (bar % 4 === 3 && i === 6) {
          notes.drums.push({ type: 'tom_high', midi: drumTypeToMidi('tom_high'), time: t + step * 0.5, duration: 0.2, velocity: 0.82, played: false });
        }
        if (bar % 4 === 3 && i === 7) {
          notes.drums.push({ type: 'tom_low', midi: drumTypeToMidi('tom_low'), time: t + step * 0.35, duration: 0.22, velocity: 0.86, played: false });
        }
      }
    }
    return { ...notes, bpm, duration: 0.25 + totalBars * 4 * beat + 1.5 };
  }

  if (id === 'brass_jazz_symphony') {
    const bpm = 118;
    const beat = 60 / bpm;
    const chords = [
      { bass: [38, 41, 45, 43], piano: [62, 65, 69, 72], guitar: [57, 60, 65], brass: [65, 69, 74], flute: [81, 84, 86, 84], vocal: [74, 72, 69, 72], str: [69, 72], synth: [77, 81] },
      { bass: [43, 47, 50, 48], piano: [62, 65, 67, 71], guitar: [55, 59, 65], brass: [67, 71, 74], flute: [83, 86, 88, 86], vocal: [71, 74, 77, 74], str: [67, 71], synth: [79, 83] },
      { bass: [36, 40, 43, 47], piano: [60, 64, 67, 71], guitar: [52, 55, 60], brass: [64, 67, 72], flute: [84, 88, 86, 84], vocal: [76, 74, 72, 71], str: [64, 67], synth: [84, 88] },
      { bass: [33, 36, 40, 39], piano: [57, 61, 64, 67], guitar: [55, 61, 64], brass: [61, 64, 69], flute: [81, 85, 88, 85], vocal: [73, 76, 73, 69], str: [64, 69], synth: [81, 85] }
    ];
    const totalBars = 12;
    for (let bar = 0; bar < totalBars; bar++) {
      const c = chords[bar % 4];
      const barTime = 0.25 + bar * 4 * beat;

      // Walking bass
      c.bass.forEach((bm, idx) => {
        const bp = assignFret(bm, BASS_OPEN_STRINGS);
        notes.bass.push({ midi: bm, string: bp.string, fret: bp.fret, time: barTime + idx * beat, duration: beat * 0.9, velocity: 0.86, played: false });
      });
      // Syncopated jazz piano comping
      [0, 1.5, 3].forEach((bOff) => {
        c.piano.forEach((pm) => {
          notes.piano.push({ midi: pm, time: barTime + bOff * beat, duration: beat * 0.65, velocity: 0.62, played: false });
        });
      });
      // Clean guitar chord voicings on beats 2 & 4
      [1, 3].forEach((bOff) => {
        c.guitar.forEach((gm) => {
          const gp = assignFret(gm, GUITAR_OPEN_STRINGS);
          notes.guitar.push({ midi: gm, string: gp.string, fret: gp.fret, time: barTime + bOff * beat, duration: beat * 0.5, velocity: 0.58, played: false });
        });
      });
      // Bold Brass section hits
      [0, 2.66].forEach((bOff, idx) => {
        c.brass.forEach((bm) => {
          notes.brass.push({ midi: bm, time: barTime + bOff * beat, duration: idx === 0 ? beat * 0.7 : beat * 0.45, velocity: 0.85, played: false });
        });
      });
      // Expressive Flute solo
      if (bar >= 1) {
        c.flute.forEach((fm, idx) => {
          notes.woodwind.push({ midi: fm, time: barTime + idx * beat + beat * 0.15, duration: beat * 0.72, velocity: 0.74, played: false });
        });
      }
      // Smooth Strings & Vocal melody
      c.str.forEach((sm) => notes.strings.push({ midi: sm, time: barTime, duration: beat * 3.8, velocity: 0.54, played: false }));
      if (bar >= 2) {
        c.vocal.forEach((vm, idx) => {
          notes.vocals.push({ midi: vm, time: barTime + idx * beat, duration: beat * 0.82, velocity: 0.76, played: false });
        });
      }
      // Synth sparkles
      if (bar >= 4) {
        c.synth.forEach((sm, idx) => {
          notes.synth.push({ midi: sm, time: barTime + (idx * 2 + 0.5) * beat, duration: beat * 0.6, velocity: 0.55, played: false });
        });
      }
      // Swing ride + brush snare + kick + toms
      for (let b = 0; b < 4; b++) {
        const t = barTime + b * beat;
        notes.drums.push({ type: 'ride', midi: drumTypeToMidi('ride'), time: t, duration: 0.24, velocity: 0.72, played: false });
        if (b === 1 || b === 3) {
          notes.drums.push({ type: 'ride', midi: drumTypeToMidi('ride'), time: t + beat * 0.66, duration: 0.18, velocity: 0.54, played: false });
          notes.drums.push({ type: 'hihat', midi: drumTypeToMidi('hihat'), time: t, duration: 0.1, velocity: 0.52, played: false });
          notes.drums.push({ type: 'snare', midi: drumTypeToMidi('snare'), time: t, duration: 0.14, velocity: 0.68, played: false });
        }
        if (b === 0 || b === 2) {
          notes.drums.push({ type: 'kick', midi: drumTypeToMidi('kick'), time: t, duration: 0.18, velocity: 0.78, played: false });
        }
      }
      if (bar % 4 === 3) {
        notes.drums.push({ type: 'tom_high', midi: drumTypeToMidi('tom_high'), time: barTime + 3.2 * beat, duration: 0.18, velocity: 0.75, played: false });
        notes.drums.push({ type: 'tom_low', midi: drumTypeToMidi('tom_low'), time: barTime + 3.6 * beat, duration: 0.2, velocity: 0.8, played: false });
      }
      if (bar % 4 === 0) {
        notes.drums.push({ type: 'crash', midi: drumTypeToMidi('crash'), time: barTime, duration: 0.36, velocity: 0.82, played: false });
      }
    }
    return { ...notes, bpm, duration: 0.25 + totalBars * 4 * beat + 1.5 };
  }

  // Default: moonlight_fusion (9 instruments)
  const bpm = 104;
  const beat = 60 / bpm;
  const step = beat / 3;
  const chords = [
    { bass: 40, tri: [56, 61, 64], str: [68, 73], vocal: [73, 76, 75, 73], brass: [61, 64], flute: [80, 83, 85, 83], lead: [76, 75, 76, 80] },
    { bass: 39, tri: [56, 61, 64], str: [68, 71], vocal: [71, 73, 75, 71], brass: [59, 64], flute: [78, 80, 83, 80], lead: [75, 73, 75, 78] },
    { bass: 37, tri: [57, 61, 64], str: [69, 73], vocal: [73, 76, 78, 76], brass: [61, 69], flute: [81, 85, 83, 81], lead: [73, 76, 73, 71] },
    { bass: 42, tri: [57, 62, 66], str: [69, 74], vocal: [74, 73, 71, 69], brass: [62, 66], flute: [78, 81, 86, 81], lead: [74, 73, 71, 69] }
  ];
  const totalBars = 10;
  for (let bar = 0; bar < totalBars; bar++) {
    const c = chords[bar % 4];
    const barTime = 0.25 + bar * 4 * beat;
    for (let i = 0; i < 12; i++) {
      notes.piano.push({ midi: c.tri[i % 3], time: barTime + i * step, duration: step * 1.4, velocity: 0.58, played: false });
    }
    [c.tri[0] - 12, c.tri[2] - 12, c.tri[1], c.tri[2]].forEach((m, idx) => {
      const pos = assignFret(m, GUITAR_OPEN_STRINGS);
      notes.guitar.push({ midi: m, string: pos.string, fret: pos.fret, time: barTime + idx * beat, duration: beat * 0.85, velocity: 0.62, played: false });
    });
    const bpos = assignFret(c.bass - 12, BASS_OPEN_STRINGS);
    notes.bass.push({ midi: c.bass - 12, string: bpos.string, fret: bpos.fret, time: barTime, duration: beat * 3.7, velocity: 0.82, played: false });
    c.str.forEach((sm) => notes.strings.push({ midi: sm, time: barTime, duration: beat * 3.8, velocity: 0.62, played: false }));
    if (bar >= 1) {
      c.vocal.forEach((vm, idx) => notes.vocals.push({ midi: vm, time: barTime + idx * beat, duration: beat * 0.88, velocity: 0.72, played: false }));
      c.lead.forEach((lm, idx) => notes.synth.push({ midi: lm, time: barTime + idx * beat, duration: beat * 0.8, velocity: 0.7, played: false }));
    }
    if (bar >= 2) {
      c.brass.forEach((bm) => notes.brass.push({ midi: bm, time: barTime + beat * 2, duration: beat * 1.5, velocity: 0.62, played: false }));
      c.flute.forEach((fm, idx) => notes.woodwind.push({ midi: fm, time: barTime + idx * beat, duration: beat * 0.78, velocity: 0.64, played: false }));
    }
    notes.drums.push({ type: 'kick', midi: drumTypeToMidi('kick'), time: barTime, duration: 0.2, velocity: 0.85, played: false });
    notes.drums.push({ type: 'snare', midi: drumTypeToMidi('snare'), time: barTime + beat * 2, duration: 0.18, velocity: 0.72, played: false });
    for (let b = 0; b < 4; b++) {
      notes.drums.push({ type: b === 0 ? 'ride' : 'hihat', midi: drumTypeToMidi(b === 0 ? 'ride' : 'hihat'), time: barTime + b * beat, duration: 0.12, velocity: 0.5, played: false });
    }
  }
  return { ...notes, bpm, duration: 0.25 + totalBars * 4 * beat + 1.5 };
}
