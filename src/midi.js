import {
  MIDI_MIN,
  MIDI_MAX,
  GUITAR_OPEN_STRINGS,
  BASS_OPEN_STRINGS,
  GUITAR_TONE_PRESETS,
  BASS_TONE_PRESETS,
  INSTRUMENTS,
  assignFret,
  createEmptyNotes,
  drumMidiToType,
  drumTypeToMidi
} from './instruments.js';

function inferInstFromTrackName(name) {
  if (!name) return null;
  const s = name.toLowerCase();
  if (/drum|perc|kit|kick|snare|hat|cymbal/.test(s)) return 'drums';
  if (/bass/.test(s)) return 'bass';
  if (/guitar|gtr|overdrive|distort|acoustic|electric/.test(s)) return 'guitar';
  if (/vocal|voice|sing|choir|vox|lyric|melody/.test(s)) return 'vocals';
  if (/string|violin|viola|cello|orch|ensemble|harp|pad/.test(s)) return 'strings';
  if (/brass|trumpet|horn|sax|tromb|tuba/.test(s)) return 'brass';
  if (/flute|woodwind|clarinet|oboe|piccolo|recorder|bassoon/.test(s)) return 'woodwind';
  if (/synth|lead|arp|saw|square|pluck|edm|poly/.test(s)) return 'synth';
  if (/piano|keys|keyb|organ|epiano|grand|rhodes/.test(s)) return 'piano';
  return null;
}

/**
 * Parses Standard MIDI Files (.mid / .midi / .kar / RIFF-MIDI) with full 128-program GM routing
 * + MIDI Track Name heuristic fallback across all 9 AeroStage instruments + 7-piece drum kit + BPM extraction.
 */
export function parseMidiFile(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  // Support RIFF-wrapped MIDI (RIFF....RMID) by scanning for `MThd` in the first 64 bytes
  let headerOffset = 0;
  const maxScan = Math.min(bytes.length - 4, 64);
  for (let i = 0; i <= maxScan; i++) {
    if (bytes[i] === 0x4d && bytes[i + 1] === 0x54 && bytes[i + 2] === 0x68 && bytes[i + 3] === 0x64) {
      headerOffset = i;
      break;
    }
  }
  const view = new DataView(arrayBuffer, headerOffset);
  let pos = 0;
  const readStr = (n) => {
    let s = '';
    for (let i = 0; i < n && pos < view.byteLength; i++) s += String.fromCharCode(view.getUint8(pos++));
    return s;
  };
  const readU32 = () => { const v = view.getUint32(pos); pos += 4; return v; };
  const readU16 = () => { const v = view.getUint16(pos); pos += 2; return v; };
  const readVLQ = () => {
    let val = 0;
    let count = 0;
    while (pos < view.byteLength && count < 4) {
      const b = view.getUint8(pos++);
      val = (val << 7) | (b & 0x7f);
      count++;
      if (!(b & 0x80)) break;
    }
    return val;
  };

  if (readStr(4) !== 'MThd') throw new Error('不是有效的 MIDI 文件（缺少 MThd 头）');
  const headerLen = readU32();
  readU16(); // format
  const numTracks = readU16();
  const division = readU16();
  const ticksPerBeat = (division & 0x8000) ? 480 : Math.max(1, division);
  pos = 8 + headerLen;

  const tempoEvents = [{ tick: 0, usPerBeat: 500000 }];
  const rawEvents = [];
  const textDec = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;

  for (let t = 0; t < numTracks && pos + 8 <= view.byteLength; t++) {
    const chunkType = readStr(4);
    const chunkLen = readU32();
    const trackEnd = Math.min(view.byteLength, pos + chunkLen);
    if (chunkType !== 'MTrk') { pos = trackEnd; continue; }
    let tick = 0;
    let runningStatus = 0;
    const trackPrograms = {};
    const trackHasProg = {};
    let trackNameHint = null;

    while (pos < trackEnd) {
      tick += readVLQ();
      if (pos >= trackEnd) break;
      let status = view.getUint8(pos);
      if (status < 0x80) {
        status = runningStatus;
      } else {
        pos++;
        if (status < 0xf0) runningStatus = status;
      }

      if (status === 0xff) {
        if (pos >= trackEnd) break;
        const metaType = view.getUint8(pos++);
        const len = readVLQ();
        if (metaType === 0x51 && len === 3 && pos + 3 <= trackEnd) {
          const us = (view.getUint8(pos) << 16) | (view.getUint8(pos + 1) << 8) | view.getUint8(pos + 2);
          if (us > 0) tempoEvents.push({ tick, usPerBeat: us });
        } else if ((metaType === 0x03 || metaType === 0x04) && len > 0 && pos + len <= trackEnd) {
          try {
            const slice = bytes.subarray(headerOffset + pos, headerOffset + pos + len);
            const txt = textDec ? textDec.decode(slice) : String.fromCharCode(...slice);
            const inferred = inferInstFromTrackName(txt);
            if (inferred && !trackNameHint) trackNameHint = inferred;
          } catch (_) {}
        }
        pos = Math.min(trackEnd, pos + len);
      } else if (status === 0xf0 || status === 0xf7) {
        const len = readVLQ();
        pos = Math.min(trackEnd, pos + len);
      } else {
        const type = status & 0xf0;
        const ch = status & 0x0f;
        if (type === 0xc0 || type === 0xd0) {
          if (pos >= trackEnd) break;
          const d1 = view.getUint8(pos++);
          if (type === 0xc0) {
            trackPrograms[ch] = d1;
            trackHasProg[ch] = true;
          }
        } else {
          if (pos + 1 >= trackEnd) break;
          const d1 = view.getUint8(pos++);
          const d2 = view.getUint8(pos++);
          if (type === 0x90 && d2 > 0) {
            rawEvents.push({
              tick,
              on: true,
              ch,
              trk: t,
              prog: trackHasProg[ch] ? trackPrograms[ch] : -1,
              nameHint: trackNameHint,
              midi: d1,
              vel: d2 / 127
            });
          } else if (type === 0x80 || (type === 0x90 && d2 === 0)) {
            rawEvents.push({
              tick,
              on: false,
              ch,
              trk: t,
              prog: trackHasProg[ch] ? trackPrograms[ch] : -1,
              nameHint: trackNameHint,
              midi: d1,
              vel: 0
            });
          }
        }
      }
    }
    pos = trackEnd;
  }

  tempoEvents.sort((a, b) => a.tick - b.tick);
  // Prefer actual file tempo event over the default 120 BPM fallback
  const fileTempos = tempoEvents.slice(1).filter((e) => e.usPerBeat > 0);
  const primaryTempo = fileTempos[0] || tempoEvents[0];
  const bpm = Math.round(Math.max(40, Math.min(240, 60000000 / primaryTempo.usPerBeat)));

  function tickToSec(targetTick) {
    let sec = 0;
    let lastTick = 0;
    let usPerBeat = 500000;
    for (const te of tempoEvents) {
      if (te.tick > targetTick) break;
      sec += ((te.tick - lastTick) / ticksPerBeat) * (usPerBeat / 1e6);
      lastTick = te.tick;
      usPerBeat = te.usPerBeat;
    }
    return sec + ((targetTick - lastTick) / ticksPerBeat) * (usPerBeat / 1e6);
  }

  rawEvents.sort((a, b) => a.tick - b.tick);
  const activeMap = new Map();
  const notes = createEmptyNotes();
  let maxTime = 5;

  const pushRoutedNote = (st, endSec) => {
    const dur = Math.max(0.04, Math.min(6.0, endSec - st.time));
    const m = Math.max(28, Math.min(96, st.midi));
    const p = st.prog;

    let target = null;
    if (p >= 32 && p <= 39) target = 'bass';
    else if (p >= 24 && p <= 31) target = 'guitar';
    else if (p >= 52 && p <= 55) target = 'vocals';
    else if (p >= 40 && p <= 51) target = 'strings';
    else if (p >= 56 && p <= 71) target = 'brass';
    else if (p >= 72 && p <= 79) target = 'woodwind';
    else if (p >= 80 && p <= 111) target = 'synth';
    else if (p >= 0 && p <= 23) target = (st.nameHint && st.nameHint !== 'drums') ? st.nameHint : 'piano';
    else if (st.nameHint && st.nameHint !== 'drums') target = st.nameHint;
    else target = 'piano';

    if (target === 'bass') {
      const bp = assignFret(m, BASS_OPEN_STRINGS);
      notes.bass.push({ midi: m, string: bp.string, fret: bp.fret, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (target === 'guitar') {
      const gp = assignFret(m, GUITAR_OPEN_STRINGS);
      notes.guitar.push({ midi: m, string: gp.string, fret: gp.fret, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (target === 'piano') {
      notes.piano.push({ midi: Math.max(MIDI_MIN, Math.min(MIDI_MAX, m)), time: st.time, duration: dur, velocity: st.vel, played: false });
    } else {
      notes[target].push({ midi: m, time: st.time, duration: dur, velocity: st.vel, played: false });
    }

    if (st.time + dur > maxTime) maxTime = st.time + dur;
  };

  for (const ev of rawEvents) {
    const sec = 0.4 + tickToSec(ev.tick);
    if (ev.ch === 9 || ev.nameHint === 'drums') {
      if (ev.on) {
        const dtype = drumMidiToType(ev.midi);
        notes.drums.push({
          type: dtype,
          midi: drumTypeToMidi(dtype),
          time: sec,
          duration: dtype === 'crash' ? 0.34 : dtype === 'ride' ? 0.24 : 0.16,
          velocity: Math.max(0.25, ev.vel),
          played: false
        });
        if (sec > maxTime) maxTime = sec;
      }
      continue;
    }

    const key = `${ev.trk}_${ev.ch}_${ev.midi}`;
    if (ev.on) {
      if (activeMap.has(key)) {
        pushRoutedNote(activeMap.get(key), sec);
      }
      activeMap.set(key, { time: sec, vel: Math.max(0.25, ev.vel), prog: ev.prog, nameHint: ev.nameHint, midi: ev.midi });
    } else if (activeMap.has(key)) {
      const st = activeMap.get(key);
      activeMap.delete(key);
      pushRoutedNote(st, sec);
    }
  }

  // Close any unclosed notes cleanly
  for (const st of activeMap.values()) {
    pushRoutedNote(st, Math.max(st.time + 0.35, maxTime));
  }

  for (const inst of INSTRUMENTS) {
    notes[inst.id].sort((a, b) => a.time - b.time);
  }

  return { ...notes, bpm, duration: maxTime + 1.5 };
}

function writeVLQ(out, value) {
  let v = Math.max(0, Math.floor(value));
  const bytes = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    bytes.push((v & 0x7f) | 0x80);
    v >>= 7;
  }
  for (let i = bytes.length - 1; i >= 0; i--) out.push(bytes[i]);
}

function pushU16(out, v) {
  out.push((v >> 8) & 0xff, v & 0xff);
}

function pushU32(out, v) {
  out.push((v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff);
}

function buildTrackChunk(events) {
  events.sort((a, b) => a.tick - b.tick || a.order - b.order);
  const data = [];
  let prevTick = 0;
  for (const ev of events) {
    const dt = Math.max(0, ev.tick - prevTick);
    writeVLQ(data, dt);
    for (let i = 0; i < ev.bytes.length; i++) data.push(ev.bytes[i]);
    prevTick = ev.tick;
  }
  // End of Track
  writeVLQ(data, 0);
  data.push(0xff, 0x2f, 0x00);

  const chunk = [0x4d, 0x54, 0x72, 0x6b]; // MTrk
  pushU32(chunk, data.length);
  for (let i = 0; i < data.length; i++) chunk.push(data[i]);
  return chunk;
}

function semitonesToPitchBend14(semis, rangeSemi = 2.0) {
  const clamped = Math.max(-rangeSemi, Math.min(rangeSemi, Number(semis) || 0));
  return Math.max(0, Math.min(16383, Math.round(8192 + (clamped / rangeSemi) * 8191)));
}

/**
 * Exports all 9 AeroStage instrument tracks into a Standard MIDI File (SMF Type 1) Uint8Array.
 * - Aligns Beat 1 (`beatOffset`) squarely onto Bar 1 Beat 1 (Tick 0) for FL Studio / Ableton / Cubase
 * - Writes matching GM Program Changes (honoring selected Guitar/Bass tone presets), stereo pan & reverb
 * - Encodes RPN +/-2 semitone sensitivity + monophonic-safe 14-bit Pitch Bend (`0xE0`) from `pitch_curve`
 *   so guitar bends, bass slides, vocal vibrato & synth glides translate cleanly to any DAW!
 */
export function exportSongToMidiBytes(
  notesByInst,
  bpm = 120,
  title = 'AeroStage 3D Export',
  beatOffset = 0,
  options = {}
) {
  const ppq = 480;
  const safeBpm = Math.max(40, Math.min(240, Number(bpm) || 120));
  const beatSec = 60 / safeBpm;
  const usPerBeat = Math.round(60000000 / safeBpm);
  const secToTick = (sec) => Math.max(0, Math.round((sec * safeBpm / 60) * ppq));
  const encoder = new TextEncoder();
  const includePitchBend = options.includePitchBend !== false;
  const bendRangeSemi = 2.0;

  const guitarPreset = GUITAR_TONE_PRESETS[options.guitarTone] || GUITAR_TONE_PRESETS.crunch;
  const bassPreset = BASS_TONE_PRESETS[options.bassTone] || BASS_TONE_PRESETS.finger;

  // Compute Beat-1 phase alignment shift so exported MIDI lands cleanly on DAW measure lines
  const rawOff = Number(beatOffset) || 0;
  const normOff = rawOff > 0.004 && rawOff < beatSec ? rawOff : 0;
  let timeShift = 0;
  if (normOff > 0) {
    let minNoteT = Infinity;
    for (const inst of INSTRUMENTS) {
      const arr = notesByInst[inst.id] || [];
      if (arr.length > 0 && Number.isFinite(arr[0].time)) {
        minNoteT = Math.min(minNoteT, arr[0].time);
      }
    }
    if (minNoteT >= normOff - 0.04) {
      timeShift = -normOff;
    } else {
      // Preserve anacrusis/pickup notes while snapping all downbeats strictly to DAW bar grid
      timeShift = beatSec - normOff;
    }
  }

  const tracks = [];

  // Track 0: Title + 4/4 Time Signature + Real Set Tempo Meta
  const titleBytes = Array.from(encoder.encode(title.slice(0, 64)));
  const metaEvents = [
    { tick: 0, order: 0, bytes: [0xff, 0x03, titleBytes.length, ...titleBytes] },
    { tick: 0, order: 1, bytes: [0xff, 0x58, 0x04, 0x04, 0x02, 0x18, 0x08] },
    { tick: 0, order: 2, bytes: [0xff, 0x51, 0x03, (usPerBeat >> 16) & 0xff, (usPerBeat >> 8) & 0xff, usPerBeat & 0xff] }
  ];
  tracks.push(buildTrackChunk(metaEvents));

  const channelMap = {
    piano: 0,
    guitar: 1,
    bass: 2,
    vocals: 3,
    strings: 4,
    brass: 5,
    woodwind: 6,
    synth: 7,
    drums: 9
  };

  // Studio GM staging (CC7 vol, CC10 pan, CC91 reverb, CC93 chorus) so shared MIDIs sound mixed out of the box
  const mixSpecs = {
    piano:    { vol: 108, pan: 58, rev: 42, cho: 12 },
    guitar:   { vol: 102, pan: 42, rev: 28, cho: 22 },
    bass:     { vol: 112, pan: 64, rev: 8,  cho: 4  },
    vocals:   { vol: 104, pan: 64, rev: 50, cho: 26 },
    strings:  { vol: 92,  pan: 84, rev: 64, cho: 44 },
    brass:    { vol: 98,  pan: 76, rev: 44, cho: 16 },
    woodwind: { vol: 98,  pan: 50, rev: 52, cho: 14 },
    synth:    { vol: 98,  pan: 88, rev: 46, cho: 52 },
    drums:    { vol: 114, pan: 64, rev: 20, cho: 0  }
  };
  const expressiveTracks = new Set(['guitar', 'bass', 'vocals', 'strings', 'brass', 'woodwind', 'synth']);

  for (const inst of INSTRUMENTS) {
    const arr = notesByInst[inst.id] || [];
    // Skip empty tracks so exported MIDI stays clean without zero-note waste tracks
    if (arr.length === 0) continue;
    const ch = channelMap[inst.id];
    const nameBytes = Array.from(encoder.encode(inst.id));
    const events = [
      { tick: 0, order: 0, bytes: [0xff, 0x03, nameBytes.length, ...nameBytes] }
    ];

    let gmProg = inst.gmProgram;
    if (inst.id === 'guitar') gmProg = guitarPreset.gmProgram;
    else if (inst.id === 'bass') gmProg = bassPreset.gmProgram;

    if (gmProg >= 0) {
      events.push({ tick: 0, order: 0, bytes: [0xc0 | ch, gmProg & 0x7f] });
    }
    const spec = mixSpecs[inst.id];
    if (spec) {
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 7, spec.vol] });
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 10, spec.pan] });
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 91, spec.rev] });
      if (spec.cho > 0) events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 93, spec.cho] });
    }

    const canBend = includePitchBend && expressiveTracks.has(inst.id);
    if (canBend) {
      // Standard RPN 0,0 Pitch Bend Sensitivity = +/- 2 semitones + center wheel
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 101, 0] });
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 100, 0] });
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 6, Math.round(bendRangeSemi)] });
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 38, 0] });
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 101, 127] });
      events.push({ tick: 0, order: 0, bytes: [0xb0 | ch, 100, 127] });
      events.push({ tick: 0, order: 0, bytes: [0xe0 | ch, 0x00, 0x40] });
    }

    // Precompute sorted intervals so Pitch Bend is ONLY emitted on monophonic passages (never detunes chords!)
    // Also guard against identical-tick/overlapping same-pitch events (e.g. post-quantize collisions)
    // so exported Standard MIDI files NEVER emit malformed overlapping NoteOn/NoteOff pairs on the same pitch!
    const rawSpans = arr.map((n) => {
      const st = Math.max(0, (n.time || 0) + timeShift);
      const dur = Math.max(0.04, n.duration || 0.16);
      const midi = Math.max(0, Math.min(127, Math.round(n.midi || 60)));
      const vel = Math.max(16, Math.min(127, Math.round((n.velocity ?? 0.72) * 127)));
      const tOn = secToTick(st);
      const tOff = Math.max(tOn + 24, secToTick(st + dur));
      return { n, st, end: st + dur, midi, vel, tOn, tOff };
    });

    let spans = rawSpans;
    if (inst.id !== 'drums' && rawSpans.length > 1) {
      const byPitch = new Map();
      for (const s of rawSpans) {
        if (!byPitch.has(s.midi)) byPitch.set(s.midi, []);
        byPitch.get(s.midi).push(s);
      }
      const cleaned = [];
      for (const list of byPitch.values()) {
        list.sort((a, b) => a.tOn - b.tOn || b.tOff - a.tOff || b.vel - a.vel);
        const kept = [];
        for (const cur of list) {
          if (kept.length > 0) {
            const prev = kept[kept.length - 1];
            // Collapse exact/near-exact same-tick same-pitch duplicates (keep longer sustain + higher velocity)
            if (cur.tOn <= prev.tOn + 4) {
              if (cur.tOff > prev.tOff) {
                prev.tOff = cur.tOff;
                prev.end = Math.max(prev.end, cur.end);
              }
              if (cur.vel > prev.vel) prev.vel = cur.vel;
              continue;
            }
            // Prevent same-pitch NoteOff from firing after the next NoteOn (corrupts DAWs/RustySynth)
            if (prev.tOff >= cur.tOn) {
              prev.tOff = Math.max(prev.tOn + 1, cur.tOn - 1);
            }
          }
          kept.push(cur);
        }
        for (const k of kept) cleaned.push(k);
      }
      cleaned.sort((a, b) => a.tOn - b.tOn || a.midi - b.midi);
      spans = cleaned;
    }

    for (let i = 0; i < spans.length; i++) {
      const { n, st, end, midi, vel, tOn, tOff } = spans[i];
      events.push({ tick: tOn, order: 3, bytes: [0x90 | ch, midi, vel] });
      events.push({ tick: tOff, order: 1, bytes: [0x80 | ch, midi, 0] });

      if (canBend && Array.isArray(n.pitch_curve) && n.pitch_curve.length >= 2) {
        let maxOff = 0;
        for (let k = 0; k < n.pitch_curve.length; k++) {
          const pt = n.pitch_curve[k];
          if (pt && pt.length >= 2 && Number.isFinite(pt[1])) {
            const a = Math.abs(pt[1]);
            if (a > maxOff) maxOff = a;
          }
        }
        if (maxOff >= 0.08) {
          let overlapsAnother = false;
          for (let j = 0; j < spans.length; j++) {
            if (i === j) continue;
            if (spans[j].st < end - 0.025 && spans[j].end > st + 0.025) {
              overlapsAnother = true;
              break;
            }
          }
          if (!overlapsAnother) {
            let lastVal = 8192;
            for (let k = 0; k < n.pitch_curve.length; k++) {
              const pt = n.pitch_curve[k];
              if (!pt || pt.length < 2) continue;
              const dt = Math.max(0, Math.min(end - st, Number(pt[0]) || 0));
              const tick = Math.min(tOff - 1, secToTick(st + dt));
              const val = semitonesToPitchBend14(pt[1], bendRangeSemi);
              if (Math.abs(val - lastVal) >= 48 || (k === 0 && val !== 8192)) {
                events.push({ tick, order: 2, bytes: [0xe0 | ch, val & 0x7f, (val >> 7) & 0x7f] });
                lastVal = val;
              }
            }
            if (lastVal !== 8192) {
              events.push({ tick: tOff, order: 2, bytes: [0xe0 | ch, 0x00, 0x40] });
            }
          }
        }
      }
    }
    tracks.push(buildTrackChunk(events));
  }

  const out = [0x4d, 0x54, 0x68, 0x64]; // MThd
  pushU32(out, 6);
  pushU16(out, 1); // Format 1 (multi-track)
  pushU16(out, tracks.length);
  pushU16(out, ppq);
  for (const trk of tracks) {
    for (let i = 0; i < trk.length; i++) out.push(trk[i]);
  }
  return new Uint8Array(out);
}
