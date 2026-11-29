import {
  MIDI_MIN,
  MIDI_MAX,
  GUITAR_OPEN_STRINGS,
  BASS_OPEN_STRINGS,
  INSTRUMENTS,
  assignFret,
  createEmptyNotes,
  drumMidiToType,
  drumTypeToMidi
} from './instruments.js';

/**
 * Parses Standard MIDI Files (.mid / .midi / .kar) with full 128-program GM routing
 * across all 9 AeroStage instruments + 7-piece drum kit + BPM extraction.
 */
export function parseMidiFile(arrayBuffer) {
  const view = new DataView(arrayBuffer);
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

  for (let t = 0; t < numTracks && pos + 8 <= view.byteLength; t++) {
    const chunkType = readStr(4);
    const chunkLen = readU32();
    const trackEnd = Math.min(view.byteLength, pos + chunkLen);
    if (chunkType !== 'MTrk') { pos = trackEnd; continue; }
    let tick = 0;
    let runningStatus = 0;
    const trackPrograms = {};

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
          if (type === 0xc0) trackPrograms[ch] = d1;
        } else {
          if (pos + 1 >= trackEnd) break;
          const d1 = view.getUint8(pos++);
          const d2 = view.getUint8(pos++);
          if (type === 0x90 && d2 > 0) {
            rawEvents.push({ tick, on: true, ch, prog: trackPrograms[ch] || 0, midi: d1, vel: d2 / 127 });
          } else if (type === 0x80 || (type === 0x90 && d2 === 0)) {
            rawEvents.push({ tick, on: false, ch, prog: trackPrograms[ch] || 0, midi: d1, vel: 0 });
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
    const dur = Math.max(0.08, Math.min(6.0, endSec - st.time));
    const m = Math.max(28, Math.min(96, st.midi));
    const p = st.prog;

    if (p >= 32 && p <= 39) {
      const bp = assignFret(m, BASS_OPEN_STRINGS);
      notes.bass.push({ midi: m, string: bp.string, fret: bp.fret, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (p >= 24 && p <= 31) {
      const gp = assignFret(m, GUITAR_OPEN_STRINGS);
      notes.guitar.push({ midi: m, string: gp.string, fret: gp.fret, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (p >= 52 && p <= 55) {
      notes.vocals.push({ midi: m, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (p >= 40 && p <= 51) {
      notes.strings.push({ midi: m, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (p >= 56 && p <= 71) {
      notes.brass.push({ midi: m, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (p >= 72 && p <= 79) {
      notes.woodwind.push({ midi: m, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else if (p >= 80 && p <= 111) {
      notes.synth.push({ midi: m, time: st.time, duration: dur, velocity: st.vel, played: false });
    } else {
      notes.piano.push({ midi: Math.max(MIDI_MIN, Math.min(MIDI_MAX, m)), time: st.time, duration: dur, velocity: st.vel, played: false });
    }

    if (st.time + dur > maxTime) maxTime = st.time + dur;
  };

  for (const ev of rawEvents) {
    const sec = 0.4 + tickToSec(ev.tick);
    if (ev.ch === 9) {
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

    const key = `${ev.ch}_${ev.midi}`;
    if (ev.on) {
      if (activeMap.has(key)) {
        pushRoutedNote(activeMap.get(key), sec);
      }
      activeMap.set(key, { time: sec, vel: Math.max(0.25, ev.vel), prog: ev.prog, midi: ev.midi });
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

/**
 * Exports all 9 AeroStage instrument tracks into a Standard MIDI File (SMF Type 1) Uint8Array.
 */
export function exportSongToMidiBytes(notesByInst, bpm = 120, title = 'AeroStage 3D Export') {
  const ppq = 480;
  const safeBpm = Math.max(40, Math.min(240, Number(bpm) || 120));
  const usPerBeat = Math.round(60000000 / safeBpm);
  const secToTick = (sec) => Math.max(0, Math.round((sec * safeBpm / 60) * ppq));
  const encoder = new TextEncoder();

  const tracks = [];

  // Track 0: Tempo & Title Meta
  const titleBytes = Array.from(encoder.encode(title.slice(0, 64)));
  const metaEvents = [
    { tick: 0, order: 0, bytes: [0xff, 0x03, titleBytes.length, ...titleBytes] },
    { tick: 0, order: 1, bytes: [0xff, 0x51, 0x03, (usPerBeat >> 16) & 0xff, (usPerBeat >> 8) & 0xff, usPerBeat & 0xff] }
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

  for (const inst of INSTRUMENTS) {
    const arr = notesByInst[inst.id] || [];
    // Skip empty tracks so exported MIDI stays clean without zero-note waste tracks
    if (arr.length === 0) continue;
    const ch = channelMap[inst.id];
    const nameBytes = Array.from(encoder.encode(inst.id));
    const events = [
      { tick: 0, order: 0, bytes: [0xff, 0x03, nameBytes.length, ...nameBytes] }
    ];
    if (inst.gmProgram >= 0) {
      events.push({ tick: 0, order: 1, bytes: [0xc0 | ch, inst.gmProgram & 0x7f] });
    }
    for (const n of arr) {
      const midi = Math.max(0, Math.min(127, Math.round(n.midi || 60)));
      const vel = Math.max(16, Math.min(127, Math.round((n.velocity ?? 0.72) * 127)));
      const tOn = secToTick(n.time || 0);
      const tOff = Math.max(tOn + 24, secToTick((n.time || 0) + (n.duration || 0.16)));
      events.push({ tick: tOn, order: 2, bytes: [0x90 | ch, midi, vel] });
      events.push({ tick: tOff, order: 1, bytes: [0x80 | ch, midi, 0] });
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
