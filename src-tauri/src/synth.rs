use anyhow::Result;
use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use crate::audio_decode::write_stereo_wav;
use crate::cache::{DrumEvent, NoteEvent};

pub const SF2_RENDER_ALGO_VERSION: &str = "sf2_track_v2";

#[derive(Debug, Clone, Deserialize)]
pub struct TrackSf2Request {
    pub inst_id: String,
    #[serde(default)]
    pub program: Option<i32>,
    pub duration: f32,
    #[serde(default)]
    pub notes: Vec<NoteEvent>,
    #[serde(default)]
    pub drums: Vec<DrumEvent>,
    #[serde(default)]
    pub sample_rate: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Sf2TrackRenderResult {
    pub inst_id: String,
    pub wav_path: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub resolved_program: i32,
    pub preset_name: String,
    pub sample_rate: u32,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SynthRenderSong {
    pub duration: f32,
    pub piano: Vec<NoteEvent>,
    pub guitar: Vec<NoteEvent>,
    pub bass: Vec<NoteEvent>,
    pub vocals: Vec<NoteEvent>,
    pub strings: Vec<NoteEvent>,
    pub brass: Vec<NoteEvent>,
    pub woodwind: Vec<NoteEvent>,
    pub synth: Vec<NoteEvent>,
    pub drums: Vec<DrumEvent>,
    #[serde(default)]
    pub guitar_program: Option<i32>,
    #[serde(default)]
    pub bass_program: Option<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MidiEvKind {
    NoteOff = 0,
    PitchBend = 1,
    NoteOn = 2,
}

#[derive(Debug, Clone, Copy)]
struct ScheduledMidiEvent {
    sample: usize,
    kind: MidiEvKind,
    ch: i32,
    d1: i32,
    d2: i32,
}

fn semitones_to_pitch_bend(semis: f32, range_semi: f32) -> (i32, i32) {
    let clamped = semis.clamp(-range_semi, range_semi);
    let val = (8192.0 + (clamped / range_semi) * 8191.0)
        .round()
        .clamp(0.0, 16383.0) as i32;
    (val & 0x7f, (val >> 7) & 0x7f)
}

fn schedule_track_events(
    events: &mut Vec<ScheduledMidiEvent>,
    ch: i32,
    notes: &[NoteEvent],
    sr: usize,
    allow_pitch_bend: bool,
) {
    for (i, n) in notes.iter().enumerate() {
        let st = n.time.max(0.0);
        let dur = n.duration.max(0.05);
        let end = st + dur;
        let on_s = (st * sr as f32) as usize;
        let off_s = (end * sr as f32) as usize;
        let vel = ((n.velocity * 127.0).round() as i32).clamp(18, 127);

        events.push(ScheduledMidiEvent {
            sample: on_s,
            kind: MidiEvKind::NoteOn,
            ch,
            d1: n.midi as i32,
            d2: vel,
        });
        events.push(ScheduledMidiEvent {
            sample: off_s,
            kind: MidiEvKind::NoteOff,
            ch,
            d1: n.midi as i32,
            d2: 0,
        });

        if !allow_pitch_bend {
            continue;
        }
        let Some(curve) = n.pitch_curve.as_ref().filter(|c| c.len() >= 2) else {
            continue;
        };
        let max_off = curve.iter().fold(0.0f32, |m, pt| m.max(pt[1].abs()));
        if max_off < 0.08 {
            continue;
        }
        // Only emit channel Pitch Bend on monophonic passages so polyphonic chords never detune!
        let overlaps_chord = notes.iter().enumerate().any(|(j, other)| {
            if i == j {
                return false;
            }
            let o_st = other.time.max(0.0);
            let o_end = o_st + other.duration.max(0.05);
            o_st < end - 0.025 && o_end > st + 0.025
        });
        if overlaps_chord {
            continue;
        }

        let mut last_val = 8192i32;
        for (k, pt) in curve.iter().enumerate() {
            let dt = pt[0].clamp(0.0, dur);
            let s = ((st + dt) * sr as f32) as usize;
            let (lsb, msb) = semitones_to_pitch_bend(pt[1], 2.0);
            let val = lsb | (msb << 7);
            if (val - last_val).abs() >= 48 || (k == 0 && val != 8192) {
                events.push(ScheduledMidiEvent {
                    sample: s.min(off_s.saturating_sub(1)),
                    kind: MidiEvKind::PitchBend,
                    ch,
                    d1: lsb,
                    d2: msb,
                });
                last_val = val;
            }
        }
        if last_val != 8192 {
            events.push(ScheduledMidiEvent {
                sample: off_s,
                kind: MidiEvKind::PitchBend,
                ch,
                d1: 0x00,
                d2: 0x40,
            });
        }
    }
}

/// Offline GM SoundFont2 (.sf2) synthesizer wrapper for high-realism 9-instrument rendering
pub struct OfflineSf2Synth {
    synth: Synthesizer,
}

impl OfflineSf2Synth {
    pub fn load(sf2_path: &Path, sample_rate: i32) -> Result<Self> {
        let mut file = File::open(sf2_path)?;
        let sf = Arc::new(SoundFont::new(&mut file)?);
        let settings = SynthesizerSettings::new(sample_rate);
        let synth = Synthesizer::new(&sf, &settings)?;
        Ok(Self { synth })
    }

    /// 9-instrument General MIDI program + studio pan / reverb / chorus / RPN pitch-bend setup.
    #[allow(dead_code)]
    pub fn setup_9_instrument_band(&mut self) {
        self.setup_9_instrument_band_ex(None, None);
    }

    pub fn setup_9_instrument_band_ex(
        &mut self,
        guitar_program: Option<i32>,
        bass_program: Option<i32>,
    ) {
        let g_prog = guitar_program.unwrap_or(29).clamp(0, 127);
        let b_prog = bass_program.unwrap_or(33).clamp(0, 127);
        // (channel, gm_program, pan_0_127, vol_0_127, reverb_cc91, chorus_cc93)
        let melodic = [
            (0, 0, 58, 108, 42, 12),      // Piano: slightly left-center, hall depth
            (1, g_prog, 42, 102, 28, 22), // Electric Guitar: user-selected Clean(27)/Crunch(29)/Distortion(30)
            (2, b_prog, 64, 112, 8, 4),   // Bass: user-selected Finger(33)/Picked(34)/SynthDrive(38)
            (3, 52, 64, 100, 52, 28),     // Vocals: center, airy plate reverb
            (4, 48, 84, 90, 68, 48),      // Strings: wide right, lush hall + chorus
            (5, 61, 76, 96, 46, 16),      // Brass: right-center, punchy
            (6, 73, 50, 96, 54, 14),      // Woodwind/Flute: left-center, airy
            (7, 81, 88, 96, 48, 56),      // Synth Lead: wide right, lush chorus shimmer
        ];
        for (ch, prog, pan, vol, rev, cho) in melodic {
            self.synth.process_midi_message(ch, 0xC0, prog, 0);
            self.synth.process_midi_message(ch, 0xB0, 10, pan); // CC 10: Stereo Pan
            self.synth.process_midi_message(ch, 0xB0, 7, vol);  // CC 7: Channel Volume
            self.synth.process_midi_message(ch, 0xB0, 91, rev); // CC 91: Reverb Send
            self.synth.process_midi_message(ch, 0xB0, 93, cho); // CC 93: Chorus Send
            // RPN 0,0 Pitch Bend Sensitivity = +/- 2 semitones + center wheel
            self.synth.process_midi_message(ch, 0xB0, 101, 0);
            self.synth.process_midi_message(ch, 0xB0, 100, 0);
            self.synth.process_midi_message(ch, 0xB0, 6, 2);
            self.synth.process_midi_message(ch, 0xB0, 38, 0);
            self.synth.process_midi_message(ch, 0xB0, 101, 127);
            self.synth.process_midi_message(ch, 0xB0, 100, 127);
            self.synth.process_midi_message(ch, 0xE0, 0x00, 0x40);
        }
        // Ch 9: GM Drums (tight studio room)
        self.synth.process_midi_message(9, 0xB0, 10, 64);
        self.synth.process_midi_message(9, 0xB0, 7, 114);
        self.synth.process_midi_message(9, 0xB0, 91, 22);
    }

    pub fn render_song_to_wav(&mut self, song: &SynthRenderSong, out_wav: &Path) -> Result<()> {
        let sr = 44100usize;
        let total_samples = (((song.duration + 1.5).clamp(2.0, 900.0)) * sr as f32) as usize;
        let mut events: Vec<ScheduledMidiEvent> = Vec::new();

        schedule_track_events(&mut events, 0, &song.piano, sr, false);
        schedule_track_events(&mut events, 1, &song.guitar, sr, true);
        schedule_track_events(&mut events, 2, &song.bass, sr, true);
        schedule_track_events(&mut events, 3, &song.vocals, sr, true);
        schedule_track_events(&mut events, 4, &song.strings, sr, true);
        schedule_track_events(&mut events, 5, &song.brass, sr, true);
        schedule_track_events(&mut events, 6, &song.woodwind, sr, true);
        schedule_track_events(&mut events, 7, &song.synth, sr, true);

        for d in &song.drums {
            let on_s = (d.time.max(0.0) * sr as f32) as usize;
            let off_s = ((d.time + d.duration.max(0.08)) * sr as f32) as usize;
            let vel = ((d.velocity * 127.0).round() as i32).clamp(24, 127);
            events.push(ScheduledMidiEvent {
                sample: on_s,
                kind: MidiEvKind::NoteOn,
                ch: 9,
                d1: d.midi as i32,
                d2: vel,
            });
            events.push(ScheduledMidiEvent {
                sample: off_s,
                kind: MidiEvKind::NoteOff,
                ch: 9,
                d1: d.midi as i32,
                d2: 0,
            });
        }

        events.sort_by_key(|e| (e.sample, e.kind as u8));

        let mut left = vec![0.0f32; total_samples];
        let mut right = vec![0.0f32; total_samples];
        let block = 512usize;
        let mut ev_idx = 0usize;
        let mut pos = 0usize;

        while pos < total_samples {
            let end = (pos + block).min(total_samples);
            while ev_idx < events.len() && events[ev_idx].sample <= pos {
                let ev = events[ev_idx];
                match ev.kind {
                    MidiEvKind::NoteOn => self.synth.note_on(ev.ch, ev.d1, ev.d2),
                    MidiEvKind::NoteOff => self.synth.note_off(ev.ch, ev.d1),
                    MidiEvKind::PitchBend => {
                        self.synth.process_midi_message(ev.ch, 0xE0, ev.d1, ev.d2);
                    }
                }
                ev_idx += 1;
            }
            self.synth.render(&mut left[pos..end], &mut right[pos..end]);
            pos = end;
        }

        // Transparent studio peak normalization to -0.8 dBFS (0.91) with soft-knee safety ceiling
        let peak = left
            .iter()
            .chain(right.iter())
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        if peak > 1e-4 {
            let gain = (0.91 / peak).clamp(0.25, 3.2);
            let soft_clip = |v: f32| -> f32 {
                let y = v * gain;
                let a = y.abs();
                if a <= 0.88 {
                    y
                } else {
                    y.signum() * (0.88 + 0.09 * ((a - 0.88) / 0.09).tanh())
                }
            };
            for s in left.iter_mut() {
                *s = soft_clip(*s);
            }
            for s in right.iter_mut() {
                *s = soft_clip(*s);
            }
        }

        write_stereo_wav(out_wav, &left, &right, sr as u32)
    }
}

pub fn default_gm_program_for_inst(inst_id: &str) -> (i32, i32, i32, i32, i32) {
    // Returns (midi_channel, default_program, pan_0_127, cc7_vol, cc91_reverb)
    match inst_id {
        "piano" => (0, 0, 58, 104, 34),
        "guitar" => (1, 29, 44, 122, 20),
        "bass" => (2, 33, 64, 88, 6),
        "vocals" => (3, 52, 64, 98, 42),
        "strings" => (4, 48, 82, 74, 52),
        "brass" => (5, 61, 74, 94, 36),
        "woodwind" => (6, 73, 52, 92, 42),
        "synth" => (7, 81, 84, 76, 36),
        "drums" => (9, 0, 64, 118, 18),
        _ => (0, 0, 64, 96, 32),
    }
}

pub fn resolve_available_preset(sf: &SoundFont, is_drum: bool, requested: i32) -> (i32, String) {
    let target_bank = if is_drum { 128 } else { 0 };
    let presets = sf.get_presets();
    if let Some(p) = presets
        .iter()
        .find(|p| p.get_bank_number() == target_bank && p.get_patch_number() == requested)
    {
        return (requested, p.get_name().to_string());
    }
    let fallbacks: &[i32] = if is_drum {
        &[0, 8, 16, 24]
    } else {
        match requested {
            27 => &[27, 26, 28, 25, 24, 0],
            29 => &[29, 30, 27, 28, 26, 0],
            30 => &[30, 29, 27, 28, 0],
            33 => &[33, 34, 32, 35, 38, 0],
            34 => &[34, 33, 32, 38, 0],
            38 => &[38, 39, 34, 33, 0],
            48 => &[48, 49, 50, 51, 40, 0],
            52 => &[52, 53, 54, 48, 0],
            61 => &[61, 62, 56, 60, 0],
            73 => &[73, 72, 74, 75, 0],
            81 => &[81, 80, 82, 87, 48, 0],
            _ => &[requested, 0],
        }
    };
    for &cand in fallbacks {
        if let Some(p) = presets
            .iter()
            .find(|p| p.get_bank_number() == target_bank && p.get_patch_number() == cand)
        {
            return (cand, p.get_name().to_string());
        }
    }
    if let Some(p) = presets.iter().find(|p| p.get_bank_number() == target_bank) {
        return (p.get_patch_number(), p.get_name().to_string());
    }
    (requested, format!("GM#{requested}"))
}

/// Deterministic SHA-256 cache key covering algorithm version, SoundFont identity,
/// track instrument, GM program, sample rate, duration, and exact note/drum payloads.
/// Changing volume/mute/solo does NOT alter this key (handled live in WebAudio mixer).
pub fn compute_sf2_track_cache_key(sf2_path: &Path, req: &TrackSf2Request) -> Result<String> {
    let meta = fs::metadata(sf2_path)?;
    let size = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let sf_name = sf2_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sf2");
    let (_, def_prog, _, _, _) = default_gm_program_for_inst(&req.inst_id);
    let prog = req.program.unwrap_or(def_prog).clamp(0, 127);
    let sr = req.sample_rate.unwrap_or(44100).clamp(22050, 48000);

    let mut hasher = Sha256::new();
    hasher.update(SF2_RENDER_ALGO_VERSION.as_bytes());
    hasher.update(b"|");
    hasher.update(sf_name.as_bytes());
    hasher.update(size.to_le_bytes());
    hasher.update(mtime_ns.to_le_bytes());
    hasher.update(req.inst_id.as_bytes());
    hasher.update(prog.to_le_bytes());
    hasher.update(sr.to_le_bytes());
    hasher.update(((req.duration.max(1.0) * 100.0).round() as u64).to_le_bytes());

    if req.inst_id == "drums" {
        for d in &req.drums {
            hasher.update(d.kind.as_bytes());
            hasher.update([d.midi]);
            hasher.update(((d.time * 1000.0).round() as i64).to_le_bytes());
            hasher.update(((d.duration * 1000.0).round() as i64).to_le_bytes());
            hasher.update(((d.velocity * 1000.0).round() as i64).to_le_bytes());
        }
    } else {
        for n in &req.notes {
            hasher.update([n.midi]);
            hasher.update(((n.time * 1000.0).round() as i64).to_le_bytes());
            hasher.update(((n.duration * 1000.0).round() as i64).to_le_bytes());
            hasher.update(((n.velocity * 1000.0).round() as i64).to_le_bytes());
            if let Some(curve) = &n.pitch_curve {
                hasher.update((curve.len() as u32).to_le_bytes());
                for pt in curve {
                    hasher.update(((pt[0] * 1000.0).round() as i32).to_le_bytes());
                    hasher.update(((pt[1] * 1000.0).round() as i32).to_le_bytes());
                }
            }
        }
    }

    let digest = hex::encode(hasher.finalize());
    Ok(digest[..24].to_string())
}

/// Renders one or more tracks against a single loaded `Arc<SoundFont>` into deterministic cached
/// stereo WAV stems. Unchanged tracks hit disk cache in 0 ms; edited/program-changed tracks
/// re-render atomically without touching other tracks.
pub fn render_sf2_tracks_cached(
    sf2_path: &Path,
    cache_root: &Path,
    requests: &[TrackSf2Request],
) -> Result<Vec<Sf2TrackRenderResult>> {
    let out_dir = cache_root.join("sf2_tracks");
    fs::create_dir_all(&out_dir)?;

    let mut lazy_sf: Option<Arc<SoundFont>> = None;
    let mut results = Vec::with_capacity(requests.len());

    for req in requests {
        let is_drum = req.inst_id == "drums";
        if (is_drum && req.drums.is_empty()) || (!is_drum && req.notes.is_empty()) {
            continue;
        }
        // Automatically guard memory on very long tracks (> 6 min) by using 32 kHz unless overridden
        let sr = req
            .sample_rate
            .unwrap_or(if req.duration > 360.0 { 32000 } else { 44100 })
            .clamp(22050, 48000);
        let mut req_norm = req.clone();
        req_norm.sample_rate = Some(sr);

        let key = compute_sf2_track_cache_key(sf2_path, &req_norm)?;
        let out_wav = out_dir.join(format!("{}_{}.wav", req.inst_id, key));
        let (ch, def_prog, pan, cc7, rev) = default_gm_program_for_inst(&req.inst_id);
        let requested_prog = req.program.unwrap_or(def_prog).clamp(0, 127);

        if out_wav.is_file() {
            if let Ok(meta) = fs::metadata(&out_wav) {
                if meta.len() > 44 {
                    results.push(Sf2TrackRenderResult {
                        inst_id: req.inst_id.clone(),
                        wav_path: out_wav.to_string_lossy().to_string(),
                        cache_key: key,
                        cache_hit: true,
                        resolved_program: requested_prog,
                        preset_name: format!("GM#{requested_prog}"),
                        sample_rate: sr,
                        size_bytes: meta.len(),
                    });
                    continue;
                }
            }
        }

        if lazy_sf.is_none() {
            let mut file = File::open(sf2_path)?;
            lazy_sf = Some(Arc::new(SoundFont::new(&mut file)?));
        }
        let sf = lazy_sf.as_ref().unwrap();
        let (resolved_prog, preset_name) = resolve_available_preset(sf, is_drum, requested_prog);

        let settings = SynthesizerSettings::new(sr as i32);
        let mut synth = Synthesizer::new(sf, &settings)?;
        if !is_drum {
            synth.process_midi_message(ch, 0xC0, resolved_prog, 0);
            synth.process_midi_message(ch, 0xB0, 10, pan);
            synth.process_midi_message(ch, 0xB0, 7, cc7);
            synth.process_midi_message(ch, 0xB0, 91, rev);
            synth.process_midi_message(ch, 0xB0, 93, if req.inst_id == "strings" || req.inst_id == "synth" { 40 } else { 14 });
            // RPN 0,0 Pitch Bend Sensitivity = +/- 2 semitones + center wheel
            synth.process_midi_message(ch, 0xB0, 101, 0);
            synth.process_midi_message(ch, 0xB0, 100, 0);
            synth.process_midi_message(ch, 0xB0, 6, 2);
            synth.process_midi_message(ch, 0xB0, 38, 0);
            synth.process_midi_message(ch, 0xB0, 101, 127);
            synth.process_midi_message(ch, 0xB0, 100, 127);
            synth.process_midi_message(ch, 0xE0, 0x00, 0x40);
        } else {
            synth.process_midi_message(9, 0xB0, 10, 64);
            synth.process_midi_message(9, 0xB0, 7, cc7);
            synth.process_midi_message(9, 0xB0, 91, rev);
        }

        let mut events: Vec<ScheduledMidiEvent> = Vec::new();
        let mut max_end = req.duration.max(1.0);
        if is_drum {
            for d in &req.drums {
                let on_s = (d.time.max(0.0) * sr as f32) as usize;
                let off_t = d.time + d.duration.max(0.18);
                if off_t > max_end {
                    max_end = off_t;
                }
                let off_s = (off_t * sr as f32) as usize;
                let vel = ((d.velocity * 127.0).round() as i32).clamp(20, 127);
                events.push(ScheduledMidiEvent {
                    sample: on_s,
                    kind: MidiEvKind::NoteOn,
                    ch: 9,
                    d1: d.midi as i32,
                    d2: vel,
                });
                events.push(ScheduledMidiEvent {
                    sample: off_s,
                    kind: MidiEvKind::NoteOff,
                    ch: 9,
                    d1: d.midi as i32,
                    d2: 0,
                });
            }
        } else {
            for n in &req.notes {
                let end_t = n.time + n.duration.max(0.05);
                if end_t > max_end {
                    max_end = end_t;
                }
            }
            schedule_track_events(&mut events, ch, &req.notes, sr as usize, req.inst_id != "piano");
        }
        events.sort_by_key(|e| (e.sample, e.kind as u8));

        let total_samples = (((max_end + 1.8).clamp(2.0, 960.0)) * sr as f32) as usize;
        let mut left = vec![0.0f32; total_samples];
        let mut right = vec![0.0f32; total_samples];
        let block = 512usize;
        let mut ev_idx = 0usize;
        let mut pos = 0usize;

        while pos < total_samples {
            let end = (pos + block).min(total_samples);
            while ev_idx < events.len() && events[ev_idx].sample <= pos {
                let ev = events[ev_idx];
                match ev.kind {
                    MidiEvKind::NoteOn => synth.note_on(ev.ch, ev.d1, ev.d2),
                    MidiEvKind::NoteOff => synth.note_off(ev.ch, ev.d1),
                    MidiEvKind::PitchBend => synth.process_midi_message(ev.ch, 0xE0, ev.d1, ev.d2),
                }
                ev_idx += 1;
            }
            synth.render(&mut left[pos..end], &mut right[pos..end]);
            pos = end;
        }

        // Calibrated fixed gain (+9.2 dB to match RustySynth's conservative internal headroom to ~ -17.5 dBFS
        // alongside AI stems and built-in synth, WITHOUT per-track independent peak normalization!)
        let track_gain = 2.90f32;
        let soft_limit = |v: f32| -> f32 {
            let y = v * track_gain;
            let a = y.abs();
            if a <= 0.88 {
                y
            } else {
                y.signum() * (0.88 + 0.08 * ((a - 0.88) / 0.08).tanh())
            }
        };
        for s in left.iter_mut() {
            *s = soft_limit(*s);
        }
        for s in right.iter_mut() {
            *s = soft_limit(*s);
        }

        // Atomic write so interrupted renders never corrupt disk cache
        let tmp_wav = PathBuf::from(format!("{}.tmp", out_wav.display()));
        write_stereo_wav(&tmp_wav, &left, &right, sr)?;
        fs::rename(&tmp_wav, &out_wav)?;
        let size_bytes = fs::metadata(&out_wav).map(|m| m.len()).unwrap_or(0);

        results.push(Sf2TrackRenderResult {
            inst_id: req.inst_id.clone(),
            wav_path: out_wav.to_string_lossy().to_string(),
            cache_key: key,
            cache_hit: false,
            resolved_program: resolved_prog,
            preset_name,
            sample_rate: sr,
            size_bytes,
        });
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_pitch_bend_only_on_monophonic_passages_and_resets_center() {
        let notes = vec![
            // Monophonic guitar bend (+1.0 semitone)
            NoteEvent {
                midi: 64,
                time: 0.50,
                duration: 0.60,
                velocity: 0.85,
                pitch_curve: Some(vec![[0.0, 0.0, 0.9], [0.30, 1.0, 0.9], [0.55, 1.0, 0.8]]),
                ..Default::default()
            },
            // Overlapping polyphonic chord (must NOT emit channel pitch bend!)
            NoteEvent {
                midi: 60,
                time: 2.00,
                duration: 0.50,
                velocity: 0.80,
                pitch_curve: Some(vec![[0.0, 0.0, 0.9], [0.25, 0.8, 0.9]]),
                ..Default::default()
            },
            NoteEvent {
                midi: 67,
                time: 2.00,
                duration: 0.50,
                velocity: 0.80,
                pitch_curve: Some(vec![[0.0, 0.0, 0.9], [0.25, -0.5, 0.9]]),
                ..Default::default()
            },
        ];
        let mut evs = Vec::new();
        schedule_track_events(&mut evs, 1, &notes, 44100, true);
        let bends: Vec<_> = evs.iter().filter(|e| e.kind == MidiEvKind::PitchBend).collect();
        assert!(bends.len() >= 2, "expected monophonic bend + center reset, got {bends:?}");
        // All bends must occur strictly before t=1.2s (none during the chord at t=2.0s)
        assert!(bends.iter().all(|e| e.sample <= (1.15 * 44100.0) as usize));
        // Final bend resets wheel cleanly to center (0x00, 0x40)
        let last = bends.last().unwrap();
        assert_eq!((last.d1, last.d2), (0x00, 0x40));
    }

    #[test]
    fn sf2_track_cache_key_invalidates_on_note_or_program_edit_and_keeps_6s_long_note() {
        let base = std::env::temp_dir().join(format!("aerostage_sf2_key_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let fake_sf2 = base.join("test.sf2");
        fs::write(&fake_sf2, b"RIFF\x24\x00\x00\x00sfbkLIST_DATA").unwrap();

        let req1 = TrackSf2Request {
            inst_id: "guitar".into(),
            program: Some(29),
            duration: 10.0,
            notes: vec![NoteEvent {
                midi: 52,
                time: 1.0,
                duration: 6.2, // 6.2s sustained note must NOT be truncated!
                velocity: 0.85,
                pitch_curve: None,
                ..Default::default()
            }],
            drums: vec![],
            sample_rate: Some(44100),
        };
        let mut req2 = req1.clone();
        req2.program = Some(30); // program changed -> MUST invalidate key
        let mut req3 = req1.clone();
        req3.notes[0].midi = 55; // note edited -> MUST invalidate key

        let k1 = compute_sf2_track_cache_key(&fake_sf2, &req1).unwrap();
        let k1_again = compute_sf2_track_cache_key(&fake_sf2, &req1).unwrap();
        let k2 = compute_sf2_track_cache_key(&fake_sf2, &req2).unwrap();
        let k3 = compute_sf2_track_cache_key(&fake_sf2, &req3).unwrap();
        assert_eq!(k1, k1_again);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);

        // Verify schedule_track_events preserves full 6.2s duration without 3s cap
        let mut evs = Vec::new();
        schedule_track_events(&mut evs, 1, &req1.notes, 44100, true);
        let note_off = evs.iter().find(|e| e.kind == MidiEvKind::NoteOff).unwrap();
        assert!(
            note_off.sample >= (7.15 * 44100.0) as usize,
            "6.2s note starting at 1.0s must end at 7.2s, got sample {}",
            note_off.sample
        );
        let _ = fs::remove_dir_all(&base);
    }
}
