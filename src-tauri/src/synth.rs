use anyhow::Result;
use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};
use serde::Deserialize;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use crate::audio_decode::write_stereo_wav;
use crate::cache::{DrumEvent, NoteEvent};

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
            },
            // Overlapping polyphonic chord (must NOT emit channel pitch bend!)
            NoteEvent {
                midi: 60,
                time: 2.00,
                duration: 0.50,
                velocity: 0.80,
                pitch_curve: Some(vec![[0.0, 0.0, 0.9], [0.25, 0.8, 0.9]]),
            },
            NoteEvent {
                midi: 67,
                time: 2.00,
                duration: 0.50,
                velocity: 0.80,
                pitch_curve: Some(vec![[0.0, 0.0, 0.9], [0.25, -0.5, 0.9]]),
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
}
