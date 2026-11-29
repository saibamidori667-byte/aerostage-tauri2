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

    /// 9-instrument General MIDI program + studio pan / reverb / chorus / volume staging:
    /// Ch 0: Acoustic Grand Piano (0)
    /// Ch 1: Overdriven Guitar (29)
    /// Ch 2: Electric Bass Finger (33)
    /// Ch 3: Choir Aahs / Vocals (52)
    /// Ch 4: String Ensemble 1 (48)
    /// Ch 5: Brass Section (61)
    /// Ch 6: Flute / Woodwind (73)
    /// Ch 7: Synth Saw Lead (81)
    /// Ch 9: GM Percussion (standard channel 10)
    pub fn setup_9_instrument_band(&mut self) {
        // (channel, gm_program, pan_0_127, vol_0_127, reverb_cc91, chorus_cc93)
        let melodic = [
            (0, 0, 58, 108, 42, 12),   // Piano: slightly left-center, hall depth
            (1, 29, 42, 98, 28, 22),   // Electric Guitar: left stage, subtle stereo chorus
            (2, 33, 64, 112, 8, 4),    // Bass: dead center, tight & dry
            (3, 52, 64, 100, 52, 28),  // Vocals: center, airy plate reverb
            (4, 48, 84, 90, 68, 48),   // Strings: wide right, lush hall + chorus
            (5, 61, 76, 96, 46, 16),   // Brass: right-center, punchy
            (6, 73, 50, 96, 54, 14),   // Woodwind/Flute: left-center, airy
            (7, 81, 88, 96, 48, 56),   // Synth Lead: wide right, lush chorus shimmer
        ];
        for (ch, prog, pan, vol, rev, cho) in melodic {
            self.synth.process_midi_message(ch, 0xC0, prog, 0);
            self.synth.process_midi_message(ch, 0xB0, 10, pan); // CC 10: Stereo Pan
            self.synth.process_midi_message(ch, 0xB0, 7, vol);  // CC 7: Channel Volume
            self.synth.process_midi_message(ch, 0xB0, 91, rev); // CC 91: Reverb Send
            self.synth.process_midi_message(ch, 0xB0, 93, cho); // CC 93: Chorus Send
        }
        // Ch 9: GM Drums (tight studio room)
        self.synth.process_midi_message(9, 0xB0, 10, 64);
        self.synth.process_midi_message(9, 0xB0, 7, 114);
        self.synth.process_midi_message(9, 0xB0, 91, 22);
    }

    pub fn render_song_to_wav(&mut self, song: &SynthRenderSong, out_wav: &Path) -> Result<()> {
        let sr = 44100usize;
        let total_samples = (((song.duration + 1.5).clamp(2.0, 900.0)) * sr as f32) as usize;
        let mut events: Vec<(usize, bool, i32, i32, i32)> = Vec::new();

        let mut push_track = |ch: i32, notes: &[NoteEvent]| {
            for n in notes {
                let on_s = (n.time.max(0.0) * sr as f32) as usize;
                let off_s = ((n.time + n.duration.max(0.05)) * sr as f32) as usize;
                let vel = ((n.velocity * 127.0).round() as i32).clamp(18, 127);
                events.push((on_s, true, ch, n.midi as i32, vel));
                events.push((off_s, false, ch, n.midi as i32, 0));
            }
        };

        push_track(0, &song.piano);
        push_track(1, &song.guitar);
        push_track(2, &song.bass);
        push_track(3, &song.vocals);
        push_track(4, &song.strings);
        push_track(5, &song.brass);
        push_track(6, &song.woodwind);
        push_track(7, &song.synth);

        for d in &song.drums {
            let on_s = (d.time.max(0.0) * sr as f32) as usize;
            let off_s = ((d.time + d.duration.max(0.08)) * sr as f32) as usize;
            let vel = ((d.velocity * 127.0).round() as i32).clamp(24, 127);
            events.push((on_s, true, 9, d.midi as i32, vel));
            events.push((off_s, false, 9, d.midi as i32, 0));
        }

        events.sort_by_key(|e| (e.0, !e.1));

        let mut left = vec![0.0f32; total_samples];
        let mut right = vec![0.0f32; total_samples];
        let block = 512usize;
        let mut ev_idx = 0usize;
        let mut pos = 0usize;

        while pos < total_samples {
            let end = (pos + block).min(total_samples);
            while ev_idx < events.len() && events[ev_idx].0 <= pos {
                let (_, is_on, ch, midi, vel) = events[ev_idx];
                if is_on {
                    self.synth.note_on(ch, midi, vel);
                } else {
                    self.synth.note_off(ch, midi);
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
