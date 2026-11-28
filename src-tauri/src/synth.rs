use anyhow::Result;
use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Offline GM SoundFont2 (.sf2) synthesizer wrapper for high-realism instrument resynthesis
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

    /// Channel GM program mapping: 0=Acoustic Grand Piano, 30=Distortion Guitar, 33=Electric Bass, 48=Strings, 81=Synth Saw Lead
    pub fn setup_default_band(&mut self) {
        self.synth.process_midi_message(0, 0xC0, 0, 0);
        self.synth.process_midi_message(1, 0xC0, 30, 0);
        self.synth.process_midi_message(2, 0xC0, 33, 0);
        self.synth.process_midi_message(3, 0xC0, 48, 0);
        self.synth.process_midi_message(4, 0xC0, 81, 0);
    }

    pub fn note_on(&mut self, channel: i32, midi: i32, velocity: i32) {
        self.synth.note_on(channel, midi, velocity);
    }

    pub fn note_off(&mut self, channel: i32, midi: i32) {
        self.synth.note_off(channel, midi);
    }

    pub fn render_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.synth.render(left, right);
    }
}
