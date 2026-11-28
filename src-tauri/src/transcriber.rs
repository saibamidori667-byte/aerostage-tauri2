use crate::cache::{DrumEvent, NoteEvent};
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;

/// Clean single-stem polyphonic note extraction with electric-guitar harmonic suppression.
/// Because each input stem is ALREADY cleanly separated by htdemucs_6s, pitch accuracy is dramatically higher!
pub fn transcribe_clean_stem(
    mono_44100: &[f32],
    min_midi: u8,
    max_midi: u8,
    max_polyphony: usize,
    suppress_distortion_harmonics: bool,
) -> Vec<NoteEvent> {
    let sr = 44100.0f32;
    let fft_size = 4096usize;
    let hop = 2048usize; // ~46.4 ms
    if mono_44100.len() < fft_size {
        return Vec::new();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos()))
        .collect();

    let bin_hz = sr / fft_size as f32;
    let num_midis = (max_midi - min_midi + 1) as usize;
    let mut bin_to_midi = vec![Vec::<usize>::new(); num_midis];
    for b in 2..(fft_size / 2) {
        let f = b as f32 * bin_hz;
        if !(35.0..=3200.0).contains(&f) {
            continue;
        }
        let m = (69.0 + 12.0 * (f / 440.0).log2()).round() as i32;
        if m >= min_midi as i32 && m <= max_midi as i32 {
            bin_to_midi[(m - min_midi as i32) as usize].push(b);
        }
    }

    let mut active: HashMap<u8, (f32, f32, u8)> = HashMap::new(); // midi -> (start_t, max_vel, miss_frames)
    let mut notes = Vec::new();
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];

    for (fi, offset) in (0..=(mono_44100.len() - fft_size)).step_by(hop).enumerate() {
        let t = (fi * hop) as f32 / sr;
        for i in 0..fft_size {
            buf[i] = Complex::new(mono_44100[offset + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);

        let mut midi_e = vec![0.0f32; num_midis];
        let mut sum_e = 0.0f32;
        for (idx, bins) in bin_to_midi.iter().enumerate() {
            let mut mx = 0.0f32;
            for &b in bins {
                let mag = buf[b].norm();
                if mag > mx {
                    mx = mag;
                }
            }
            midi_e[idx] = mx;
            sum_e += mx;
        }

        let avg = sum_e / num_midis.max(1) as f32;
        let thresh = (avg * 3.4).max(4.5);

        let mut cands: Vec<(u8, f32)> = Vec::new();
        for idx in 1..(num_midis.saturating_sub(1)) {
            let v = midi_e[idx];
            if v > thresh && v >= midi_e[idx - 1] && v >= midi_e[idx + 1] {
                cands.push((min_midi + idx as u8, v));
            }
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut kept: Vec<(u8, f32)> = Vec::new();
        for (m, v) in cands {
            if suppress_distortion_harmonics
                && kept
                    .iter()
                    .any(|&(km, kv)| (m == km + 12 || m == km + 19) && v < kv * 0.78)
            {
                continue;
            }
            kept.push((m, v));
            if kept.len() >= max_polyphony {
                break;
            }
        }

        let mut frame_set = Vec::with_capacity(kept.len());
        for (m, v) in kept {
            frame_set.push(m);
            let vel = (v / (thresh * 2.8)).clamp(0.35, 1.0);
            active
                .entry(m)
                .and_modify(|e| {
                    e.1 = e.1.max(vel);
                    e.2 = 0;
                })
                .or_insert((t, vel, 0));
        }

        let mut to_remove = Vec::new();
        for (&m, info) in active.iter_mut() {
            if !frame_set.contains(&m) {
                info.2 += 1;
                if info.2 > 1 {
                    let dur = t - info.0;
                    if dur >= 0.075 {
                        notes.push(NoteEvent {
                            midi: m,
                            time: info.0,
                            duration: dur.min(3.0),
                            velocity: info.1,
                        });
                    }
                    to_remove.push(m);
                }
            }
        }
        for m in to_remove {
            active.remove(&m);
        }
    }

    notes.sort_by(|a, b| a.time.total_cmp(&b.time));
    notes
}

/// Extracts Kick / Snare / Hi-Hat / Crash triggers directly from the isolated htdemucs drums stem
pub fn extract_drum_events(drums_mono_44100: &[f32]) -> Vec<DrumEvent> {
    let sr = 44100.0f32;
    let fft_size = 2048usize;
    let hop = 1024usize;
    if drums_mono_44100.len() < fft_size {
        return Vec::new();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let bin_hz = sr / fft_size as f32;
    let kick_max = (135.0 / bin_hz) as usize;
    let snare_min = (180.0 / bin_hz) as usize;
    let snare_max = (950.0 / bin_hz) as usize;
    let hat_min = (4500.0 / bin_hz) as usize;

    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut prev = (0.0f32, 0.0f32, 0.0f32);
    let mut last_t = (-1.0f32, -1.0f32, -1.0f32);
    let mut events = Vec::new();

    for (fi, offset) in (0..=(drums_mono_44100.len() - fft_size)).step_by(hop).enumerate() {
        let t = (fi * hop) as f32 / sr;
        for i in 0..fft_size {
            buf[i] = Complex::new(drums_mono_44100[offset + i], 0.0);
        }
        fft.process(&mut buf);

        let (mut ke, mut se, mut he) = (0.0f32, 0.0f32, 0.0f32);
        for b in 1..(fft_size / 2) {
            let m = buf[b].norm();
            if b <= kick_max {
                ke += m;
            } else if b >= snare_min && b <= snare_max {
                se += m;
            } else if b >= hat_min {
                he += m;
            }
        }

        let kf = (ke - prev.0).max(0.0);
        let sf = (se - prev.1).max(0.0);
        let hf = (he - prev.2).max(0.0);
        prev = (prev.0 * 0.65 + ke * 0.35, prev.1 * 0.65 + se * 0.35, prev.2 * 0.65 + he * 0.35);

        if kf > 24.0 && t - last_t.0 > 0.15 {
            events.push(DrumEvent { kind: "kick".into(), midi: 36, time: t, duration: 0.18, velocity: (kf / 80.0).clamp(0.4, 1.0) });
            last_t.0 = t;
        }
        if sf > 22.0 && t - last_t.1 > 0.15 {
            events.push(DrumEvent { kind: "snare".into(), midi: 42, time: t, duration: 0.16, velocity: (sf / 75.0).clamp(0.4, 1.0) });
            last_t.1 = t;
        }
        if hf > 16.0 && t - last_t.2 > 0.11 {
            let is_crash = hf > 42.0;
            events.push(DrumEvent {
                kind: if is_crash { "crash" } else { "hihat" }.into(),
                midi: if is_crash { 53 } else { 48 },
                time: t,
                duration: if is_crash { 0.32 } else { 0.1 },
                velocity: (hf / 55.0).clamp(0.4, 1.0),
            });
            last_t.2 = t;
        }
    }
    events
}
