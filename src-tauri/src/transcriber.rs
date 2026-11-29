use crate::audio_decode::lanczos_resample;
use crate::cache::{DrumEvent, NoteEvent};
use crate::separator::{build_ort_session, ensure_ort_initialized, ThermalProfile};
use anyhow::{anyhow, Result};
use ort::session::Session;
use ort::value::Tensor;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Reusable Spotify Basic Pitch (ICASSP 2022, 225KB ONNX) neural polyphonic transcriber.
/// Input: [B, 43844, 1] float32 mono @ 22,050 Hz
/// Outputs: contour [B, 172, 264], note [B, 172, 88], onset [B, 172, 88] (MIDI 21..=108)
pub struct BasicPitchSession {
    session: Session,
    note_out_idx: usize,
    onset_out_idx: usize,
    pub accelerator: String,
}

impl BasicPitchSession {
    pub fn load(
        model_path: &Path,
        search_dirs: &[PathBuf],
        profile: ThermalProfile,
    ) -> Result<Self> {
        ensure_ort_initialized(search_dirs)?;
        let (session, accelerator) = build_ort_session(model_path, profile)?;

        // Match Spotify's exported ONNX output indices dynamically by name/shape
        let mut idx_88 = Vec::new();
        for (idx, o) in session.outputs.iter().enumerate() {
            let name = o.name.as_str();
            if name.ends_with(":1") || name.ends_with(":2") || format!("{:?}", o.output_type).contains(", 88]") {
                idx_88.push((idx, name.to_string()));
            }
        }
        // In Spotify nmp.onnx: StatefulPartitionedCall:1 = note (frames), StatefulPartitionedCall:2 = onset
        let note_out_idx = idx_88
            .iter()
            .find(|(_, n)| n.ends_with(":1") || n.contains("note"))
            .map(|(i, _)| *i)
            .unwrap_or(1);
        let onset_out_idx = idx_88
            .iter()
            .find(|(_, n)| n.ends_with(":2") || n.contains("onset"))
            .map(|(i, _)| *i)
            .unwrap_or(0);

        Ok(Self {
            session,
            note_out_idx,
            onset_out_idx,
            accelerator,
        })
    }

    /// Runs batched Basic Pitch inference on a 44.1 kHz mono stem and returns decoded polyphonic NoteEvents.
    pub fn transcribe_stem(
        &mut self,
        mono_44100: &[f32],
        min_midi: u8,
        max_midi: u8,
        onset_thresh: f32,
        frame_thresh: f32,
        max_polyphony: usize,
    ) -> Result<Vec<NoteEvent>> {
        if mono_44100.len() < 4096 {
            return Ok(Vec::new());
        }

        // Exact 44.1 kHz -> 22.05 kHz anti-aliased downsample
        let audio_22k = lanczos_resample(mono_44100, 44100, 22050);

        const WIN_SAMPLES: usize = 43844;
        const HOP_FRAMES: usize = 172;
        const OVERLAP_FRAMES: usize = 30;
        const HALF_OV: usize = OVERLAP_FRAMES / 2; // 15 frames trimmed on interior boundaries
        const FFT_HOP: usize = 256;
        const HOP_SAMPLES: usize = WIN_SAMPLES - OVERLAP_FRAMES * FFT_HOP; // 36164
        const N_PITCHES: usize = 88; // MIDI 21..=108
        const BATCH_SIZE: usize = 16;

        // Pad start by half-overlap so timestamps align cleanly at t = 0
        let pad_front = HALF_OV * FFT_HOP;
        let mut padded = Vec::with_capacity(pad_front + audio_22k.len() + WIN_SAMPLES);
        padded.resize(pad_front, 0.0f32);
        padded.extend_from_slice(&audio_22k);

        let mut starts = Vec::new();
        let mut pos = 0usize;
        while pos < audio_22k.len() + pad_front {
            starts.push(pos);
            pos += HOP_SAMPLES;
            if pos >= padded.len() {
                break;
            }
        }
        if starts.is_empty() {
            starts.push(0);
        }

        let mut all_note_frames: Vec<[f32; N_PITCHES]> = Vec::new();
        let mut all_onset_frames: Vec<[f32; N_PITCHES]> = Vec::new();
        let mut auto_swapped: Option<bool> = None;

        for batch_starts in starts.chunks(BATCH_SIZE) {
            let bsz = batch_starts.len();
            let mut input_vec = vec![0.0f32; bsz * WIN_SAMPLES];
            for (bi, &st) in batch_starts.iter().enumerate() {
                let dst = &mut input_vec[bi * WIN_SAMPLES..(bi + 1) * WIN_SAMPLES];
                let avail = padded.len().saturating_sub(st).min(WIN_SAMPLES);
                dst[..avail].copy_from_slice(&padded[st..st + avail]);
            }

            let input_tensor = Tensor::from_array(([bsz, WIN_SAMPLES, 1usize], input_vec))
                .map_err(|e| anyhow!("{e}"))?;
            let outputs = self
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow!("{e}"))?;

            let (_, raw_a) = outputs[self.note_out_idx]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?;
            let (_, raw_b) = outputs[self.onset_out_idx]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?;

            // Self-verify note vs onset head on first non-silent batch:
            // Sustained frame activations always have noticeably higher mean probability than sparse onset impulses!
            let swapped = *auto_swapped.get_or_insert_with(|| {
                let sum_a: f32 = raw_a.iter().copied().sum();
                let sum_b: f32 = raw_b.iter().copied().sum();
                sum_b > sum_a * 1.15
            });
            let (note_flat, onset_flat) = if swapped {
                (raw_b, raw_a)
            } else {
                (raw_a, raw_b)
            };

            let stride = HOP_FRAMES * N_PITCHES;
            for bi in 0..bsz {
                let f_start = HALF_OV;
                let f_end = HOP_FRAMES - HALF_OV;
                for f in f_start..f_end {
                    let base = bi * stride + f * N_PITCHES;
                    let mut nf = [0.0f32; N_PITCHES];
                    let mut of = [0.0f32; N_PITCHES];
                    nf.copy_from_slice(&note_flat[base..base + N_PITCHES]);
                    of.copy_from_slice(&onset_flat[base..base + N_PITCHES]);
                    all_note_frames.push(nf);
                    all_onset_frames.push(of);
                }
            }
        }

        let frame_sec = FFT_HOP as f32 / 22050.0;
        let max_valid_frames = ((audio_22k.len() as f32 / FFT_HOP as f32).ceil() as usize)
            .min(all_note_frames.len());
        all_note_frames.truncate(max_valid_frames);
        all_onset_frames.truncate(max_valid_frames);

        Ok(decode_basic_pitch_posteriorgrams(
            &all_note_frames,
            &all_onset_frames,
            frame_sec,
            min_midi,
            max_midi,
            onset_thresh,
            frame_thresh,
            max_polyphony,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_basic_pitch_posteriorgrams(
    note_frames: &[[f32; 88]],
    onset_frames: &[[f32; 88]],
    frame_sec: f32,
    min_midi: u8,
    max_midi: u8,
    onset_thresh: f32,
    frame_thresh: f32,
    max_polyphony: usize,
) -> Vec<NoteEvent> {
    let n_frames = note_frames.len();
    if n_frames < 4 {
        return Vec::new();
    }

    let p_min = min_midi.saturating_sub(21).min(87) as usize;
    let p_max = max_midi.saturating_sub(21).min(87) as usize;
    let min_note_frames = 7usize; // ~81 ms
    let energy_tol = 2usize;

    let mut used = vec![vec![false; 88]; n_frames];
    let mut notes = Vec::new();

    // 1. Onset-anchored polyphonic note decoding (highest timing & attack precision)
    for p in p_min..=p_max {
        let mut t = 1usize;
        while t + 1 < n_frames {
            let ov = onset_frames[t][p];
            let is_peak = ov >= onset_thresh
                && ov >= onset_frames[t - 1][p]
                && ov >= onset_frames[t + 1][p];
            if !is_peak || used[t][p] {
                t += 1;
                continue;
            }

            let mut end = t + 1;
            let mut misses = 0usize;
            let mut peak_vel = ov.max(note_frames[t][p]);
            while end < n_frames {
                // Stop if a new re-articulation onset occurs on the same pitch
                if end > t + 3
                    && onset_frames[end][p] >= onset_thresh * 1.1
                    && onset_frames[end][p] >= onset_frames[end - 1][p]
                {
                    break;
                }
                let nv = note_frames[end][p];
                if nv >= frame_thresh {
                    peak_vel = peak_vel.max(nv);
                    misses = 0;
                } else {
                    misses += 1;
                    if misses > energy_tol {
                        break;
                    }
                }
                end += 1;
            }
            let clean_end = end.saturating_sub(misses).max(t + 1);
            if clean_end - t >= min_note_frames {
                for u in &mut used[t..clean_end] {
                    u[p] = true;
                }
                let dur = ((clean_end - t) as f32 * frame_sec).min(4.0);
                notes.push(NoteEvent {
                    midi: (p + 21) as u8,
                    time: t as f32 * frame_sec,
                    duration: dur,
                    velocity: peak_vel.clamp(0.32, 1.0),
                });
            }
            t = clean_end.max(t + 1);
        }
    }

    // 2. Sustained legato notes without sharp onset (captures bowed strings, vocals, pads)
    let legato_thresh = (frame_thresh + 0.16).min(0.85);
    for p in p_min..=p_max {
        let mut t = 0usize;
        while t < n_frames {
            if used[t][p] || note_frames[t][p] < legato_thresh {
                t += 1;
                continue;
            }
            let mut end = t + 1;
            let mut peak_vel = note_frames[t][p];
            while end < n_frames && !used[end][p] && note_frames[end][p] >= frame_thresh {
                peak_vel = peak_vel.max(note_frames[end][p]);
                end += 1;
            }
            if end - t >= min_note_frames + 3 {
                let dur = ((end - t) as f32 * frame_sec).min(4.0);
                notes.push(NoteEvent {
                    midi: (p + 21) as u8,
                    time: t as f32 * frame_sec,
                    duration: dur,
                    velocity: (peak_vel * 0.92).clamp(0.30, 1.0),
                });
            }
            t = end;
        }
    }

    // 3. Enforce per-stem polyphony cap so dense mixes stay clean & playable
    notes.sort_by(|a, b| a.time.total_cmp(&b.time).then_with(|| b.velocity.total_cmp(&a.velocity)));
    let mut filtered: Vec<NoteEvent> = Vec::with_capacity(notes.len());
    for n in notes {
        let concurrent = filtered
            .iter()
            .filter(|prev| prev.time + prev.duration > n.time + 0.02 && prev.time <= n.time + 0.02)
            .count();
        if concurrent < max_polyphony {
            filtered.push(n);
        }
    }

    filtered
}

/// Routes neural Basic Pitch notes from the `other` stem into Strings / Brass / Woodwind / Synth
/// by measuring local FFT harmonic richness, odd/even overtone balance, and attack flux at each note's onset.
pub fn classify_other_notes_by_timbre(
    other_mono_44100: &[f32],
    neural_notes: Vec<NoteEvent>,
) -> OtherStemSplit {
    let mut strings = Vec::new();
    let mut brass = Vec::new();
    let mut woodwind = Vec::new();
    let mut synth = Vec::new();

    if neural_notes.is_empty() || other_mono_44100.len() < 4096 {
        return OtherStemSplit {
            strings,
            brass,
            woodwind,
            synth,
        };
    }

    let sr = 44100.0f32;
    let fft_size = 4096usize;
    let half = fft_size / 2;
    let bin_hz = sr / fft_size as f32;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos()))
        .collect();
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut mags = vec![0.0f32; half];

    let sample_harm = |mags: &[f32], freq: f32| -> f32 {
        let b = (freq / bin_hz).round() as usize;
        if b < 1 || b + 1 >= mags.len() {
            return 0.0;
        }
        mags[b - 1].max(mags[b]).max(mags[b + 1])
    };

    for n in neural_notes {
        let center_sample = ((n.time + (n.duration * 0.25).min(0.12)) * sr) as usize;
        let start = center_sample
            .saturating_sub(fft_size / 2)
            .min(other_mono_44100.len() - fft_size);
        for i in 0..fft_size {
            buf[i] = Complex::new(other_mono_44100[start + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);
        for b in 0..half {
            mags[b] = buf[b].norm();
        }

        let f0 = 440.0 * 2.0f32.powf((n.midi as f32 - 69.0) / 12.0);
        let h1 = sample_harm(&mags, f0).max(1e-5);
        let h2 = sample_harm(&mags, f0 * 2.0);
        let h3 = sample_harm(&mags, f0 * 3.0);
        let h4 = sample_harm(&mags, f0 * 4.0);
        let h5 = sample_harm(&mags, f0 * 5.0);

        let harm_richness = (h2 + h3 + h4) / h1;
        let odd_ratio = (h3 + h5) / (h2 + h4 + 1e-5);

        if n.midi >= 64 && harm_richness < 0.45 {
            woodwind.push(n);
        } else if (50..=82).contains(&n.midi) && harm_richness >= 0.72 && n.duration < 1.35 {
            brass.push(n);
        } else if odd_ratio > 1.25 || (n.midi >= 74 && n.duration < 0.55) {
            synth.push(n);
        } else {
            strings.push(n);
        }
    }

    OtherStemSplit {
        strings,
        brass,
        woodwind,
        synth,
    }
}

pub struct OtherStemSplit {
    pub strings: Vec<NoteEvent>,
    pub brass: Vec<NoteEvent>,
    pub woodwind: Vec<NoteEvent>,
    pub synth: Vec<NoteEvent>,
}

/// Parabolic interpolation around FFT magnitude peak for sub-bin pitch accuracy (critical for Bass E1-E2!)
fn peak_freq_interpolated(mags: &[f32], peak_bin: usize, bin_hz: f32) -> f32 {
    if peak_bin == 0 || peak_bin + 1 >= mags.len() {
        return peak_bin as f32 * bin_hz;
    }
    let y0 = mags[peak_bin - 1];
    let y1 = mags[peak_bin];
    let y2 = mags[peak_bin + 1];
    let denom = y0 - 2.0 * y1 + y2;
    let delta = if denom.abs() > 1e-6 {
        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    (peak_bin as f32 + delta) * bin_hz
}

/// High-resolution polyphonic note extractor (8192-pt FFT = 5.38 Hz bins + parabolic interpolation).
/// Accurately tracks everything from Bass E1 (MIDI 28) up to Flute/Piano C7 (MIDI 96).
pub fn transcribe_clean_stem(
    mono_44100: &[f32],
    min_midi: u8,
    max_midi: u8,
    max_polyphony: usize,
    suppress_distortion_harmonics: bool,
    vibrato_tolerant: bool,
) -> Vec<NoteEvent> {
    let sr = 44100.0f32;
    let fft_size = 8192usize;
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
    let half = fft_size / 2;
    let min_hz = 440.0 * 2.0f32.powf((min_midi as f32 - 69.5) / 12.0);
    let max_hz = 440.0 * 2.0f32.powf((max_midi as f32 - 68.5) / 12.0);
    let min_bin = ((min_hz / bin_hz).floor() as usize).max(2);
    let max_bin = ((max_hz / bin_hz).ceil() as usize).min(half - 2);

    let mut active: HashMap<u8, (f32, f32, u8)> = HashMap::new(); // midi -> (start_t, max_vel, miss_frames)
    let mut notes = Vec::new();
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut mags = vec![0.0f32; half];
    let max_miss = if vibrato_tolerant { 2 } else { 1 };
    let mut last_t = 0.0f32;

    for (fi, offset) in (0..=(mono_44100.len() - fft_size)).step_by(hop).enumerate() {
        let t = (fi * hop) as f32 / sr;
        last_t = t;

        for i in 0..fft_size {
            buf[i] = Complex::new(mono_44100[offset + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);

        let mut sum_e = 0.0f32;
        let mut count_e = 0usize;
        for b in 0..half {
            let m = buf[b].norm();
            mags[b] = m;
            if b >= min_bin && b <= max_bin {
                sum_e += m;
                count_e += 1;
            }
        }

        let avg = sum_e / count_e.max(1) as f32;
        let thresh = (avg * 3.6).max(6.5);

        let mut midi_peak: HashMap<u8, f32> = HashMap::new();
        for b in min_bin..=max_bin {
            let v = mags[b];
            if v > thresh && v >= mags[b - 1] && v >= mags[b + 1] {
                let freq = peak_freq_interpolated(&mags, b, bin_hz);
                if freq < 32.0 || freq > 4200.0 {
                    continue;
                }
                let midi = (69.0 + 12.0 * (freq / 440.0).log2()).round() as i32;
                if midi >= min_midi as i32 && midi <= max_midi as i32 {
                    let m = midi as u8;
                    midi_peak
                        .entry(m)
                        .and_modify(|e| *e = e.max(v))
                        .or_insert(v);
                }
            }
        }

        let mut cands: Vec<(u8, f32)> = midi_peak.into_iter().collect();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut kept: Vec<(u8, f32)> = Vec::new();
        for (m, v) in cands {
            if suppress_distortion_harmonics
                && kept.iter().any(|&(km, kv)| {
                    (m == km + 12 || m == km + 19 || m == km + 24) && v < kv * 0.80
                })
            {
                continue;
            }
            if vibrato_tolerant
                && kept
                    .iter()
                    .any(|&(km, kv)| (m as i16 - km as i16).abs() == 1 && v < kv * 0.85)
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
            let vel = (v / (thresh * 2.8)).clamp(0.32, 1.0);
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
                if info.2 > max_miss {
                    let dur = (t - info.0).max(0.0);
                    if dur >= 0.075 {
                        notes.push(NoteEvent {
                            midi: m,
                            time: info.0,
                            duration: dur.min(3.5),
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

    // Flush remaining active notes at end of track
    let end_t = last_t + (hop as f32 / sr);
    for (m, (start_t, vel, _)) in active {
        let dur = end_t - start_t;
        if dur >= 0.075 {
            notes.push(NoteEvent {
                midi: m,
                time: start_t,
                duration: dur.min(3.5),
                velocity: vel,
            });
        }
    }

    notes.sort_by(|a, b| a.time.total_cmp(&b.time));
    notes
}

/// Timbral sub-classifier that splits the `other` stem into 4 distinct musical roles:
/// - Strings (legato/warm sustained harmonics)
/// - Brass (bright harmonic-rich mid-high punch, strong 2f/3f/4f overtones)
/// - Woodwind / Flute (high-register pure fundamental-dominant tones)
/// - Synth (electronic brilliance, strong odd/high-order partials or sharp arpeggios)
pub fn split_other_stem_into_4_instruments(other_mono_44100: &[f32]) -> OtherStemSplit {
    let sr = 44100.0f32;
    let fft_size = 8192usize;
    let hop = 2048usize;
    if other_mono_44100.len() < fft_size {
        return OtherStemSplit {
            strings: Vec::new(),
            brass: Vec::new(),
            woodwind: Vec::new(),
            synth: Vec::new(),
        };
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos()))
        .collect();

    let bin_hz = sr / fft_size as f32;
    let half = fft_size / 2;
    let min_bin = ((110.0 / bin_hz).floor() as usize).max(2);
    let max_bin = ((3600.0 / bin_hz).ceil() as usize).min(half - 2);

    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut mags = vec![0.0f32; half];
    let mut prev_mags = vec![0.0f32; half];

    // bucket 0: strings, 1: brass, 2: woodwind, 3: synth
    let mut active: [HashMap<u8, (f32, f32, u8)>; 4] = [
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    ];
    let mut out: [Vec<NoteEvent>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut last_t = 0.0f32;

    let sample_harmonic = |mags: &[f32], freq: f32| -> f32 {
        let bin = (freq / bin_hz).round() as usize;
        if bin < 1 || bin + 1 >= mags.len() {
            return 0.0;
        }
        mags[bin - 1].max(mags[bin]).max(mags[bin + 1])
    };

    for (fi, offset) in (0..=(other_mono_44100.len() - fft_size))
        .step_by(hop)
        .enumerate()
    {
        let t = (fi * hop) as f32 / sr;
        last_t = t;

        for i in 0..fft_size {
            buf[i] = Complex::new(other_mono_44100[offset + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);

        let mut sum_e = 0.0f32;
        let mut count_e = 0usize;
        for b in 0..half {
            let m = buf[b].norm();
            mags[b] = m;
            if b >= min_bin && b <= max_bin {
                sum_e += m;
                count_e += 1;
            }
        }

        let avg = sum_e / count_e.max(1) as f32;
        let thresh = (avg * 3.8).max(7.0);

        let mut cands: Vec<(u8, f32, usize)> = Vec::new();
        for b in min_bin..=max_bin {
            let v = mags[b];
            if v > thresh && v >= mags[b - 1] && v >= mags[b + 1] {
                let freq = peak_freq_interpolated(&mags, b, bin_hz);
                let midi = (69.0 + 12.0 * (freq / 440.0).log2()).round() as i32;
                if (45..=96).contains(&midi) {
                    cands.push((midi as u8, v, b));
                }
            }
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut frame_sets: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut used_midi = Vec::new();

        for (midi, v, bin) in cands {
            if used_midi.contains(&midi) {
                continue;
            }
            if used_midi.len() >= 6 {
                break;
            }
            used_midi.push(midi);

            let f0 = peak_freq_interpolated(&mags, bin, bin_hz);
            let h2 = sample_harmonic(&mags, f0 * 2.0);
            let h3 = sample_harmonic(&mags, f0 * 3.0);
            let h4 = sample_harmonic(&mags, f0 * 4.0);
            let h5 = sample_harmonic(&mags, f0 * 5.0);

            let harm_richness = (h2 + h3 + h4) / (v + 1e-5);
            let odd_ratio = (h3 + h5) / (h2 + h4 + 1e-5);
            let flux = ((v - prev_mags[bin]).max(0.0)) / (v + 1e-5);

            // Timbral routing heuristics across Strings / Brass / Woodwind / Synth
            let bucket = if midi >= 64 && harm_richness < 0.42 {
                2 // Woodwind / Flute: pure narrowband upper-register fundamental
            } else if (50..=82).contains(&midi) && harm_richness >= 0.72 && (flux > 0.35 || h2 + h3 > v * 0.55) {
                1 // Brass: bright punchy 2nd/3rd/4th harmonic stack
            } else if (odd_ratio > 1.25 && harm_richness >= 0.45) || (midi >= 74 && flux > 0.48) {
                3 // Synth: square/saw odd-harmonic richness or crisp high arp
            } else if flux < 0.32 && (45..=86).contains(&midi) {
                0 // Strings: smooth sustained legato warmth
            } else if midi >= 68 {
                3 // Fallback upper melodic -> Synth
            } else {
                0 // Fallback mid harmonic -> Strings
            };

            let vel = (v / (thresh * 2.8)).clamp(0.32, 1.0);
            frame_sets[bucket].push(midi);
            active[bucket]
                .entry(midi)
                .and_modify(|e| {
                    e.1 = e.1.max(vel);
                    e.2 = 0;
                })
                .or_insert((t, vel, 0));
        }

        for b_idx in 0..4 {
            let mut to_remove = Vec::new();
            for (&m, info) in active[b_idx].iter_mut() {
                if !frame_sets[b_idx].contains(&m) {
                    info.2 += 1;
                    if info.2 > 1 {
                        let dur = t - info.0;
                        if dur >= 0.08 {
                            out[b_idx].push(NoteEvent {
                                midi: m,
                                time: info.0,
                                duration: dur.min(3.4),
                                velocity: info.1,
                            });
                        }
                        to_remove.push(m);
                    }
                }
            }
            for m in to_remove {
                active[b_idx].remove(&m);
            }
        }

        prev_mags.copy_from_slice(&mags);
    }

    let end_t = last_t + (hop as f32 / sr);
    for b_idx in 0..4 {
        for (m, (start_t, vel, _)) in active[b_idx].drain() {
            let dur = end_t - start_t;
            if dur >= 0.08 {
                out[b_idx].push(NoteEvent {
                    midi: m,
                    time: start_t,
                    duration: dur.min(3.4),
                    velocity: vel,
                });
            }
        }
        out[b_idx].sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    let [strings, brass, woodwind, synth] = out;
    OtherStemSplit {
        strings,
        brass,
        woodwind,
        synth,
    }
}

/// Extracts 7 drum kit voices (Kick, Low Tom, Snare, High Tom, Hi-Hat, Ride, Crash)
/// using Hann-windowed STFT spectral flux from the isolated drums stem.
pub fn extract_drum_events(drums_mono_44100: &[f32]) -> Vec<DrumEvent> {
    let sr = 44100.0f32;
    let fft_size = 2048usize;
    let hop = 1024usize;
    if drums_mono_44100.len() < fft_size {
        return Vec::new();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos()))
        .collect();

    let bin_hz = sr / fft_size as f32;
    let kick_max = (125.0 / bin_hz) as usize;
    let low_tom_min = (126.0 / bin_hz) as usize;
    let low_tom_max = (210.0 / bin_hz) as usize;
    let snare_min = (211.0 / bin_hz) as usize;
    let snare_max = (950.0 / bin_hz) as usize;
    let crack_min = (1800.0 / bin_hz) as usize;
    let crack_max = (4200.0 / bin_hz) as usize;
    let ride_min = (3400.0 / bin_hz) as usize;
    let ride_max = (6400.0 / bin_hz) as usize;
    let hat_min = (6500.0 / bin_hz) as usize;

    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut prev = [0.0f32; 6]; // kick, low_tom, snare, crack, ride, hat
    let mut last_t = [-1.0f32; 6];
    let mut events = Vec::new();

    for (fi, offset) in (0..=(drums_mono_44100.len() - fft_size))
        .step_by(hop)
        .enumerate()
    {
        let t = (fi * hop) as f32 / sr;
        for i in 0..fft_size {
            buf[i] = Complex::new(drums_mono_44100[offset + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);

        let mut e = [0.0f32; 6];
        for b in 1..(fft_size / 2) {
            let m = buf[b].norm();
            if b <= kick_max {
                e[0] += m;
            } else if b >= low_tom_min && b <= low_tom_max {
                e[1] += m;
            } else if b >= snare_min && b <= snare_max {
                e[2] += m;
            }
            if b >= crack_min && b <= crack_max {
                e[3] += m;
            }
            if b >= ride_min && b <= ride_max {
                e[4] += m;
            }
            if b >= hat_min {
                e[5] += m;
            }
        }

        let mut flux = [0.0f32; 6];
        for k in 0..6 {
            flux[k] = (e[k] - prev[k]).max(0.0);
            prev[k] = prev[k] * 0.65 + e[k] * 0.35;
        }

        // Kick
        if flux[0] > 18.0 && t - last_t[0] > 0.14 {
            events.push(DrumEvent {
                kind: "kick".into(),
                midi: 36,
                time: t,
                duration: 0.18,
                velocity: (flux[0] / 65.0).clamp(0.4, 1.0),
            });
            last_t[0] = t;
        }

        // Low Tom (strong 126-210Hz punch without simultaneous kick dominance)
        if flux[1] > 14.0 && flux[1] > flux[0] * 0.72 && t - last_t[1] > 0.17 {
            events.push(DrumEvent {
                kind: "tom_low".into(),
                midi: 43,
                time: t,
                duration: 0.22,
                velocity: (flux[1] / 52.0).clamp(0.4, 1.0),
            });
            last_t[1] = t;
        }

        // Snare vs High Tom (Snare has strong high-mid crack 1.8-4.2kHz; High Tom is warmer)
        if flux[2] > 18.0 && t - last_t[2] > 0.14 {
            if flux[3] > 10.0 {
                events.push(DrumEvent {
                    kind: "snare".into(),
                    midi: 38,
                    time: t,
                    duration: 0.16,
                    velocity: ((flux[2] + flux[3] * 0.5) / 72.0).clamp(0.4, 1.0),
                });
            } else {
                events.push(DrumEvent {
                    kind: "tom_high".into(),
                    midi: 48,
                    time: t,
                    duration: 0.20,
                    velocity: (flux[2] / 60.0).clamp(0.4, 1.0),
                });
            }
            last_t[2] = t;
        }

        // Crash / Hi-Hat / Ride
        let cymbal_flux = flux[4] + flux[5];
        if flux[5] > 14.0 && cymbal_flux > 38.0 && t - last_t[5] > 0.30 {
            events.push(DrumEvent {
                kind: "crash".into(),
                midi: 49,
                time: t,
                duration: 0.36,
                velocity: (cymbal_flux / 85.0).clamp(0.5, 1.0),
            });
            last_t[5] = t;
            last_t[4] = t;
        } else if flux[5] > 12.0 && t - last_t[5] > 0.10 {
            events.push(DrumEvent {
                kind: "hihat".into(),
                midi: 42,
                time: t,
                duration: 0.10,
                velocity: (flux[5] / 46.0).clamp(0.35, 1.0),
            });
            last_t[5] = t;
        } else if flux[4] > 15.0 && flux[4] > flux[5] * 1.15 && t - last_t[4] > 0.14 {
            events.push(DrumEvent {
                kind: "ride".into(),
                midi: 51,
                time: t,
                duration: 0.24,
                velocity: (flux[4] / 52.0).clamp(0.38, 1.0),
            });
            last_t[4] = t;
        }
    }

    events.sort_by(|a, b| a.time.total_cmp(&b.time));
    events
}

/// Estimates song BPM (65-185 BPM) via onset envelope autocorrelation
pub fn estimate_bpm(drums: &[DrumEvent], fallback_audio: &[f32]) -> f32 {
    let mut onsets: Vec<f32> = drums
        .iter()
        .filter(|d| d.kind == "kick" || d.kind == "snare")
        .map(|d| d.time)
        .collect();

    if onsets.len() < 8 && fallback_audio.len() > 44100 * 4 {
        // Fallback: simple RMS onset envelope on mono audio
        let hop = 1024usize;
        let mut prev_rms = 0.0f32;
        for (i, chunk) in fallback_audio.chunks(hop).enumerate() {
            let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32).sqrt();
            if rms > prev_rms * 1.45 && rms > 0.06 {
                onsets.push((i * hop) as f32 / 44100.0);
            }
            prev_rms = prev_rms * 0.75 + rms * 0.25;
        }
    }

    if onsets.len() < 6 {
        return 120.0;
    }

    // Build inter-onset interval histogram folded into [65, 185] BPM
    let mut scores = [0.0f32; 121]; // idx = bpm - 65
    for i in 0..onsets.len() {
        for j in (i + 1)..onsets.len().min(i + 12) {
            let dt = onsets[j] - onsets[i];
            if dt < 0.25 || dt > 1.5 {
                continue;
            }
            let mut bpm = 60.0 / dt;
            while bpm < 65.0 {
                bpm *= 2.0;
            }
            while bpm > 185.0 {
                bpm *= 0.5;
            }
            let center = bpm.round() as i32 - 65;
            for delta in -2..=2 {
                let idx = center + delta;
                if (0..121).contains(&idx) {
                    let weight = match delta.abs() {
                        0 => 1.0,
                        1 => 0.6,
                        _ => 0.25,
                    };
                    scores[idx as usize] += weight;
                }
            }
        }
    }

    let (best_idx, _) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or((55, &0.0));
    (best_idx + 65) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq_hz: f32, dur_sec: f32, amp: f32) -> Vec<f32> {
        let sr = 44100.0f32;
        let len = (sr * dur_sec) as usize;
        (0..len)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq_hz * i as f32 / sr).sin())
            .collect()
    }

    #[test]
    fn detects_low_bass_e1_pitch_accurately() {
        // E1 = 41.203 Hz = MIDI 28 (previously missed by 4096-pt FFT empty bins!)
        let wave = sine_wave(41.203, 0.8, 0.85);
        let notes = transcribe_clean_stem(&wave, 28, 60, 2, false, false);
        assert!(
            notes.iter().any(|n| n.midi == 28),
            "expected MIDI 28 (E1), got: {notes:?}"
        );
    }

    #[test]
    fn splits_pure_high_flute_tone_into_woodwind() {
        // Pure fundamental C6 (1046.5 Hz, MIDI 84) with zero overtones -> woodwind
        let wave = sine_wave(1046.5, 0.7, 0.8);
        let split = split_other_stem_into_4_instruments(&wave);
        assert!(
            split.woodwind.iter().any(|n| n.midi == 84),
            "expected MIDI 84 in woodwind, got woodwind={:?}, strings={:?}, brass={:?}, synth={:?}",
            split.woodwind,
            split.strings,
            split.brass,
            split.synth
        );
    }

    #[test]
    fn bpm_estimator_identifies_120_bpm_clicks() {
        let drums: Vec<DrumEvent> = (0..16)
            .map(|i| DrumEvent {
                kind: if i % 2 == 0 { "kick" } else { "snare" }.into(),
                midi: 36,
                time: i as f32 * 0.5,
                duration: 0.15,
                velocity: 0.9,
            })
            .collect();
        let bpm = estimate_bpm(&drums, &[]);
        assert!((bpm - 120.0).abs() <= 2.0, "expected ~120 BPM, got {bpm}");
    }
}
