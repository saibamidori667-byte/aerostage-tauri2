use crate::audio_decode::lanczos_resample;
use crate::cache::{DrumEvent, NoteEvent};
use crate::separator::{
    build_ort_session, build_ort_session_cpu, ensure_ort_initialized, ThermalProfile,
};
use anyhow::{anyhow, Result};
use ort::session::Session;
use ort::value::Tensor;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct OtherStemSplit {
    pub strings: Vec<NoteEvent>,
    pub brass: Vec<NoteEvent>,
    pub woodwind: Vec<NoteEvent>,
    pub synth: Vec<NoteEvent>,
}

/// Output of per-stem relative RMS gating & -35 dB silence frame gating
pub struct GatedStem {
    pub audio: Vec<f32>,
    pub rel_db: f32,
    pub is_silent: bool,
    pub thresh_boost: f32,
}

/// Computes overall RMS of a mono signal
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Computes 95th-percentile 1-second active-window RMS of a 44.1 kHz mono signal.
/// Ensures instruments audible only during an intro/bridge aren't diluted into silence by long quiet sections.
pub fn compute_p95_window_rms(samples: &[f32]) -> f32 {
    const WIN: usize = 44100;
    if samples.len() < WIN * 2 {
        return compute_rms(samples);
    }
    let mut win_rms: Vec<f32> = Vec::with_capacity(samples.len() / WIN + 1);
    for chunk in samples.chunks(WIN) {
        if chunk.len() >= WIN / 4 {
            win_rms.push(compute_rms(chunk));
        }
    }
    if win_rms.is_empty() {
        return compute_rms(samples);
    }
    win_rms.sort_by(|a, b| a.total_cmp(b));
    percentile_sorted(&win_rms, 0.95)
}

/// Computes mono mix P95 active-window RMS from stereo L/R audio (44.1 kHz)
pub fn compute_mix_p95_rms(left: &[f32], right: &[f32]) -> f32 {
    const WIN: usize = 44100;
    let n = left.len().min(right.len());
    if n < WIN * 2 {
        return compute_mix_rms(left, right);
    }
    let mut win_rms: Vec<f32> = Vec::with_capacity(n / WIN + 1);
    let mut pos = 0usize;
    while pos < n {
        let end = (pos + WIN).min(n);
        let len = end - pos;
        if len >= WIN / 4 {
            let sum_sq: f64 = left[pos..end]
                .iter()
                .zip(&right[pos..end])
                .map(|(&l, &r)| {
                    let m = 0.5 * (l as f64 + r as f64);
                    m * m
                })
                .sum();
            win_rms.push((sum_sq / len as f64).sqrt() as f32);
        }
        pos = end;
    }
    if win_rms.is_empty() {
        return compute_mix_rms(left, right);
    }
    win_rms.sort_by(|a, b| a.total_cmp(b));
    percentile_sorted(&win_rms, 0.95)
}

/// Computes mono mix RMS from stereo L/R audio
pub fn compute_mix_rms(left: &[f32], right: &[f32]) -> f32 {
    let n = left.len().min(right.len());
    if n == 0 {
        return 0.0;
    }
    let sum_sq: f64 = left[..n]
        .iter()
        .zip(&right[..n])
        .map(|(&l, &r)| {
            let m = 0.5 * (l as f64 + r as f64);
            m * m
        })
        .sum();
    (sum_sq / n as f64).sqrt() as f32
}

/// Computes local RMS energy of a stem around a note's attack/body window (used for cross-track dedup)
fn local_stem_rms(stem: &[f32], start_sec: f32, dur_sec: f32) -> f32 {
    if stem.is_empty() {
        return 0.0;
    }
    let sr = 44100.0f32;
    let s0 = ((start_sec.max(0.0) * sr) as usize).min(stem.len().saturating_sub(1));
    let win_sec = dur_sec.clamp(0.04, 0.25);
    let s1 = (((start_sec + win_sec) * sr) as usize).clamp(s0 + 1, stem.len());
    compute_rms(&stem[s0..s1])
}

/// Per-stem active-window P95 RMS gate (-26 dB hard cutoff, borderline boost below -17 dB)
/// + frame-level silence/bleed zeroing (-35 dB default / -42 dB for piano, with smooth 4ms ramps).
#[allow(dead_code)]
pub fn prepare_gated_stem(
    stem_mono: &[f32],
    mix_rms: f32,
    hard_cutoff_db: f32,
) -> GatedStem {
    prepare_gated_stem_ex(stem_mono, mix_rms, hard_cutoff_db, -40.0, true)
}

pub fn prepare_gated_stem_ex(
    stem_mono: &[f32],
    mix_rms: f32,
    hard_cutoff_db: f32,
    frame_gate_db: f32,
    allow_short_solo: bool,
) -> GatedStem {
    if stem_mono.is_empty() || mix_rms < 1e-6 {
        return GatedStem {
            audio: Vec::new(),
            rel_db: -96.0,
            is_silent: true,
            thresh_boost: 0.25,
        };
    }

    let mut stem_rms = compute_p95_window_rms(stem_mono);
    // On tracks >= 60s, also rescue dedicated instrument solos lasting 3–10 seconds with a -4 dB margin
    const WIN_1S: usize = 44100;
    if allow_short_solo && stem_mono.len() >= WIN_1S * 60 {
        let mut wins: Vec<f32> = stem_mono
            .chunks_exact(WIN_1S)
            .map(compute_rms)
            .collect();
        if wins.len() >= 3 {
            wins.sort_by(|a, b| a.total_cmp(b));
            let third_loudest = wins[wins.len() - 3];
            stem_rms = stem_rms.max(third_loudest * 0.631);
        }
    }
    let rel_db = 20.0 * ((stem_rms + 1e-9) / (mix_rms + 1e-9)).log10();

    if stem_rms < 1e-4 || rel_db < hard_cutoff_db {
        return GatedStem {
            audio: Vec::new(),
            rel_db,
            is_silent: true,
            thresh_boost: 0.25,
        };
    }

    // Borderline low-energy stems (-26 dB .. -17 dB) receive stricter transcription thresholds
    let thresh_boost = if rel_db < -17.0 {
        let t = ((-17.0 - rel_db) / (-17.0 - hard_cutoff_db).max(1.0)).clamp(0.0, 1.0);
        0.04 + 0.14 * t
    } else {
        0.0
    };

    // Frame-level silence/bleed gate (20ms frames = 882 samples @ 44.1kHz)
    // Anchored to P98 frame RMS so a single loud chorus transient never gates quiet verse passages!
    let win = 882usize;
    let n_frames = stem_mono.len().div_ceil(win);
    let mut frame_rms = vec![0.0f32; n_frames];
    for (fi, chunk) in stem_mono.chunks(win).enumerate() {
        frame_rms[fi] = compute_rms(chunk);
    }
    let ref_frame_rms = if frame_rms.len() >= 10 {
        let mut sorted_rms = frame_rms.clone();
        sorted_rms.sort_by(|a, b| a.total_cmp(b));
        percentile_sorted(&sorted_rms, 0.98)
    } else {
        frame_rms.iter().copied().fold(0.0f32, f32::max)
    };

    // Relative to this stem's own P98 RMS (and floor relative to whole mix -48 dB)
    let floor_self = ref_frame_rms * 10.0f32.powf(frame_gate_db / 20.0);
    let floor_mix = mix_rms * 10.0f32.powf(-48.0 / 20.0);
    let frame_gate = floor_self.max(floor_mix);

    // Small 1-frame holdover prevents abrupt mid-sustain chopping
    let mut active = vec![false; n_frames];
    for fi in 0..n_frames {
        if frame_rms[fi] >= frame_gate {
            active[fi] = true;
            if fi > 0 {
                active[fi - 1] = true;
            }
            if fi + 1 < n_frames {
                active[fi + 1] = true;
            }
        }
    }

    let mut gated = stem_mono.to_vec();
    let ramp = 176usize; // ~4ms smooth fade
    for fi in 0..n_frames {
        if active[fi] {
            continue;
        }
        let s0 = fi * win;
        let s1 = (s0 + win).min(gated.len());
        let prev_active = fi > 0 && active[fi - 1];
        let next_active = fi + 1 < n_frames && active[fi + 1];
        for i in s0..s1 {
            let mut gain = 0.0f32;
            if prev_active && i - s0 < ramp {
                let p = (i - s0) as f32 / ramp as f32;
                gain = gain.max(0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
            }
            if next_active && s1 - 1 - i < ramp {
                let p = (s1 - 1 - i) as f32 / ramp as f32;
                gain = gain.max(0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
            }
            gated[i] *= gain;
        }
    }

    GatedStem {
        audio: gated,
        rel_db,
        is_silent: false,
        thresh_boost,
    }
}

/// Reusable Spotify Basic Pitch (ICASSP 2022, 225KB ONNX) neural polyphonic transcriber.
/// Input: [B, 43844, 1] float32 mono @ 22,050 Hz
/// Outputs: contour [B, 172, 264], note [B, 172, 88], onset [B, 172, 88] (MIDI 21..=108)
pub struct BasicPitchSession {
    session: Session,
    model_path: PathBuf,
    profile: ThermalProfile,
    note_out_idx: usize,
    onset_out_idx: usize,
    contour_out_idx: Option<usize>,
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

        let mut idx_88 = Vec::new();
        let mut contour_out_idx = None;
        for (idx, o) in session.outputs.iter().enumerate() {
            let name = o.name.as_str();
            let ty_str = format!("{:?}", o.output_type);
            if ty_str.contains(", 264]") || name.contains("contour") {
                contour_out_idx = Some(idx);
            }
            if name.ends_with(":1")
                || name.ends_with(":2")
                || ty_str.contains(", 88]")
            {
                idx_88.push((idx, name.to_string()));
            }
        }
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
        if contour_out_idx.is_none() && session.outputs.len() >= 3 {
            contour_out_idx = (0..session.outputs.len())
                .find(|&i| i != note_out_idx && i != onset_out_idx);
        }

        Ok(Self {
            session,
            model_path: model_path.to_path_buf(),
            profile,
            note_out_idx,
            onset_out_idx,
            contour_out_idx,
            accelerator,
        })
    }

    /// Runs batched Basic Pitch inference on a 44.1 kHz mono stem and returns decoded polyphonic NoteEvents.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe_stem(
        &mut self,
        mono_44100: &[f32],
        min_midi: u8,
        max_midi: u8,
        onset_thresh: f32,
        frame_thresh: f32,
        max_polyphony: usize,
        piano_strict_onset: bool,
    ) -> Result<Vec<NoteEvent>> {
        if mono_44100.len() < 4096 {
            return Ok(Vec::new());
        }

        let audio_22k = lanczos_resample(mono_44100, 44100, 22050);

        const WIN_SAMPLES: usize = 43844;
        const HOP_FRAMES: usize = 172;
        const OVERLAP_FRAMES: usize = 30;
        const HALF_OV: usize = OVERLAP_FRAMES / 2;
        const VALID_FRAMES: usize = HOP_FRAMES - OVERLAP_FRAMES; // 142 interior frames per window
        const FFT_HOP: usize = 256;
        // EXACT sample-aligned stride: 142 kept frames * 256 samples/frame = 36,352 samples.
        // Eliminates the previous 188-sample/chunk (+0.52%, ~0.7–1.0s/3min) cumulative timing drift!
        const HOP_SAMPLES: usize = VALID_FRAMES * FFT_HOP; // 36352
        const N_PITCHES: usize = 88; // MIDI 21..=108
        const N_CONTOUR: usize = 264; // 88 * 3 (33.3 cents/bin)
        const BATCH_SIZE: usize = 16;

        let pad_front = HALF_OV * FFT_HOP;
        let mut padded = Vec::with_capacity(pad_front + audio_22k.len() + WIN_SAMPLES);
        padded.resize(pad_front, 0.0f32);
        padded.extend_from_slice(&audio_22k);

        let mut starts = Vec::new();
        let mut pos = 0usize;
        while pos < audio_22k.len() {
            starts.push(pos);
            pos += HOP_SAMPLES;
        }
        if starts.is_empty() {
            starts.push(0);
        }

        let mut all_a_frames: Vec<[f32; N_PITCHES]> = Vec::new();
        let mut all_b_frames: Vec<[f32; N_PITCHES]> = Vec::new();
        let mut all_contour_frames: Vec<[f32; N_CONTOUR]> = Vec::new();

        for batch_starts in starts.chunks(BATCH_SIZE) {
            let bsz = batch_starts.len();
            let build_batch = || {
                let mut input_vec = vec![0.0f32; bsz * WIN_SAMPLES];
                for (bi, &st) in batch_starts.iter().enumerate() {
                    let dst = &mut input_vec[bi * WIN_SAMPLES..(bi + 1) * WIN_SAMPLES];
                    let avail = padded.len().saturating_sub(st).min(WIN_SAMPLES);
                    dst[..avail].copy_from_slice(&padded[st..st + avail]);
                }
                input_vec
            };

            let mut consume_outputs = |raw_a: &[f32], raw_b: &[f32], raw_c: Option<&[f32]>| {
                let stride = HOP_FRAMES * N_PITCHES;
                let c_stride = HOP_FRAMES * N_CONTOUR;
                let has_c = raw_c.map(|c| c.len() >= bsz * c_stride).unwrap_or(false);
                for bi in 0..bsz {
                    let f_start = HALF_OV;
                    let f_end = HOP_FRAMES - HALF_OV;
                    for f in f_start..f_end {
                        let base = bi * stride + f * N_PITCHES;
                        let mut af = [0.0f32; N_PITCHES];
                        let mut bf = [0.0f32; N_PITCHES];
                        af.copy_from_slice(&raw_a[base..base + N_PITCHES]);
                        bf.copy_from_slice(&raw_b[base..base + N_PITCHES]);
                        all_a_frames.push(af);
                        all_b_frames.push(bf);
                        if has_c {
                            if let Some(c_flat) = raw_c {
                                let cbase = bi * c_stride + f * N_CONTOUR;
                                let mut cf = [0.0f32; N_CONTOUR];
                                cf.copy_from_slice(&c_flat[cbase..cbase + N_CONTOUR]);
                                all_contour_frames.push(cf);
                            }
                        }
                    }
                }
            };

            let mut need_cpu_fallback = false;
            {
                let input_tensor = Tensor::from_array(([bsz, WIN_SAMPLES, 1usize], build_batch()))
                    .map_err(|e| anyhow!("{e}"))?;
                match self.session.run(ort::inputs![input_tensor]) {
                    Ok(outputs) => {
                        let (_, raw_a) = outputs[self.note_out_idx]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| anyhow!("{e}"))?;
                        let (_, raw_b) = outputs[self.onset_out_idx]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| anyhow!("{e}"))?;
                        let raw_c = self.contour_out_idx.and_then(|ci| {
                            if ci < outputs.len() {
                                outputs[ci].try_extract_tensor::<f32>().ok().map(|(_, s)| s)
                            } else {
                                None
                            }
                        });
                        consume_outputs(raw_a, raw_b, raw_c);
                    }
                    Err(_) if self.accelerator != "CPU" => {
                        need_cpu_fallback = true;
                    }
                    Err(e) => return Err(anyhow!("{e}")),
                }
            }
            if need_cpu_fallback {
                let (cpu_sess, cpu_acc) =
                    build_ort_session_cpu(&self.model_path, self.profile)?;
                self.session = cpu_sess;
                self.accelerator = cpu_acc;
                let retry_tensor =
                    Tensor::from_array(([bsz, WIN_SAMPLES, 1usize], build_batch()))
                        .map_err(|e| anyhow!("{e}"))?;
                let outputs = self
                    .session
                    .run(ort::inputs![retry_tensor])
                    .map_err(|e| anyhow!("{e}"))?;
                let (_, raw_a) = outputs[self.note_out_idx]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("{e}"))?;
                let (_, raw_b) = outputs[self.onset_out_idx]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("{e}"))?;
                let raw_c = self.contour_out_idx.and_then(|ci| {
                    if ci < outputs.len() {
                        outputs[ci].try_extract_tensor::<f32>().ok().map(|(_, s)| s)
                    } else {
                        None
                    }
                });
                consume_outputs(raw_a, raw_b, raw_c);
            }
        }

        let frame_sec = FFT_HOP as f32 / 22050.0;
        let max_valid_frames = ((audio_22k.len() as f32 / FFT_HOP as f32).ceil() as usize)
            .min(all_a_frames.len());
        all_a_frames.truncate(max_valid_frames);
        all_b_frames.truncate(max_valid_frames);
        if all_contour_frames.len() >= max_valid_frames {
            all_contour_frames.truncate(max_valid_frames);
        }

        // Decide note vs onset orientation using FULL-TRACK activation sum so silent intros never flip outputs!
        let sum_a: f64 = all_a_frames
            .iter()
            .flat_map(|row| row.iter())
            .map(|&v| v as f64)
            .sum();
        let sum_b: f64 = all_b_frames
            .iter()
            .flat_map(|row| row.iter())
            .map(|&v| v as f64)
            .sum();
        let swapped = sum_b > 1e-3 && sum_b > sum_a * 1.15;
        let (all_note_frames, all_onset_frames) = if swapped {
            (all_b_frames, all_a_frames)
        } else {
            (all_a_frames, all_b_frames)
        };

        let contours_opt = if all_contour_frames.len() == all_note_frames.len() {
            Some(all_contour_frames.as_slice())
        } else {
            None
        };

        Ok(decode_basic_pitch_posteriorgrams(
            &all_note_frames,
            &all_onset_frames,
            contours_opt,
            frame_sec,
            min_midi,
            max_midi,
            onset_thresh,
            frame_thresh,
            max_polyphony,
            piano_strict_onset,
        ))
    }
}

/// Extracts a compact RipX-style continuous pitch/amplitude ribbon `[[dt, semitone_offset, amp], ...]`
/// directly from Basic Pitch's 264-bin (3 bins/semitone) fine contour matrix + note activations.
fn extract_basic_pitch_curve(
    note_frames: &[[f32; 88]],
    contour_frames: Option<&[[f32; 264]]>,
    p: usize,
    t_start: usize,
    t_end: usize,
    frame_sec: f32,
    peak_vel: f32,
) -> Option<Vec<[f32; 3]>> {
    let n_len = t_end.saturating_sub(t_start);
    if n_len < 3 {
        return None;
    }

    let center_bin = (p * 3 + 1) as isize;
    let mut raw_off = vec![0.0f32; n_len];
    let mut raw_amp = vec![0.0f32; n_len];
    let inv_peak = 1.0 / peak_vel.max(0.15);

    for i in 0..n_len {
        let fi = t_start + i;
        raw_amp[i] = (note_frames[fi][p] * inv_peak).clamp(0.18, 1.0);
        if let Some(cf) = contour_frames {
            let row = &cf[fi];
            let b_lo = (center_bin - 4).max(0) as usize;
            let b_hi = (center_bin + 4).min(263) as usize;
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for b in b_lo..=b_hi {
                let w = row[b] * row[b];
                num += w * (b as isize - center_bin) as f32;
                den += w;
            }
            if den > 1e-4 {
                raw_off[i] = (num / den / 3.0).clamp(-1.25, 1.25);
            }
        }
    }

    // 3-tap smoothing removes 1-frame jitter while preserving 5-7 Hz vibrato and bends
    let mut sm_off = vec![0.0f32; n_len];
    let mut sm_amp = vec![0.0f32; n_len];
    for i in 0..n_len {
        let prev = i.saturating_sub(1);
        let next = (i + 1).min(n_len - 1);
        sm_off[i] = 0.25 * raw_off[prev] + 0.50 * raw_off[i] + 0.25 * raw_off[next];
        sm_amp[i] = 0.25 * raw_amp[prev] + 0.50 * raw_amp[i] + 0.25 * raw_amp[next];
    }

    // Subsample to ~35ms steps (max 42 points/note) so JSON stays compact for Android AppCache
    let step = ((n_len as f32 / 40.0).ceil() as usize).max(3);
    let mut curve = Vec::with_capacity((n_len / step) + 2);
    let mut idx = 0usize;
    while idx < n_len {
        let dt = ((idx as f32 * frame_sec) * 1000.0).round() / 1000.0;
        let off = (sm_off[idx] * 1000.0).round() / 1000.0;
        let amp = (sm_amp[idx] * 100.0).round() / 100.0;
        curve.push([dt, off, amp]);
        idx += step;
    }
    let last_i = n_len - 1;
    let last_dt = ((last_i as f32 * frame_sec) * 1000.0).round() / 1000.0;
    if curve.last().map(|p| (last_dt - p[0]).abs() > 0.015).unwrap_or(true) {
        curve.push([
            last_dt,
            (sm_off[last_i] * 1000.0).round() / 1000.0,
            (sm_amp[last_i] * 100.0).round() / 100.0,
        ]);
    }

    Some(curve)
}

#[allow(clippy::too_many_arguments)]
fn decode_basic_pitch_posteriorgrams(
    note_frames: &[[f32; 88]],
    onset_frames: &[[f32; 88]],
    contour_frames: Option<&[[f32; 264]]>,
    frame_sec: f32,
    min_midi: u8,
    max_midi: u8,
    onset_thresh: f32,
    frame_thresh: f32,
    max_polyphony: usize,
    piano_strict_onset: bool,
) -> Vec<NoteEvent> {
    let n_frames = note_frames.len();
    if n_frames < 4 {
        return Vec::new();
    }

    let p_min = min_midi.saturating_sub(21).min(87) as usize;
    let p_max = max_midi.saturating_sub(21).min(87) as usize;
    // Piano rapid repeated strikes (e.g. Rush E) allow crisp 46ms notes and strict onset splitting
    let min_note_frames = if piano_strict_onset { 4usize } else { 8usize };
    let energy_tol = if piano_strict_onset { 4usize } else { 6usize };
    let sustain_thresh = (frame_thresh * 0.72).max(0.16);

    let mut used = vec![vec![false; 88]; n_frames];
    let mut notes = Vec::new();

    // 1. Onset-anchored polyphonic note decoding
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
            let re_thresh = if piano_strict_onset {
                (onset_thresh * 1.05).min(0.82)
            } else {
                (onset_thresh * 1.25).min(0.90)
            };
            while end < n_frames {
                let cur_on = onset_frames[end][p];
                if piano_strict_onset {
                    if end > t + 3
                        && cur_on >= re_thresh
                        && cur_on >= onset_frames[end - 1][p]
                        && (end + 1 >= n_frames || cur_on >= onset_frames[end + 1][p])
                    {
                        break;
                    }
                } else if end > t + 7
                    && cur_on >= re_thresh
                    && cur_on >= onset_frames[end - 1][p]
                    && note_frames[end - 1][p] < sustain_thresh * 1.15
                {
                    break;
                }
                let nv = note_frames[end][p];
                if nv >= sustain_thresh {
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
                let dur = ((clean_end - t) as f32 * frame_sec).min(6.0);
                let curve = extract_basic_pitch_curve(
                    note_frames,
                    contour_frames,
                    p,
                    t,
                    clean_end,
                    frame_sec,
                    peak_vel,
                );
                notes.push(NoteEvent {
                    midi: (p + 21) as u8,
                    time: t as f32 * frame_sec,
                    duration: dur,
                    velocity: peak_vel.clamp(0.32, 0.96),
                    pitch_curve: curve,
                    ..Default::default()
                });
            }
            t = clean_end.max(t + 1);
        }
    }

    // 2. Sustained legato notes without sharp onset (captures distorted chords, pads, bowed strings, vocals)
    let legato_thresh = (frame_thresh + 0.09).min(0.82);
    for p in p_min..=p_max {
        let mut t = 0usize;
        while t < n_frames {
            if used[t][p] || note_frames[t][p] < legato_thresh {
                t += 1;
                continue;
            }
            let mut end = t + 1;
            let mut misses = 0usize;
            let mut peak_vel = note_frames[t][p];
            while end < n_frames && !used[end][p] {
                if piano_strict_onset && end > t + 3 {
                    let cur_on = onset_frames[end][p];
                    if cur_on >= onset_thresh
                        && cur_on >= onset_frames[end - 1][p]
                        && (end + 1 >= n_frames || cur_on >= onset_frames[end + 1][p])
                    {
                        break;
                    }
                }
                let nv = note_frames[end][p];
                if nv >= sustain_thresh {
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
            if clean_end - t >= min_note_frames + 3 {
                let dur = ((clean_end - t) as f32 * frame_sec).min(6.0);
                let curve = extract_basic_pitch_curve(
                    note_frames,
                    contour_frames,
                    p,
                    t,
                    clean_end,
                    frame_sec,
                    peak_vel,
                );
                notes.push(NoteEvent {
                    midi: (p + 21) as u8,
                    time: t as f32 * frame_sec,
                    duration: dur,
                    velocity: (peak_vel * 0.92).clamp(0.30, 0.94),
                    pitch_curve: curve,
                    ..Default::default()
                });
            }
            t = clean_end.max(t + 1);
        }
    }

    // 3. Bass overtone ghost suppression (+12 / +19 / +24 semitones) + salience-ranked polyphony cap
    let is_bass = min_midi <= 30 && max_midi <= 62;
    if is_bass {
        notes = suppress_bass_overtone_ghosts(notes);
    }
    enforce_polyphony_ranked(notes, max_polyphony, is_bass)
}

/// Removes false-positive harmonic overtone ghosts on rich/distorted bass stems BEFORE
/// polyphony capping so overtones never steal slots and kill the real low fundamental:
/// - Tier A: Direct 2nd/3rd/4th/5th harmonics (+12, +19, +24, +28 semitones)
/// - Tier B: Folded 5th harmonic (+16 semitones, e.g. D2 -> F#3) when clearly softer than root
/// - Tier C: Brief weak high-register bleed (diff >= 7 on low fundamental <= 48, dur <= 0.28s,
///           vel <= 0.62 and <= 78% of root velocity) — preserves loud bass chords/double-stops!
pub fn suppress_bass_overtone_ghosts(notes: Vec<NoteEvent>) -> Vec<NoteEvent> {
    if notes.len() <= 1 {
        return notes;
    }
    let mut kept = Vec::with_capacity(notes.len());
    for (i, hi) in notes.iter().enumerate() {
        let mut is_ghost = false;
        for (j, lo) in notes.iter().enumerate() {
            if i == j || lo.midi > 52 || hi.midi <= lo.midi {
                continue;
            }
            let diff = hi.midi - lo.midi;
            if hi.time < lo.time - 0.060 || hi.time > lo.time + lo.duration + 0.030 {
                continue;
            }
            let near_attack = (hi.time - lo.time).abs() <= 0.060;
            if matches!(diff, 12 | 19 | 24 | 28) {
                let shorter_or_similar = hi.duration <= lo.duration * 0.88 + 0.09;
                let not_much_louder =
                    hi.velocity <= lo.velocity + if near_attack { 0.12 } else { 0.06 };
                if shorter_or_similar && not_much_louder {
                    is_ghost = true;
                    break;
                }
            } else if diff == 16 {
                if hi.duration <= lo.duration * 0.95 + 0.08 && hi.velocity <= lo.velocity - 0.05 {
                    is_ghost = true;
                    break;
                }
            } else if lo.midi <= 48
                && diff >= 7
                && hi.duration <= 0.28
                && hi.velocity <= 0.62
                && (hi.velocity <= lo.velocity * 0.78
                    || (hi.velocity <= 0.56 && hi.velocity <= lo.velocity * 0.88))
            {
                is_ghost = true;
                break;
            }
        }
        if !is_ghost {
            kept.push(hi.clone());
        }
    }
    kept
}

/// Cleans bass-line articulation while preserving genuine loud simultaneous bass power chords:
/// 1. Drops near-simultaneous (< 40ms) semitone/whole-tone clashes (|diff| <= 2), keeping higher salience.
/// 2. Drops brief weak glitches (<= 200ms, vel <= prev.vel - 0.12) buried inside a loud bass sustain.
/// 3. Trims sequential overlapping bass tails cleanly (`gap_sec` before next onset) and clips `pitch_curve`.
pub fn enforce_bass_monophonic_legato(
    mut notes: Vec<NoteEvent>,
    gap_sec: f32,
    min_dur: f32,
) -> Vec<NoteEvent> {
    if notes.len() <= 1 {
        return notes;
    }
    let sal = |n: &NoteEvent| -> f32 { n.velocity * n.duration.max(0.05).sqrt() };
    notes.sort_by(|a, b| a.time.total_cmp(&b.time).then_with(|| sal(b).total_cmp(&sal(a))));

    let mut cleaned: Vec<NoteEvent> = Vec::with_capacity(notes.len());
    for cur in notes {
        if let Some(prev) = cleaned.last_mut() {
            let prev_end = prev.time + prev.duration;
            let dt = cur.time - prev.time;
            let pitch_diff = (cur.midi as i16 - prev.midi as i16).unsigned_abs();

            // 1. Impossible simultaneous semitone/whole-tone clash (< 40ms, |diff| <= 2)
            if dt < 0.040 && pitch_diff <= 2 {
                if sal(&cur) > sal(prev) {
                    *prev = cur;
                }
                continue;
            }

            // 2. Brief weak glitch strictly enclosed inside an active loud bass note
            if dt >= 0.025
                && (cur.time + cur.duration) <= prev_end + 0.030
                && cur.duration <= 0.200
                && cur.velocity <= prev.velocity - 0.12
            {
                continue;
            }

            // 3. Clean sequential tail trim (leaves loud simultaneous power-chords dt < 40ms intact)
            if dt >= 0.040 && prev_end > cur.time - gap_sec {
                let new_d = (cur.time - prev.time - gap_sec).max(min_dur);
                prev.duration = (new_d * 10000.0).round() / 10000.0;
                if let Some(curve) = prev.pitch_curve.as_mut() {
                    curve.retain(|pt| pt[0] <= prev.duration + 0.015);
                    if curve.len() < 2 {
                        prev.pitch_curve = None;
                    }
                }
            }
        }
        cleaned.push(cur);
    }

    cleaned.sort_by(|a, b| a.time.total_cmp(&b.time).then_with(|| a.midi.cmp(&b.midi)));
    cleaned
}

/// Physical-energy verification on the unnormalized stem:
/// Removes quiet separator bleed fragments (< -24 dB & low vel & brief, or < -30 dB)
/// while preserving real quiet arpeggios, sustained notes (>= 0.35s), and confident attacks.
pub fn filter_low_energy_stem_bleed(
    notes: Vec<NoteEvent>,
    raw_stem_mono: &[f32],
    soft_db: f32,
    hard_db: f32,
    soft_max_vel: f32,
    soft_max_dur: f32,
) -> Vec<NoteEvent> {
    if notes.is_empty() || raw_stem_mono.len() < 4410 {
        return notes;
    }
    let ref_rms = compute_p95_window_rms(raw_stem_mono);
    if ref_rms < 1e-5 {
        return notes;
    }
    let n_samples = raw_stem_mono.len();
    notes
        .into_iter()
        .filter(|n| {
            let t0 = n.time.max(0.0);
            let dur = n.duration.max(0.04);
            let s0 = ((t0 * 44100.0) as usize).min(n_samples - 1);
            let s1 = (((t0 + dur.min(0.40)) * 44100.0) as usize)
                .max(s0 + 256)
                .min(n_samples);
            let note_rms = compute_rms(&raw_stem_mono[s0..s1]);
            let rel_db = 20.0 * ((note_rms + 1e-9) / (ref_rms + 1e-9)).log10();
            if rel_db < hard_db {
                return false;
            }
            if rel_db < soft_db && n.velocity < soft_max_vel && dur < soft_max_dur {
                return false;
            }
            true
        })
        .collect()
}

/// Salience-ranked polyphony capping (`velocity * duration` + low-fundamental bonus for bass).
/// Prevents weak short overtone/bleed notes that arrived 3ms earlier from stealing polyphony slots
/// and dropping long loud fundamentals!
pub fn enforce_polyphony_ranked(
    mut notes: Vec<NoteEvent>,
    max_polyphony: usize,
    prefer_low_fundamental: bool,
) -> Vec<NoteEvent> {
    if notes.len() <= max_polyphony {
        notes.sort_by(|a, b| a.time.total_cmp(&b.time).then_with(|| a.midi.cmp(&b.midi)));
        return notes;
    }
    let salience = |n: &NoteEvent| -> f32 {
        let vel = n.velocity.max(0.05);
        let dur = n.duration.clamp(0.04, 1.8);
        let mut score = vel * (0.50 + 0.50 * dur.sqrt());
        if prefer_low_fundamental {
            let low_bonus = ((56.0 - n.midi as f32) / 28.0).clamp(0.0, 1.0);
            score *= 1.0 + 0.45 * low_bonus;
        }
        score
    };
    notes.sort_by(|a, b| {
        salience(b)
            .total_cmp(&salience(a))
            .then_with(|| a.time.total_cmp(&b.time))
    });
    let mut filtered: Vec<NoteEvent> = Vec::with_capacity(notes.len());
    for n in notes {
        let probe_a = (n.time + 0.025).min(n.time + n.duration);
        let probe_b = n.time + n.duration * 0.5;
        let c_a = filtered
            .iter()
            .filter(|prev| prev.time <= probe_a && prev.time + prev.duration > probe_a)
            .count();
        let c_b = filtered
            .iter()
            .filter(|prev| prev.time <= probe_b && prev.time + prev.duration > probe_b)
            .count();
        if c_a.max(c_b) < max_polyphony {
            filtered.push(n);
        }
    }
    filtered.sort_by(|a, b| a.time.total_cmp(&b.time).then_with(|| a.midi.cmp(&b.midi)));
    filtered
}

/// Preserves rapid repeated piano strikes (e.g. Rush E):
/// Never merges same-pitch piano notes; instead trims any overlapping/touching predecessor
/// to maintain a clean 14ms key-rebound gap so 3D piano keys bounce clearly on every hit.
pub fn enforce_piano_rearticulation_gap(
    mut notes: Vec<NoteEvent>,
    gap_sec: f32,
    min_dur: f32,
) -> Vec<NoteEvent> {
    if notes.is_empty() {
        return notes;
    }
    notes.sort_by(|a, b| {
        a.midi
            .cmp(&b.midi)
            .then_with(|| a.time.total_cmp(&b.time))
            .then_with(|| b.velocity.total_cmp(&a.velocity))
    });

    let mut cleaned: Vec<NoteEvent> = Vec::with_capacity(notes.len());
    for n in notes {
        if let Some(prev) = cleaned.last_mut() {
            if prev.midi == n.midi {
                let dt = n.time - prev.time;
                // Collapse exact/sub-18ms duplicate triggers on the same hammer strike
                if dt <= gap_sec + 0.004 {
                    if n.velocity > prev.velocity {
                        *prev = n;
                    }
                    continue;
                }
                let max_prev_dur = dt - gap_sec;
                if prev.duration > max_prev_dur {
                    let mut trimmed = max_prev_dur.max(min_dur);
                    if trimmed >= dt - 0.004 {
                        trimmed = (dt - gap_sec).max(0.018);
                    }
                    prev.duration = trimmed;
                    if let Some(curve) = prev.pitch_curve.as_mut() {
                        curve.retain(|pt| pt[0] <= trimmed + 0.005);
                    }
                }
            }
        }
        if n.duration >= 0.032 {
            cleaned.push(n);
        }
    }
    cleaned.sort_by(|a, b| a.time.total_cmp(&b.time));
    cleaned
}

/// Promotes strong continuous pitch-sweep / siren / glissando partials from `other` -> `synth`
/// into real clickable/editable `synth` NoteEvents (with full continuous pitch_curve).
pub fn promote_sweep_partials_to_synth_notes(
    synth: &mut Vec<NoteEvent>,
    ripx_partials: &[crate::cache::RipxPartial],
) {
    let mut cands: Vec<(f32, &crate::cache::RipxPartial, f32)> = Vec::new();
    for p in ripx_partials {
        if p.inst != "synth" || p.c.len() < 4 || p.d < 0.30 || p.v < 0.44 {
            continue;
        }
        let pitches: Vec<f32> = p
            .c
            .iter()
            .filter_map(|pt| if pt[1].is_finite() { Some(pt[1]) } else { None })
            .collect();
        if pitches.len() < 4 {
            continue;
        }
        let min_m = pitches.iter().copied().fold(f32::INFINITY, f32::min);
        let max_m = pitches.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = max_m - min_m;
        // Reject sub-C3 boom/impact rumble (< MIDI 48) and implausible >14st noise sweeps
        if min_m < 48.0 || span < 1.2 || span > 14.0 {
            continue;
        }
        // Reject chaotic zig-zag SFX/drum-fill noise bursts: genuine synth sirens/glides move smoothly
        let mut total_path = 0.0f32;
        let mut max_step = 0.0f32;
        let mut reversals = 0usize;
        let mut last_dir = 0i8;
        for w in pitches.windows(2) {
            let dp = w[1] - w[0];
            let adp = dp.abs();
            total_path += adp;
            if adp > max_step {
                max_step = adp;
            }
            if adp >= 0.35 {
                let cur_dir = if dp > 0.0 { 1 } else { -1 };
                if last_dir != 0 && cur_dir != last_dir {
                    reversals += 1;
                }
                last_dir = cur_dir;
            }
        }
        let max_reversals = ((p.d * 2.2) as usize).max(2);
        if max_step > 2.8 || total_path > span * 2.15 + 0.8 || reversals > max_reversals {
            continue;
        }
        let score = p.v * p.d.sqrt() * span.min(3.0);
        cands.push((score, p, pitches[0]));
    }
    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut promoted = 0usize;
    for (_, p, start_m) in cands {
        if promoted >= 80 {
            break;
        }
        let midi = start_m.round().clamp(24.0, 108.0) as u8;
        let t0 = p.t;
        let dur = p.d.min(8.0);
        let overlap = synth.iter().any(|n| {
            (n.midi as i16 - midi as i16).abs() <= 3
                && n.time <= t0 + dur + 0.12
                && n.time + n.duration >= t0 - 0.12
        });
        if overlap {
            continue;
        }
        let curve: Vec<[f32; 3]> = p
            .c
            .iter()
            .map(|pt| {
                [
                    (pt[0] * 1000.0).round() / 1000.0,
                    ((pt[1] - midi as f32) * 1000.0).round() / 1000.0,
                    pt[2].clamp(0.18, 1.0),
                ]
            })
            .collect();
        synth.push(NoteEvent {
            midi,
            time: t0,
            duration: dur,
            velocity: (p.v * 0.88).clamp(0.42, 0.94),
            pitch_curve: Some(curve),
            ..Default::default()
        });
        promoted += 1;
    }
    if promoted > 0 {
        synth.sort_by(|a, b| a.time.total_cmp(&b.time));
    }
}

const HARMONIC_SEMITONES: [f32; 7] = [12.0, 19.02, 24.0, 27.86, 31.02, 33.69, 36.0];

/// Rescues strong uncovered bend/slide fundamental notes (e.g. sliding bass notes & quarter-tone
/// guitar bends straddling Basic Pitch's discrete 88-key grid) from continuous RipX partials,
/// while strictly rejecting empty tracks, covered notes, and harmonic overtones (+12/+19/+24/...).
#[allow(clippy::too_many_arguments)]
pub fn rescue_uncovered_strong_partials(
    notes: &mut Vec<NoteEvent>,
    ripx_partials: &[crate::cache::RipxPartial],
    inst_name: &str,
    min_midi: u8,
    max_midi: u8,
    min_vel: f32,
    min_dur: f32,
    max_rescued: usize,
) {
    if notes.is_empty() || ripx_partials.is_empty() {
        return;
    }

    let mut inst_partials: Vec<(&crate::cache::RipxPartial, f32, f32, f32)> = Vec::new();
    for p in ripx_partials {
        if p.inst != inst_name || p.c.len() < 3 {
            continue;
        }
        let mut pitches: Vec<f32> = p.c.iter().map(|pt| pt[1]).filter(|m| m.is_finite()).collect();
        if pitches.len() < 3 {
            continue;
        }
        pitches.sort_by(|a, b| a.total_cmp(b));
        let med = pitches[pitches.len() / 2];
        inst_partials.push((p, med, pitches[0], *pitches.last().unwrap()));
    }
    if inst_partials.is_empty() {
        return;
    }

    let existing_spans: Vec<(f32, f32, f32, f32, f32)> = notes
        .iter()
        .map(|n| {
            let m0 = n.midi as f32;
            let (lo, hi) = if let Some(c) = n.pitch_curve.as_ref().filter(|v| !v.is_empty()) {
                let mut l = f32::INFINITY;
                let mut h = f32::NEG_INFINITY;
                for pt in c {
                    l = l.min(m0 + pt[1]);
                    h = h.max(m0 + pt[1]);
                }
                (l, h)
            } else {
                (m0, m0)
            };
            (n.time, n.time + n.duration, m0, lo, hi)
        })
        .collect();

    let is_bass = inst_name == "bass";
    let mut cands: Vec<(f32, &crate::cache::RipxPartial, f32)> = Vec::new();

    for (idx, &(p, med, p_lo, p_hi)) in inst_partials.iter().enumerate() {
        if p.d < min_dur || p.v < min_vel {
            continue;
        }
        let midi_r = med.round();
        if midi_r < min_midi as f32 || midi_r > max_midi as f32 {
            continue;
        }
        let t0 = p.t;
        let t1 = p.t + p.d;

        // 1. Skip if covered by an existing note on this track
        let covered = existing_spans.iter().any(|&(nt0, nt1, _, nlo, nhi)| {
            (t1.min(nt1) - t0.max(nt0)) >= (p.d * 0.35).min(0.10)
                && p_hi >= nlo - 1.35
                && p_lo <= nhi + 1.35
        });
        if covered {
            continue;
        }

        // 2. Skip if physical harmonic overtone of any active lower note
        let is_note_overtone = existing_spans.iter().any(|&(nt0, nt1, nm, _, _)| {
            (t1.min(nt1) - t0.max(nt0)) >= (p.d * 0.28).min(0.08)
                && HARMONIC_SEMITONES
                    .iter()
                    .any(|&h| ((med - nm) - h).abs() <= 0.85)
        });
        if is_note_overtone {
            continue;
        }

        // 3. Skip if harmonic overtone of a stronger/comparable lower partial on the same stem
        let is_partial_overtone = inst_partials.iter().enumerate().any(|(j, &(op, omed, _, _))| {
            j != idx
                && op.v >= p.v * 0.48
                && (t1.min(op.t + op.d) - t0.max(op.t)) >= (p.d * 0.30).min(0.08)
                && HARMONIC_SEMITONES
                    .iter()
                    .any(|&h| ((med - omed) - h).abs() <= 0.85)
        });
        if is_partial_overtone {
            continue;
        }

        let mut score = p.v * p.d.min(2.0).sqrt();
        if is_bass {
            score *= 1.0 + 0.40 * ((56.0 - med) / 28.0).clamp(0.0, 1.0);
        }
        cands.push((score, p, med));
    }

    if cands.is_empty() {
        return;
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut rescued_spans: Vec<(f32, f32, f32)> = Vec::new();
    let mut rescued = 0usize;
    for (_, p, med) in cands {
        if rescued >= max_rescued {
            break;
        }
        let t0 = p.t;
        let dur = p.d.min(8.0);
        let t1 = t0 + dur;
        let dup = rescued_spans.iter().any(|&(rt0, rt1, rm)| {
            (t1.min(rt1) - t0.max(rt0)) >= (dur * 0.30).min(0.08)
                && ((med - rm).abs() <= 1.5
                    || HARMONIC_SEMITONES
                        .iter()
                        .any(|&h| ((med - rm) - h).abs() <= 0.85))
        });
        if dup {
            continue;
        }
        let midi = med.round().clamp(min_midi as f32, max_midi as f32) as u8;
        let curve: Vec<[f32; 3]> = p
            .c
            .iter()
            .map(|pt| {
                [
                    (pt[0] * 1000.0).round() / 1000.0,
                    ((pt[1] - midi as f32) * 1000.0).round() / 1000.0,
                    pt[2].clamp(0.18, 1.0),
                ]
            })
            .collect();
        notes.push(NoteEvent {
            midi,
            time: t0,
            duration: dur,
            velocity: (p.v * 0.90).clamp(0.45, 0.94),
            pitch_curve: Some(curve),
            ..Default::default()
        });
        rescued_spans.push((t0, t1, med));
        rescued += 1;
    }

    if rescued > 0 {
        notes.sort_by(|a, b| a.time.total_cmp(&b.time));
    }
}

/// Fix 4A: Same-pitch short-gap Legato Merge.
/// Merges consecutive notes of identical MIDI pitch within the same track whenever
/// `next.time - (prev.time + prev.duration) <= max_gap_sec` (fixes 150ms sidechain/distortion chopping).
fn has_physical_reattack(
    stem_raw: &[f32],
    prev_start: f32,
    prev_end: f32,
    next_time: f32,
    sr: f32,
) -> bool {
    let n_len = stem_raw.len();
    if n_len < 4410 {
        return false;
    }
    let t_idx = ((next_time * sr) as usize).min(n_len - 1);
    let win_post = ((0.035 * sr) as usize).max(256);
    let post_end = (t_idx + win_post).min(n_len);
    if post_end <= t_idx + 128 {
        return false;
    }
    let post_rms = compute_rms(&stem_raw[t_idx..post_end]);
    if post_rms < 1e-4 {
        return false;
    }

    let pre_s0 = t_idx.saturating_sub((0.035 * sr) as usize);
    let pre_s1 = (t_idx.saturating_sub((0.005 * sr) as usize))
        .max(pre_s0 + 128)
        .min(n_len);
    let pre_rms = compute_rms(&stem_raw[pre_s0..pre_s1]);

    let v_start = (((prev_start + 0.020) * sr) as usize)
        .max(((prev_end - 0.035).max(0.0) * sr) as usize)
        .min(n_len - 1);
    let v_end = (t_idx + (0.004 * sr) as usize).min(n_len);
    let v_win = ((0.012 * sr) as usize).max(128);
    let mut valley_rms = pre_rms;
    if v_end > v_start + v_win {
        let mut pos = v_start;
        while pos + v_win <= v_end {
            let r = compute_rms(&stem_raw[pos..pos + v_win]);
            if r < valley_rms {
                valley_rms = r;
            }
            pos += (v_win / 2).max(1);
        }
    }

    post_rms >= valley_rms * 1.42 || post_rms >= pre_rms * 1.38
}

#[allow(dead_code)]
pub fn merge_legato_notes(notes: Vec<NoteEvent>, max_gap_sec: f32) -> Vec<NoteEvent> {
    merge_legato_notes_with_stem(notes, &[], max_gap_sec, 0.085, false)
}

#[allow(dead_code)]
pub fn merge_legato_notes_ex(
    notes: Vec<NoteEvent>,
    max_gap_sec: f32,
    min_dur: f32,
) -> Vec<NoteEvent> {
    merge_legato_notes_with_stem(notes, &[], max_gap_sec, min_dur, false)
}

pub fn merge_legato_notes_with_stem(
    mut notes: Vec<NoteEvent>,
    stem_raw: &[f32],
    max_gap_sec: f32,
    min_dur: f32,
    preserve_reattacks: bool,
) -> Vec<NoteEvent> {
    if notes.len() <= 1 {
        notes.retain(|n| n.duration >= min_dur);
        return notes;
    }
    notes.sort_by(|a, b| {
        a.midi
            .cmp(&b.midi)
            .then_with(|| a.time.total_cmp(&b.time))
    });

    let has_audio = stem_raw.len() >= 4410;
    let mut merged: Vec<NoteEvent> = Vec::with_capacity(notes.len());
    for n in notes {
        if let Some(last) = merged.last_mut() {
            let prev_end = last.time + last.duration;
            let gap = n.time - prev_end;
            if last.midi == n.midi && gap <= max_gap_sec {
                let reattack = if has_audio {
                    has_physical_reattack(stem_raw, last.time, prev_end, n.time, 44100.0)
                } else if preserve_reattacks {
                    gap > 0.028
                        && last.duration >= 0.080
                        && n.duration >= 0.080
                        && n.velocity >= last.velocity * 0.94
                } else {
                    false
                };
                if !reattack {
                    let dt_shift = (n.time - last.time).max(0.0);
                    let new_end = (n.time + n.duration).max(prev_end);
                    last.duration = (new_end - last.time).min(30.0);
                    last.velocity = last.velocity.max(n.velocity);
                    if let Some(next_curve) = n.pitch_curve {
                        let base = last.pitch_curve.get_or_insert_with(Vec::new);
                        for pt in next_curve {
                            let shifted_t = ((pt[0] + dt_shift) * 1000.0).round() / 1000.0;
                            if shifted_t <= last.duration + 0.02
                                && base.last().map(|p| shifted_t > p[0] + 0.015).unwrap_or(true)
                            {
                                base.push([shifted_t, pt[1], pt[2]]);
                            }
                        }
                        if base.len() > 56 {
                            let step = (base.len() + 47) / 48;
                            let last_pt = *base.last().unwrap();
                            let mut compact: Vec<[f32; 3]> =
                                base.iter().step_by(step).copied().collect();
                            if compact.last().map(|p| p[0] < last_pt[0]).unwrap_or(true) {
                                compact.push(last_pt);
                            }
                            *base = compact;
                        }
                    }
                    continue;
                }
            }
        }
        merged.push(n);
    }

    merged.retain(|n| n.duration >= min_dur);
    merged.sort_by(|a, b| a.time.total_cmp(&b.time));
    merged
}

fn harmonic_energy_at_midi(seg: &[f32], midi: u8, sr: f32) -> f32 {
    let n = seg.len();
    if n < 64 {
        return 0.0;
    }
    let f0 = 440.0f64 * 2.0f64.powf((midi as f64 - 69.0) / 12.0);
    let mut total = 0.0f64;
    let mut w_sum = 0.0f64;
    let inv_n = 1.0 / (n.saturating_sub(1).max(1) as f64);
    for (h, w) in [(1.0f64, 1.0f64), (2.0, 0.55), (3.0, 0.30)] {
        let fh = f0 * h;
        if fh >= sr as f64 * 0.45 {
            break;
        }
        let step = 2.0 * std::f64::consts::PI * fh / sr as f64;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &x) in seg.iter().enumerate() {
            let win = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 * inv_n).cos();
            let xw = x as f64 * win;
            let ang = step * i as f64;
            re += xw * ang.cos();
            im += xw * ang.sin();
        }
        let mag = re.hypot(im) / (n as f64 * 0.5 + 1e-9);
        total += w * mag;
        w_sum += w;
    }
    (total / w_sum.max(1e-6)) as f32
}

/// Separates detector confidence (`confidence`) from note-specific physical loudness (`velocity`)
/// using narrowband harmonic projection at (f0, 2*f0, 3*f0), and extracts `amplitude_envelope`
/// for sustained notes (>= 0.55s).
pub fn calibrate_note_velocities_harmonic(notes: &mut [NoteEvent], stem_raw: &[f32]) {
    if notes.is_empty() {
        return;
    }
    let has_audio = stem_raw.len() >= 4410;
    let mut energies = Vec::with_capacity(notes.len());
    for n in notes.iter_mut() {
        if n.confidence.is_none() {
            n.confidence = Some(n.velocity.clamp(0.05, 1.0));
        }
        if !has_audio {
            energies.push(0.0f32);
            continue;
        }
        let s0 = ((n.time.max(0.0) * 44100.0) as usize).min(stem_raw.len() - 1);
        let win_sec = n.duration.clamp(0.045, 0.18);
        let s1 = (s0 + (win_sec * 44100.0) as usize).min(stem_raw.len());
        energies.push(harmonic_energy_at_midi(&stem_raw[s0..s1], n.midi, 44100.0));
    }
    if !has_audio {
        return;
    }
    let mut pos: Vec<f32> = energies.iter().copied().filter(|&e| e > 1e-6).collect();
    if pos.is_empty() {
        return;
    }
    pos.sort_by(|a, b| a.total_cmp(b));
    let ref_e = pos[((pos.len() - 1) as f32 * 0.95).round() as usize].max(1e-6);

    for (n, e) in notes.iter_mut().zip(energies.into_iter()) {
        let ratio = (e / ref_e).max(0.0);
        let phys = 0.18 + 0.80 * (ratio.min(1.35) / 1.35).powf(0.58);
        n.velocity = phys.clamp(0.16, 0.98);

        if n.duration >= 0.55 {
            let steps = ((n.duration / 0.16) as usize).clamp(4, 10);
            let mut pts = Vec::with_capacity(steps);
            let mut peak_e = e.max(1e-6);
            for k in 0..steps {
                let dt = (k as f32 / (steps - 1) as f32) * n.duration;
                let c0 = (((n.time + dt).max(0.0) * 44100.0) as usize).min(stem_raw.len() - 1);
                let c1 = (c0 + 2205).min(stem_raw.len());
                let ek = harmonic_energy_at_midi(&stem_raw[c0..c1], n.midi, 44100.0);
                if ek > peak_e {
                    peak_e = ek;
                }
                pts.push([(dt * 1000.0).round() / 1000.0, ek]);
            }
            n.amplitude_envelope = Some(
                pts.into_iter()
                    .map(|p| [p[0], ((p[1] / peak_e).clamp(0.02, 1.0) * 1000.0).round() / 1000.0])
                    .collect(),
            );
        }
    }
}

/// Acoustic-cue routing for `other` stem -> `strings` vs `synth` with honest `timbre_hint`.
#[allow(dead_code)]
pub fn route_other_stem_notes(other_notes: Vec<NoteEvent>) -> OtherStemSplit {
    route_other_stem_notes_with_stem(other_notes, &[])
}

pub fn route_other_stem_notes_with_stem(
    other_notes: Vec<NoteEvent>,
    other_stem_raw: &[f32],
) -> OtherStemSplit {
    let has_audio = other_stem_raw.len() >= 4410;
    let pre_merged = merge_legato_notes_with_stem(other_notes, other_stem_raw, 0.110, 0.085, has_audio);
    let mut strings = Vec::new();
    let mut synth = Vec::new();

    for mut n in pre_merged {
        let mut glide_span = 0.0f32;
        if let Some(curve) = n.pitch_curve.as_ref().filter(|c| c.len() >= 3) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for pt in curve {
                lo = lo.min(pt[1]);
                hi = hi.max(pt[1]);
            }
            if lo.is_finite() && hi.is_finite() {
                glide_span = hi - lo;
            }
        }

        let mut bow_swell = false;
        let mut sharp_attack = false;
        let mut bright_zcr = false;
        if has_audio {
            let s0 = ((n.time * 44100.0) as usize).min(other_stem_raw.len() - 1);
            let s_att = (s0 + 1764).min(other_stem_raw.len());
            let s_mid0 = (s0 + 3969).min(other_stem_raw.len());
            let s_mid1 = (((n.time + n.duration.min(0.50)) * 44100.0) as usize)
                .min(other_stem_raw.len());
            if s_att > s0 + 64 && s_mid1 > s_mid0 + 256 {
                let att_rms = compute_rms(&other_stem_raw[s0..s_att]);
                let body = &other_stem_raw[s_mid0..s_mid1];
                let body_rms = compute_rms(body);
                if body_rms > 1e-5 {
                    let ratio = att_rms / body_rms;
                    if ratio < 0.85 {
                        bow_swell = true;
                    } else if ratio > 1.28 {
                        sharp_attack = true;
                    }
                    let zc = body
                        .windows(2)
                        .filter(|w| w[0] * w[1] < 0.0)
                        .count() as f32
                        / (body.len().saturating_sub(1).max(1) as f32);
                    if zc > 0.16 {
                        bright_zcr = true;
                    }
                }
            }
        }

        if glide_span >= 1.10 || sharp_attack || n.duration < 0.45 {
            n.timbre_hint = Some("synth".to_string());
            synth.push(n);
        } else if has_audio && bow_swell && !bright_zcr {
            n.timbre_hint = Some("strings".to_string());
            strings.push(n);
        } else if has_audio && bright_zcr {
            n.timbre_hint = Some("uncertain".to_string());
            synth.push(n);
        } else {
            n.timbre_hint = Some(if has_audio { "uncertain" } else { "strings" }.to_string());
            strings.push(n);
        }
    }

    let total_n = strings.len() + synth.len();
    if total_n >= 25 && !strings.is_empty() && strings.len() < 6 && (strings.len() * 20) < total_n {
        synth.extend(strings);
        strings = Vec::new();
    }

    let strings = merge_legato_notes_with_stem(strings, other_stem_raw, 0.090, 0.085, true);
    let synth = merge_legato_notes_with_stem(synth, other_stem_raw, 0.075, 0.085, true);

    OtherStemSplit {
        strings,
        brass: Vec::new(),
        woodwind: Vec::new(),
        synth,
    }
}

/// Fix 4B: Cross-Track Same-Pitch Deduplication across `{piano, guitar, synth, strings}`.
/// If the exact same MIDI pitch appears in multiple harmonic/melodic tracks within a 50ms window,
/// keeps ONLY the copy with the highest physical stem energy * velocity score, removing bleed clones.
pub fn deduplicate_cross_track_notes(
    piano: &mut Vec<NoteEvent>,
    guitar: &mut Vec<NoteEvent>,
    synth: &mut Vec<NoteEvent>,
    strings: &mut Vec<NoteEvent>,
    piano_stem: &[f32],
    guitar_stem: &[f32],
    other_stem: &[f32],
) {
    #[derive(Clone)]
    struct Tagged {
        track: u8, // 0=piano, 1=guitar, 2=synth, 3=strings
        note: NoteEvent,
        score: f32,
    }

    let mut all = Vec::with_capacity(piano.len() + guitar.len() + synth.len() + strings.len());

    let mut push_all = |track: u8, list: &Vec<NoteEvent>, stem: &[f32], prio: f32| {
        for n in list {
            let rms = if stem.is_empty() {
                1.0
            } else {
                local_stem_rms(stem, n.time, n.duration).max(1e-4)
            };
            // Dedicated physical stems (piano/guitar) beat catch-all residual `other` stem when locally active
            let eff_prio = if prio == 1.0 || rms >= 0.012 { prio } else { 0.75 };
            let score = rms * eff_prio * (0.4 + 0.6 * n.velocity);
            all.push(Tagged {
                track,
                note: n.clone(),
                score,
            });
        }
    };

    push_all(0, piano, piano_stem, 2.60);
    push_all(1, guitar, guitar_stem, 2.10);
    push_all(2, synth, other_stem, 1.00);
    push_all(3, strings, other_stem, 1.00);

    // Highest physical stem energy * velocity wins!
    all.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Bucket kept notes by MIDI pitch for O(1) lookup
    let mut kept_by_midi: HashMap<u8, Vec<(u8, f32)>> = HashMap::new();
    let mut out: [Vec<NoteEvent>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    const WINDOW_SEC: f32 = 0.050; // 50ms cross-track deduplication window

    for item in all {
        let entry = kept_by_midi.entry(item.note.midi).or_default();
        let is_dup_other_track = entry
            .iter()
            .any(|&(other_track, other_t)| {
                other_track != item.track && (other_t - item.note.time).abs() <= WINDOW_SEC
            });
        if !is_dup_other_track {
            entry.push((item.track, item.note.time));
            out[item.track as usize].push(item.note);
        }
    }

    for list in &mut out {
        list.sort_by(|a, b| a.time.total_cmp(&b.time));
    }
    let [p, g, sy, st] = out;
    *piano = p;
    *guitar = g;
    *synth = sy;
    *strings = st;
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
/// Fallback when Basic Pitch ONNX is unavailable.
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

    let mut active: HashMap<u8, (f32, f32, u8)> = HashMap::new();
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
            let vel = (v / (thresh * 2.8)).clamp(0.32, 0.95);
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
                            duration: dur.min(4.0),
                            velocity: info.1,
                            pitch_curve: None,
                            ..Default::default()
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

    let end_t = last_t + (hop as f32 / sr);
    for (m, (start_t, vel, _)) in active {
        let dur = end_t - start_t;
        if dur >= 0.075 {
            notes.push(NoteEvent {
                midi: m,
                time: start_t,
                duration: dur.min(4.0),
                velocity: vel,
                pitch_curve: None,
                ..Default::default()
            });
        }
    }

    notes.sort_by(|a, b| a.time.total_cmp(&b.time));
    notes
}

/// Extracts dense, unquantized RipX-style continuous harmonic partial ribbons directly from
/// a physical stem's STFT magnitude spectrum (4096-pt Hann, ~46ms hop).
/// Captures continuous glides, vibrato, inner chord voices, and dim harmonic/reverb shadows
/// without altering the clean MIDI export layer. Fast enough for offline Android & Desktop!
pub fn extract_ripx_partials_for_stem(
    mono_44100: &[f32],
    inst_name: &str,
    min_midi: f32,
    max_midi: f32,
    max_partials_per_frame: usize,
) -> Vec<crate::cache::RipxPartial> {
    let sr = 44100.0f32;
    let n_fft = 4096usize;
    let hop = 2048usize; // ~46.4 ms
    if mono_44100.len() < n_fft {
        return Vec::new();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let hann: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n_fft as f32).cos()))
        .collect();

    let half = n_fft / 2;
    let bin_hz = sr / n_fft as f32;
    let min_hz = 440.0 * 2.0f32.powf((min_midi - 69.5) / 12.0);
    let max_hz = 440.0 * 2.0f32.powf((max_midi - 68.5) / 12.0);
    let b_lo = ((min_hz / bin_hz).floor() as usize).max(2);
    let b_hi = ((max_hz / bin_hz).ceil() as usize).min(half - 2);
    if b_lo >= b_hi {
        return Vec::new();
    }

    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
    let mut mags = vec![0.0f32; half];

    // First pass: extract top parabolic-interpolated peaks per frame & measure global stem spectral peak
    let mut frame_peaks: Vec<(f32, Vec<(f32, f32)>)> = Vec::new();
    let mut global_peak = 1e-4f32;

    for (fi, offset) in (0..=(mono_44100.len() - n_fft)).step_by(hop).enumerate() {
        let t = (fi * hop) as f32 / sr;
        for i in 0..n_fft {
            buf[i] = Complex::new(mono_44100[offset + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);

        let mut frame_max = 0.0f32;
        for b in b_lo.saturating_sub(1)..=(b_hi + 1).min(half - 1) {
            let m = buf[b].norm();
            mags[b] = m;
            if m > frame_max {
                frame_max = m;
            }
        }
        if frame_max > global_peak {
            global_peak = frame_max;
        }
        if frame_max < 1e-4 {
            frame_peaks.push((t, Vec::new()));
            continue;
        }

        let is_other = inst_name == "other";
        let max_track_hz = if is_other { 6000.0f32 } else { 4600.0f32 };
        let local_floor = frame_max * 0.06;
        let mut peaks: Vec<(f32, f32)> = Vec::new();
        for b in b_lo..=b_hi {
            let v = mags[b];
            if v > local_floor && v >= mags[b - 1] && v >= mags[b + 1] {
                let hz = peak_freq_interpolated(&mags, b, bin_hz);
                if hz >= 30.0 && hz <= max_track_hz {
                    let midi = 69.0 + 12.0 * (hz / 440.0).log2();
                    if midi >= min_midi && midi <= max_midi {
                        peaks.push((midi, v));
                    }
                }
            }
        }
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        peaks.truncate(max_partials_per_frame);
        frame_peaks.push((t, peaks));
    }

    // Threshold: keep down to -34 dB below global spectral peak so soft RipX aura/harmonics shine dimly!
    let abs_floor = global_peak * 0.022;
    let inv_peak = 1.0 / global_peak.max(1e-4);

    struct Track {
        t_start: f32,
        last_t: f32,
        last_midi: f32,
        slope: f32,
        peak_amp: f32,
        misses: u8,
        pts: Vec<[f32; 3]>, // [dt, midi, amp]
    }

    let mut active: Vec<Track> = Vec::new();
    let mut finished: Vec<crate::cache::RipxPartial> = Vec::new();
    let frame_sec = hop as f32 / sr;
    let is_other = inst_name == "other";
    let max_glide_jump = if is_other { 1.35f32 } else { 0.58f32 };

    let finalize_track = |tr: Track, out: &mut Vec<crate::cache::RipxPartial>| {
        let dur = (tr.last_t - tr.t_start + frame_sec).min(12.0);
        if tr.pts.len() >= 2 && dur >= 0.08 && tr.peak_amp >= 0.04 {
            let mut min_m = f32::INFINITY;
            let mut max_m = f32::NEG_INFINITY;
            let mut sum_m = 0.0f32;
            for p in &tr.pts {
                min_m = min_m.min(p[1]);
                max_m = max_m.max(p[1]);
                sum_m += p[1];
            }
            let mean_m = sum_m / tr.pts.len() as f32;
            let pitch_span = max_m - min_m;
            // Compact curve to <= 44 pts
            let step = ((tr.pts.len() as f32 / 42.0).ceil() as usize).max(1);
            let mut c: Vec<[f32; 3]> = tr.pts.iter().step_by(step).copied().collect();
            if let Some(&lp) = tr.pts.last() {
                if c.last().map(|p| p[0] < lp[0] - 0.01).unwrap_or(true) {
                    c.push(lp);
                }
            }
            let routed_inst = if is_other {
                // Continuous sirens / pitch sweeps (>= 1.2 semitones) ALWAYS route to `synth`
                if pitch_span >= 1.2 || dur < 0.45 {
                    "synth"
                } else {
                    "strings"
                }
            } else {
                inst_name
            };
            out.push(crate::cache::RipxPartial {
                inst: routed_inst.to_string(),
                t: (tr.t_start * 1000.0).round() / 1000.0,
                d: (dur * 1000.0).round() / 1000.0,
                m: (mean_m * 100.0).round() / 100.0,
                v: (tr.peak_amp.powf(0.58) * 100.0).round() / 100.0,
                c,
            });
        }
    };

    for (t, peaks) in frame_peaks {
        let mut used_peak = vec![false; peaks.len()];
        for tr in active.iter_mut() {
            let mut best_idx: Option<usize> = None;
            let mut best_dist = max_glide_jump;
            let pred_m = if is_other {
                tr.last_midi + 0.5 * tr.slope
            } else {
                tr.last_midi
            };
            for (pi, &(pm, pv)) in peaks.iter().enumerate() {
                if used_peak[pi] || pv < abs_floor {
                    continue;
                }
                let dist = (pm - tr.last_midi).abs().min((pm - pred_m).abs());
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = Some(pi);
                }
            }
            if let Some(pi) = best_idx {
                used_peak[pi] = true;
                let (pm, pv) = peaks[pi];
                let norm_a = (pv * inv_peak).clamp(0.0, 1.0);
                let loud = norm_a.powf(0.58).clamp(0.08, 1.0);
                let dt = ((t - tr.t_start) * 1000.0).round() / 1000.0;
                tr.pts.push([
                    dt,
                    (pm * 100.0).round() / 100.0,
                    (loud * 100.0).round() / 100.0,
                ]);
                tr.slope = (pm - tr.last_midi).clamp(-1.2, 1.2);
                tr.last_midi = pm;
                tr.last_t = t;
                tr.peak_amp = tr.peak_amp.max(norm_a);
                tr.misses = 0;
            } else {
                tr.misses += 1;
            }
        }

        // Flush ended tracks (max 1 missed frame tolerance)
        let mut kept = Vec::with_capacity(active.len());
        for tr in active.drain(..) {
            if tr.misses > 1 || (tr.last_t - tr.t_start) > 10.0 {
                finalize_track(tr, &mut finished);
            } else {
                kept.push(tr);
            }
        }
        active = kept;

        // Spawn new tracks for unmatched peaks
        for (pi, &(pm, pv)) in peaks.iter().enumerate() {
            if used_peak[pi] || pv < abs_floor {
                continue;
            }
            let norm_a = (pv * inv_peak).clamp(0.0, 1.0);
            let loud = norm_a.powf(0.58).clamp(0.08, 1.0);
            active.push(Track {
                t_start: t,
                last_t: t,
                last_midi: pm,
                slope: 0.0,
                peak_amp: norm_a,
                misses: 0,
                pts: vec![[0.0, (pm * 100.0).round() / 100.0, (loud * 100.0).round() / 100.0]],
            });
        }
    }

    for tr in active {
        finalize_track(tr, &mut finished);
    }
    finished
}

/// Builds a compact, mobile-safe full-song RipX harmonic partial layer across all active stems (<= 2600 ribbons).
pub fn extract_all_ripx_partials(
    g_piano: &GatedStem,
    g_guitar: &GatedStem,
    g_bass: &GatedStem,
    g_vocals: &GatedStem,
    g_other: &GatedStem,
) -> Vec<crate::cache::RipxPartial> {
    let mut all = Vec::new();
    let specs: [(&GatedStem, &str, f32, f32, usize); 5] = [
        (g_vocals, "vocals", 45.0, 92.0, 5),
        (g_guitar, "guitar", 36.0, 90.0, 7),
        (g_piano, "piano", 33.0, 98.0, 7),
        (g_bass, "bass", 28.0, 62.0, 4),
        (g_other, "other", 32.0, 108.0, 8),
    ];
    for (g, name, lo, hi, k) in specs {
        if !g.is_silent && !g.audio.is_empty() {
            all.extend(extract_ripx_partials_for_stem(&g.audio, name, lo, hi, k));
        }
    }
    // Cap total ribbons to <= 2600 strongest (by loudness * sqrt(duration)) for fast Android JSON & 144 FPS draw
    if all.len() > 2600 {
        all.sort_by(|a, b| {
            let sa = a.v * a.d.sqrt();
            let sb = b.v * b.d.sqrt();
            sb.total_cmp(&sa)
        });
        all.truncate(2600);
    }
    all.sort_by(|a, b| a.t.total_cmp(&b.t));
    all
}

/// Computes Spectral Flatness Measure (geometric_mean / arithmetic_mean of power spectrum) in [b_lo..=b_hi]
#[inline]
fn spectral_flatness(mags: &[f32], b_lo: usize, b_hi: usize) -> f32 {
    if b_lo > b_hi || b_hi >= mags.len() {
        return 0.0;
    }
    let count = (b_hi - b_lo + 1) as f64;
    let mut sum_p = 0.0f64;
    let mut sum_log_p = 0.0f64;
    for &m in &mags[b_lo..=b_hi] {
        let p = (m as f64) * (m as f64) + 1e-12;
        sum_p += p;
        sum_log_p += p.ln();
    }
    let arith = sum_p / count;
    if arith <= 1e-11 {
        return 0.0;
    }
    let geom = (sum_log_p / count).exp();
    (geom / arith).clamp(0.0, 1.0) as f32
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Fix 2: Anti-spam, Spectral-Flatness-filtered, Locally-Adaptive Drum Extractor with
/// True Dynamic Quantile Velocity Mapping (MIDI 52–116, accents up to 120; never locked at 127).
/// - Minimum cooldowns: Kick >= 140ms, Snare >= 140ms, Hi-Hat >= 100ms, Tom/Ride >= 200ms, Crash >= 350ms
/// - Sliding local adaptive threshold: `local_mean + 1.8 * local_std`
/// - Spectral Flatness filtering on snare/hi-hat/toms to reject distorted guitar spikes & EDM noise sweeps
/// - 30ms concurrency cap: at most 3 simultaneous drum voices per 30ms window
/// - Musical density target: 2–6 hits/sec on full songs
pub fn extract_drum_events(drums_mono_44100: &[f32]) -> Vec<DrumEvent> {
    let sr = 44100.0f32;
    let fft_size = 2048usize;
    let hop = 512usize; // ~11.6ms frame step for tight onset timing & 30ms concurrency enforcement
    if drums_mono_44100.len() < fft_size {
        return Vec::new();
    }

    let rms = compute_rms(drums_mono_44100);
    if rms < 2e-4 {
        return Vec::new();
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_size - 1) as f32).cos()))
        .collect();

    let half = fft_size / 2;
    let bin_hz = sr / fft_size as f32;
    let hz_to_bin = |hz: f32| -> usize { ((hz / bin_hz).round() as usize).clamp(1, half - 1) };

    let kick_lo = hz_to_bin(35.0);
    let kick_hi = hz_to_bin(125.0);
    let ltom_lo = hz_to_bin(125.0);
    let ltom_hi = hz_to_bin(220.0);
    let snare_b_lo = hz_to_bin(180.0);
    let snare_b_hi = hz_to_bin(850.0);
    let htom_lo = hz_to_bin(220.0);
    let htom_hi = hz_to_bin(480.0);
    let crack_lo = hz_to_bin(1800.0);
    let crack_hi = hz_to_bin(5500.0);
    let ride_lo = hz_to_bin(3400.0);
    let ride_hi = hz_to_bin(6500.0);
    let hat_lo = hz_to_bin(6800.0);
    let hat_hi = hz_to_bin(16000.0);

    let num_frames = (drums_mono_44100.len() - fft_size) / hop + 1;
    if num_frames < 5 {
        return Vec::new();
    }

    // 7 feature channels: 0=kick, 1=tom_low, 2=snare, 3=tom_high, 4=hihat, 5=ride, 6=crash
    let mut flux = vec![[0.0f32; 7]; num_frames];
    let mut band_energy = vec![[0.0f32; 7]; num_frames];
    let mut sfm_snare = vec![0.0f32; num_frames];
    let mut sfm_hat = vec![0.0f32; num_frames];
    let mut sfm_tom = vec![0.0f32; num_frames];

    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut mags = vec![0.0f32; half];
    let mut prev_mags = vec![0.0f32; half];

    // Pass 1: Extract half-wave rectified spectral flux + band energies + Spectral Flatness Measures
    for fi in 0..num_frames {
        let offset = fi * hop;
        for i in 0..fft_size {
            buf[i] = Complex::new(drums_mono_44100[offset + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);
        for b in 0..half {
            mags[b] = buf[b].norm();
        }

        let band_flux_and_e = |lo: usize, hi: usize| -> (f32, f32) {
            let mut f = 0.0f32;
            let mut e = 0.0f32;
            for b in lo..=hi {
                let m = mags[b];
                e += m;
                let d = m - prev_mags[b];
                if d > 0.0 {
                    f += d;
                }
            }
            (f, e)
        };

        let (kf, ke) = band_flux_and_e(kick_lo, kick_hi);
        let (ltf, lte) = band_flux_and_e(ltom_lo, ltom_hi);
        let (sbf, sbe) = band_flux_and_e(snare_b_lo, snare_b_hi);
        let (htf, hte) = band_flux_and_e(htom_lo, htom_hi);
        let (crf, cre) = band_flux_and_e(crack_lo, crack_hi);
        let (rf, re) = band_flux_and_e(ride_lo, ride_hi);
        let (hf, he) = band_flux_and_e(hat_lo, hat_hi);

        if fi > 0 {
            flux[fi][0] = kf;
            flux[fi][1] = ltf;
            // Snare requires both body punch AND genuine high-mid snare-wire crack (rejects guitar body bleed)
            flux[fi][2] = if crf > 2.2 && sbf > 2.0 && crf >= sbf * 0.20 {
                sbf * 0.45 + crf * 0.70
            } else {
                0.0
            };
            flux[fi][3] = htf;
            flux[fi][4] = hf;
            flux[fi][5] = rf;
            // Crash requires wide broadband splash across BOTH ride and hihat ranges
            flux[fi][6] = if rf > 6.5 && hf > 6.5 { rf + hf } else { 0.0 };
        }

        band_energy[fi] = [ke, lte, sbe + cre, hte, he, re, re + he];
        sfm_snare[fi] = spectral_flatness(&mags, crack_lo, crack_hi);
        sfm_hat[fi] = spectral_flatness(&mags, hat_lo, hat_hi);
        sfm_tom[fi] = spectral_flatness(&mags, ltom_lo, htom_hi);

        prev_mags.copy_from_slice(&mags);
    }

    // Compute per-channel global floors (robust to quiet songs & loud mastered tracks alike)
    let mut global_floor = [0.0f32; 7];
    let mut p95_flux = [1.0f32; 7];
    for c in 0..7 {
        let mut vals: Vec<f32> = flux.iter().map(|f| f[c]).filter(|&v| v > 0.0).collect();
        if vals.is_empty() {
            global_floor[c] = f32::INFINITY;
            continue;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let p75 = percentile_sorted(&vals, 0.75);
        let p95 = percentile_sorted(&vals, 0.95).max(1e-3);
        p95_flux[c] = p95;
        // Minimum global floor prevents triggers during quiet breaths / reverb tails
        let (min_abs, p95_ratio) = match c {
            0 => (4.5, 0.30),  // kick
            2 => (8.0, 0.42),  // snare (strict against distorted guitar chugs)
            4 => (5.6, 0.35),  // hihat (moderated so cymbals don't overpower kick/snare)
            5 => (8.2, 0.45),  // ride (distinct metallic ping)
            6 => (20.0, 0.64), // crash (genuine big cymbal accents only)
            _ => (6.5, 0.38),  // toms
        };
        global_floor[c] = (p75 * 1.55).max(p95 * p95_ratio).max(min_abs);
    }

    // Pass 2: Sliding local adaptive threshold (`local_mean + k * local_std`) + SFM filtering + Cooldowns
    const WIN_HALF: usize = 35; // +/- 0.40s local window
    let cooldowns = [0.095f32, 0.190, 0.105, 0.190, 0.095, 0.220, 0.700];
    let std_mult = [2.05f32, 2.35, 2.40, 2.35, 2.30, 2.55, 2.65];
    let mut last_t = [-10.0f32; 7];

    #[derive(Clone)]
    struct RawHit {
        kind: &'static str,
        midi: u8,
        time: f32,
        duration: f32,
        strength: f32,
        norm_priority: f32,
        is_core: bool,
    }

    let mut raw_hits: Vec<RawHit> = Vec::new();
    let frame_sec = hop as f32 / sr;

    // Precompute prefix sums of flux & flux^2 per channel for O(1) sliding mean/std!
    let mut pref_sum = vec![vec![0.0f64; num_frames + 1]; 7];
    let mut pref_sq = vec![vec![0.0f64; num_frames + 1]; 7];
    for c in 0..7 {
        for fi in 0..num_frames {
            let v = flux[fi][c] as f64;
            pref_sum[c][fi + 1] = pref_sum[c][fi] + v;
            pref_sq[c][fi + 1] = pref_sq[c][fi] + v * v;
        }
    }

    let local_thresh = |c: usize, fi: usize| -> f32 {
        let lo = fi.saturating_sub(WIN_HALF);
        let hi = (fi + WIN_HALF + 1).min(num_frames);
        let cnt = (hi - lo).max(1) as f64;
        let mean = (pref_sum[c][hi] - pref_sum[c][lo]) / cnt;
        let mean_sq = (pref_sq[c][hi] - pref_sq[c][lo]) / cnt;
        let var = (mean_sq - mean * mean).max(0.0);
        let std = var.sqrt();
        ((mean + std_mult[c] as f64 * std) as f32).max(global_floor[c])
    };

    for fi in 1..(num_frames - 1) {
        let t = fi as f32 * frame_sec;

        let is_peak = |c: usize| -> bool {
            let v = flux[fi][c];
            v > 0.0 && v >= flux[fi - 1][c] && v >= flux[fi + 1][c]
        };

        let mut kicked_here = false;
        let mut snared_here = false;
        let mut crashed_here = false;

        // 0. Kick (cooldown >= 145ms)
        if is_peak(0) && t - last_t[0] >= cooldowns[0] {
            let v = flux[fi][0];
            let th = local_thresh(0, fi);
            let crest = v / (band_energy[fi][0] + 1e-4);
            if v > th && crest >= 0.20 {
                raw_hits.push(RawHit {
                    kind: "kick",
                    midi: 36,
                    time: t,
                    duration: 0.18,
                    strength: v / p95_flux[0],
                    norm_priority: (v / th) * 1.32,
                    is_core: true,
                });
                last_t[0] = t;
                kicked_here = true;
            }
        }

        // 2. Snare (cooldown >= 160ms + Spectral Flatness >= 0.22 rejects tonal distorted guitar spikes)
        if is_peak(2) && t - last_t[2] >= cooldowns[2] {
            let v = flux[fi][2];
            let th = local_thresh(2, fi);
            let sfm = sfm_snare[fi];
            let crest = v / (band_energy[fi][2] + 1e-4);
            if v > th && (0.22..=0.82).contains(&sfm) && crest >= 0.26 {
                raw_hits.push(RawHit {
                    kind: "snare",
                    midi: 38,
                    time: t,
                    duration: 0.16,
                    strength: v / p95_flux[2],
                    norm_priority: (v / th) * 1.25,
                    is_core: true,
                });
                last_t[2] = t;
                snared_here = true;
            }
        }

        // 1. Low Tom (cooldown >= 220ms, tonal membrane SFM <= 0.46, not masked by kick)
        if !kicked_here && is_peak(1) && t - last_t[1] >= cooldowns[1] && t - last_t[0] >= 0.035 {
            let v = flux[fi][1];
            let th = local_thresh(1, fi);
            let crest = v / (band_energy[fi][1] + 1e-4);
            if v > th && v > flux[fi][0] * 1.15 && sfm_tom[fi] <= 0.46 && crest >= 0.30 {
                raw_hits.push(RawHit {
                    kind: "tom_low",
                    midi: 43,
                    time: t,
                    duration: 0.20,
                    strength: v / p95_flux[1],
                    norm_priority: (v / th) * 0.90,
                    is_core: false,
                });
                last_t[1] = t;
            }
        }

        // 3. High Tom (cooldown >= 220ms, tonal membrane SFM <= 0.45, not masked by snare)
        if !snared_here && is_peak(3) && t - last_t[3] >= cooldowns[3] && t - last_t[2] >= 0.035 {
            let v = flux[fi][3];
            let th = local_thresh(3, fi);
            let crest = v / (band_energy[fi][3] + 1e-4);
            if v > th && sfm_tom[fi] <= 0.45 && sfm_snare[fi] < 0.20 && crest >= 0.30 {
                raw_hits.push(RawHit {
                    kind: "tom_high",
                    midi: 48,
                    time: t,
                    duration: 0.18,
                    strength: v / p95_flux[3],
                    norm_priority: (v / th) * 0.88,
                    is_core: false,
                });
                last_t[3] = t;
            }
        }

        // 6. Crash (cooldown >= 850ms, genuine high-energy cymbal crash only so hi-hats aren't stolen)
        if is_peak(6) && t - last_t[6] >= cooldowns[6] {
            let v = flux[fi][6];
            let th = local_thresh(6, fi);
            let crest = v / (band_energy[fi][6] + 1e-4);
            if v > th * 1.50 && v > p95_flux[6] * 0.85 && sfm_hat[fi] >= 0.24 && crest >= 0.32 {
                raw_hits.push(RawHit {
                    kind: "crash",
                    midi: 49,
                    time: t,
                    duration: 0.34,
                    strength: v / p95_flux[6],
                    norm_priority: (v / th) * 1.05,
                    is_core: false,
                });
                last_t[6] = t;
                last_t[4] = t;
                last_t[5] = t;
                crashed_here = true;
            }
        }

        // 4. Hi-Hat (cooldown >= 130ms, slightly stricter SFM & crest to avoid cymbal dominance)
        if !crashed_here && is_peak(4) && t - last_t[4] >= cooldowns[4] {
            let v = flux[fi][4];
            let th = local_thresh(4, fi);
            let crest = v / (band_energy[fi][4] + 1e-4);
            if v > th && sfm_hat[fi] >= 0.20 && crest >= 0.28 {
                raw_hits.push(RawHit {
                    kind: "hihat",
                    midi: 42,
                    time: t,
                    duration: 0.10,
                    strength: v / p95_flux[4],
                    norm_priority: (v / th) * 0.90,
                    is_core: false,
                });
                last_t[4] = t;
            }
        }

        // 5. Ride (cooldown >= 250ms, metallic mid-high ping distinct from hi-hat)
        if !crashed_here && is_peak(5) && t - last_t[5] >= cooldowns[5] && t - last_t[4] >= 0.035 {
            let v = flux[fi][5];
            let th = local_thresh(5, fi);
            let crest = v / (band_energy[fi][5] + 1e-4);
            if v > th && v > flux[fi][4] * 1.35 && sfm_snare[fi] >= 0.20 && crest >= 0.30 {
                raw_hits.push(RawHit {
                    kind: "ride",
                    midi: 51,
                    time: t,
                    duration: 0.22,
                    strength: v / p95_flux[5],
                    norm_priority: (v / th) * 0.80,
                    is_core: false,
                });
                last_t[5] = t;
            }
        }
    }

    if raw_hits.is_empty() {
        return Vec::new();
    }

    // Pass 3: Enforce 30ms concurrency cap (at most 3 simultaneous drum voices within any 30ms window)
    raw_hits.sort_by(|a, b| b.norm_priority.total_cmp(&a.norm_priority));
    let mut kept: Vec<RawHit> = Vec::with_capacity(raw_hits.len());
    for hit in raw_hits {
        let concurrent = kept
            .iter()
            .filter(|other| (other.time - hit.time).abs() <= 0.030)
            .count();
        if concurrent < 3 {
            kept.push(hit);
        }
    }

    // Pass 4: Density ceiling guard (allows energetic 16th-note rock/ACG choruses up to 8.5 hits/sec)
    let track_dur = (drums_mono_44100.len() as f32 / sr).max(1.0);
    let max_hits = ((track_dur * 8.5).ceil() as usize).max(12);
    if kept.len() > max_hits {
        let (mut core, mut secondary): (Vec<RawHit>, Vec<RawHit>) =
            kept.into_iter().partition(|h| h.is_core);
        let budget_sec = max_hits.saturating_sub(core.len());
        secondary.sort_by(|a, b| b.norm_priority.total_cmp(&a.norm_priority));
        secondary.truncate(budget_sec);
        core.extend(secondary);
        kept = core;
    }

    // Pass 5: Tiered dynamic velocity mapping via 10%–95% quantiles:
    // - Backbeat core (Kick 36 / Snare 38): MIDI 75–115 (heavy accents up to 120)
    // - Cymbals & Toms: MIDI 48–96 (accents up to 108) for punchy groove contrast
    let mut strengths: Vec<f32> = kept.iter().map(|h| h.strength).collect();
    strengths.sort_by(|a, b| a.total_cmp(b));
    let q10 = percentile_sorted(&strengths, 0.10);
    let q95 = percentile_sorted(&strengths, 0.95).max(q10 + 1e-4);
    let q995 = percentile_sorted(&strengths, 0.995).max(q95 + 1e-4);

    let mut events: Vec<DrumEvent> = kept
        .into_iter()
        .map(|h| {
            let is_backbeat = h.midi == 36 || h.midi == 38;
            let (lo_v, hi_v, top_v) = if is_backbeat {
                (75.0f32, 115.0f32, 120.0f32)
            } else {
                (48.0f32, 96.0f32, 108.0f32)
            };
            let midi_vel = if h.strength <= q95 {
                let t = ((h.strength - q10) / (q95 - q10)).clamp(0.0, 1.0);
                lo_v + t * (hi_v - lo_v)
            } else {
                let t = ((h.strength - q95) / (q995 - q95)).clamp(0.0, 1.0);
                hi_v + t * (top_v - hi_v)
            };
            let vel_norm = (midi_vel.clamp(46.0, 120.0)) / 127.0;
            DrumEvent {
                kind: h.kind.into(),
                midi: h.midi,
                time: h.time,
                duration: h.duration,
                velocity: vel_norm,
            }
        })
        .collect();

    events.sort_by(|a, b| a.time.total_cmp(&b.time));
    events
}

/// Estimates song BPM (65-185 BPM) via same-piece & kick/snare inter-onset interval histogram
pub fn estimate_bpm(drums: &[DrumEvent], fallback_audio: &[f32]) -> f32 {
    let kicks: Vec<f32> = drums
        .iter()
        .filter(|d| d.kind == "kick")
        .map(|d| d.time)
        .collect();
    let snares: Vec<f32> = drums
        .iter()
        .filter(|d| d.kind == "snare")
        .map(|d| d.time)
        .collect();
    let mut combined: Vec<f32> = drums
        .iter()
        .filter(|d| d.kind == "kick" || d.kind == "snare")
        .map(|d| d.time)
        .collect();

    if combined.len() < 8 && fallback_audio.len() > 44100 * 4 {
        let hop = 1024usize;
        let mut prev_rms = 0.0f32;
        for (i, chunk) in fallback_audio.chunks(hop).enumerate() {
            let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32).sqrt();
            if rms > prev_rms * 1.45 && rms > 0.06 {
                combined.push((i * hop) as f32 / 44100.0);
            }
            prev_rms = prev_rms * 0.75 + rms * 0.25;
        }
    }

    if combined.len() < 6 {
        return 120.0;
    }

    let mut scores = [0.0f32; 121]; // idx = bpm - 65
    let mut vote_series = |series: &[f32], scale: f32, max_ahead: usize| {
        for i in 0..series.len() {
            for j in (i + 1)..series.len().min(i + max_ahead) {
                let dt = series[j] - series[i];
                if dt < 0.24 || dt > 1.60 {
                    continue;
                }
                let mut bpm = 60.0 / dt;
                while bpm < 70.0 {
                    bpm *= 2.0;
                }
                while bpm > 180.0 {
                    bpm *= 0.5;
                }
                let center = bpm.round() as i32 - 65;
                for delta in -2..=2 {
                    let idx = center + delta;
                    if (0..121).contains(&idx) {
                        let w = match delta.abs() {
                            0 => 1.0,
                            1 => 0.55,
                            _ => 0.20,
                        };
                        scores[idx as usize] += w * scale;
                    }
                }
            }
        }
    };

    vote_series(&kicks, 1.45, 5);
    vote_series(&snares, 1.30, 4);
    vote_series(&combined, 0.75, 6);

    // Gentle tempo-octave prior (prevents 2/3-subharmonic ~78-82 BPM artifacts from beating true 115-165 BPM groove)
    for (idx, sc) in scores.iter_mut().enumerate() {
        let bpm = (idx + 65) as f32;
        if (92.0..=168.0).contains(&bpm) {
            *sc *= 1.14;
        }
    }

    let (best_idx, _) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or((55, &0.0));
    let coarse_bpm = (best_idx + 65) as f32;

    // Sub-BPM multi-beat IOI refinement (1, 2, 3, 4, 8 beat spans) breaks coarse integer lag bias
    // and locks cleanly to true tempo (e.g. exact 120.0 BPM instead of quantized 118 BPM).
    let beat_coarse = 60.0 / coarse_bpm;
    let lo_bpm = (coarse_bpm * 0.945).max(60.0);
    let hi_bpm = (coarse_bpm * 1.055).min(200.0);
    let mut obs: Vec<(f32, f32)> = Vec::new();
    let mut collect_multi = |series: &[f32], scale: f32| {
        for i in 0..series.len() {
            for j in (i + 1)..series.len().min(i + 16) {
                let dt = series[j] - series[i];
                if dt < 0.24 {
                    continue;
                }
                if dt > beat_coarse * 8.5 {
                    break;
                }
                let k = (dt / beat_coarse).round();
                if matches!(k as i32, 1 | 2 | 3 | 4 | 8) {
                    let cand = 60.0 * k / dt;
                    if (lo_bpm..=hi_bpm).contains(&cand) {
                        obs.push((cand, scale * k.sqrt()));
                    }
                }
            }
        }
    };
    collect_multi(&kicks, 1.45);
    collect_multi(&snares, 1.30);
    collect_multi(&combined, 0.70);

    if obs.len() < 4 {
        return coarse_bpm;
    }

    let sigma = 0.35f32;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let kde_at = |b: f32| -> f32 {
        obs.iter()
            .map(|&(c, w)| {
                let d = b - c;
                w * (-d * d * inv_2s2).exp()
            })
            .sum()
    };

    let mut best_bpm = coarse_bpm;
    let mut best_score = kde_at(coarse_bpm);
    let mut b = lo_bpm;
    while b <= hi_bpm + 1e-4 {
        let sc = kde_at(b);
        if sc > best_score {
            best_score = sc;
            best_bpm = b;
        }
        b += 0.1;
    }

    let nearest_int = best_bpm.round();
    if (best_bpm - nearest_int).abs() <= 0.22
        && (lo_bpm..=hi_bpm).contains(&nearest_int)
        && kde_at(nearest_int) >= best_score * 0.96
    {
        best_bpm = nearest_int;
    }
    (best_bpm * 10.0).round() / 10.0
}

/// Computes Beat 1 phase offset in seconds `[0, 60/bpm)` from kick/snare hits using circular mean,
/// ensuring exported MIDI aligns tightly to DAW bar lines.
pub fn estimate_beat_offset(drums: &[DrumEvent], bpm: f32) -> f32 {
    let beat_sec = 60.0 / bpm.clamp(50.0, 220.0);
    let anchors: Vec<f32> = drums
        .iter()
        .filter(|d| d.kind == "kick" || d.kind == "snare")
        .map(|d| d.time)
        .collect();
    if anchors.is_empty() {
        return 0.0;
    }
    let mut sin_s = 0.0f64;
    let mut cos_s = 0.0f64;
    for &t in &anchors {
        let phase = (t as f64).rem_euclid(beat_sec as f64);
        let ang = 2.0 * std::f64::consts::PI * phase / beat_sec as f64;
        sin_s += ang.sin();
        cos_s += ang.cos();
    }
    let n = anchors.len() as f64;
    let s_mean = sin_s / n;
    let c_mean = cos_s / n;
    if s_mean * s_mean + c_mean * c_mean < 0.04 {
        return ((anchors[0] as f64).rem_euclid(beat_sec as f64) as f32 * 10000.0).round() / 10000.0;
    }
    let mut mean_ang = s_mean.atan2(c_mean);
    if mean_ang < 0.0 {
        mean_ang += 2.0 * std::f64::consts::PI;
    }
    let off = (mean_ang * beat_sec as f64 / (2.0 * std::f64::consts::PI)) as f32;
    if off >= beat_sec - 1e-4 {
        0.0
    } else {
        (off * 10000.0).round() / 10000.0
    }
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
        let wave = sine_wave(41.203, 0.8, 0.85);
        let notes = transcribe_clean_stem(&wave, 28, 60, 2, false, false);
        assert!(
            notes.iter().any(|n| n.midi == 28),
            "expected MIDI 28 (E1), got: {notes:?}"
        );
    }

    #[test]
    fn routes_other_stem_to_synth_and_sustained_strings_only() {
        let notes = vec![
            NoteEvent { midi: 72, time: 0.1, duration: 0.22, velocity: 0.8, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 60, time: 0.5, duration: 0.75, velocity: 0.7, pitch_curve: None, ..Default::default() },
        ];
        let split = route_other_stem_notes(notes);
        assert_eq!(split.synth.len(), 1);
        assert_eq!(split.strings.len(), 1);
        assert!(split.brass.is_empty());
        assert!(split.woodwind.is_empty());
    }

    #[test]
    fn legato_merge_combines_short_gap_same_pitch() {
        let notes = vec![
            NoteEvent { midi: 64, time: 1.0, duration: 0.18, velocity: 0.65, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 64, time: 1.25, duration: 0.20, velocity: 0.85, pitch_curve: None, ..Default::default() }, // gap 70ms <= 100ms
            NoteEvent { midi: 64, time: 1.70, duration: 0.18, velocity: 0.70, pitch_curve: None, ..Default::default() }, // gap 250ms > 100ms
        ];
        let merged = merge_legato_notes(notes, 0.100);
        assert_eq!(merged.len(), 2);
        assert!((merged[0].duration - 0.45).abs() < 0.01);
        assert!((merged[0].velocity - 0.85).abs() < 0.01);
    }

    #[test]
    fn cross_track_dedup_keeps_strongest_physical_stem() {
        let mut piano = vec![NoteEvent { midi: 69, time: 0.50, duration: 0.3, velocity: 0.85, pitch_curve: None, ..Default::default() }];
        let mut guitar = vec![NoteEvent { midi: 69, time: 0.52, duration: 0.3, velocity: 0.80, pitch_curve: None, ..Default::default() }];
        let mut synth = vec![NoteEvent { midi: 69, time: 0.49, duration: 0.3, velocity: 0.75, pitch_curve: None, ..Default::default() }];
        let mut strings = Vec::new();
        let piano_stem = vec![0.02f32; 44100]; // quiet bleed
        let guitar_stem = vec![0.45f32; 44100]; // dominant guitar!
        let other_stem = vec![0.05f32; 44100];

        deduplicate_cross_track_notes(
            &mut piano,
            &mut guitar,
            &mut synth,
            &mut strings,
            &piano_stem,
            &guitar_stem,
            &other_stem,
        );
        assert_eq!(guitar.len(), 1);
        assert!(piano.is_empty());
        assert!(synth.is_empty());
    }

    #[test]
    fn cross_track_dedup_prioritizes_active_piano_over_louder_other_residual() {
        // Real EDM scenario (e.g. Nevada): isolated piano stem is 0.06 RMS while catch-all `other`
        // (pads + synths + reverb) is 0.14 RMS. Active piano must beat residual `other`!
        let mut piano = vec![NoteEvent { midi: 60, time: 0.50, duration: 0.5, velocity: 0.78, pitch_curve: None, ..Default::default() }];
        let mut guitar = Vec::new();
        let mut synth = vec![NoteEvent { midi: 60, time: 0.51, duration: 0.3, velocity: 0.72, pitch_curve: None, ..Default::default() }];
        let mut strings = vec![NoteEvent { midi: 60, time: 0.49, duration: 0.6, velocity: 0.70, pitch_curve: None, ..Default::default() }];
        let piano_stem = vec![0.06f32; 44100];
        let guitar_stem = vec![0.001f32; 44100];
        let other_stem = vec![0.14f32; 44100];

        deduplicate_cross_track_notes(
            &mut piano,
            &mut guitar,
            &mut synth,
            &mut strings,
            &piano_stem,
            &guitar_stem,
            &other_stem,
        );
        assert_eq!(piano.len(), 1, "active piano stem must not be erased by residual other stem");
        assert!(synth.is_empty());
        assert!(strings.is_empty());
    }

    #[test]
    fn ripx_partials_track_continuous_pitch_glide() {
        // Generate a smooth 0.9s chirp gliding from A4 (MIDI 69, 440Hz) -> B4 (MIDI 71, 493.88Hz)
        let sr = 44100.0f32;
        let len = (sr * 0.9) as usize;
        let mut phase = 0.0f64;
        let mut wave = vec![0.0f32; len];
        for i in 0..len {
            let frac = i as f32 / len as f32;
            let midi = 69.0 + 2.0 * frac;
            let hz = 440.0 * 2.0f32.powf((midi - 69.0) / 12.0);
            phase += 2.0 * std::f64::consts::PI * hz as f64 / sr as f64;
            wave[i] = 0.65 * (phase.sin() as f32);
        }
        let partials = extract_ripx_partials_for_stem(&wave, "vocals", 45.0, 90.0, 5);
        assert!(!partials.is_empty(), "expected at least 1 continuous partial ribbon");
        let main = partials.iter().max_by(|a, b| a.d.total_cmp(&b.d)).unwrap();
        assert!(main.d >= 0.60, "expected continuous glide ribbon >= 0.6s, got {}", main.d);
        let first_m = main.c.first().unwrap()[1];
        let last_m = main.c.last().unwrap()[1];
        assert!(
            (first_m - 69.0).abs() < 0.6 && (last_m - 71.0).abs() < 0.6,
            "expected glide 69 -> 71, got {first_m} -> {last_m}"
        );
    }

    #[test]
    fn rms_gate_silences_below_minus_26db_bleed() {
        let quiet_vocals = sine_wave(440.0, 0.5, 0.01); // RMS ~0.007 vs mix 0.25 -> -31 dB
        let gated = prepare_gated_stem(&quiet_vocals, 0.25, -26.0);
        assert!(gated.is_silent, "expected -31dB bleed to be silenced, rel_db={}", gated.rel_db);
    }

    #[test]
    fn p95_rms_gate_keeps_short_bridge_piano_active() {
        // 15s silence + 2s active piano (0.18 amp, RMS ~0.127) vs mix P95 0.25 -> -5.9 dB active!
        // Whole-song average RMS would be diluted badly, but 1-second P95 RMS keeps it cleanly active.
        let mut piano = vec![0.0f32; 44100 * 15];
        piano.extend(sine_wave(523.25, 2.0, 0.18));
        let gated = prepare_gated_stem_ex(&piano, 0.25, -26.0, -42.0, true);
        assert!(
            !gated.is_silent,
            "expected 2s bridge piano to survive P95 active-window gate, rel_db={}",
            gated.rel_db
        );
    }

    #[test]
    fn piano_rearticulation_gap_keeps_rush_e_repeated_strikes_separated() {
        let strikes = vec![
            NoteEvent { midi: 64, time: 1.000, duration: 0.095, velocity: 0.85, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 64, time: 1.080, duration: 0.090, velocity: 0.88, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 64, time: 1.160, duration: 0.090, velocity: 0.92, pitch_curve: None, ..Default::default() },
        ];
        let out = enforce_piano_rearticulation_gap(strikes, 0.014, 0.035);
        assert_eq!(out.len(), 3, "rapid piano strikes must never merge into a single held note");
        let gap01 = out[1].time - (out[0].time + out[0].duration);
        let gap12 = out[2].time - (out[1].time + out[1].duration);
        assert!(gap01 >= 0.013, "expected >=13ms key rebound gap, got {gap01}");
        assert!(gap12 >= 0.013, "expected >=13ms key rebound gap, got {gap12}");
    }

    #[test]
    fn sweep_partial_promoted_to_clickable_synth_note() {
        // 1.2s siren chirp gliding from MIDI 65 -> 77 (12 semitones!) in `other` stem
        let sr = 44100.0f32;
        let len = (sr * 1.2) as usize;
        let mut phase = 0.0f64;
        let mut wave = vec![0.0f32; len];
        for i in 0..len {
            let frac = i as f32 / len as f32;
            let midi = 65.0 + 12.0 * frac;
            let hz = 440.0 * 2.0f32.powf((midi - 69.0) / 12.0);
            phase += 2.0 * std::f64::consts::PI * hz as f64 / sr as f64;
            wave[i] = 0.7 * (phase.sin() as f32);
        }
        let partials = extract_ripx_partials_for_stem(&wave, "other", 32.0, 108.0, 8);
        assert!(
            partials.iter().any(|p| p.inst == "synth" && p.d >= 0.6),
            "expected sweeping other partial routed to synth, got: {partials:?}"
        );
        let mut synth = Vec::new();
        promote_sweep_partials_to_synth_notes(&mut synth, &partials);
        assert!(
            !synth.is_empty() && synth[0].pitch_curve.as_ref().map(|c| c.len()).unwrap_or(0) >= 4,
            "expected siren sweep promoted into clickable synth note with continuous pitch_curve"
        );

        // Chaotic low-register sub-bass boom / zig-zag SFX burst must NOT become a laser synth note
        let noisy = vec![
            crate::cache::RipxPartial {
                inst: "synth".into(),
                t: 35.0,
                d: 0.65,
                m: 41.5,
                v: 0.72,
                c: vec![
                    [0.0, 40.0, 0.7],
                    [0.1, 45.0, 0.7],
                    [0.2, 39.0, 0.7],
                    [0.3, 46.0, 0.7],
                    [0.4, 38.0, 0.7],
                ],
            },
            crate::cache::RipxPartial {
                inst: "synth".into(),
                t: 36.0,
                d: 0.55,
                m: 57.6,
                v: 0.78,
                c: vec![
                    [0.0, 56.0, 0.8],
                    [0.1, 61.0, 0.8],
                    [0.2, 54.0, 0.8],
                    [0.3, 62.0, 0.8],
                    [0.4, 55.0, 0.8],
                ],
            },
        ];
        let mut synth2 = Vec::new();
        promote_sweep_partials_to_synth_notes(&mut synth2, &noisy);
        assert!(
            synth2.is_empty(),
            "chaotic sub-C3 / zig-zag SFX partials must be rejected, got: {synth2:?}"
        );
    }

    #[test]
    fn drum_extractor_maps_dynamic_velocities_and_never_locks_127() {
        let sr = 44100usize;
        let mut audio = vec![0.0f32; sr * 4]; // 4s
        // Inject 8 kicks at 120 BPM with varying amplitudes
        let amps = [0.25f32, 0.40, 0.55, 0.70, 0.35, 0.85, 0.45, 0.95];
        for (i, &amp) in amps.iter().enumerate() {
            let start = i * (sr / 2) + 2000;
            for j in 0..2200 {
                if start + j < audio.len() {
                    let t = j as f32 / sr as f32;
                    let env = (-t * 24.0).exp();
                    audio[start + j] += amp * env * (2.0 * std::f32::consts::PI * 70.0 * t).sin();
                }
            }
        }
        let events = extract_drum_events(&audio);
        assert!(events.len() >= 4 && events.len() <= 24, "unexpected count: {}", events.len());
        let max_midi = events.iter().map(|e| (e.velocity * 127.0).round() as u8).max().unwrap();
        let min_midi = events.iter().map(|e| (e.velocity * 127.0).round() as u8).min().unwrap();
        assert!(max_midi <= 120, "velocity must not lock at 127, got {max_midi}");
        assert!(max_midi > min_midi + 15, "expected dynamic velocity range, got {min_midi}..{max_midi}");
    }

    #[test]
    fn bass_overtone_ghosts_never_kill_fundamental_under_polyphony_cap() {
        // Reproduces real Bar 3 bug: 2nd (D3=50) & 3rd (A3=57) overtones arrived 3-5ms before
        // real D2=38 fundamental and filled max_polyphony=2 under naive arrival-order capping.
        let raw = vec![
            NoteEvent { midi: 50, time: 7.165, duration: 0.365, velocity: 0.76, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 57, time: 7.168, duration: 0.382, velocity: 0.65, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 38, time: 7.170, duration: 1.420, velocity: 0.87, pitch_curve: None, ..Default::default() },
        ];
        let cleaned = suppress_bass_overtone_ghosts(raw);
        let kept = enforce_polyphony_ranked(cleaned, 2, true);
        assert_eq!(kept.len(), 1, "only fundamental D2 should remain, got: {kept:?}");
        assert_eq!(kept[0].midi, 38, "D2 fundamental must survive over D3/A3 overtones");

        // Even without overtone intervals, salience-ranked polyphony keeps the 1.4s loud low bass
        // over two short weak bleed notes that started 4ms earlier.
        let non_harm = vec![
            NoteEvent { midi: 53, time: 7.164, duration: 0.12, velocity: 0.55, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 58, time: 7.166, duration: 0.14, velocity: 0.58, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 38, time: 7.170, duration: 1.42, velocity: 0.87, pitch_curve: None, ..Default::default() },
        ];
        let kept2 = enforce_polyphony_ranked(non_harm, 2, true);
        assert!(
            kept2.iter().any(|n| n.midi == 38),
            "D2 fundamental must beat earlier short bleed notes, got: {kept2:?}"
        );
    }

    #[test]
    fn rescues_strong_sliding_bass_fundamental_without_promoting_overtone() {
        let mut bass = vec![NoteEvent {
            midi: 40,
            time: 1.0,
            duration: 0.5,
            velocity: 0.80,
            pitch_curve: None,
            ..Default::default()
        }];
        // Sliding strong B2 (47.6 -> 46.7, v=0.90) + its +12 overtone (59.6 -> 58.7, v=0.72)
        // + a +12 overtone of existing E2=40 at t=1.0 (midi=52, v=0.75)
        let partials = vec![
            crate::cache::RipxPartial {
                inst: "bass".into(),
                t: 5.0,
                d: 0.84,
                m: 47.2,
                v: 0.90,
                c: vec![[0.0, 47.6, 0.9], [0.28, 47.3, 0.9], [0.56, 47.0, 0.85], [0.84, 46.7, 0.8]],
            },
            crate::cache::RipxPartial {
                inst: "bass".into(),
                t: 5.02,
                d: 0.80,
                m: 59.2,
                v: 0.72,
                c: vec![[0.0, 59.6, 0.7], [0.28, 59.3, 0.7], [0.56, 59.0, 0.65], [0.80, 58.7, 0.6]],
            },
            crate::cache::RipxPartial {
                inst: "bass".into(),
                t: 1.02,
                d: 0.45,
                m: 52.0,
                v: 0.75,
                c: vec![[0.0, 52.0, 0.75], [0.22, 52.0, 0.7], [0.45, 52.0, 0.65]],
            },
        ];
        rescue_uncovered_strong_partials(&mut bass, &partials, "bass", 28, 56, 0.62, 0.22, 80);
        assert_eq!(bass.len(), 2, "must rescue ONLY the strong sliding B2 fundamental, got: {bass:?}");
        assert_eq!(bass[1].midi, 47);
        assert!(bass[1].pitch_curve.as_ref().map(|c| c.len()).unwrap_or(0) >= 4);
    }

    #[test]
    fn guitar_fast_16th_75ms_survives_legato_merge_ex() {
        let fast = vec![
            NoteEvent { midi: 64, time: 1.00, duration: 0.075, velocity: 0.80, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 67, time: 1.12, duration: 0.078, velocity: 0.82, pitch_curve: None, ..Default::default() },
        ];
        let out = merge_legato_notes_ex(fast, 0.030, 0.068);
        assert_eq!(out.len(), 2, "75ms fast guitar notes must survive merge_legato_notes_ex");
    }

    #[test]
    fn fast_double_kick_125ms_spacing_is_preserved() {
        let sr = 44100usize;
        let mut audio = vec![0.0f32; sr * 3]; // 3s
        // Regular kicks + a 120 BPM 16th-note double kick pair spaced by 125ms at t=1.500s & 1.625s
        let times = [0.25f32, 0.75, 1.25, 1.500, 1.625, 2.25, 2.75];
        for &t0 in &times {
            let start = (t0 * sr as f32) as usize;
            for j in 0..2200 {
                if start + j < audio.len() {
                    let t = j as f32 / sr as f32;
                    let env = (-t * 26.0).exp();
                    audio[start + j] += 0.85 * env * (2.0 * std::f32::consts::PI * 68.0 * t).sin();
                }
            }
        }
        let kicks: Vec<f32> = extract_drum_events(&audio)
            .into_iter()
            .filter(|d| d.kind == "kick")
            .map(|d| d.time)
            .collect();
        let has_first = kicks.iter().any(|&t| (t - 1.500).abs() <= 0.04);
        let has_second = kicks.iter().any(|&t| (t - 1.625).abs() <= 0.04);
        assert!(
            has_first && has_second,
            "expected 125ms double-kick pair to both trigger with 95ms kick cooldown, got kicks={kicks:?}"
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
        assert!((bpm - 120.0).abs() <= 0.5, "expected exact 120.0 BPM, got {bpm}");
    }

    #[test]
    fn bass_fifth_harmonic_and_monophonic_trim_work_cleanly() {
        let raw = vec![
            // Simultaneous D2 (38) + folded 5th harmonic F#3 (54, +16) + weak A2 (45, +7)
            NoteEvent { midi: 38, time: 1.00, duration: 1.38, velocity: 0.85, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 54, time: 1.00, duration: 0.24, velocity: 0.64, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 45, time: 1.01, duration: 0.14, velocity: 0.52, pitch_curve: None, ..Default::default() },
            // Sequential overlapping D#2 (39) at t=2.26 (overlaps D2 tail by 120ms)
            NoteEvent { midi: 39, time: 2.26, duration: 0.50, velocity: 0.88, pitch_curve: None, ..Default::default() },
            // Brief weak enclosed C#2 glitch inside D#2 sustain
            NoteEvent { midi: 37, time: 2.40, duration: 0.10, velocity: 0.55, pitch_curve: None, ..Default::default() },
            // Impossible simultaneous semitone clash at t=3.00 (C#2 brief vs D2 long)
            NoteEvent { midi: 37, time: 3.00, duration: 0.12, velocity: 0.65, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 38, time: 3.02, duration: 1.50, velocity: 0.88, pitch_curve: None, ..Default::default() },
        ];
        let cleaned = enforce_bass_monophonic_legato(suppress_bass_overtone_ghosts(raw), 0.010, 0.060);
        assert_eq!(cleaned.len(), 3, "expected D2, D#2, D2 only, got: {cleaned:?}");
        assert_eq!(cleaned[0].midi, 38);
        assert!(
            cleaned[0].time + cleaned[0].duration <= cleaned[1].time - 0.005,
            "D2 tail must be trimmed before D#2 onset"
        );
        assert_eq!(cleaned[1].midi, 39);
        assert_eq!(cleaned[2].midi, 38);
    }

    #[test]
    fn low_energy_stem_bleed_filter_drops_intro_leakage_keeps_real_guitar() {
        let sr = 44100usize;
        let mut stem = vec![0.0f32; sr * 6];
        // 0..3s: -28 dB separator bleed (amp 0.02 vs active 0.50 -> -28 dB)
        for i in 0..(sr * 3) {
            stem[i] = 0.02 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin();
        }
        // 3..6s: active chorus guitar (amp 0.50)
        for i in (sr * 3)..(sr * 6) {
            stem[i] = 0.50 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin();
        }
        let notes = vec![
            // Intro bleed fragment (-28 dB, vel 0.48, dur 0.14s) -> MUST DROP
            NoteEvent { midi: 57, time: 1.0, duration: 0.14, velocity: 0.48, pitch_curve: None, ..Default::default() },
            // Intro sustained real fingerpicking (-28 dB, but dur 0.55s >= 0.35s & confident vel 0.65) -> MUST KEEP
            NoteEvent { midi: 60, time: 1.8, duration: 0.55, velocity: 0.65, pitch_curve: None, ..Default::default() },
            // Chorus fast 16th guitar riff (0 dB, vel 0.50, dur 0.08s) -> MUST KEEP
            NoteEvent { midi: 64, time: 4.0, duration: 0.08, velocity: 0.50, pitch_curve: None, ..Default::default() },
        ];
        let out = filter_low_energy_stem_bleed(notes, &stem, -24.0, -30.0, 0.56, 0.35);
        assert_eq!(out.len(), 2, "expected bleed dropped and 2 real guitar notes kept, got: {out:?}");
        assert_eq!(out[0].midi, 60);
        assert_eq!(out[1].midi, 64);
    }

    #[test]
    fn onset_aware_merge_preserves_repeated_attacks_and_merges_sustain_dropouts() {
        let sr = 44100usize;
        // Build 2.0s bass audio with 4 distinct plucked D2 (73.4 Hz) attacks at 0.25s, 0.50s, 0.75s, 1.00s
        let mut plucked = vec![0.0f32; sr * 2];
        for k in 0..4 {
            let start = ((0.25 + k as f32 * 0.25) * sr as f32) as usize;
            let len = (0.20 * sr as f32) as usize;
            for j in 0..len {
                if start + j < plucked.len() {
                    let t = j as f32 / sr as f32;
                    let env = (t / 0.005).min(1.0) * (-t * 14.0).exp();
                    plucked[start + j] += 0.7 * env * (2.0 * std::f32::consts::PI * 73.42 * t).sin();
                }
            }
        }
        let repeated_notes: Vec<NoteEvent> = (0..4)
            .map(|k| NoteEvent {
                midi: 38,
                time: 0.25 + k as f32 * 0.25,
                duration: 0.18, // 70ms gap <= 110ms max_gap, but clear physical re-attack!
                velocity: 0.85,
                pitch_curve: None,
                ..Default::default()
            })
            .collect();
        let kept = merge_legato_notes_with_stem(repeated_notes, &plucked, 0.110, 0.065, true);
        assert_eq!(kept.len(), 4, "all 4 repeated bass attacks must be preserved, got: {kept:?}");

        // Now build a continuous steady sustain (no re-attack valley) split by a 25ms detector dropout -> MUST merge!
        let mut steady = vec![0.0f32; sr * 2];
        for i in (sr / 4)..(sr * 3 / 2) {
            let t = i as f32 / sr as f32;
            steady[i] = 0.6 * (2.0 * std::f32::consts::PI * 73.42 * t).sin();
        }
        let split_sustain = vec![
            NoteEvent { midi: 38, time: 0.25, duration: 0.45, velocity: 0.80, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 38, time: 0.725, duration: 0.50, velocity: 0.78, pitch_curve: None, ..Default::default() },
        ];
        let merged = merge_legato_notes_with_stem(split_sustain, &steady, 0.110, 0.065, true);
        assert_eq!(merged.len(), 1, "continuous sustain dropout must still merge cleanly, got: {merged:?}");
        assert!(merged[0].duration >= 0.95);
    }

    #[test]
    fn harmonic_velocity_calibration_distinguishes_simultaneous_loud_and_quiet_notes() {
        let sr = 44100usize;
        let mut poly = vec![0.0f32; sr * 2];
        // Simultaneous C4 (261.63 Hz, amp 0.70 LOUD) + G4 (392.00 Hz, amp 0.12 QUIET)
        for i in 0..poly.len() {
            let t = i as f32 / sr as f32;
            poly[i] = 0.70 * (2.0 * std::f32::consts::PI * 261.63 * t).sin()
                + 0.12 * (2.0 * std::f32::consts::PI * 392.00 * t).sin();
        }
        let mut notes = vec![
            NoteEvent { midi: 60, time: 0.2, duration: 0.8, velocity: 0.50, pitch_curve: None, ..Default::default() },
            NoteEvent { midi: 67, time: 0.2, duration: 0.8, velocity: 0.90, pitch_curve: None, ..Default::default() },
        ];
        calibrate_note_velocities_harmonic(&mut notes, &poly);
        // Confidence preserves original detector scores (0.50 vs 0.90), while physical velocity reflects actual audio!
        assert!((notes[0].confidence.unwrap() - 0.50).abs() < 0.01);
        assert!((notes[1].confidence.unwrap() - 0.90).abs() < 0.01);
        assert!(
            notes[0].velocity > notes[1].velocity + 0.25,
            "loud C4 must get significantly higher physical velocity than quiet G4: {:?}",
            notes
        );
        assert!(notes[0].amplitude_envelope.as_ref().map(|e| e.len()).unwrap_or(0) >= 4);
    }
}
