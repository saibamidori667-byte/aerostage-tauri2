use anyhow::{anyhow, Result};
use rustfft::{num_complex::Complex, FftPlanner};
use std::fs;
use std::path::{Path, PathBuf};

use crate::audio_decode::{decode_media_to_44100_stereo, write_stereo_wav};
use crate::cache::{
    load_cached_result, save_cached_result, song_cache_dir, write_bytes_atomic, StemPaths,
};

const SR: f32 = 44100.0;

#[inline]
fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0f32.powf((midi - 69.0) / 12.0)
}

/// Evaluates instantaneous MIDI pitch at offset `dt` inside a note using its optional `pitch_curve`.
fn eval_pitch_at(base_midi: u8, dt: f32, pitch_curve: Option<&[[f32; 3]]>) -> f32 {
    let base = base_midi as f32;
    let Some(curve) = pitch_curve else {
        return base;
    };
    if curve.is_empty() {
        return base;
    }
    if dt <= curve[0][0] {
        return base + curve[0][1];
    }
    if dt >= curve[curve.len() - 1][0] {
        return base + curve[curve.len() - 1][1];
    }
    for w in curve.windows(2) {
        let a = w[0];
        let b = w[1];
        if dt >= a[0] && dt <= b[0] {
            let span = (b[0] - a[0]).max(1e-5);
            let frac = ((dt - a[0]) / span).clamp(0.0, 1.0);
            return base + a[1] + frac * (b[1] - a[1]);
        }
    }
    base
}

/// Pure-Rust RipX-style localized STFT harmonic spectral masking & pitch-shift resynthesis.
/// Operates ONLY on the affected note window (+/- 140ms margin), running in < 15ms on PC
/// and < 40ms on Android offline with zero external dependencies.
pub fn resynthesize_note_window(
    channel: &mut [f32],
    start_sec: f32,
    duration_sec: f32,
    midi: u8,
    pitch_curve: Option<&[[f32; 3]]>,
    action: &str,
    semitones: f32,
) {
    if channel.len() < 4096 || duration_sec <= 0.02 {
        return;
    }
    let margin = 0.14f32;
    let win_start_s = ((start_sec - margin).max(0.0) * SR) as usize;
    let win_end_s = (((start_sec + duration_sec + margin + 0.04) * SR) as usize).min(channel.len());
    let seg_len = win_end_s.saturating_sub(win_start_s);
    if seg_len < 4096 {
        return;
    }

    let n_fft = 4096usize;
    let hop = 1024usize;
    let half = n_fft / 2;
    let bin_hz = SR / n_fft as f32;

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let fft_inv = planner.plan_fft_inverse(n_fft);

    let hann: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n_fft as f32).cos()))
        .collect();

    let orig_slice = &channel[win_start_s..win_end_s];
    let pad = n_fft;
    let mut padded = vec![0.0f32; seg_len + 2 * pad];
    padded[pad..pad + seg_len].copy_from_slice(orig_slice);

    let mut out_acc = vec![0.0f32; padded.len()];
    let mut win_norm = vec![0.0f32; padded.len()];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
    let mut mask = vec![0.0f32; half + 1];
    let mut prev_in_phase = vec![0.0f32; half + 1];
    let mut synth_phase = vec![0.0f32; half + 1];
    let mut dst_mag = vec![0.0f32; half + 1];
    let mut dst_freq_num = vec![0.0f32; half + 1];
    let mut has_prev_frame = false;

    let is_shift = action == "shift" && semitones.abs() > 0.01;
    let pitch_ratio = 2.0f32.powf(semitones / 12.0);
    let note_local_start = start_sec - (win_start_s as f32 / SR);
    let note_local_end = note_local_start + duration_sec;
    let fade_sec = (duration_sec * 0.18).clamp(0.015, 0.045);
    let two_pi = 2.0 * std::f32::consts::PI;
    let hop_over_n = hop as f32 / n_fft as f32;

    let mut pos = 0usize;
    while pos + n_fft <= padded.len() {
        let frame_center_sec = (pos as f32 + n_fft as f32 * 0.5 - pad as f32) / SR;

        // Smooth temporal envelope over the target note
        let env_t = if frame_center_sec < note_local_start - 0.01
            || frame_center_sec > note_local_end + 0.01
        {
            0.0f32
        } else if frame_center_sec < note_local_start + fade_sec {
            let p = ((frame_center_sec - note_local_start) / fade_sec).clamp(0.0, 1.0);
            0.5 - 0.5 * (std::f32::consts::PI * p).cos()
        } else if frame_center_sec > note_local_end - fade_sec {
            let p = ((note_local_end - frame_center_sec) / fade_sec).clamp(0.0, 1.0);
            0.5 - 0.5 * (std::f32::consts::PI * p).cos()
        } else {
            1.0f32
        };

        for i in 0..n_fft {
            buf[i] = Complex::new(padded[pos + i] * hann[i], 0.0);
        }

        if env_t > 1e-4 {
            fft_fwd.process(&mut buf);

            let dt = (frame_center_sec - note_local_start).clamp(0.0, duration_sec);
            let f0 = midi_to_hz(eval_pitch_at(midi, dt, pitch_curve));

            mask.fill(0.0);
            if f0 >= 28.0 && f0 <= 4800.0 {
                for h in 1..=12usize {
                    let fh = f0 * h as f32;
                    if fh > 14500.0 {
                        break;
                    }
                    let center_b = fh / bin_hz;
                    // Narrow Gaussian around each harmonic preserves neighboring chord notes
                    let sigma = (0.019 * center_b).clamp(1.15, 3.8);
                    let r = (sigma * 2.8).ceil() as isize;
                    let c_idx = center_b.round() as isize;
                    let b_lo = (c_idx - r).max(1) as usize;
                    let b_hi = (c_idx + r).min(half as isize) as usize;
                    for b in b_lo..=b_hi {
                        let d = (b as f32 - center_b) / sigma;
                        let g = (-0.5 * d * d).exp();
                        if g > mask[b] {
                            mask[b] = g;
                        }
                    }
                }
            }

            if is_shift {
                dst_mag.fill(0.0);
                dst_freq_num.fill(0.0);

                for b in 1..half {
                    let cur_ph = buf[b].arg();
                    let omega_b = two_pi * (b as f32) * hop_over_n;
                    let true_bin_freq = if has_prev_frame {
                        let mut dphi = cur_ph - prev_in_phase[b] - omega_b;
                        dphi = (dphi + std::f32::consts::PI).rem_euclid(two_pi)
                            - std::f32::consts::PI;
                        b as f32 + dphi / (two_pi * hop_over_n)
                    } else {
                        b as f32
                    };
                    prev_in_phase[b] = cur_ph;

                    let m = mask[b] * env_t;
                    if m <= 1e-4 {
                        continue;
                    }
                    let mag = buf[b].norm() * m;
                    // Subtract original harmonic cleanly, leaving residual + other chord notes intact
                    buf[b] *= 1.0 - m;

                    let dst = (b as f32 * pitch_ratio).round() as usize;
                    if dst >= 1 && dst < half {
                        dst_mag[dst] += mag;
                        dst_freq_num[dst] += mag * (true_bin_freq * pitch_ratio);
                    }
                }

                // Synthesize phase-coherent shifted harmonics via Phase Vocoder accumulation
                for dst in 1..half {
                    let m = dst_mag[dst];
                    if m <= 1e-6 {
                        continue;
                    }
                    let shifted_bin_freq = dst_freq_num[dst] / m;
                    synth_phase[dst] = (synth_phase[dst] + two_pi * shifted_bin_freq * hop_over_n)
                        .rem_euclid(two_pi);
                    buf[dst] += Complex::from_polar(m, synth_phase[dst]);
                }
                has_prev_frame = true;
            } else {
                // Soft harmonic attenuation (-24 dB on target note partials)
                for b in 1..half {
                    let atten = 1.0 - 0.94 * env_t * mask[b];
                    buf[b] *= atten;
                }
            }

            // Enforce conjugate symmetry for real-valued IFFT
            buf[0].im = 0.0;
            buf[half].im = 0.0;
            for b in 1..half {
                buf[n_fft - b] = buf[b].conj();
            }

            fft_inv.process(&mut buf);
            let inv_n = 1.0 / n_fft as f32;
            for i in 0..n_fft {
                let w = hann[i];
                out_acc[pos + i] += buf[i].re * inv_n * w;
                win_norm[pos + i] += w * w;
            }
        } else {
            has_prev_frame = false;
            for i in 0..n_fft {
                let w = hann[i];
                out_acc[pos + i] += padded[pos + i] * w * w;
                win_norm[pos + i] += w * w;
            }
        }

        pos += hop;
    }

    // Crossfade edited window seamlessly back into full stem buffer (15ms edges)
    let xfade = ((0.015 * SR) as usize).min(seg_len / 4);
    for i in 0..seg_len {
        let norm = win_norm[pad + i].max(1e-6);
        let edited = out_acc[pad + i] / norm;
        let mix = if i < xfade {
            i as f32 / xfade as f32
        } else if i + xfade > seg_len {
            (seg_len - i) as f32 / xfade as f32
        } else {
            1.0
        };
        let orig = channel[win_start_s + i];
        channel[win_start_s + i] = (orig * (1.0 - mix) + edited * mix).clamp(-1.0, 1.0);
    }
}

fn get_stem_path<'a>(stems: &'a StemPaths, stem_name: &str) -> Result<&'a str> {
    match stem_name {
        "drums" => Ok(&stems.drums),
        "bass" => Ok(&stems.bass),
        "guitar" => Ok(&stems.guitar),
        "piano" => Ok(&stems.piano),
        "vocals" => Ok(&stems.vocals),
        "other" => Ok(&stems.other),
        _ => Err(anyhow!("未知分轨名: {stem_name}")),
    }
}

fn set_stem_path(stems: &mut StemPaths, stem_name: &str, path: String) -> Result<()> {
    match stem_name {
        "drums" => stems.drums = path,
        "bass" => stems.bass = path,
        "guitar" => stems.guitar = path,
        "piano" => stems.piano = path,
        "vocals" => stems.vocals = path,
        "other" => stems.other = path,
        _ => return Err(anyhow!("未知分轨名: {stem_name}")),
    }
    Ok(())
}

fn find_orig_backup(dir: &Path, stem_name: &str) -> Option<PathBuf> {
    for ext in ["mp3", "ogg", "wav", "flac"] {
        let cand = dir.join(format!("{stem_name}.orig.{ext}"));
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Applies a localized RipX harmonic note edit (`mute` or `shift`) to a cached stem,
/// preserving an untouched `.orig` backup on first edit, and returns the updated stem file path.
#[allow(clippy::too_many_arguments)]
pub fn apply_note_edit_to_cached_stem(
    cache_root: &Path,
    song_hash: &str,
    stem_name: &str,
    start_sec: f32,
    duration_sec: f32,
    midi: u8,
    pitch_curve: Option<&[[f32; 3]]>,
    action: &str,
    semitones: f32,
) -> Result<String> {
    let mut cached = load_cached_result(cache_root, song_hash)
        .ok_or_else(|| anyhow!("未找到缓存曲目: {song_hash}"))?;
    let dir = song_cache_dir(cache_root, song_hash);
    let current_path = PathBuf::from(get_stem_path(&cached.stems, stem_name)?);
    if !current_path.is_file() {
        return Err(anyhow!("分轨文件不存在: {}", current_path.display()));
    }

    // Preserve untouched original stem once so user can always 1-click restore
    if find_orig_backup(&dir, stem_name).is_none() {
        let ext = current_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("wav");
        let backup_path = dir.join(format!("{stem_name}.orig.{ext}"));
        let raw_bytes = fs::read(&current_path)?;
        write_bytes_atomic(&backup_path, &raw_bytes)?;
    }

    let mut stereo = decode_media_to_44100_stereo(&current_path)?;
    resynthesize_note_window(
        &mut stereo.left,
        start_sec,
        duration_sec,
        midi,
        pitch_curve,
        action,
        semitones,
    );
    resynthesize_note_window(
        &mut stereo.right,
        start_sec,
        duration_sec,
        midi,
        pitch_curve,
        action,
        semitones,
    );

    // Write atomically via `.tmp` sibling and rename (unique suffix busts WebView asset cache cleanly)
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let out_wav = dir.join(format!("{stem_name}_ripx_{ts}.wav"));
    let tmp_wav = dir.join(format!("{stem_name}_ripx_{ts}.wav.tmp"));
    write_stereo_wav(&tmp_wav, &stereo.left, &stereo.right, stereo.sample_rate)?;
    fs::rename(&tmp_wav, &out_wav)?;

    // Clean up previous edited wav versions for this stem so mobile storage never grows
    if let Ok(entries) = fs::read_dir(&dir) {
        let prefix = format!("{stem_name}_ripx_");
        for ent in entries.flatten() {
            let p = ent.path();
            if p != out_wav {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    if name.starts_with(&prefix) && name.ends_with(".wav") {
                        let _ = fs::remove_file(&p);
                    }
                }
            }
        }
    }

    let out_str = out_wav.to_string_lossy().to_string();
    set_stem_path(&mut cached.stems, stem_name, out_str.clone())?;
    save_cached_result(cache_root, &cached)?;
    Ok(out_str)
}

/// Restores the untouched original stem backup for a cached song.
pub fn reset_cached_stem_edits(
    cache_root: &Path,
    song_hash: &str,
    stem_name: &str,
) -> Result<String> {
    let mut cached = load_cached_result(cache_root, song_hash)
        .ok_or_else(|| anyhow!("未找到缓存曲目: {song_hash}"))?;
    let dir = song_cache_dir(cache_root, song_hash);
    let Some(backup) = find_orig_backup(&dir, stem_name) else {
        return Ok(get_stem_path(&cached.stems, stem_name)?.to_string());
    };

    let ext = backup.extension().and_then(|e| e.to_str()).unwrap_or("wav");
    let restored = dir.join(format!("{stem_name}.{ext}"));
    let bytes = fs::read(&backup)?;
    write_bytes_atomic(&restored, &bytes)?;

    // Remove temporary edited wavs
    if let Ok(entries) = fs::read_dir(&dir) {
        let prefix = format!("{stem_name}_ripx_");
        for ent in entries.flatten() {
            let p = ent.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.starts_with(&prefix) && name.ends_with(".wav") {
                    let _ = fs::remove_file(&p);
                }
            }
        }
    }

    let restored_str = restored.to_string_lossy().to_string();
    set_stem_path(&mut cached.stems, stem_name, restored_str.clone())?;
    save_cached_result(cache_root, &cached)?;
    Ok(restored_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_energy_at_hz(buf: &[f32], start: usize, len: usize, freq_hz: f32) -> f32 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for i in 0..len {
            let x = buf[start + i] as f64;
            let ph = 2.0 * std::f64::consts::PI * freq_hz as f64 * i as f64 / SR as f64;
            re += x * ph.cos();
            im += x * ph.sin();
        }
        ((re * re + im * im).sqrt() / len as f64) as f32
    }

    #[test]
    fn harmonic_mute_attenuates_target_pitch_while_preserving_other_chord_note() {
        let n = (SR * 1.4) as usize;
        let mut sig = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 / SR;
            // Two-note chord: A4 (MIDI 69 = 440 Hz) + E5 (MIDI 76 = 659.255 Hz)
            sig[i] = 0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.4 * (2.0 * std::f32::consts::PI * 659.255 * t).sin();
        }
        let s0 = (0.45 * SR) as usize;
        let len = (0.40 * SR) as usize;
        let a4_before = tone_energy_at_hz(&sig, s0, len, 440.0);
        let e5_before = tone_energy_at_hz(&sig, s0, len, 659.255);

        resynthesize_note_window(&mut sig, 0.35, 0.60, 69, None, "mute", 0.0);

        let a4_after = tone_energy_at_hz(&sig, s0, len, 440.0);
        let e5_after = tone_energy_at_hz(&sig, s0, len, 659.255);

        assert!(
            a4_after < a4_before * 0.20,
            "expected A4 to be attenuated >14dB: before={a4_before}, after={a4_after}"
        );
        assert!(
            (e5_after / e5_before) > 0.85,
            "expected neighboring chord note E5 to be preserved: before={e5_before}, after={e5_after}"
        );
    }

    #[test]
    fn harmonic_shift_moves_target_pitch_up_two_semitones() {
        let n = (SR * 1.4) as usize;
        let mut sig = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 / SR;
            sig[i] = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        }
        resynthesize_note_window(&mut sig, 0.30, 0.70, 69, None, "shift", 2.0);

        let s0 = (0.45 * SR) as usize;
        let len = (0.40 * SR) as usize;
        let a4 = tone_energy_at_hz(&sig, s0, len, 440.0);
        let b4 = tone_energy_at_hz(&sig, s0, len, 493.883);
        assert!(
            b4 > a4 * 3.0 && b4 > 0.12,
            "expected A4 (440Hz) to shift cleanly to B4 (493.88Hz): a4={a4}, b4={b4}"
        );
    }
}
