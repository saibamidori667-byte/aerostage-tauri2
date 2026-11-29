use anyhow::{anyhow, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use rustfft::{num_complex::Complex, FftPlanner};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

use crate::audio_decode::{write_stereo_wav, DecodedStereoAudio};
use crate::cache::StemPaths;

#[derive(Debug, Clone, Copy)]
pub struct ThermalProfile {
    pub max_threads: usize,
    pub chunk_cooldown_ms: u64,
    pub overlap_ratio: f32,
}

impl ThermalProfile {
    pub fn from_name(name: &str) -> Self {
        let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let is_mobile = cfg!(any(target_os = "android", target_os = "ios"));
        match name {
            "eco" => Self {
                max_threads: (cores / 3).clamp(1, 2),
                chunk_cooldown_ms: if is_mobile { 85 } else { 18 },
                overlap_ratio: 0.12,
            },
            "performance" => Self {
                max_threads: cores.clamp(2, 8),
                chunk_cooldown_ms: 0,
                overlap_ratio: 0.18,
            },
            _ => Self {
                // "balanced" (default medium load mobile thermal control)
                max_threads: (cores / 2).clamp(2, 4),
                chunk_cooldown_ms: if is_mobile { 45 } else { 0 },
                overlap_ratio: 0.15,
            },
        }
    }
}

pub struct SeparatedStems {
    pub drums: Vec<f32>,
    pub bass: Vec<f32>,
    pub other: Vec<f32>,
    pub vocals: Vec<f32>,
    pub guitar: Vec<f32>,
    pub piano: Vec<f32>,
    pub paths: StemPaths,
    pub mode: String,
    pub accelerator: String,
}

static ORT_INIT_RESULT: OnceLock<Result<String, String>> = OnceLock::new();

pub fn preferred_accelerator_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "DirectML (DX12 GPU)"
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        "CoreML (Apple Neural Engine)"
    }
    #[cfg(target_os = "android")]
    {
        "NNAPI (Android NPU)"
    }
    #[cfg(not(any(
        target_os = "windows",
        target_os = "macos",
        target_os = "ios",
        target_os = "android"
    )))]
    {
        "CPU (ONNX Runtime)"
    }
}

fn ort_dylib_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "onnxruntime.dll"
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        "libonnxruntime.dylib"
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "ios")))]
    {
        "libonnxruntime.so"
    }
}

pub fn find_ort_dylib(search_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Some(p);
        }
    }
    let lib_name = ort_dylib_filename();
    for dir in search_dirs {
        let direct = dir.join(lib_name);
        if direct.exists() {
            return Some(direct);
        }
        let sub = dir.join("ort").join(lib_name);
        if sub.exists() {
            return Some(sub);
        }
        let res_sub = dir.join("resources").join("ort").join(lib_name);
        if res_sub.exists() {
            return Some(res_sub);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let candidate = parent.join(lib_name);
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    for rel in ["src-tauri/resources/ort", "resources/ort"] {
        let candidate = PathBuf::from(rel).join(lib_name);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

pub fn ensure_ort_initialized(search_dirs: &[PathBuf]) -> Result<String> {
    let res = ORT_INIT_RESULT.get_or_init(|| {
        if let Some(dylib_path) = find_ort_dylib(search_dirs) {
            return match ort::init_from(dylib_path.to_string_lossy().as_ref())
                .with_name("AeroStage3D")
                .commit()
            {
                Ok(committed) => Ok(format!(
                    "dynamic:{} (init={committed})",
                    dylib_path.display()
                )),
                Err(e) => Err(format!(
                    "无法加载 ONNX Runtime ({}): {e}",
                    dylib_path.display()
                )),
            };
        }
        // On Android / Linux / macOS, `libonnxruntime.so` may live in system/APK jniLibs path
        #[cfg(any(target_os = "android", target_os = "linux", target_os = "macos"))]
        {
            return match ort::init_from(ort_dylib_filename())
                .with_name("AeroStage3D")
                .commit()
            {
                Ok(committed) => Ok(format!(
                    "system:{} (init={committed})",
                    ort_dylib_filename()
                )),
                Err(e) => Err(format!("未找到系统 {}: {e}", ort_dylib_filename())),
            };
        }
        #[cfg(not(any(target_os = "android", target_os = "linux", target_os = "macos")))]
        {
            Err(format!(
                "未找到 {}（可放置于程序目录、缓存目录或设置 ORT_DYLIB_PATH）",
                ort_dylib_filename()
            ))
        }
    });

    res.clone().map_err(|e| anyhow!("{e}"))
}

pub fn build_ort_session(
    model_path: &Path,
    profile: ThermalProfile,
) -> Result<(Session, String)> {
    let mut accelerator = "CPU".to_string();

    let builder = Session::builder()
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(profile.max_threads)
        .map_err(|e| anyhow!("{e}"))?;

    #[cfg(target_os = "windows")]
    let builder = {
        use ort::execution_providers::{CPUExecutionProvider, DirectMLExecutionProvider};
        match builder.with_execution_providers([
            DirectMLExecutionProvider::default().build(),
            CPUExecutionProvider::default().build(),
        ]) {
            Ok(b) => {
                accelerator = "DirectML / CPU".to_string();
                b
            }
            Err(_) => Session::builder()
                .map_err(|e| anyhow!("{e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("{e}"))?
                .with_intra_threads(profile.max_threads)
                .map_err(|e| anyhow!("{e}"))?,
        }
    };

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let builder = {
        use ort::execution_providers::{CPUExecutionProvider, CoreMLExecutionProvider};
        match builder.with_execution_providers([
            CoreMLExecutionProvider::default().with_subgraphs(true).build(),
            CPUExecutionProvider::default().build(),
        ]) {
            Ok(b) => {
                accelerator = "CoreML / CPU".to_string();
                b
            }
            Err(_) => Session::builder()
                .map_err(|e| anyhow!("{e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("{e}"))?
                .with_intra_threads(profile.max_threads)
                .map_err(|e| anyhow!("{e}"))?,
        }
    };

    #[cfg(target_os = "android")]
    let builder = {
        use ort::execution_providers::{CPUExecutionProvider, NNAPIExecutionProvider};
        match builder.with_execution_providers([
            NNAPIExecutionProvider::default().with_fp16(true).build(),
            CPUExecutionProvider::default().build(),
        ]) {
            Ok(b) => {
                accelerator = "NNAPI / CPU".to_string();
                b
            }
            Err(_) => Session::builder()
                .map_err(|e| anyhow!("{e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("{e}"))?
                .with_intra_threads(profile.max_threads)
                .map_err(|e| anyhow!("{e}"))?,
        }
    };

    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| anyhow!("ONNX 模型加载失败: {e}"))?;

    Ok((session, accelerator))
}

pub fn separate_with_htdemucs_6s<F>(
    model_path: &Path,
    search_dirs: &[PathBuf],
    audio: &DecodedStereoAudio,
    out_dir: &Path,
    profile: ThermalProfile,
    mut on_progress: F,
) -> Result<SeparatedStems>
where
    F: FnMut(f32, &str),
{
    on_progress(
        0.10,
        &format!(
            "正在初始化 ONNX 硬件加速引擎（{}）...",
            preferred_accelerator_name()
        ),
    );

    ensure_ort_initialized(search_dirs)?;
    let (mut session, accelerator) = build_ort_session(model_path, profile)?;

    let total = audio.left.len();
    let seg_len: usize = 343_980;
    let overlap = ((seg_len as f32) * profile.overlap_ratio) as usize;
    let hop = seg_len - overlap;

    let mut out_l = vec![vec![0.0f32; total]; 6];
    let mut out_r = vec![vec![0.0f32; total]; 6];
    let mut weight = vec![0.0f32; total];

    let num_chunks = total.div_ceil(hop).max(1);
    let mut starts: Vec<usize> = (0..total).step_by(hop).collect();
    if starts.is_empty() {
        starts.push(0);
    }

    for (ci, &start) in starts.iter().enumerate() {
        let end = (start + seg_len).min(total);
        let len = end - start;
        let is_first = ci == 0;
        let is_last = ci + 1 == starts.len() || end >= total;

        let mut input_vec = vec![0.0f32; 2 * seg_len];
        for i in 0..len {
            input_vec[i] = audio.left[start + i];
            input_vec[seg_len + i] = audio.right[start + i];
        }

        let input_tensor = Tensor::from_array(([1usize, 2, seg_len], input_vec))
            .map_err(|e| anyhow!("{e}"))?;
        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow!("{e}"))?;
        let (_shape, flat) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("{e}"))?;

        if flat.len() < 12 * seg_len {
            return Err(anyhow!(
                "ONNX 模型输出维度不匹配（预期 6x2x{seg_len}，实际 {}）",
                flat.len()
            ));
        }

        // Raised-cosine crossfade window with flat 1.0 boundaries at start/end of track
        for i in 0..len {
            let mut w = 1.0f32;
            if !is_first && i < overlap {
                let phase = (i as f32 + 0.5) / overlap as f32;
                w = 0.5 - 0.5 * (std::f32::consts::PI * phase).cos();
            }
            if !is_last && i >= seg_len.saturating_sub(overlap) {
                let rem = seg_len - 1 - i;
                let phase = (rem as f32 + 0.5) / overlap as f32;
                w = w.min(0.5 - 0.5 * (std::f32::consts::PI * phase).cos());
            }
            let w = w.max(1e-4);

            for stem_idx in 0..6 {
                let base_l = (stem_idx * 2) * seg_len;
                let base_r = (stem_idx * 2 + 1) * seg_len;
                out_l[stem_idx][start + i] += flat[base_l + i] * w;
                out_r[stem_idx][start + i] += flat[base_r + i] * w;
            }
            weight[start + i] += w;
        }

        let pct = 0.14 + 0.66 * ((ci + 1) as f32 / num_chunks as f32);
        on_progress(
            pct,
            &format!(
                "正在 AI 6 轨精分 ({}/{}) [{} · {}线程]...",
                ci + 1,
                num_chunks,
                accelerator,
                profile.max_threads
            ),
        );

        if profile.chunk_cooldown_ms > 0 {
            thread::sleep(Duration::from_millis(profile.chunk_cooldown_ms));
        }
    }

    for stem_idx in 0..6 {
        for i in 0..total {
            let w = weight[i].max(1e-6);
            out_l[stem_idx][i] /= w;
            out_r[stem_idx][i] /= w;
        }
    }

    write_and_pack_stems(out_dir, &out_l, &out_r, "htdemucs_6s", &accelerator)
}

/// Pure-Rust zero-model Fast Multi-Band + Mid/Side + HPSS Stem Separator.
/// Produces 6 playable energy-preserving stereo WAV stems in ~1-3s without needing ONNX Runtime or model downloads.
pub fn separate_with_fast_dsp<F>(
    audio: &DecodedStereoAudio,
    out_dir: &Path,
    mut on_progress: F,
) -> Result<SeparatedStems>
where
    F: FnMut(f32, &str),
{
    on_progress(0.14, "正在运行本地极速多频段 + HPSS 6轨分离引擎（免模型）...");

    let total = audio.left.len();
    let fft_size = 2048usize;
    let hop = 512usize; // 75% overlap for artifact-free Hann COLA reconstruction
    let bins = fft_size / 2 + 1;
    let sr = 44100.0f32;
    let bin_hz = sr / fft_size as f32;

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(fft_size);
    let fft_inv = planner.plan_fft_inverse(fft_size);

    let hann: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / fft_size as f32).cos()))
        .collect();

    let mut out_l = vec![vec![0.0f32; total]; 6];
    let mut out_r = vec![vec![0.0f32; total]; 6];
    let mut norm_w = vec![0.0f32; total];

    let mut buf_l = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut buf_r = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut stem_l = vec![vec![Complex::new(0.0f32, 0.0f32); fft_size]; 6];
    let mut stem_r = vec![vec![Complex::new(0.0f32, 0.0f32); fft_size]; 6];

    let mut smooth_mag = vec![0.0f32; bins];
    let num_frames = (total.saturating_add(hop - 1) / hop).max(1);
    let inv_scale = 1.0f32 / fft_size as f32;

    for (fi, start) in (0..total).step_by(hop).enumerate() {
        for i in 0..fft_size {
            let idx = start + i;
            let w = hann[i];
            if idx < total {
                buf_l[i] = Complex::new(audio.left[idx] * w, 0.0);
                buf_r[i] = Complex::new(audio.right[idx] * w, 0.0);
            } else {
                buf_l[i] = Complex::new(0.0, 0.0);
                buf_r[i] = Complex::new(0.0, 0.0);
            }
        }

        fft_fwd.process(&mut buf_l);
        fft_fwd.process(&mut buf_r);

        for s in 0..6 {
            for c in &mut stem_l[s] {
                *c = Complex::new(0.0, 0.0);
            }
            for c in &mut stem_r[s] {
                *c = Complex::new(0.0, 0.0);
            }
        }

        // Compute spectral masks per bin (0:drums, 1:bass, 2:other, 3:vocals, 4:guitar, 5:piano)
        for b in 0..bins {
            let f = b as f32 * bin_hz;
            let cl = buf_l[b];
            let cr = buf_r[b];
            let mid = (cl + cr) * 0.5;
            let side = (cl - cr) * 0.5;
            let mag = (cl.norm() + cr.norm()) * 0.5;

            // Temporal harmonic smoothing vs percussive transient flux
            let prev = smooth_mag[b];
            smooth_mag[b] = prev * 0.72 + mag * 0.28;
            let percussive_ratio = if mag > 1e-6 {
                ((mag - prev).max(0.0) / mag).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let mid_e = mid.norm_sqr();
            let side_e = side.norm_sqr();
            let center_ratio = (mid_e / (mid_e + side_e + 1e-9)).clamp(0.0, 1.0);

            // Soft frequency weights
            let mut w = [0.0f32; 6];
            // 0. Drums: strong percussive transients across kick (<140Hz), snare (180-1.5kHz), hihat (>5kHz)
            let drum_band = if f < 140.0 || f > 5200.0 { 1.0 } else { 0.65 };
            w[0] = (percussive_ratio * 1.45 * drum_band).clamp(0.0, 0.92);

            let harm = (1.0 - w[0]).max(0.08);
            if f < 210.0 {
                // 1. Bass dominates sub & low harmonic region
                let low_t = ((210.0 - f) / 140.0).clamp(0.0, 1.0);
                w[1] = harm * (0.55 + 0.40 * low_t);
                w[5] = harm * (1.0 - (0.55 + 0.40 * low_t)) * 0.65;
                w[4] = harm * (1.0 - (0.55 + 0.40 * low_t)) * 0.35;
            } else if f < 3400.0 {
                // Mid-range: Vocals (center-panned), Guitar (wider/rich mid), Piano (balanced), Other (sustained harmonic)
                let vocal_band = (-((f - 1050.0) / 1100.0).powi(2)).exp();
                w[3] = harm * center_ratio.powf(1.6) * (0.28 + 0.52 * vocal_band);
                w[4] = harm * (1.0 - center_ratio * 0.65) * 0.42;
                w[5] = harm * (0.24 + 0.16 * (1.0 - vocal_band));
                w[2] = (harm - w[3] - w[4] - w[5]).max(0.05);
            } else {
                // Upper harmonics: Other (strings/flute/synth air), Piano shimmer, Vocals air, Guitar presence
                w[2] = harm * 0.46;
                w[5] = harm * 0.24;
                w[4] = harm * 0.16;
                w[3] = harm * 0.14 * center_ratio;
            }

            // Normalize masks so stems sum cleanly back to original audio!
            let sum_w: f32 = w.iter().sum::<f32>().max(1e-6);
            for s in 0..6 {
                let m = w[s] / sum_w;
                stem_l[s][b] = cl * m;
                stem_r[s][b] = cr * m;
                if b > 0 && b < fft_size / 2 {
                    let mirror = fft_size - b;
                    stem_l[s][mirror] = buf_l[mirror] * m;
                    stem_r[s][mirror] = buf_r[mirror] * m;
                }
            }
        }

        for s in 0..6 {
            fft_inv.process(&mut stem_l[s]);
            fft_inv.process(&mut stem_r[s]);
            let end = (start + fft_size).min(total);
            for i in 0..(end - start) {
                let win = hann[i] * inv_scale;
                out_l[s][start + i] += stem_l[s][i].re * win;
                out_r[s][start + i] += stem_r[s][i].re * win;
            }
        }

        let end = (start + fft_size).min(total);
        for i in 0..(end - start) {
            norm_w[start + i] += hann[i] * hann[i];
        }

        if fi % 64 == 0 || fi + 1 == num_frames {
            let pct = 0.15 + 0.63 * ((fi + 1) as f32 / num_frames as f32);
            on_progress(
                pct,
                &format!("本地极速 6 轨频谱分离 ({}/{})...", fi + 1, num_frames),
            );
        }
    }

    for s in 0..6 {
        for i in 0..total {
            let w = norm_w[i].max(1e-4);
            out_l[s][i] = (out_l[s][i] / w).clamp(-1.0, 1.0);
            out_r[s][i] = (out_r[s][i] / w).clamp(-1.0, 1.0);
        }
    }

    write_and_pack_stems(out_dir, &out_l, &out_r, "fast_dsp", "Rust Fast DSP")
}

fn write_and_pack_stems(
    out_dir: &Path,
    out_l: &[Vec<f32>],
    out_r: &[Vec<f32>],
    mode: &str,
    accelerator: &str,
) -> Result<SeparatedStems> {
    let names = ["drums", "bass", "other", "vocals", "guitar", "piano"];
    let mut path_strings = Vec::with_capacity(6);
    for (idx, name) in names.iter().enumerate() {
        let wav_path = out_dir.join(format!("{name}.wav"));
        write_stereo_wav(&wav_path, &out_l[idx], &out_r[idx], 44100)?;
        path_strings.push(wav_path.to_string_lossy().to_string());
    }

    let to_mono = |l: &[f32], r: &[f32]| -> Vec<f32> {
        l.iter().zip(r.iter()).map(|(a, b)| (a + b) * 0.5).collect()
    };

    Ok(SeparatedStems {
        drums: to_mono(&out_l[0], &out_r[0]),
        bass: to_mono(&out_l[1], &out_r[1]),
        other: to_mono(&out_l[2], &out_r[2]),
        vocals: to_mono(&out_l[3], &out_r[3]),
        guitar: to_mono(&out_l[4], &out_r[4]),
        piano: to_mono(&out_l[5], &out_r[5]),
        paths: StemPaths {
            drums: path_strings[0].clone(),
            bass: path_strings[1].clone(),
            other: path_strings[2].clone(),
            vocals: path_strings[3].clone(),
            guitar: path_strings[4].clone(),
            piano: path_strings[5].clone(),
        },
        mode: mode.to_string(),
        accelerator: accelerator.to_string(),
    })
}
