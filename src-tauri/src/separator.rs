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
        let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(6);
        let is_mobile = cfg!(any(target_os = "android", target_os = "ios"));
        match name {
            "eco" => Self {
                max_threads: if is_mobile {
                    (cores / 2).clamp(3, 4)
                } else {
                    (cores / 3).clamp(2, 4)
                },
                chunk_cooldown_ms: if is_mobile { 10 } else { 0 },
                overlap_ratio: 0.05,
            },
            "performance" => Self {
                max_threads: if is_mobile {
                    cores.clamp(4, 6)
                } else {
                    cores.clamp(6, 12)
                },
                chunk_cooldown_ms: 0,
                overlap_ratio: 0.05,
            },
            _ => Self {
                // "balanced": mobile 4–6 threads (ARM XNNPACK); desktop 6–10 threads
                max_threads: if is_mobile {
                    ((cores * 3) / 4).clamp(4, 6)
                } else {
                    ((cores * 3) / 4).clamp(6, 10)
                },
                chunk_cooldown_ms: if is_mobile { 5 } else { 0 },
                overlap_ratio: 0.05,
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
        "XNNPACK (ARM NEON)"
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

pub fn build_ort_session_cpu(
    model_path: &Path,
    profile: ThermalProfile,
) -> Result<(Session, String)> {
    use ort::execution_providers::CPUExecutionProvider;
    let session = Session::builder()
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(profile.max_threads)
        .map_err(|e| anyhow!("{e}"))?
        .with_execution_providers([CPUExecutionProvider::default().build()])
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(model_path)
        .map_err(|e| anyhow!("ONNX CPU 模型加载失败: {e}"))?;
    Ok((session, "CPU".to_string()))
}

pub fn build_ort_session(
    model_path: &Path,
    profile: ThermalProfile,
) -> Result<(Session, String)> {
    if std::env::var("AEROSTAGE_ORT_CPU").as_deref() == Ok("1") {
        return build_ort_session_cpu(model_path, profile);
    }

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
        let dml_device = std::env::var("AEROSTAGE_DML_DEVICE")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        // Disable DirectML graph fusion (`ep.dml.disable_graph_fusion=1`) to prevent
        // `DmlFusedNode_0_0` / `0x887A0006 DXGI_ERROR_DEVICE_HUNG` TDR crashes on complex
        // FP16 Demucs STFT/Transformer graphs while keeping full DX12 GPU acceleration.
        match builder
            .with_memory_pattern(false)
            .and_then(|b| b.with_parallel_execution(false))
            .and_then(|b| b.with_config_entry("ep.dml.disable_graph_fusion", "1"))
            .and_then(|b| {
                b.with_execution_providers([
                    DirectMLExecutionProvider::default()
                        .with_device_id(dml_device)
                        .build(),
                    CPUExecutionProvider::default().build(),
                ])
            }) {
            Ok(b) => {
                accelerator = format!("DirectML(GPU#{dml_device}) / CPU");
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
        use ort::execution_providers::{
            CPUExecutionProvider, NNAPIExecutionProvider, XNNPACKExecutionProvider,
        };
        use std::num::NonZeroUsize;

        let xnn_threads = NonZeroUsize::new(profile.max_threads.clamp(1, 8))
            .unwrap_or_else(|| NonZeroUsize::new(4).unwrap());
        let use_nnapi = std::env::var("AEROSTAGE_ANDROID_NNAPI").as_deref() == Ok("1");

        if use_nnapi {
            // Optional NNAPI mode: explicitly set NNAPI_FLAG_CPU_DISABLED (`with_disable_cpu(true)`)
            // so unsupported Demucs ops never silently fall back to slow `nnapi-reference`.
            match builder.with_execution_providers([
                NNAPIExecutionProvider::default()
                    .with_fp16(true)
                    .with_disable_cpu(true)
                    .build(),
                XNNPACKExecutionProvider::default()
                    .with_intra_op_num_threads(xnn_threads)
                    .build(),
                CPUExecutionProvider::default().build(),
            ]) {
                Ok(b) => {
                    accelerator = "NNAPI(NPU) + XNNPACK".to_string();
                    b
                }
                Err(_) => Session::builder()
                    .map_err(|e| anyhow!("{e}"))?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| anyhow!("{e}"))?
                    .with_intra_threads(profile.max_threads)
                    .map_err(|e| anyhow!("{e}"))?,
            }
        } else {
            // Default Android fast path: XNNPACK (ARM NEON) with dedicated threadpool,
            // disabling ORT intra-op spinning & setting session intra threads=1 to avoid thread contention.
            match builder
                .with_intra_op_spinning(false)
                .and_then(|b| b.with_intra_threads(1))
                .and_then(|b| {
                    b.with_execution_providers([
                        XNNPACKExecutionProvider::default()
                            .with_intra_op_num_threads(xnn_threads)
                            .build(),
                        CPUExecutionProvider::default().build(),
                    ])
                }) {
                Ok(b) => {
                    accelerator = format!("XNNPACK (ARM NEON · {}T)", xnn_threads.get());
                    b
                }
                Err(_) => Session::builder()
                    .map_err(|e| anyhow!("{e}"))?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| anyhow!("{e}"))?
                    .with_intra_threads(profile.max_threads)
                    .map_err(|e| anyhow!("{e}"))?,
            }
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

    // On Windows DirectML (DX12), `htdemucs_6s.onnx`'s 4096-pt ISTFT node (`/real_istft/ConvTranspose_1`)
    // triggers DX12 workspace OOM (0x8007000E) or WDDM GPU TDR hang (0x887A0006).
    // Route `htdemucs_6s` directly to multi-threaded ONNX CPU on Windows to avoid GPU flicker & double-loading
    // (while Basic Pitch still uses DirectML GPU, and RTX 4060 users get full CUDA FP16 via `gpu-server`).
    let (mut session, mut accelerator) = {
        #[cfg(target_os = "windows")]
        {
            if std::env::var("AEROSTAGE_FORCE_DML_DEMUCS").as_deref() == Ok("1") {
                build_ort_session(model_path, profile)?
            } else {
                on_progress(
                    0.11,
                    &format!(
                        "Windows 本地模式：已启用 ONNX CPU {} 线程优化执行 htdemucs_6s（避开 DX12 ISTFT 显存限制）...",
                        profile.max_threads
                    ),
                );
                build_ort_session_cpu(model_path, profile)?
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            build_ort_session(model_path, profile)?
        }
    };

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

        let build_input_vec = || {
            let mut input_vec = vec![0.0f32; 2 * seg_len];
            for i in 0..len {
                input_vec[i] = audio.left[start + i];
                input_vec[seg_len + i] = audio.right[start + i];
            }
            input_vec
        };

        let mut accumulate_flat = |flat: &[f32]| -> Result<()> {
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
            Ok(())
        };

        let mut need_cpu_fallback = false;
        {
            let input_tensor = Tensor::from_array(([1usize, 2, seg_len], build_input_vec()))
                .map_err(|e| anyhow!("{e}"))?;
            match session.run(ort::inputs![input_tensor]) {
                Ok(outputs) => {
                    let (_shape, flat) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| anyhow!("{e}"))?;
                    accumulate_flat(flat)?;
                }
                Err(_) if accelerator != "CPU" => {
                    need_cpu_fallback = true;
                }
                Err(e) => return Err(anyhow!("{e}")),
            }
        }
        if need_cpu_fallback {
            on_progress(
                0.12,
                "硬件 GPU/NPU 推理异常，已自动切换 ONNX CPU 多线程模式继续 AI 6 轨精分...",
            );
            let (cpu_sess, cpu_acc) = build_ort_session_cpu(model_path, profile)?;
            session = cpu_sess;
            accelerator = cpu_acc;
            let retry_tensor = Tensor::from_array(([1usize, 2, seg_len], build_input_vec()))
                .map_err(|e| anyhow!("{e}"))?;
            let outputs = session
                .run(ort::inputs![retry_tensor])
                .map_err(|e| anyhow!("{e}"))?;
            let (_shape, flat) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?;
            accumulate_flat(flat)?;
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

    // Post-separation Fix 1: Recover distorted guitar palm-mute/chord harmonics leaked into drums
    // via lightweight pure-Rust STFT HPSS in [120 Hz, 4500 Hz] with exact L/R energy conservation.
    // Guard: skip reflow if the original guitar stem is inactive (< -28 dB vs mix) so tom/snare
    // resonances never inject false guitar notes into guitar-less electronic or solo-piano tracks!
    let mix_p95 = crate::transcriber::compute_mix_p95_rms(&audio.left, &audio.right);
    let guitar_mono_probe: Vec<f32> = out_l[4]
        .iter()
        .zip(&out_r[4])
        .map(|(&l, &r)| 0.5 * (l + r))
        .collect();
    let guitar_p95 = crate::transcriber::compute_p95_window_rms(&guitar_mono_probe);
    if guitar_p95 >= 0.002f32.max(mix_p95 * 10.0f32.powf(-28.0 / 20.0)) {
        on_progress(0.80, "正在执行鼓轨→电吉他谐波 HPSS 回流（能量守恒）...");
        // out_l / out_r indices: 0 = drums, 4 = guitar
        let (drums_slice_l, rest_l) = out_l.split_at_mut(1);
        let (drums_slice_r, rest_r) = out_r.split_at_mut(1);
        reflow_drums_harmonics_to_guitar(
            &mut drums_slice_l[0],
            &mut drums_slice_r[0],
            &mut rest_l[3], // index 4 in original out_l
            &mut rest_r[3], // index 4 in original out_r
            44100,
        );
    }

    write_and_pack_stems(out_dir, &out_l, &out_r, "htdemucs_6s", &accelerator)
}

#[inline]
fn median_f32(vals: &mut [f32]) -> f32 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    vals[mid]
}

/// Pure-Rust lightweight STFT Harmonic-Percussive Source Separation (HPSS) on the drums stem:
/// Extracts sustained harmonic energy in 120 Hz – 4500 Hz (e.g. heavy distorted guitar palm-mutes/chords
/// misrouted into drums by htdemucs_6s), subtracts it from `drums`, and adds it identically to `guitar`.
/// Guarantees strict stereo sample-by-sample energy conservation:
///   drums_new[i] + guitar_new[i] == drums_old[i] + guitar_old[i]  (for both L and R).
pub fn reflow_drums_harmonics_to_guitar(
    drums_l: &mut [f32],
    drums_r: &mut [f32],
    guitar_l: &mut [f32],
    guitar_r: &mut [f32],
    sample_rate: u32,
) {
    let total = drums_l
        .len()
        .min(drums_r.len())
        .min(guitar_l.len())
        .min(guitar_r.len());
    const FFT_SIZE: usize = 2048;
    const HOP: usize = 512; // 75% overlap (~11.6ms/frame), exact Hann^2 COLA
    const BINS: usize = FFT_SIZE / 2 + 1;
    const TIME_WIN: usize = 13; // ~151ms temporal median: captures 8th/16th guitar chugs while staying 4x longer than drum attacks
    const TIME_HALF: usize = TIME_WIN / 2;
    const FREQ_HALF: usize = 10; // 21 bins (~452 Hz) frequency median for clean broadband percussive estimate
    const BETA: f32 = 1.10; // Balanced margin: recovers distorted guitar harmonics without dulling crisp drum attacks

    if total < FFT_SIZE {
        return;
    }

    let sr = sample_rate.max(8000) as f32;
    let bin_hz = sr / FFT_SIZE as f32;

    // Smooth raised-cosine bandpass weights covering 120 Hz – 4500 Hz (0 outside 100 Hz – 4800 Hz)
    let mut band_w = vec![0.0f32; BINS];
    let mut active_min_bin = BINS;
    let mut active_max_bin = 0usize;
    for b in 0..BINS {
        let f = b as f32 * bin_hz;
        let w = if f <= 100.0 || f >= 4800.0 {
            0.0
        } else if f < 135.0 {
            let t = (f - 100.0) / 35.0;
            0.5 - 0.5 * (std::f32::consts::PI * t).cos()
        } else if f > 4200.0 {
            let t = (4800.0 - f) / 600.0;
            0.5 - 0.5 * (std::f32::consts::PI * t).cos()
        } else {
            1.0
        };
        band_w[b] = w;
        if w > 0.0 {
            active_min_bin = active_min_bin.min(b);
            active_max_bin = active_max_bin.max(b);
        }
    }
    if active_min_bin > active_max_bin {
        return;
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(FFT_SIZE);
    let fft_inv = planner.plan_fft_inverse(FFT_SIZE);
    let inv_scale = 1.0f32 / FFT_SIZE as f32;

    let hann: Vec<f32> = (0..FFT_SIZE)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / FFT_SIZE as f32).cos()))
        .collect();

    let num_frames = total.div_ceil(HOP);
    // Sliding ring buffer holding only TIME_WIN frames (~350 KB total RAM!)
    let mut ring_l: Vec<Vec<Complex<f32>>> = vec![vec![Complex::new(0.0, 0.0); BINS]; TIME_WIN];
    let mut ring_r: Vec<Vec<Complex<f32>>> = vec![vec![Complex::new(0.0, 0.0); BINS]; TIME_WIN];
    let mut ring_mag: Vec<Vec<f32>> = vec![vec![0.0f32; BINS]; TIME_WIN];
    let mut ring_frame_idx: Vec<usize> = vec![usize::MAX; TIME_WIN];

    let mut fft_l = vec![Complex::new(0.0f32, 0.0f32); FFT_SIZE];
    let mut fft_r = vec![Complex::new(0.0f32, 0.0f32); FFT_SIZE];
    let mut harm_l = vec![0.0f32; total];
    let mut harm_r = vec![0.0f32; total];
    let mut norm_w = vec![0.0f32; total];

    let mut t_scratch = [0.0f32; TIME_WIN];
    let mut f_scratch = [0.0f32; 2 * FREQ_HALF + 1];

    let compute_frame = |fi: usize,
                         slot: usize,
                         ring_l: &mut [Vec<Complex<f32>>],
                         ring_r: &mut [Vec<Complex<f32>>],
                         ring_mag: &mut [Vec<f32>],
                         ring_frame_idx: &mut [usize],
                         fft_l: &mut [Complex<f32>],
                         fft_r: &mut [Complex<f32>]| {
        let start = fi * HOP;
        for i in 0..FFT_SIZE {
            let idx = start + i;
            let w = hann[i];
            if idx < total {
                fft_l[i] = Complex::new(drums_l[idx] * w, 0.0);
                fft_r[i] = Complex::new(drums_r[idx] * w, 0.0);
            } else {
                fft_l[i] = Complex::new(0.0, 0.0);
                fft_r[i] = Complex::new(0.0, 0.0);
            }
        }
        fft_fwd.process(fft_l);
        fft_fwd.process(fft_r);
        for b in 0..BINS {
            ring_l[slot][b] = fft_l[b];
            ring_r[slot][b] = fft_r[b];
            ring_mag[slot][b] = 0.5 * (fft_l[b].norm() + fft_r[b].norm());
        }
        ring_frame_idx[slot] = fi;
    };

    // Pre-fill initial lookahead frames
    let init_fill = (TIME_HALF + 1).min(num_frames);
    for fi in 0..init_fill {
        let slot = fi % TIME_WIN;
        compute_frame(
            fi,
            slot,
            &mut ring_l,
            &mut ring_r,
            &mut ring_mag,
            &mut ring_frame_idx,
            &mut fft_l,
            &mut fft_r,
        );
    }

    for center_fi in 0..num_frames {
        // Compute newly entering lookahead frame if in range
        let ahead_fi = center_fi + TIME_HALF;
        if ahead_fi < num_frames && ring_frame_idx[ahead_fi % TIME_WIN] != ahead_fi {
            compute_frame(
                ahead_fi,
                ahead_fi % TIME_WIN,
                &mut ring_l,
                &mut ring_r,
                &mut ring_mag,
                &mut ring_frame_idx,
                &mut fft_l,
                &mut fft_r,
            );
        }

        let c_slot = center_fi % TIME_WIN;
        let t_lo = center_fi.saturating_sub(TIME_HALF);
        let t_hi = (center_fi + TIME_HALF).min(num_frames - 1);

        for c in fft_l.iter_mut() {
            *c = Complex::new(0.0, 0.0);
        }
        for c in fft_r.iter_mut() {
            *c = Complex::new(0.0, 0.0);
        }

        for b in active_min_bin..=active_max_bin {
            let bw = band_w[b];
            if bw <= 0.0 {
                continue;
            }
            // Temporal median -> sustained harmonic component
            let mut tc = 0usize;
            for tf in t_lo..=t_hi {
                t_scratch[tc] = ring_mag[tf % TIME_WIN][b];
                tc += 1;
            }
            let h = median_f32(&mut t_scratch[..tc]);

            // Frequency median -> broadband percussive component
            let b_lo = b.saturating_sub(FREQ_HALF);
            let b_hi = (b + FREQ_HALF).min(BINS - 1);
            let mut fc = 0usize;
            for bf in b_lo..=b_hi {
                f_scratch[fc] = ring_mag[c_slot][bf];
                fc += 1;
            }
            let p = median_f32(&mut f_scratch[..fc]);

            let h2 = h * h;
            let bp2 = (BETA * p) * (BETA * p);
            let mask = bw * (h2 / (h2 + bp2 + 1e-12));

            let cl = ring_l[c_slot][b] * mask;
            let cr = ring_r[c_slot][b] * mask;
            fft_l[b] = cl;
            fft_r[b] = cr;
            if b > 0 && b < FFT_SIZE / 2 {
                let mirror = FFT_SIZE - b;
                fft_l[mirror] = cl.conj();
                fft_r[mirror] = cr.conj();
            }
        }

        fft_inv.process(&mut fft_l);
        fft_inv.process(&mut fft_r);

        let start = center_fi * HOP;
        let end = (start + FFT_SIZE).min(total);
        for i in 0..(end - start) {
            let w = hann[i];
            let s = w * inv_scale;
            harm_l[start + i] += fft_l[i].re * s;
            harm_r[start + i] += fft_r[i].re * s;
            norm_w[start + i] += w * w;
        }
    }

    // Strictly energy-conserving stereo reflow: drums -= harm, guitar += harm
    for i in 0..total {
        let w = norm_w[i].max(1e-6);
        let hl = harm_l[i] / w;
        let hr = harm_r[i] / w;
        drums_l[i] -= hl;
        drums_r[i] -= hr;
        guitar_l[i] += hl;
        guitar_r[i] += hr;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpss_reflow_preserves_stereo_energy_and_recovers_guitar_harmonics() {
        let sr = 44100usize;
        let len = sr; // 1.0s
        let mut drums_l = vec![0.0f32; len];
        let mut drums_r = vec![0.0f32; len];
        let mut guitar_l = vec![0.0f32; len];
        let mut guitar_r = vec![0.0f32; len];

        // Inject a sustained 330Hz + 660Hz distorted guitar harmonic into drums + a sharp broadband click at 0.5s
        for i in 0..len {
            let t = i as f32 / sr as f32;
            let harmonic = 0.4 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
                + 0.25 * (2.0 * std::f32::consts::PI * 660.0 * t).sin();
            drums_l[i] = harmonic;
            drums_r[i] = harmonic * 0.8;
            guitar_l[i] = 0.1 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
            guitar_r[i] = -0.1 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
        }
        // Sharp percussive transient click at 0.5s
        for i in 0..24 {
            let v = if i % 2 == 0 { 0.9 } else { -0.9 };
            drums_l[sr / 2 + i] += v;
            drums_r[sr / 2 + i] += v;
        }

        let sum_l_before: Vec<f32> = drums_l.iter().zip(&guitar_l).map(|(a, b)| a + b).collect();
        let sum_r_before: Vec<f32> = drums_r.iter().zip(&guitar_r).map(|(a, b)| a + b).collect();
        let guitar_rms_before =
            (guitar_l.iter().map(|x| x * x).sum::<f32>() / len as f32).sqrt();

        reflow_drums_harmonics_to_guitar(
            &mut drums_l,
            &mut drums_r,
            &mut guitar_l,
            &mut guitar_r,
            sr as u32,
        );

        // 1. Exact L/R sample-by-sample energy conservation
        for i in 0..len {
            let diff_l = ((drums_l[i] + guitar_l[i]) - sum_l_before[i]).abs();
            let diff_r = ((drums_r[i] + guitar_r[i]) - sum_r_before[i]).abs();
            assert!(diff_l < 1e-5, "L conservation violated at {i}: {diff_l}");
            assert!(diff_r < 1e-5, "R conservation violated at {i}: {diff_r}");
        }

        // 2. Guitar gained substantial harmonic energy from drums
        let guitar_rms_after =
            (guitar_l.iter().map(|x| x * x).sum::<f32>() / len as f32).sqrt();
        assert!(
            guitar_rms_after > guitar_rms_before * 2.0,
            "expected guitar RMS to increase substantially: before={guitar_rms_before}, after={guitar_rms_after}"
        );
    }
}
