use anyhow::{anyhow, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::path::Path;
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
    pub fn medium_load_mobile() -> Self {
        let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let half = (cores / 2).clamp(2, 4);
        Self {
            max_threads: half,
            chunk_cooldown_ms: if cfg!(any(target_os = "android", target_os = "ios")) { 45 } else { 0 },
            overlap_ratio: 0.15,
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
}

pub fn separate_with_htdemucs_6s<F>(
    model_path: &Path,
    audio: &DecodedStereoAudio,
    out_dir: &Path,
    profile: ThermalProfile,
    mut on_progress: F,
) -> Result<SeparatedStems>
where
    F: FnMut(f32, &str),
{
    on_progress(0.10, "正在初始化本地 ONNX 硬件加速引擎（中负载温控模式）...");

    let mut session = Session::builder()
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(profile.max_threads)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(model_path)
        .map_err(|e| anyhow!("{e}"))?;

    let total = audio.left.len();
    let seg_len: usize = 343_980;
    let overlap = ((seg_len as f32) * profile.overlap_ratio) as usize;
    let hop = seg_len - overlap;

    let mut out_l = vec![vec![0.0f32; total]; 6];
    let mut out_r = vec![vec![0.0f32; total]; 6];
    let mut weight = vec![0.0f32; total];

    let mut win = vec![1.0f32; seg_len];
    for i in 0..overlap {
        let ramp = i as f32 / overlap as f32;
        win[i] = ramp;
        win[seg_len - 1 - i] = ramp;
    }

    let num_chunks = total.div_ceil(hop).max(1);
    for (ci, start) in (0..total).step_by(hop).enumerate() {
        let end = (start + seg_len).min(total);
        let len = end - start;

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

        for stem_idx in 0..6 {
            let base_l = (stem_idx * 2) * seg_len;
            let base_r = (stem_idx * 2 + 1) * seg_len;
            for i in 0..len {
                let w = win[i];
                out_l[stem_idx][start + i] += flat[base_l + i] * w;
                out_r[stem_idx][start + i] += flat[base_r + i] * w;
            }
        }
        for i in 0..len {
            weight[start + i] += win[i];
        }

        let pct = 0.12 + 0.68 * ((ci + 1) as f32 / num_chunks as f32);
        on_progress(
            pct,
            &format!("正在 AI 6 轨分离 ({}/{})，中负载温控运行中...", ci + 1, num_chunks),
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
    })
}
