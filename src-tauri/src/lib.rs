mod audio_decode;
mod cache;
mod separator;
mod synth;
mod transcriber;

use cache::{compute_fast_file_hash, load_cached_result, save_cached_result, song_cache_dir, AnalysisResult};
use separator::{separate_with_htdemucs_6s, ThermalProfile};
use serde::Serialize;
use std::path::PathBuf;
use tauri::{AppHandle, Emitter, Manager};

#[derive(Clone, Serialize)]
struct ProgressPayload {
    progress: f32,
    message: String,
}

#[tauri::command]
async fn analyze_media_file(app: AppHandle, file_path: String) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let path = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&file_path)
    };
    let song_hash = compute_fast_file_hash(&path).map_err(|e| e.to_string())?;

    // 1. Instant 0-CPU playback if already analyzed before!
    if let Some(cached) = load_cached_result(&cache_root, &song_hash) {
        let _ = app.emit("analysis-progress", ProgressPayload {
            progress: 1.0,
            message: "命中本地缓存，0 秒直接开播！".into(),
        });
        return Ok(cached);
    }

    let app_clone = app.clone();
    let cached_model = cache_root.join("htdemucs_6s.onnx");
    let model_path = if cached_model.exists() {
        cached_model
    } else {
        app.path()
            .resource_dir()
            .map_err(|e| e.to_string())?
            .join("resources/models/htdemucs_6s.onnx")
    };

    // Run heavy audio decode + ONNX stem separation + transcription on blocking worker thread
    tauri::async_runtime::spawn_blocking(move || -> Result<AnalysisResult, String> {
        let emit_p = |p: f32, msg: &str| {
            let _ = app_clone.emit("analysis-progress", ProgressPayload {
                progress: p,
                message: msg.to_string(),
            });
        };

        emit_p(0.04, "正在本地解封装音视频并重采样至 44.1kHz...");
        let audio = audio_decode::decode_media_to_44100_stereo(&path).map_err(|e| e.to_string())?;
        let duration = audio.left.len() as f32 / audio.sample_rate as f32;
        let out_dir = song_cache_dir(&cache_root, &song_hash);
        std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

        if !model_path.exists() {
            return Err(format!(
                "未找到分轨模型文件：{}。请先运行 scripts/prepare_models.py 下载 htdemucs_6s.onnx",
                model_path.display()
            ));
        }

        let profile = ThermalProfile::medium_load_mobile();
        let stems = separate_with_htdemucs_6s(&model_path, &audio, &out_dir, profile, |p, m| emit_p(p, m))
            .map_err(|e| e.to_string())?;

        emit_p(0.84, "正在从 6 条干净分轨提取钢琴、电吉他、贝斯、弦乐、合成器与鼓点...");
        let piano = transcriber::transcribe_clean_stem(&stems.piano, 36, 96, 6, false);
        let guitar = transcriber::transcribe_clean_stem(&stems.guitar, 40, 84, 4, true);
        let bass = transcriber::transcribe_clean_stem(&stems.bass, 28, 58, 2, false);
        let strings = transcriber::transcribe_clean_stem(&stems.vocals, 48, 92, 3, false);
        let synth = transcriber::transcribe_clean_stem(&stems.other, 52, 96, 4, false);
        let drums = transcriber::extract_drum_events(&stems.drums);

        let result = AnalysisResult {
            song_hash,
            duration,
            mode: "htdemucs_6s".into(),
            stems: stems.paths,
            piano,
            guitar,
            bass,
            strings,
            synth,
            drums,
        };
        save_cached_result(&cache_root, &result).map_err(|e| e.to_string())?;
        emit_p(1.0, "解析完成并已写入本地缓存！");
        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .invoke_handler(tauri::generate_handler![analyze_media_file])
        .run(tauri::generate_context!())
        .expect("error while running AeroStage 3D Tauri application");
}
