mod audio_decode;
mod cache;
mod separator;
mod synth;
mod transcriber;

use cache::{
    clear_song_cache, compute_fast_file_hash, list_cached_songs, load_cached_result,
    save_cached_result, song_cache_dir, AnalysisResult, CachedSongSummary, CACHE_SCHEMA_VERSION,
};
use separator::{
    find_ort_dylib, preferred_accelerator_name, separate_with_fast_dsp, separate_with_htdemucs_6s,
    ThermalProfile,
};
use serde::Serialize;
use std::path::PathBuf;
use synth::{OfflineSf2Synth, SynthRenderSong};
use tauri::{AppHandle, Emitter, Manager};

#[derive(Clone, Serialize)]
struct ProgressPayload {
    progress: f32,
    message: String,
}

#[derive(Clone, Serialize)]
struct RuntimeStatus {
    has_model: bool,
    model_path: String,
    has_basic_pitch: bool,
    has_ort_lib: bool,
    has_ffmpeg: bool,
    platform: String,
    preferred_accelerator: String,
    cached_songs_count: usize,
}

fn resolve_basic_pitch_path(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(cache_root) = app.path().app_cache_dir() {
        let p = cache_root.join("basic_pitch_nmp.onnx");
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        let p = res_dir.join("resources/models/basic_pitch_nmp.onnx");
        if p.exists() {
            return Some(p);
        }
    }
    for rel in [
        "src-tauri/resources/models/basic_pitch_nmp.onnx",
        "resources/models/basic_pitch_nmp.onnx",
        "public/models/basic_pitch_nmp.onnx",
    ] {
        let p = PathBuf::from(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn resolve_model_and_search_dirs(app: &AppHandle) -> Result<(PathBuf, Vec<PathBuf>), String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let mut search_dirs = vec![cache_root.clone()];

    if let Ok(app_data) = app.path().app_data_dir() {
        search_dirs.push(app_data);
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        search_dirs.push(res_dir.clone());
        let res_models = res_dir.join("resources/models/htdemucs_6s.onnx");
        let cached_model = cache_root.join("htdemucs_6s.onnx");
        if cached_model.exists() {
            return Ok((cached_model, search_dirs));
        }
        if res_models.exists() {
            return Ok((res_models, search_dirs));
        }
        let dev_model = PathBuf::from("src-tauri/resources/models/htdemucs_6s.onnx");
        if dev_model.exists() {
            return Ok((dev_model, search_dirs));
        }
        let pub_model = PathBuf::from("public/models/htdemucs_6s.onnx");
        if pub_model.exists() {
            return Ok((pub_model, search_dirs));
        }
        return Ok((cached_model, search_dirs));
    }

    Ok((cache_root.join("htdemucs_6s.onnx"), search_dirs))
}

#[tauri::command]
fn get_runtime_status(app: AppHandle) -> Result<RuntimeStatus, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let (model_path, search_dirs) = resolve_model_and_search_dirs(&app)?;
    let has_ort_lib = find_ort_dylib(&search_dirs).is_some()
        || cfg!(any(target_os = "android", target_os = "ios"));
    let cached_songs_count = list_cached_songs(&cache_root).len();

    Ok(RuntimeStatus {
        has_model: model_path.exists(),
        model_path: model_path.to_string_lossy().to_string(),
        has_basic_pitch: resolve_basic_pitch_path(&app).is_some(),
        has_ort_lib,
        has_ffmpeg: audio_decode::check_ffmpeg_available(),
        platform: std::env::consts::OS.to_string(),
        preferred_accelerator: preferred_accelerator_name().to_string(),
        cached_songs_count,
    })
}

#[tauri::command]
fn get_cached_songs(app: AppHandle) -> Result<Vec<CachedSongSummary>, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    Ok(list_cached_songs(&cache_root))
}

#[tauri::command]
fn load_cached_song(app: AppHandle, song_hash: String) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    load_cached_result(&cache_root, &song_hash)
        .ok_or_else(|| "缓存文件已失效或已被清理".to_string())
}

#[tauri::command]
fn clear_cache(app: AppHandle) -> Result<u64, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    clear_song_cache(&cache_root).map_err(|e| e.to_string())
}

#[tauri::command]
fn import_model_file(app: AppHandle, source_path: String) -> Result<String, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&cache_root).map_err(|e| e.to_string())?;
    let dst = cache_root.join("htdemucs_6s.onnx");
    std::fs::copy(&source_path, &dst).map_err(|e| format!("复制模型失败: {e}"))?;
    Ok(dst.to_string_lossy().to_string())
}

#[tauri::command]
async fn render_midi_with_sf2(
    app: AppHandle,
    sf2_path: String,
    song: SynthRenderSong,
) -> Result<String, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || -> Result<String, String> {
        let out_dir = cache_root.join("sf2_renders");
        std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
        let out_wav = out_dir.join("rendered_band.wav");
        let mut synth =
            OfflineSf2Synth::load(std::path::Path::new(&sf2_path), 44100).map_err(|e| e.to_string())?;
        synth.setup_9_instrument_band();
        synth
            .render_song_to_wav(&song, &out_wav)
            .map_err(|e| e.to_string())?;
        Ok(out_wav.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn analyze_media_file(
    app: AppHandle,
    file_path: String,
    engine_mode: Option<String>,
    thermal_mode: Option<String>,
    display_title: Option<String>,
) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let path = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&file_path)
    };

    let (model_path, search_dirs) = resolve_model_and_search_dirs(&app)?;
    let requested_engine = engine_mode.unwrap_or_else(|| "auto".into());
    let thermal = thermal_mode.unwrap_or_else(|| "balanced".into());

    let prefer_ai = match requested_engine.as_str() {
        "fast_dsp" => false,
        "ai" => true,
        _ => model_path.exists(),
    };

    let base_hash = compute_fast_file_hash(&path).map_err(|e| e.to_string())?;
    let primary_key = format!(
        "{}_{}",
        base_hash,
        if prefer_ai { "ai6s" } else { "dsp6s" }
    );

    // 1. Instant 0-CPU playback if already analyzed before!
    if let Some(cached) = load_cached_result(&cache_root, &primary_key) {
        let _ = app.emit(
            "analysis-progress",
            ProgressPayload {
                progress: 1.0,
                message: "命中本地缓存，0 秒直接开播！".into(),
            },
        );
        return Ok(cached);
    }

    let title = display_title.unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("本地曲目")
            .to_string()
    });

    let bp_model_path = resolve_basic_pitch_path(&app);
    let app_clone = app.clone();

    tauri::async_runtime::spawn_blocking(move || -> Result<AnalysisResult, String> {
        let emit_p = |p: f32, msg: &str| {
            let _ = app_clone.emit(
                "analysis-progress",
                ProgressPayload {
                    progress: p,
                    message: msg.to_string(),
                },
            );
        };

        emit_p(0.04, "正在本地解封装音视频并 Lanczos 重采样至 44.1kHz...");
        let audio =
            audio_decode::decode_media_to_44100_stereo(&path).map_err(|e| e.to_string())?;
        let duration = audio.left.len() as f32 / audio.sample_rate as f32;

        let profile = ThermalProfile::from_name(&thermal);

        // Try AI 6-stem first when requested/available; automatically fall back to Fast DSP in "auto" mode!
        let (stems, final_cache_key) = if prefer_ai {
            let ai_dir = song_cache_dir(&cache_root, &format!("{base_hash}_ai6s"));
            std::fs::create_dir_all(&ai_dir).map_err(|e| e.to_string())?;
            if !model_path.exists() {
                if requested_engine == "ai" {
                    return Err(format!(
                        "未找到分轨模型：{}。请运行 npm run prepare:models 或在设置中切换为「极速 DSP 模式」。",
                        model_path.display()
                    ));
                }
                let dsp_key = format!("{base_hash}_dsp6s");
                let dsp_dir = song_cache_dir(&cache_root, &dsp_key);
                std::fs::create_dir_all(&dsp_dir).map_err(|e| e.to_string())?;
                emit_p(0.10, "未检测到 AI 模型，自动切换极速多频段 DSP 6轨引擎...");
                let s = separate_with_fast_dsp(&audio, &dsp_dir, |p, m| emit_p(p, m))
                    .map_err(|e| e.to_string())?;
                (s, dsp_key)
            } else {
                match separate_with_htdemucs_6s(
                    &model_path,
                    &search_dirs,
                    &audio,
                    &ai_dir,
                    profile,
                    |p, m| emit_p(p, m),
                ) {
                    Ok(s) => (s, format!("{base_hash}_ai6s")),
                    Err(ai_err) if requested_engine == "auto" => {
                        let dsp_key = format!("{base_hash}_dsp6s");
                        let dsp_dir = song_cache_dir(&cache_root, &dsp_key);
                        std::fs::create_dir_all(&dsp_dir).map_err(|e| e.to_string())?;
                        emit_p(
                            0.12,
                            &format!(
                                "ONNX 运行时不可用（{ai_err}），已自动回退极速本地 DSP 6轨引擎..."
                            ),
                        );
                        let s = separate_with_fast_dsp(&audio, &dsp_dir, |p, m| emit_p(p, m))
                            .map_err(|e| e.to_string())?;
                        (s, dsp_key)
                    }
                    Err(ai_err) => return Err(ai_err.to_string()),
                }
            }
        } else {
            let dsp_key = format!("{base_hash}_dsp6s");
            let dsp_dir = song_cache_dir(&cache_root, &dsp_key);
            std::fs::create_dir_all(&dsp_dir).map_err(|e| e.to_string())?;
            let s = separate_with_fast_dsp(&audio, &dsp_dir, |p, m| emit_p(p, m))
                .map_err(|e| e.to_string())?;
            (s, dsp_key)
        };

        // Prefer Spotify Basic Pitch (225KB neural CNN) for clean harmonic transcription; fall back to 8192-pt FFT if unavailable!
        let mut bp_session = bp_model_path.as_deref().and_then(|bp_path| {
            transcriber::BasicPitchSession::load(bp_path, &search_dirs, profile).ok()
        });

        let (piano, guitar, bass, vocals, other_split, accel_suffix) = if let Some(bp) =
            bp_session.as_mut()
        {
            emit_p(
                0.82,
                &format!("正在使用 Basic Pitch 神经网络（{}）高精度提取 9 乐器音符...", bp.accelerator),
            );
            let piano = bp
                .transcribe_stem(&stems.piano, 36, 96, 0.50, 0.34, 6)
                .unwrap_or_else(|_| transcriber::transcribe_clean_stem(&stems.piano, 36, 96, 6, false, false));
            emit_p(0.86, "Basic Pitch 神经网络：正在提取电吉他与贝斯音符...");
            let guitar = bp
                .transcribe_stem(&stems.guitar, 40, 84, 0.52, 0.36, 4)
                .unwrap_or_else(|_| transcriber::transcribe_clean_stem(&stems.guitar, 40, 84, 4, true, false));
            let bass = bp
                .transcribe_stem(&stems.bass, 28, 60, 0.48, 0.34, 2)
                .unwrap_or_else(|_| transcriber::transcribe_clean_stem(&stems.bass, 28, 60, 2, false, false));
            emit_p(0.91, "Basic Pitch 神经网络：正在提取人声、弦乐、铜管、木管与合成器...");
            let vocals = bp
                .transcribe_stem(&stems.vocals, 48, 88, 0.48, 0.34, 2)
                .unwrap_or_else(|_| transcriber::transcribe_clean_stem(&stems.vocals, 48, 88, 2, false, true));
            let other_notes = bp
                .transcribe_stem(&stems.other, 45, 96, 0.50, 0.35, 6)
                .unwrap_or_default();
            let other_split = if !other_notes.is_empty() {
                transcriber::classify_other_notes_by_timbre(&stems.other, other_notes)
            } else {
                transcriber::split_other_stem_into_4_instruments(&stems.other)
            };
            (piano, guitar, bass, vocals, other_split, " + BasicPitch")
        } else {
            emit_p(
                0.82,
                "正在高精度提取 9 大乐器音符（钢琴/吉他/贝斯/人声/弦乐/铜管/木管/合成器/7件套鼓）...",
            );
            let piano = transcriber::transcribe_clean_stem(&stems.piano, 36, 96, 6, false, false);
            let guitar = transcriber::transcribe_clean_stem(&stems.guitar, 40, 84, 4, true, false);
            let bass = transcriber::transcribe_clean_stem(&stems.bass, 28, 60, 2, false, false);
            let vocals = transcriber::transcribe_clean_stem(&stems.vocals, 48, 88, 2, false, true);
            let other_split = transcriber::split_other_stem_into_4_instruments(&stems.other);
            (piano, guitar, bass, vocals, other_split, "")
        };

        let drums = transcriber::extract_drum_events(&stems.drums);
        let bpm = transcriber::estimate_bpm(&drums, &stems.drums);

        let result = AnalysisResult {
            schema_version: CACHE_SCHEMA_VERSION,
            song_hash: final_cache_key,
            title,
            duration,
            bpm,
            mode: stems.mode,
            accelerator: format!("{}{}", stems.accelerator, accel_suffix),
            stems: stems.paths,
            piano,
            guitar,
            bass,
            vocals,
            strings: other_split.strings,
            brass: other_split.brass,
            woodwind: other_split.woodwind,
            synth: other_split.synth,
            drums,
        };
        save_cached_result(&cache_root, &result).map_err(|e| e.to_string())?;
        emit_p(1.0, "9 乐器解析完成并已写入本地缓存！");
        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// CLI/integration helper to test decode -> 6-stem separation -> 9-instrument transcription on any local file
pub fn debug_decode_and_analyze(
    input_path: &std::path::Path,
    out_dir: &std::path::Path,
) -> Result<String, String> {
    use std::time::Instant;
    let t0 = Instant::now();
    let audio = audio_decode::decode_media_to_44100_stereo(input_path).map_err(|e| e.to_string())?;
    let decode_s = t0.elapsed().as_secs_f32();
    let duration = audio.left.len() as f32 / audio.sample_rate as f32;
    let peak_l = audio.left.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    let peak_r = audio.right.iter().fold(0.0f32, |a, &b| a.max(b.abs()));

    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let t1 = Instant::now();
    let stems = separator::separate_with_fast_dsp(&audio, out_dir, |_p, _m| {})
        .map_err(|e| e.to_string())?;
    let sep_s = t1.elapsed().as_secs_f32();

    let t2 = Instant::now();
    let search_dirs = vec![
        PathBuf::from("src-tauri/resources/ort"),
        PathBuf::from("resources/ort"),
    ];
    let bp_path = PathBuf::from("src-tauri/resources/models/basic_pitch_nmp.onnx");
    let mut bp_session = if bp_path.exists() {
        transcriber::BasicPitchSession::load(&bp_path, &search_dirs, ThermalProfile::from_name("balanced")).ok()
    } else {
        None
    };

    let (transcriber_name, piano, guitar, bass, vocals, other_split) = if let Some(bp) = bp_session.as_mut() {
        let piano = bp.transcribe_stem(&stems.piano, 36, 96, 0.50, 0.34, 6).map_err(|e| e.to_string())?;
        let guitar = bp.transcribe_stem(&stems.guitar, 40, 84, 0.52, 0.36, 4).map_err(|e| e.to_string())?;
        let bass = bp.transcribe_stem(&stems.bass, 28, 60, 0.48, 0.34, 2).map_err(|e| e.to_string())?;
        let vocals = bp.transcribe_stem(&stems.vocals, 48, 88, 0.48, 0.34, 2).map_err(|e| e.to_string())?;
        let other_notes = bp.transcribe_stem(&stems.other, 45, 96, 0.50, 0.35, 6).map_err(|e| e.to_string())?;
        let other_split = transcriber::classify_other_notes_by_timbre(&stems.other, other_notes);
        (format!("Spotify Basic Pitch ONNX ({})", bp.accelerator), piano, guitar, bass, vocals, other_split)
    } else {
        let piano = transcriber::transcribe_clean_stem(&stems.piano, 36, 96, 6, false, false);
        let guitar = transcriber::transcribe_clean_stem(&stems.guitar, 40, 84, 4, true, false);
        let bass = transcriber::transcribe_clean_stem(&stems.bass, 28, 60, 2, false, false);
        let vocals = transcriber::transcribe_clean_stem(&stems.vocals, 48, 88, 2, false, true);
        let other_split = transcriber::split_other_stem_into_4_instruments(&stems.other);
        ("8192-pt FFT Fallback".to_string(), piano, guitar, bass, vocals, other_split)
    };
    let drums = transcriber::extract_drum_events(&stems.drums);
    let bpm = transcriber::estimate_bpm(&drums, &stems.drums);
    let tr_s = t2.elapsed().as_secs_f32();

    let mut drum_breakdown = std::collections::BTreeMap::<&str, usize>::new();
    for d in &drums {
        *drum_breakdown.entry(d.kind.as_str()).or_insert(0) += 1;
    }

    Ok(format!(
        "=== Decode & Analysis Report ===\n\
         Input: {}\n\
         Duration: {:.2}s ({} stereo samples @ {}Hz, peak L={:.3}, R={:.3})\n\
         Transcriber: {}\n\
         Timings: decode={:.2}s | fast_dsp_6stems={:.2}s | transcribe_9inst={:.2}s\n\
         Estimated BPM: {:.0}\n\
         Note counts (9 instruments):\n\
           - Piano:    {}\n\
           - Guitar:   {}\n\
           - Bass:     {}\n\
           - Vocals:   {}\n\
           - Strings:  {}\n\
           - Brass:    {}\n\
           - Woodwind: {}\n\
           - Synth:    {}\n\
           - Drums:    {} ({:?})\n\
         Stems saved to: {}",
        input_path.display(),
        duration,
        audio.left.len(),
        audio.sample_rate,
        peak_l,
        peak_r,
        transcriber_name,
        decode_s,
        sep_s,
        tr_s,
        bpm,
        piano.len(),
        guitar.len(),
        bass.len(),
        vocals.len(),
        other_split.strings.len(),
        other_split.brass.len(),
        other_split.woodwind.len(),
        other_split.synth.len(),
        drums.len(),
        drum_breakdown,
        out_dir.display()
    ))
}

/// CLI/integration helper to verify ORT 1.22.x dynamic loading + hardware EP + ONNX tensor I/O metadata
pub fn debug_inspect_onnx_model(model_path: &std::path::Path) -> Result<String, String> {
    let search_dirs = vec![
        PathBuf::from("src-tauri/resources/ort"),
        PathBuf::from("resources/ort"),
    ];
    let init_info = separator::ensure_ort_initialized(&search_dirs).map_err(|e| e.to_string())?;
    let profile = ThermalProfile::from_name("balanced");
    let (session, accel) =
        separator::build_ort_session(model_path, profile).map_err(|e| e.to_string())?;

    let mut out = format!("ORT init: {init_info}\nAccelerator: {accel}\nInputs:\n");
    for inp in &session.inputs {
        out.push_str(&format!("  - {} : {:?}\n", inp.name, inp.input_type));
    }
    out.push_str("Outputs:\n");
    for o in &session.outputs {
        out.push_str(&format!("  - {} : {:?}\n", o.name, o.output_type));
    }
    Ok(out)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .invoke_handler(tauri::generate_handler![
            analyze_media_file,
            get_runtime_status,
            get_cached_songs,
            load_cached_song,
            clear_cache,
            import_model_file,
            render_midi_with_sf2
        ])
        .run(tauri::generate_context!())
        .expect("error while running AeroStage 3D Tauri application");
}
