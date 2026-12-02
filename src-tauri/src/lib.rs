pub mod audio_decode;
pub mod cache;
mod local_gpu_server;
mod model_pack;
pub mod native_audio;
mod remote_gpu;
mod resynth;
mod separator;
pub mod synth;
mod transcriber;

use cache::{
    clear_song_cache, compute_fast_file_hash, delete_cached_song as remove_cached_song_dir,
    list_cached_songs, load_cached_result, rename_cached_song as update_cached_song_title,
    save_cached_result, song_cache_dir, write_bytes_atomic, AnalysisResult, CachedSongSummary,
    DrumEvent, NoteEvent, RipxPartial, CACHE_SCHEMA_VERSION,
};
use separator::{
    find_ort_dylib, preferred_accelerator_name, separate_with_fast_dsp, separate_with_htdemucs_6s,
    SeparatedStems, ThermalProfile,
};
use serde::Serialize;
use std::path::{Path, PathBuf};
use synth::{
    render_sf2_tracks_cached, OfflineSf2Synth, Sf2TrackRenderResult, SynthRenderSong,
    TrackSf2Request,
};
use tauri::{AppHandle, Emitter, Manager};

#[derive(Clone, Serialize)]
struct ProgressPayload {
    task_id: String,
    stage: String,
    seq: u64,
    progress: f32,
    message: String,
}

fn infer_stage_from_progress(p: f32, msg: &str) -> &'static str {
    if msg.contains("缓存") && p >= 0.88 {
        return "commit_cache";
    }
    if p < 0.12 {
        "prepare_decode"
    } else if p < 0.68 {
        "separation"
    } else if p < 0.88 {
        "transcription"
    } else if p < 0.94 {
        "commit_cache"
    } else {
        "load_audio"
    }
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

struct TranscribedTracks {
    piano: Vec<NoteEvent>,
    guitar: Vec<NoteEvent>,
    bass: Vec<NoteEvent>,
    vocals: Vec<NoteEvent>,
    strings: Vec<NoteEvent>,
    brass: Vec<NoteEvent>,
    woodwind: Vec<NoteEvent>,
    synth: Vec<NoteEvent>,
    drums: Vec<DrumEvent>,
    ripx_partials: Vec<RipxPartial>,
    bpm: f32,
    beat_offset: f32,
    transcriber_tag: String,
    stem_rel_dbs: [(&'static str, f32, bool); 6],
}

/// Shared transcription + P95 active-window gating + 6-stem routing + articulation + cross-track dedup pipeline
/// used identically by both Tauri IPC (`analyze_media_file`) and CLI verification (`analyze_cli`).
fn run_transcription_pipeline<F>(
    mix_rms: f32,
    stems: &SeparatedStems,
    mut bp_session: Option<&mut transcriber::BasicPitchSession>,
    mut emit_p: F,
) -> TranscribedTracks
where
    F: FnMut(f32, &str),
{
    // Active-window 1-second P95 RMS gate (-26 dB instruments / -22.5 dB vocals)
    // + borderline threshold boost + per-stem dynamic frame silence gate (-42 dB for piano)
    let g_piano = transcriber::prepare_gated_stem_ex(&stems.piano, mix_rms, -26.0, -42.0, true);
    let g_guitar = transcriber::prepare_gated_stem_ex(&stems.guitar, mix_rms, -26.0, -34.0, true);
    let g_bass = transcriber::prepare_gated_stem_ex(&stems.bass, mix_rms, -26.0, -40.0, true);
    let g_vocals = transcriber::prepare_gated_stem_ex(&stems.vocals, mix_rms, -22.5, -40.0, false);
    let g_other = transcriber::prepare_gated_stem_ex(&stems.other, mix_rms, -26.0, -40.0, true);
    let g_drums = transcriber::prepare_gated_stem_ex(&stems.drums, mix_rms, -26.0, -40.0, true);

    let stem_rel_dbs = [
        ("drums", g_drums.rel_db, g_drums.is_silent),
        ("bass", g_bass.rel_db, g_bass.is_silent),
        ("guitar", g_guitar.rel_db, g_guitar.is_silent),
        ("piano", g_piano.rel_db, g_piano.is_silent),
        ("vocals", g_vocals.rel_db, g_vocals.is_silent),
        ("other", g_other.rel_db, g_other.is_silent),
    ];

    let transcribe_one = |bp: &mut Option<&mut transcriber::BasicPitchSession>,
                          gated: &transcriber::GatedStem,
                          min_m: u8,
                          max_m: u8,
                          base_onset: f32,
                          base_frame: f32,
                          poly: usize,
                          suppress_harm: bool,
                          vibrato: bool,
                          piano_strict: bool|
     -> Vec<NoteEvent> {
        if gated.is_silent || gated.audio.len() < 4096 {
            return Vec::new();
        }
        let onset = (base_onset + gated.thresh_boost).min(0.84);
        let frame = (base_frame + gated.thresh_boost * 0.85).min(0.74);
        if let Some(sess) = bp.as_deref_mut() {
            sess.transcribe_stem(&gated.audio, min_m, max_m, onset, frame, poly, piano_strict)
                .unwrap_or_else(|_| {
                    transcriber::transcribe_clean_stem(
                        &gated.audio,
                        min_m,
                        max_m,
                        poly,
                        suppress_harm,
                        vibrato,
                    )
                })
        } else {
            transcriber::transcribe_clean_stem(
                &gated.audio,
                min_m,
                max_m,
                poly,
                suppress_harm,
                vibrato,
            )
        }
    };

    let transcriber_tag = if let Some(sess) = bp_session.as_deref() {
        emit_p(
            0.82,
            &format!(
                "正在使用 Basic Pitch 神经网络（{}）+ P95 活跃窗口门限提取主干音轨...",
                sess.accelerator
            ),
        );
        format!(" + BasicPitch ({})", sess.accelerator)
    } else {
        emit_p(0.82, "正在执行 8192点 FFT + P95 活跃窗口门限音轨扒谱...");
        String::new()
    };

    // Transcribe the 5 harmonic/melodic physical stems.
    let (guitar_onset, guitar_frame) = if g_guitar.rel_db >= -13.0 {
        (0.37, 0.26)
    } else {
        (0.49, 0.34)
    };
    // Piano uses strict onset splitting (`piano_strict = true`) & full C1..G7 range for rapid strikes (e.g. Rush E)
    let mut piano = transcribe_one(
        &mut bp_session,
        &g_piano,
        24,
        103,
        0.40,
        0.27,
        8,
        false,
        false,
        true,
    );
    emit_p(0.86, "正在提取电吉他（含 HPSS 回流谐波）与贝斯音符...");
    let mut guitar = transcribe_one(
        &mut bp_session,
        &g_guitar,
        36,
        86,
        guitar_onset,
        guitar_frame,
        5,
        true,
        false,
        false,
    );
    let bass_raw = transcribe_one(
        &mut bp_session,
        &g_bass,
        28,
        60,
        0.46,
        0.32,
        2,
        false,
        false,
        false,
    );
    emit_p(0.90, "正在提取人声与合成器/弦乐铺底音符...");
    let vocals_raw = transcribe_one(
        &mut bp_session,
        &g_vocals,
        48,
        88,
        0.52,
        0.36,
        2,
        false,
        true,
        false,
    );
    let other_raw = transcribe_one(
        &mut bp_session,
        &g_other,
        33,
        96,
        0.42,
        0.30,
        6,
        false,
        false,
        false,
    );

    // Onset-aware articulation rules (preserve repeated guitar strums & repeated bass attacks!):
    piano = transcriber::enforce_piano_rearticulation_gap(piano, 0.014, 0.035);
    guitar = transcriber::merge_legato_notes_with_stem(guitar, &g_guitar.audio, 0.045, 0.065, true);
    let mut bass = transcriber::merge_legato_notes_with_stem(
        transcriber::suppress_bass_overtone_ghosts(bass_raw),
        &g_bass.audio,
        0.110,
        0.065,
        true,
    );
    let mut vocals = transcriber::merge_legato_notes_with_stem(vocals_raw, &g_vocals.audio, 0.115, 0.085, false);

    // Acoustic-cue routing for `other` -> `strings` vs `synth` (with honest `timbre_hint`)
    let mut other_split = transcriber::route_other_stem_notes_with_stem(other_raw, &g_other.audio);

    // Separate detector confidence from narrowband per-note physical harmonic loudness
    transcriber::calibrate_note_velocities_harmonic(&mut piano, &g_piano.audio);
    transcriber::calibrate_note_velocities_harmonic(&mut guitar, &g_guitar.audio);
    transcriber::calibrate_note_velocities_harmonic(&mut bass, &g_bass.audio);
    transcriber::calibrate_note_velocities_harmonic(&mut vocals, &g_vocals.audio);
    transcriber::calibrate_note_velocities_harmonic(&mut other_split.strings, &g_other.audio);
    transcriber::calibrate_note_velocities_harmonic(&mut other_split.synth, &g_other.audio);

    // Extract RipX harmonic partials first so strong continuous pitch sweeps / sirens (other -> synth)
    // and uncovered sliding/bending fundamentals (bass/guitar/vocals/piano) can be rescued cleanly!
    let mut ripx_partials =
        transcriber::extract_all_ripx_partials(&g_piano, &g_guitar, &g_bass, &g_vocals, &g_other);
    transcriber::promote_sweep_partials_to_synth_notes(&mut other_split.synth, &ripx_partials);
    transcriber::rescue_uncovered_strong_partials(&mut bass, &ripx_partials, "bass", 28, 56, 0.62, 0.22, 80);
    transcriber::rescue_uncovered_strong_partials(&mut guitar, &ripx_partials, "guitar", 36, 84, 0.64, 0.20, 80);
    transcriber::rescue_uncovered_strong_partials(&mut vocals, &ripx_partials, "vocals", 48, 86, 0.64, 0.22, 60);
    transcriber::rescue_uncovered_strong_partials(&mut piano, &ripx_partials, "piano", 24, 103, 0.66, 0.22, 60);

    // Second-pass bass overtone guard + monophonic legato trim & physical-energy guitar bleed filter
    bass = transcriber::enforce_bass_monophonic_legato(
        transcriber::suppress_bass_overtone_ghosts(bass),
        0.010,
        0.060,
    );
    guitar = transcriber::filter_low_energy_stem_bleed(guitar, &g_guitar.audio, -24.0, -30.0, 0.56, 0.35);

    // Cross-Track Same-Pitch Deduplication (50ms window across piano/guitar/synth/strings)
    emit_p(0.95, "正在执行钢琴回弹切分、跨轨去重与重拍鼓点动态映射...");
    transcriber::deduplicate_cross_track_notes(
        &mut piano,
        &mut guitar,
        &mut other_split.synth,
        &mut other_split.strings,
        &g_piano.audio,
        &g_guitar.audio,
        &g_other.audio,
    );
    // Guarantee final piano notes still respect 14ms key rebound gap
    piano = transcriber::enforce_piano_rearticulation_gap(piano, 0.014, 0.035);

    // Strict empty-track RipX partials synchronization: never emit unclickable ghost harmonic lines
    // for any track whose final note count is 0!
    ripx_partials.retain(|p| match p.inst.as_str() {
        "piano" => !piano.is_empty(),
        "guitar" => !guitar.is_empty(),
        "bass" => !bass.is_empty(),
        "vocals" => !vocals.is_empty(),
        "strings" => !other_split.strings.is_empty(),
        "brass" => !other_split.brass.is_empty(),
        "woodwind" => !other_split.woodwind.is_empty(),
        "synth" => !other_split.synth.is_empty(),
        _ => false,
    });

    // Anti-spam, SFM-filtered, locally-adaptive drum extraction (Kick/Snare 75–115 dynamic range)
    let drums = if g_drums.is_silent {
        Vec::new()
    } else {
        transcriber::extract_drum_events(&g_drums.audio)
    };
    let bpm = transcriber::estimate_bpm(&drums, &stems.drums);
    let beat_offset = transcriber::estimate_beat_offset(&drums, bpm);

    TranscribedTracks {
        piano,
        guitar,
        bass,
        vocals,
        strings: other_split.strings,
        brass: other_split.brass,
        woodwind: other_split.woodwind,
        synth: other_split.synth,
        drums,
        ripx_partials,
        bpm,
        beat_offset,
        transcriber_tag,
        stem_rel_dbs,
    }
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
async fn get_runtime_status(app: AppHandle) -> Result<RuntimeStatus, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let (model_path, search_dirs) = resolve_model_and_search_dirs(&app)?;
    let has_basic_pitch = resolve_basic_pitch_path(&app).is_some();

    tauri::async_runtime::spawn_blocking(move || {
        let has_ort_lib = find_ort_dylib(&search_dirs).is_some()
            || cfg!(any(target_os = "android", target_os = "ios"));
        let cached_songs_count = list_cached_songs(&cache_root).len();
        RuntimeStatus {
            has_model: model_path.exists(),
            model_path: model_path.to_string_lossy().to_string(),
            has_basic_pitch,
            has_ort_lib,
            has_ffmpeg: audio_decode::check_ffmpeg_available(),
            platform: std::env::consts::OS.to_string(),
            preferred_accelerator: preferred_accelerator_name().to_string(),
            cached_songs_count,
        }
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_cached_songs(app: AppHandle) -> Result<Vec<CachedSongSummary>, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || list_cached_songs(&cache_root))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn load_cached_song(app: AppHandle, song_hash: String) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        load_cached_result(&cache_root, &song_hash)
            .ok_or_else(|| "缓存文件已失效或已被清理".to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn clear_cache(app: AppHandle) -> Result<u64, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        clear_song_cache(&cache_root).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn rename_cached_song(
    app: AppHandle,
    song_hash: String,
    new_title: String,
) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let safe_hash = sanitize_cache_token(&song_hash)?;
    tauri::async_runtime::spawn_blocking(move || {
        update_cached_song_title(&cache_root, &safe_hash, &new_title).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn delete_cached_song(app: AppHandle, song_hash: String) -> Result<u64, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let safe_hash = sanitize_cache_token(&song_hash)?;
    tauri::async_runtime::spawn_blocking(move || {
        remove_cached_song_dir(&cache_root, &safe_hash).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Clone, Serialize)]
struct MediaProbeInfo {
    is_midi: bool,
    drm_error: Option<String>,
    metadata_title: Option<String>,
    clean_title: String,
}

#[tauri::command]
async fn probe_media_info(
    app: AppHandle,
    file_path: String,
    raw_name: Option<String>,
) -> Result<MediaProbeInfo, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let path = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&file_path)
    };
    tauri::async_runtime::spawn_blocking(move || {
        let is_midi = audio_decode::is_midi_file_header(&path);
        let drm_error = audio_decode::detect_drm_encrypted_file(&path).map(|label| {
            format!("该文件为平台加密格式（{label}），请导入未加密的标准音视频（如 MP3 / FLAC / WAV / M4A / MP4）。")
        });
        let metadata_title = if !is_midi && drm_error.is_none() {
            audio_decode::extract_media_title_artist(&path)
        } else {
            None
        };
        let clean_title = if is_midi {
            let base = raw_name
                .as_deref()
                .map(audio_decode::decode_percent_title)
                .unwrap_or_else(|| {
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .map(audio_decode::decode_percent_title)
                        .unwrap_or_else(|| "MIDI 乐谱".to_string())
                });
            PathBuf::from(&base)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&base)
                .to_string()
        } else {
            audio_decode::resolve_clean_display_title(&path, raw_name.as_deref())
        };
        Ok(MediaProbeInfo {
            is_midi,
            drm_error,
            metadata_title,
            clean_title,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn analyze_remote_gpu_native(
    app: AppHandle,
    file_path: String,
    base_url: String,
    token: Option<String>,
    stem_format: Option<String>,
    transcription_mode: Option<String>,
    display_title: Option<String>,
    task_id: Option<String>,
) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let is_tmp_upload = file_path.starts_with("__APPCACHE__/remote_upload_")
        || file_path.starts_with("__APPCACHE__/local_import_");
    let path = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&file_path)
    };
    let app_clone = app.clone();
    let tid = task_id.unwrap_or_else(|| {
        format!(
            "remote_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        )
    });
    // Spawn on Tokio's worker pool inside a boxed future so `tauri::generate_handler!` on Windows'
    // 1 MB main UI thread stack NEVER holds the remote pipeline state machine on its stack!
    let res = tauri::async_runtime::spawn(Box::pin(async move {
        let mut seq: u64 = 0;
        let mut last_p: f32 = 0.0;
        let out = remote_gpu::run_remote_gpu_pipeline(
            &cache_root,
            &path,
            &base_url,
            token.as_deref().unwrap_or(""),
            stem_format.as_deref().unwrap_or("mp3"),
            transcription_mode.as_deref().unwrap_or("stems_default"),
            display_title.as_deref(),
            move |p, msg| {
                seq = seq.saturating_add(1);
                let mono_p = p.clamp(0.0, 1.0).max(last_p);
                last_p = mono_p;
                let _ = app_clone.emit(
                    "analysis-progress",
                    ProgressPayload {
                        task_id: tid.clone(),
                        stage: infer_stage_from_progress(mono_p, msg).to_string(),
                        seq,
                        progress: mono_p,
                        message: msg.to_string(),
                    },
                );
            },
        )
        .await
        .map_err(|e| e.to_string());

        if is_tmp_upload {
            let _ = std::fs::remove_file(&path);
        }
        out
    }))
    .await
    .map_err(|e| format!("后台远程解析任务异常中止: {e}"))?;

    res
}

#[tauri::command]
async fn cancel_remote_gpu_native() -> Result<bool, String> {
    remote_gpu::cancel_active_remote_job()
        .await
        .map_err(|e| e.to_string())
}

#[derive(Clone, Serialize)]
struct RemoteCacheCheck {
    song_hash: String,
    cached: Option<AnalysisResult>,
}

fn sanitize_cache_token(raw: &str) -> Result<String, String> {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    if cleaned.is_empty() || cleaned.len() > 64 {
        return Err("无效的缓存标识".to_string());
    }
    Ok(cleaned)
}

#[tauri::command]
async fn prepare_remote_cache_check(
    app: AppHandle,
    file_path: String,
) -> Result<RemoteCacheCheck, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        let path = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
            cache_root.join(rel)
        } else {
            PathBuf::from(&file_path)
        };
        let base_hash = compute_fast_file_hash(&path).map_err(|e| e.to_string())?;
        let song_hash = format!("{base_hash}_gpu");
        let cached = load_cached_result(&cache_root, &song_hash);
        Ok(RemoteCacheCheck { song_hash, cached })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn read_media_binary(
    app: AppHandle,
    file_path: String,
) -> Result<tauri::ipc::Response, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let path = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&file_path)
    };
    let bytes = tauri::async_runtime::spawn_blocking(move || std::fs::read(&path))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("读取本地音视频失败: {e}"))?;
    Ok(tauri::ipc::Response::new(bytes))
}

#[tauri::command]
async fn save_remote_stem_atomic(
    app: AppHandle,
    req: tauri::ipc::Request<'_>,
) -> Result<String, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let headers = req.headers();

    // Android WebView IPC falls back to JSON `postMessage` instead of raw binary HTTP POST bodies,
    // so support BOTH JSON `{ songHash, stemName, stemExt, dataBase64 }` (Android + Desktop universal)
    // AND legacy raw `InvokeBody::Raw` / JSON byte-array payloads with custom headers.
    let (raw_hash, stem_name, stem_ext, bytes): (String, String, String, Vec<u8>) = match req.body()
    {
        tauri::ipc::InvokeBody::Raw(data) => {
            let h = headers
                .get("x-song-hash")
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| "缺少 x-song-hash 请求头".to_string())?
                .to_string();
            let s = headers
                .get("x-stem-name")
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| "缺少 x-stem-name 请求头".to_string())?
                .to_string();
            let e = headers
                .get("x-stem-ext")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("mp3")
                .to_string();
            (h, s, e, data.clone())
        }
        tauri::ipc::InvokeBody::Json(val) => {
            if let Some(obj) = val.as_object() {
                let h = obj
                    .get("songHash")
                    .or_else(|| obj.get("song_hash"))
                    .and_then(|v| v.as_str())
                    .or_else(|| headers.get("x-song-hash").and_then(|v| v.to_str().ok()))
                    .ok_or_else(|| "缺少 songHash 参数".to_string())?
                    .to_string();
                let s = obj
                    .get("stemName")
                    .or_else(|| obj.get("stem_name"))
                    .and_then(|v| v.as_str())
                    .or_else(|| headers.get("x-stem-name").and_then(|v| v.to_str().ok()))
                    .ok_or_else(|| "缺少 stemName 参数".to_string())?
                    .to_string();
                let e = obj
                    .get("stemExt")
                    .or_else(|| obj.get("stem_ext"))
                    .and_then(|v| v.as_str())
                    .or_else(|| headers.get("x-stem-ext").and_then(|v| v.to_str().ok()))
                    .unwrap_or("mp3")
                    .to_string();
                let data = if let Some(b64) = obj
                    .get("dataBase64")
                    .or_else(|| obj.get("data_base64"))
                    .and_then(|v| v.as_str())
                {
                    cache::decode_base64(b64)
                        .map_err(|err| format!("Base64 解码分轨失败: {err}"))?
                } else if let Some(arr) = obj.get("bytes").and_then(|v| v.as_array()) {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as u8))
                        .collect()
                } else {
                    return Err("分轨二进制数据为空（缺少 dataBase64）".to_string());
                };
                (h, s, e, data)
            } else if let Some(arr) = val.as_array() {
                // Fallback for Android WebView serializing Uint8Array directly as JSON array
                let h = headers
                    .get("x-song-hash")
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| "缺少 x-song-hash 请求头".to_string())?
                    .to_string();
                let s = headers
                    .get("x-stem-name")
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| "缺少 x-stem-name 请求头".to_string())?
                    .to_string();
                let e = headers
                    .get("x-stem-ext")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("mp3")
                    .to_string();
                let data: Vec<u8> = arr
                    .iter()
                    .filter_map(|x| x.as_u64().map(|n| n as u8))
                    .collect();
                (h, s, e, data)
            } else {
                return Err("分轨二进制数据为空".to_string());
            }
        }
    };

    let song_hash = sanitize_cache_token(&raw_hash)?;
    if !matches!(
        stem_name.as_str(),
        "drums"
            | "bass"
            | "guitar"
            | "piano"
            | "vocals"
            | "other"
            | "kick"
            | "snare"
            | "hihat"
            | "drums_other"
    ) {
        return Err(format!("非法分轨名称: {stem_name}"));
    }
    if !matches!(stem_ext.as_str(), "mp3" | "ogg" | "wav" | "m4a" | "opus") {
        return Err(format!("非法分轨扩展名: {stem_ext}"));
    }
    if bytes.is_empty() {
        return Err(format!("远程分轨 {stem_name} 内容为空"));
    }

    let dest = song_cache_dir(&cache_root, &song_hash).join(format!("{stem_name}.{stem_ext}"));
    let dest_clone = dest.clone();
    tauri::async_runtime::spawn_blocking(move || write_bytes_atomic(&dest_clone, &bytes))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("原子写入分轨缓存失败: {e}"))?;

    Ok(dest.to_string_lossy().to_string())
}

#[tauri::command]
async fn commit_remote_analysis_atomic(
    app: AppHandle,
    mut result: AnalysisResult,
) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        result.song_hash = sanitize_cache_token(&result.song_hash)?;
        result.schema_version = CACHE_SCHEMA_VERSION;
        if !result.stems.all_exist() {
            return Err("远程分轨缓存文件不完整，无法提交原子缓存".to_string());
        }
        save_cached_result(&cache_root, &result)
            .map_err(|e| format!("原子保存乐谱缓存失败: {e}"))?;
        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn get_local_gpu_server_status(
    app: AppHandle,
    port: Option<u16>,
) -> Result<local_gpu_server::LocalGpuServerStatus, String> {
    let p = port.unwrap_or(8765);
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<local_gpu_server::LocalGpuServerState>();
        local_gpu_server::get_status(&app, &state, p)
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
fn install_local_gpu_server(
    app: AppHandle,
    proxy: Option<String>,
    port: Option<u16>,
) -> Result<String, String> {
    local_gpu_server::launch_installer(&app, proxy, port.unwrap_or(8765))
}

#[tauri::command]
fn start_local_gpu_server(
    app: AppHandle,
    state: tauri::State<'_, local_gpu_server::LocalGpuServerState>,
    token: Option<String>,
    proxy: Option<String>,
    port: Option<u16>,
) -> Result<local_gpu_server::LocalGpuServerStatus, String> {
    let bp_path = resolve_basic_pitch_path(&app);
    local_gpu_server::start_server(&app, &state, token, proxy, port.unwrap_or(8765), bp_path)
}

#[tauri::command]
fn stop_local_gpu_server(
    app: AppHandle,
    state: tauri::State<'_, local_gpu_server::LocalGpuServerState>,
    port: Option<u16>,
    token: Option<String>,
) -> Result<local_gpu_server::LocalGpuServerStatus, String> {
    local_gpu_server::stop_server(&app, &state, port.unwrap_or(8765), token)
}

#[tauri::command]
fn set_local_gpu_auto_stop(
    state: tauri::State<'_, local_gpu_server::LocalGpuServerState>,
    enabled: bool,
) {
    local_gpu_server::set_auto_stop_on_exit(&state, enabled);
}

#[tauri::command]
async fn import_model_file(
    app: AppHandle,
    source_path: String,
) -> Result<model_pack::ImportModelReport, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let resolved = if let Some(rel) = source_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&source_path)
    };
    let is_tmp = source_path.starts_with("__APPCACHE__/import_model_tmp.");
    let report = tauri::async_runtime::spawn_blocking(move || {
        let res = model_pack::import_model_or_zip(&resolved, &cache_root);
        if is_tmp {
            let _ = std::fs::remove_file(&resolved);
        }
        res
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| format!("导入模型失败: {e}"))?;
    Ok(report)
}

#[tauri::command]
async fn apply_ripx_note_edit(
    app: AppHandle,
    song_hash: String,
    stem_name: String,
    start_sec: f32,
    duration_sec: f32,
    midi: u8,
    pitch_curve: Option<Vec<[f32; 3]>>,
    action: String,
    semitones: f32,
) -> Result<String, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let safe_hash = sanitize_cache_token(&song_hash)?;
    tauri::async_runtime::spawn_blocking(move || {
        resynth::apply_note_edit_to_cached_stem(
            &cache_root,
            &safe_hash,
            &stem_name,
            start_sec,
            duration_sec,
            midi,
            pitch_curve.as_deref(),
            &action,
            semitones,
        )
        .map_err(|e| format!("音符谐波重合成失败: {e}"))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn reset_ripx_stem_edits(
    app: AppHandle,
    song_hash: String,
    stem_name: String,
) -> Result<String, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let safe_hash = sanitize_cache_token(&song_hash)?;
    tauri::async_runtime::spawn_blocking(move || {
        resynth::reset_cached_stem_edits(&cache_root, &safe_hash, &stem_name)
            .map_err(|e| format!("还原原始分轨失败: {e}"))
    })
    .await
    .map_err(|e| e.to_string())?
}

fn resolve_soundfont_dirs(app: &AppHandle) -> Result<(PathBuf, Vec<PathBuf>), String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let user_dir = data_dir.join("soundfonts");
    let mut res_dirs = Vec::new();
    if let Ok(res_dir) = app.path().resource_dir() {
        res_dirs.push(res_dir.join("resources").join("soundfonts"));
        res_dirs.push(res_dir.join("soundfonts"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            res_dirs.push(parent.join("resources").join("soundfonts"));
            res_dirs.push(parent.join("soundfonts"));
        }
    }
    Ok((user_dir, res_dirs))
}

#[tauri::command]
async fn list_soundfonts(app: AppHandle) -> Result<Vec<model_pack::SoundFontEntry>, String> {
    let (user_dir, res_dirs) = resolve_soundfont_dirs(&app)?;
    tauri::async_runtime::spawn_blocking(move || model_pack::scan_soundfont_dirs(&user_dir, &res_dirs))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn import_soundfont_pack(
    app: AppHandle,
    file_path: String,
) -> Result<model_pack::ImportSoundFontReport, String> {
    let (user_dir, _) = resolve_soundfont_dirs(&app)?;
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let src = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&file_path)
    };
    let is_tmp = file_path.starts_with("__APPCACHE__/import_sf2_tmp.");
    tauri::async_runtime::spawn_blocking(move || {
        let res = model_pack::import_soundfont_or_zip(&src, &user_dir);
        if is_tmp {
            let _ = std::fs::remove_file(&src);
        }
        res
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn delete_user_soundfont(app: AppHandle, file_name: String) -> Result<bool, String> {
    let (user_dir, _) = resolve_soundfont_dirs(&app)?;
    let clean = Path::new(&file_name)
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "无效的音色库文件名".to_string())?
        .to_string();
    tauri::async_runtime::spawn_blocking(move || -> Result<bool, String> {
        let target = user_dir.join(clean);
        if target.is_file() {
            std::fs::remove_file(&target).map_err(|e| e.to_string())?;
            Ok(true)
        } else {
            Ok(false)
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn render_sf2_tracks(
    app: AppHandle,
    sf2_path: String,
    tracks: Vec<TrackSf2Request>,
) -> Result<Vec<Sf2TrackRenderResult>, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let (user_dir, res_dirs) = resolve_soundfont_dirs(&app)?;
    tauri::async_runtime::spawn_blocking(move || -> Result<Vec<Sf2TrackRenderResult>, String> {
        let resolved_sf2 = if sf2_path.trim().is_empty() {
            model_pack::scan_soundfont_dirs(&user_dir, &res_dirs)
                .into_iter()
                .next()
                .map(|e| PathBuf::from(e.path))
                .ok_or_else(|| "未找到已安装的 .sf2 音色库，请先导入 .sf2 文件".to_string())?
        } else if let Some(rel) = sf2_path.strip_prefix("__APPDATA__/") {
            user_dir.parent().unwrap_or(&user_dir).join(rel)
        } else {
            PathBuf::from(&sf2_path)
        };
        render_sf2_tracks_cached(&resolved_sf2, &cache_root, &tracks).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn render_midi_with_sf2(
    app: AppHandle,
    sf2_path: String,
    song: SynthRenderSong,
) -> Result<String, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let (user_dir, res_dirs) = resolve_soundfont_dirs(&app)?;
    tauri::async_runtime::spawn_blocking(move || -> Result<String, String> {
        let resolved_sf2 = if sf2_path.trim().is_empty() {
            model_pack::scan_soundfont_dirs(&user_dir, &res_dirs)
                .into_iter()
                .next()
                .map(|e| PathBuf::from(e.path))
                .ok_or_else(|| "未找到已安装的 .sf2 音色库，请先导入 .sf2 文件".to_string())?
        } else {
            PathBuf::from(&sf2_path)
        };
        let out_dir = cache_root.join("sf2_renders");
        std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
        let out_wav = out_dir.join("rendered_band.wav");
        let mut synth = OfflineSf2Synth::load(&resolved_sf2, 44100).map_err(|e| e.to_string())?;
        synth.setup_9_instrument_band_ex(song.guitar_program, song.bass_program);
        synth
            .render_song_to_wav(&song, &out_wav)
            .map_err(|e| e.to_string())?;
        Ok(out_wav.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn native_audio_load_song(
    app: AppHandle,
    mut payload: native_audio::NativeSongPayload,
) -> Result<native_audio::NativePlaybackState, String> {
    let (user_dir, res_dirs) = resolve_soundfont_dirs(&app)?;
    if let Some(ref sf2_str) = payload.sf2_path {
        if let Some(rel) = sf2_str.strip_prefix("__APPDATA__/") {
            payload.sf2_path = Some(
                user_dir
                    .parent()
                    .unwrap_or(&user_dir)
                    .join(rel)
                    .to_string_lossy()
                    .to_string(),
            );
        } else if sf2_str.trim().is_empty() {
            payload.sf2_path = model_pack::scan_soundfont_dirs(&user_dir, &res_dirs)
                .into_iter()
                .next()
                .map(|e| e.path);
        }
    }
    tauri::async_runtime::spawn_blocking(move || {
        native_audio::global_native_audio()
            .load_song(payload)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn native_audio_update_mix(mix: native_audio::NativeMixConfig) {
    native_audio::global_native_audio().update_mix(mix);
}

#[tauri::command]
fn native_audio_play() -> native_audio::NativePlaybackState {
    let eng = native_audio::global_native_audio();
    eng.play();
    eng.get_state()
}

#[tauri::command]
fn native_audio_pause() -> native_audio::NativePlaybackState {
    let eng = native_audio::global_native_audio();
    eng.pause();
    eng.get_state()
}

#[tauri::command]
fn native_audio_seek(sec: f64) -> native_audio::NativePlaybackState {
    let eng = native_audio::global_native_audio();
    eng.seek_sec(sec);
    eng.get_state()
}

#[tauri::command]
fn native_audio_set_rate(rate: f32) -> native_audio::NativePlaybackState {
    let eng = native_audio::global_native_audio();
    eng.set_rate(rate);
    eng.get_state()
}

#[tauri::command]
fn native_audio_set_loop(
    loop_a: Option<f64>,
    loop_b: Option<f64>,
) -> native_audio::NativePlaybackState {
    let eng = native_audio::global_native_audio();
    eng.set_loop(loop_a, loop_b);
    eng.get_state()
}

#[tauri::command]
fn native_audio_get_state() -> native_audio::NativePlaybackState {
    native_audio::global_native_audio().get_state()
}

#[tauri::command]
fn native_audio_get_telemetry() -> native_audio::NativeAudioTelemetry {
    native_audio::global_native_audio().get_telemetry()
}

#[tauri::command]
async fn analyze_media_file(
    app: AppHandle,
    file_path: String,
    engine_mode: Option<String>,
    thermal_mode: Option<String>,
    display_title: Option<String>,
    task_id: Option<String>,
) -> Result<AnalysisResult, String> {
    let cache_root = app.path().app_cache_dir().map_err(|e| e.to_string())?;
    let path = if let Some(rel) = file_path.strip_prefix("__APPCACHE__/") {
        cache_root.join(rel)
    } else {
        PathBuf::from(&file_path)
    };

    if let Some(drm_label) = audio_decode::detect_drm_encrypted_file(&path) {
        return Err(format!(
            "该文件为平台加密格式（{drm_label}），请导入未加密的标准音视频（如 MP3 / FLAC / WAV / M4A / MP4）。"
        ));
    }

    let tid = task_id.unwrap_or_else(|| {
        format!(
            "local_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        )
    });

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

    if let Some(cached) = load_cached_result(&cache_root, &primary_key) {
        let _ = app.emit(
            "analysis-progress",
            ProgressPayload {
                task_id: tid,
                stage: "commit_cache".into(),
                seq: 1,
                progress: 0.90,
                message: "命中本地缓存，正在初始化播放器音轨...".into(),
            },
        );
        return Ok(cached);
    }

    let title = audio_decode::resolve_clean_display_title(&path, display_title.as_deref());

    let bp_model_path = resolve_basic_pitch_path(&app);
    let app_clone = app.clone();

    tauri::async_runtime::spawn_blocking(move || -> Result<AnalysisResult, String> {
        let seq_ctr = std::sync::atomic::AtomicU64::new(0);
        let last_p_bits = std::sync::atomic::AtomicU32::new(0.0f32.to_bits());
        let emit_p = |raw_p: f32, msg: &str| {
            let seq = seq_ctr.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            // Scale backend 0..1 into 0..0.92 so frontend audio-stream init advances monotonically 92% -> 100%!
            let scaled = (raw_p.clamp(0.0, 1.0) * 0.92).min(0.92);
            let prev = f32::from_bits(last_p_bits.load(std::sync::atomic::Ordering::SeqCst));
            let mono_p = scaled.max(prev);
            last_p_bits.store(mono_p.to_bits(), std::sync::atomic::Ordering::SeqCst);
            let _ = app_clone.emit(
                "analysis-progress",
                ProgressPayload {
                    task_id: tid.clone(),
                    stage: infer_stage_from_progress(mono_p, msg).to_string(),
                    seq,
                    progress: mono_p,
                    message: msg.to_string(),
                },
            );
        };

        emit_p(0.04, "正在本地解封装音视频并 Lanczos 重采样至 44.1kHz...");
        let audio =
            audio_decode::decode_media_to_44100_stereo(&path).map_err(|e| e.to_string())?;
        let duration = audio.left.len() as f32 / audio.sample_rate as f32;
        let mix_rms = transcriber::compute_mix_p95_rms(&audio.left, &audio.right);

        let profile = ThermalProfile::from_name(&thermal);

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

        let mut bp_session = bp_model_path.as_deref().and_then(|bp_path| {
            transcriber::BasicPitchSession::load(bp_path, &search_dirs, profile).ok()
        });

        let tracks = run_transcription_pipeline(mix_rms, &stems, bp_session.as_mut(), emit_p);

        let result = AnalysisResult {
            schema_version: CACHE_SCHEMA_VERSION,
            song_hash: final_cache_key,
            title,
            duration,
            bpm: tracks.bpm,
            beat_offset: tracks.beat_offset,
            mode: stems.mode,
            accelerator: format!("{}{}", stems.accelerator, tracks.transcriber_tag),
            stems: stems.paths,
            drum_stems: None,
            ripx_partials: tracks.ripx_partials,
            piano: tracks.piano,
            guitar: tracks.guitar,
            bass: tracks.bass,
            vocals: tracks.vocals,
            strings: tracks.strings,
            brass: tracks.brass,
            woodwind: tracks.woodwind,
            synth: tracks.synth,
            drums: tracks.drums,
        };
        save_cached_result(&cache_root, &result).map_err(|e| e.to_string())?;
        emit_p(1.0, "解析完成并已写入本地缓存！");
        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// CLI/integration helper to test decode -> 6-stem separation (AI or DSP) -> full transcription pipeline
pub fn debug_decode_and_analyze(
    input_path: &std::path::Path,
    out_dir: &std::path::Path,
    use_ai: bool,
) -> Result<String, String> {
    use std::time::Instant;
    let t0 = Instant::now();
    let audio = audio_decode::decode_media_to_44100_stereo(input_path).map_err(|e| e.to_string())?;
    let decode_s = t0.elapsed().as_secs_f32();
    let duration = audio.left.len() as f32 / audio.sample_rate as f32;
    let mix_rms = transcriber::compute_mix_p95_rms(&audio.left, &audio.right);
    let peak_l = audio.left.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    let peak_r = audio.right.iter().fold(0.0f32, |a, &b| a.max(b.abs()));

    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let search_dirs = vec![
        PathBuf::from("src-tauri/resources/ort"),
        PathBuf::from("resources/ort"),
    ];
    let demucs_path = PathBuf::from("src-tauri/resources/models/htdemucs_6s.onnx");
    let profile = ThermalProfile::from_name("balanced");

    let t1 = Instant::now();
    let stems = if use_ai && demucs_path.exists() {
        separate_with_htdemucs_6s(&demucs_path, &search_dirs, &audio, out_dir, profile, |_p, _m| {})
            .map_err(|e| e.to_string())?
    } else {
        separate_with_fast_dsp(&audio, out_dir, |_p, _m| {}).map_err(|e| e.to_string())?
    };
    let sep_s = t1.elapsed().as_secs_f32();

    let t2 = Instant::now();
    let bp_path = PathBuf::from("src-tauri/resources/models/basic_pitch_nmp.onnx");
    let mut bp_session = if bp_path.exists() {
        transcriber::BasicPitchSession::load(&bp_path, &search_dirs, profile).ok()
    } else {
        None
    };

    let tracks = run_transcription_pipeline(mix_rms, &stems, bp_session.as_mut(), |_p, _m| {});
    let tr_s = t2.elapsed().as_secs_f32();

    let fmt_track = |name: &str, list: &[NoteEvent]| -> String {
        if list.is_empty() {
            return format!("  - {:<9} cnt:    0 (empty)", name);
        }
        let mut durs: Vec<f32> = list.iter().map(|n| n.duration * 1000.0).collect();
        durs.sort_by(|a, b| a.total_cmp(b));
        let med_dur = durs[durs.len() / 2];
        let mut vels: Vec<u8> = list
            .iter()
            .map(|n| (n.velocity * 127.0).round().clamp(1.0, 127.0) as u8)
            .collect();
        vels.sort();
        format!(
            "  - {:<9} cnt: {:>4} | medDur: {:>3.0}ms | vel min/med/max: {}/{}/{}",
            name,
            list.len(),
            med_dur,
            vels[0],
            vels[vels.len() / 2],
            vels[vels.len() - 1]
        )
    };

    let mut drum_breakdown = std::collections::BTreeMap::<&str, usize>::new();
    let mut drum_vels: Vec<u8> = Vec::with_capacity(tracks.drums.len());
    for d in &tracks.drums {
        *drum_breakdown.entry(d.kind.as_str()).or_insert(0) += 1;
        drum_vels.push((d.velocity * 127.0).round().clamp(1.0, 127.0) as u8);
    }
    drum_vels.sort();
    let drum_vel_str = if drum_vels.is_empty() {
        "n/a".to_string()
    } else {
        format!(
            "{}/{}/{}",
            drum_vels[0],
            drum_vels[drum_vels.len() / 2],
            drum_vels[drum_vels.len() - 1]
        )
    };
    let drum_density = tracks.drums.len() as f32 / duration.max(1.0);

    let rms_summary: Vec<String> = tracks
        .stem_rel_dbs
        .iter()
        .map(|(n, db, sil)| format!("{n}:{db:.1}dB{}", if *sil { "(GATED)" } else { "" }))
        .collect();

    Ok(format!(
        "=== Decode & Analysis Report ===\n\
         Input: {}\n\
         Duration: {:.2}s ({} stereo samples @ {}Hz, mix_rms={:.4}, peak L={:.3}, R={:.3})\n\
         Engine: {} ({}{})\n\
         Stem rel RMS: {}\n\
         Timings: decode={:.2}s | separate={:.2}s | transcribe={:.2}s\n\
         Estimated BPM: {:.0}\n\
         Tracks:\n\
         {}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n\
           - drums     cnt: {:>4} ({:.2} hits/s) | vel min/med/max: {} | {:?}\n\
         Stems saved to: {}",
        input_path.display(),
        duration,
        audio.left.len(),
        audio.sample_rate,
        mix_rms,
        peak_l,
        peak_r,
        stems.mode,
        stems.accelerator,
        tracks.transcriber_tag,
        rms_summary.join(" | "),
        decode_s,
        sep_s,
        tr_s,
        tracks.bpm,
        fmt_track("piano", &tracks.piano),
        fmt_track("guitar", &tracks.guitar),
        fmt_track("bass", &tracks.bass),
        fmt_track("vocals", &tracks.vocals),
        fmt_track("strings", &tracks.strings),
        fmt_track("brass", &tracks.brass),
        fmt_track("woodwind", &tracks.woodwind),
        fmt_track("synth", &tracks.synth),
        tracks.drums.len(),
        drum_density,
        drum_vel_str,
        drum_breakdown,
        out_dir.display()
    ))
}

/// CLI/integration helper to verify ORT 1.22.x dynamic loading + hardware EP + ONNX tensor I/O metadata
pub fn debug_inspect_onnx_model(model_path: &std::path::Path) -> Result<String, String> {
    use ort::value::Tensor;
    use std::time::Instant;

    let search_dirs = vec![
        PathBuf::from("src-tauri/resources/ort"),
        PathBuf::from("resources/ort"),
    ];
    let init_info = separator::ensure_ort_initialized(&search_dirs).map_err(|e| e.to_string())?;
    let profile = ThermalProfile::from_name("balanced");
    let t0 = Instant::now();
    let (mut session, accel) =
        separator::build_ort_session(model_path, profile).map_err(|e| e.to_string())?;
    let load_s = t0.elapsed().as_secs_f32();

    let mut out = format!("ORT init: {init_info}\nAccelerator: {accel} (load={load_s:.2}s)\nInputs:\n");
    for inp in &session.inputs {
        out.push_str(&format!("  - {} : {:?}\n", inp.name, inp.input_type));
    }
    out.push_str("Outputs:\n");
    for o in &session.outputs {
        out.push_str(&format!("  - {} : {:?}\n", o.name, o.output_type));
    }

    if model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .contains("htdemucs")
    {
        let seg_len = 343_980usize;
        let dummy = vec![0.01f32; 2 * seg_len];
        let tensor = Tensor::from_array(([1usize, 2, seg_len], dummy)).map_err(|e| e.to_string())?;
        let t1 = Instant::now();
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| format!("Direct inference failed: {e}"))?;
        let run_s = t1.elapsed().as_secs_f32();
        let (shape, flat) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        out.push_str(&format!(
            "Inference OK! 1 chunk (7.8s) took {run_s:.2}s | shape={shape:?}, len={}\n",
            flat.len()
        ));
    }
    Ok(out)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .manage(local_gpu_server::LocalGpuServerState::default())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                if window.label() == "main" {
                    let st = window.app_handle().state::<local_gpu_server::LocalGpuServerState>();
                    local_gpu_server::handle_app_exit(&st);
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            analyze_media_file,
            analyze_remote_gpu_native,
            cancel_remote_gpu_native,
            probe_media_info,
            prepare_remote_cache_check,
            read_media_binary,
            save_remote_stem_atomic,
            commit_remote_analysis_atomic,
            get_local_gpu_server_status,
            install_local_gpu_server,
            start_local_gpu_server,
            stop_local_gpu_server,
            set_local_gpu_auto_stop,
            get_runtime_status,
            get_cached_songs,
            load_cached_song,
            rename_cached_song,
            delete_cached_song,
            clear_cache,
            import_model_file,
            list_soundfonts,
            import_soundfont_pack,
            delete_user_soundfont,
            apply_ripx_note_edit,
            reset_ripx_stem_edits,
            render_sf2_tracks,
            render_midi_with_sf2,
            native_audio_load_song,
            native_audio_update_mix,
            native_audio_play,
            native_audio_pause,
            native_audio_seek,
            native_audio_set_rate,
            native_audio_set_loop,
            native_audio_get_state,
            native_audio_get_telemetry
        ])
        .build(tauri::generate_context!())
        .expect("error while building AeroStage 3D Tauri application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            let st = app_handle.state::<local_gpu_server::LocalGpuServerState>();
            local_gpu_server::handle_app_exit(&st);
        }
    });
}
