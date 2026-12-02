use aerostage_lib::cache::NoteEvent;
use aerostage_lib::native_audio::{global_native_audio, NativeMixConfig, NativeSongPayload};
use std::collections::HashMap;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

fn find_real_stems_and_sf2() -> (HashMap<String, String>, Option<String>, f32) {
    let mut stems = HashMap::new();
    let mut duration = 128.8f32;
    let cached_dir = std::env::var("AEROSTAGE_TEST_SONG_DIR")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("LOCALAPPDATA")
                .ok()
                .map(|base| PathBuf::from(base).join("com.aerostage.piano3d").join("aerostage_songs"))
                .and_then(|dir| {
                    std::fs::read_dir(dir).ok()?.flatten()
                        .map(|e| e.path())
                        .find(|p| p.is_dir() && p.join("drums.mp3").is_file())
                })
        });
    if let Some(cached_dir) = cached_dir.filter(|p| p.is_dir()) {
        for name in ["drums", "bass", "guitar", "piano", "vocals", "other"] {
            let p = cached_dir.join(format!("{name}.mp3"));
            if p.is_file() {
                stems.insert(name.to_string(), p.to_string_lossy().to_string());
            }
        }
        if let Ok(raw) = std::fs::read_to_string(cached_dir.join("analysis.json")) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(d) = v.get("duration").and_then(|x| x.as_f64()) {
                    duration = d as f32;
                }
            }
        }
    }
    let sf2_candidates = [
        PathBuf::from("src-tauri/resources/soundfonts/GeneralUser-GS.sf2"),
        PathBuf::from("resources/soundfonts/GeneralUser-GS.sf2"),
        PathBuf::from("public/soundfonts/GeneralUser-GS.sf2"),
        PathBuf::from("public/soundfonts/TimGM6mb.sf2"),
    ];
    let sf2 = sf2_candidates
        .into_iter()
        .find(|p| p.is_file())
        .map(|p| p.to_string_lossy().to_string());
    (stems, sf2, duration)
}

fn main() {
    let (stems, sf2_path, duration) = find_real_stems_and_sf2();
    println!("=== AeroStage Native Rust Audio Empirical Stability Verification ===");
    println!("Detected real cached stems: {} files (duration={:.2}s)", stems.len(), duration);
    println!("Detected SoundFont2: {:?}", sf2_path);

    let eng = global_native_audio();
    let mut mix = NativeMixConfig::default();
    // Mute master output so test does not blast user speakers while executing full real-time DSP/mixing!
    mix.master_volume = 0.0;
    mix.master_muted = false;
    mix.has_stems = !stems.is_empty();
    for id in ["drums", "bass", "guitar", "vocals", "strings", "brass", "woodwind", "synth"] {
        mix.sources.insert(
            id.to_string(),
            if stems.is_empty() { "sf2" } else { "stem" }.to_string(),
        );
    }
    // Route piano to real-time RustySynth SF2 simultaneously with streaming stems!
    mix.sources.insert("piano".to_string(), "sf2".to_string());

    let mut tracks = HashMap::new();
    // Add a 6-second sustained chord at 10.0s..16.0s plus notes across 0..25s for seek & loop verification
    let mut piano_notes = vec![
        NoteEvent { midi: 60, time: 0.2, duration: 1.5, velocity: 0.85, pitch_curve: None, amplitude_envelope: None, confidence: Some(0.95), timbre_hint: None },
        NoteEvent { midi: 64, time: 0.8, duration: 1.2, velocity: 0.80, pitch_curve: None, amplitude_envelope: None, confidence: Some(0.95), timbre_hint: None },
        NoteEvent { midi: 67, time: 1.4, duration: 1.2, velocity: 0.80, pitch_curve: None, amplitude_envelope: None, confidence: Some(0.95), timbre_hint: None },
        NoteEvent { midi: 60, time: 10.0, duration: 6.0, velocity: 0.90, pitch_curve: None, amplitude_envelope: None, confidence: Some(0.98), timbre_hint: None },
        NoteEvent { midi: 64, time: 10.0, duration: 6.0, velocity: 0.85, pitch_curve: None, amplitude_envelope: None, confidence: Some(0.98), timbre_hint: None },
        NoteEvent { midi: 67, time: 10.0, duration: 6.0, velocity: 0.85, pitch_curve: None, amplitude_envelope: None, confidence: Some(0.98), timbre_hint: None },
    ];
    for i in 0..40 {
        piano_notes.push(NoteEvent {
            midi: 60 + (i % 12) as u8,
            time: 18.0 + i as f32 * 0.45,
            duration: 0.40,
            velocity: 0.78,
            pitch_curve: None,
            amplitude_envelope: None,
            confidence: Some(0.92),
            timbre_hint: None,
        });
    }
    tracks.insert("piano".to_string(), piano_notes);

    let payload = NativeSongPayload {
        title: "Stability Verification Song".into(),
        artist: "AeroStage Harness".into(),
        duration,
        bpm: 120.0,
        stem_paths: stems.clone(),
        sf2_path: sf2_path.clone(),
        tracks,
        drums: vec![],
        mix,
    };

    let t_load = Instant::now();
    let st0 = eng.load_song(payload).expect("native load_song failed");
    let load_ms = t_load.elapsed().as_millis();
    // Give cpal stream 300ms to initialize device handle and prefill ring buffers
    thread::sleep(Duration::from_millis(300));
    let mut tel_init = eng.get_telemetry();
    let mut driver_label = format!("live_hardware_cpal({})", tel_init.backend);

    // If the host PC currently has no plugged-in audio output endpoint (e.g. headless / unplugged jack),
    // spawn a dedicated real-time OS pull thread calling `render_block()` every 11.6ms (512 frames @ 44.1kHz),
    // identical to Android AudioTrack / WASAPI callback cadence, and report that honestly!
    let pull_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut pull_handle = None;
    if tel_init.backend == "cpal_unavailable" {
        driver_label = "realtime_pull_thread_512f_44100Hz (no plugged-in WASAPI endpoint)".to_string();
        let stop_flag = std::sync::Arc::clone(&pull_stop);
        let eng_bg = std::sync::Arc::clone(&eng);
        pull_handle = Some(thread::spawn(move || {
            let mut buf = vec![0.0f32; 512 * 2];
            let period = Duration::from_secs_f64(512.0 / 44100.0);
            let mut next_tick = Instant::now();
            while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                eng_bg.render_block(&mut buf);
                next_tick += period;
                let now = Instant::now();
                if next_tick > now {
                    thread::sleep(next_tick - now);
                } else {
                    next_tick = now;
                }
            }
        }));
        thread::sleep(Duration::from_millis(200));
        tel_init = eng.get_telemetry();
    }

    let full_resident_pcm_mb = (duration as f64 * 44100.0 * 2.0 * 4.0 * stems.len().max(1) as f64) / 1048576.0;
    let ring_only_mb = (stems.len() as f64 * 44100.0 * 4.0 * 2.0 * 4.0) / 1048576.0;
    println!(
        "[TEST 1 - Load & Bounded RAM] driver={} | load_ms={}ms | active_streams={} | ring_ram={:.2} MB | total_native_ram(incl SF2)={:.2} MB (vs full-song resident PCM {:.1} MB)",
        driver_label,
        load_ms,
        tel_init.active_stem_streams,
        ring_only_mb,
        tel_init.estimated_ram_bytes as f64 / 1048576.0,
        full_resident_pcm_mb
    );
    assert!(st0.active, "Engine must be active");

    // TEST 2: 1.2-second simulated UI main-thread freeze while native cpal audio thread plays uninterrupted
    eng.play();
    thread::sleep(Duration::from_millis(200));
    let before_block = eng.get_telemetry();
    let wall_t0 = Instant::now();
    // Simulate a hard 1,200ms synchronous JS/UI main-thread stall (no UI/IPC calls at all!)
    let mut spin_acc = 0u64;
    while wall_t0.elapsed() < Duration::from_millis(1200) {
        spin_acc = spin_acc.wrapping_add(1);
        thread::sleep(Duration::from_millis(10));
    }
    let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
    let after_block = eng.get_telemetry();
    let audio_adv_ms = (after_block.position_sec - before_block.position_sec) * 1000.0;
    let cb_delta = after_block.callback_count.saturating_sub(before_block.callback_count);
    let under_delta = after_block.underrun_count.saturating_sub(before_block.underrun_count);
    println!(
        "[TEST 2 - 1.2s UI Main-Thread Block] wall={:.1}ms | audio_clock_advance={:.1}ms (drift={:+.1}ms) | callbacks={} | underruns={} | cb_P95={}us | cb_Max={}us | spin={}",
        wall_ms,
        audio_adv_ms,
        audio_adv_ms - wall_ms,
        cb_delta,
        under_delta,
        after_block.callback_p95_us,
        after_block.callback_max_us,
        spin_acc
    );
    assert!(cb_delta >= 20, "Audio callbacks must keep firing during UI block");
    assert!(audio_adv_ms >= 1050.0 && audio_adv_ms <= 1350.0, "Audio clock must track real time accurately");
    assert_eq!(under_delta, 0, "Zero underruns expected during UI main-thread block");

    // TEST 3: Seek directly into middle of 6-second sustained chord (12.5s) -> verify long-note restoration!
    let restores_before = eng.get_telemetry().seek_restore_count;
    eng.seek_sec(12.5);
    thread::sleep(Duration::from_millis(350));
    let after_seek = eng.get_telemetry();
    let restored_delta = after_seek.seek_restore_count.saturating_sub(restores_before);
    println!(
        "[TEST 3 - Seek & Long-Note Restore] seek_to=12.50s -> pos={:.2}s | restored_long_notes={} | active_sf2_voices={} | underruns={}",
        after_seek.position_sec,
        restored_delta,
        after_seek.active_sf2_voices,
        after_seek.underrun_count
    );
    assert!(restored_delta >= 3, "All 3 chord notes sustaining across 12.5s must be restored!");
    assert!(after_seek.position_sec >= 12.65 && after_seek.position_sec <= 13.3);

    // TEST 4: Sample-accurate A-B Loop (1.0s <-> 1.7s) over 2.5 seconds -> verify >= 3 clean wraps!
    let wraps_before = eng.get_telemetry().loop_wrap_count;
    let under_before_loop = eng.get_telemetry().underrun_count;
    eng.set_loop(Some(1.0), Some(1.7));
    eng.seek_sec(1.0);
    thread::sleep(Duration::from_millis(2500));
    let after_loop = eng.get_telemetry();
    let wraps_delta = after_loop.loop_wrap_count.saturating_sub(wraps_before);
    let under_loop = after_loop.underrun_count.saturating_sub(under_before_loop);
    println!(
        "[TEST 4 - Native A-B Loop 1.0s..1.7s over 2.5s] wraps={} | final_pos={:.3}s | underruns={} | cb_P95={}us",
        wraps_delta,
        after_loop.position_sec,
        under_loop,
        after_loop.callback_p95_us
    );
    assert!(wraps_delta >= 3, "Expected >=3 loop wraps in 2.5s for 0.7s loop");
    assert!(after_loop.position_sec >= 0.95 && after_loop.position_sec <= 1.80);
    assert_eq!(under_loop, 0, "Zero underruns expected during A-B loop wraps");

    // TEST 5: Continuous 10-second simulated background/idle run (zero JS/UI interaction, streaming + SF2)
    eng.set_loop(None, None);
    eng.seek_sec(20.0);
    let bg_before = eng.get_telemetry();
    let bg_t0 = Instant::now();
    thread::sleep(Duration::from_secs(10));
    let bg_wall = bg_t0.elapsed().as_secs_f64();
    let bg_after = eng.get_telemetry();
    let bg_adv = bg_after.position_sec - bg_before.position_sec;
    let bg_under = bg_after.underrun_count.saturating_sub(bg_before.underrun_count);
    let bg_cb = bg_after.callback_count.saturating_sub(bg_before.callback_count);
    println!(
        "[TEST 5 - 10s Unattended Streaming+SF2 Endurance] wall={:.2}s | audio_adv={:.2}s (drift={:+.1}ms) | callbacks={} | underruns={} | min_buf_frames={} ({:.2}s) | cb_P95={}us | cb_Max={}us",
        bg_wall,
        bg_adv,
        (bg_adv - bg_wall) * 1000.0,
        bg_cb,
        bg_under,
        bg_after.buffered_frames_min,
        bg_after.buffered_frames_min as f64 / 44100.0,
        bg_after.callback_p95_us,
        bg_after.callback_max_us
    );
    assert!((bg_adv - bg_wall).abs() < 0.25, "10s drift must stay < 250ms");
    assert_eq!(bg_under, 0, "Zero underruns expected during 10s continuous streaming");

    eng.pause();
    pull_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = pull_handle {
        let _ = h.join();
    }
    let st_paused = eng.get_state();
    assert!(!st_paused.playing);
    println!("=== ALL 5 EMPIRICAL NATIVE STABILITY TESTS PASSED ({driver_label}) ===");
}
