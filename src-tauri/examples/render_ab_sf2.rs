use aerostage_lib::audio_decode::write_stereo_wav;
use aerostage_lib::synth::{render_sf2_tracks_cached, TrackSf2Request};
use std::path::PathBuf;
use std::time::Instant;

fn read_stereo_wav_f32(path: &std::path::Path) -> (Vec<f32>, Vec<f32>, u32) {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.unwrap_or(0) as f32 / 32768.0)
        .collect();
    let ch = spec.channels as usize;
    let frames = samples.len() / ch.max(1);
    let mut l = Vec::with_capacity(frames);
    let mut r = Vec::with_capacity(frames);
    for i in 0..frames {
        l.push(samples[i * ch]);
        r.push(if ch >= 2 { samples[i * ch + 1] } else { samples[i * ch] });
    }
    (l, r, spec.sample_rate)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: render_ab_sf2 <sf2_path> <tracks_json> <out_dir>");
        std::process::exit(1);
    }
    let sf2_path = PathBuf::from(&args[1]);
    let json_path = PathBuf::from(&args[2]);
    let out_dir = PathBuf::from(&args[3]);
    let cache_dir = out_dir.join("sf2_cache_test");

    let text = std::fs::read_to_string(&json_path).expect("read tracks json");
    let reqs: Vec<TrackSf2Request> = serde_json::from_str(&text).expect("parse tracks json");

    // Pass 1: Cold per-track render
    let t0 = Instant::now();
    let res1 = render_sf2_tracks_cached(&sf2_path, &cache_dir, &reqs).expect("render pass 1");
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Pass 2: Warm cache-hit verification (must all be cache_hit=true in ~1ms!)
    let t1 = Instant::now();
    let res2 = render_sf2_tracks_cached(&sf2_path, &cache_dir, &reqs).expect("render pass 2");
    let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(
        res2.iter().all(|r| r.cache_hit),
        "Pass 2 must hit cache for every track!"
    );

    println!(
        "RustySynth per-track render OK: {} tracks | cold={:.1}ms | warm_cache_hit={:.2}ms",
        res1.len(),
        cold_ms,
        warm_ms
    );

    // Copy individual tracks + mix full band (exact unity mix matching WebAudio mixer!)
    let mut mix_l: Vec<f32> = Vec::new();
    let mut mix_r: Vec<f32> = Vec::new();
    let mut sr_out = 44100u32;

    for r in &res1 {
        let dst = out_dir.join(format!("03_v260_rustysynth_sf2_{}.wav", r.inst_id));
        std::fs::copy(&r.wav_path, &dst).expect("copy track wav");
        let (l, rr, sr) = read_stereo_wav_f32(&dst);
        sr_out = sr;
        if mix_l.len() < l.len() {
            mix_l.resize(l.len(), 0.0);
            mix_r.resize(rr.len(), 0.0);
        }
        for i in 0..l.len() {
            mix_l[i] += l[i];
            mix_r[i] += rr[i];
        }
        println!(
            "  track={:8} prog={:3} ({}) size={:.1} KB key={} hit={}",
            r.inst_id,
            r.resolved_program,
            r.preset_name,
            r.size_bytes as f64 / 1024.0,
            r.cache_key,
            r.cache_hit
        );
    }

    // Write unnormalized raw mix + RMS-matched (-18.0 dBFS) mix for fair A/B listening
    let raw_full = out_dir.join("03_v260_rustysynth_sf2_full_raw.wav");
    write_stereo_wav(&raw_full, &mix_l, &mix_r, sr_out).expect("write raw full");

    let mut sum_sq = 0.0f64;
    for i in 0..mix_l.len() {
        let m = 0.5 * (mix_l[i] + mix_r[i]) as f64;
        sum_sq += m * m;
    }
    let cur_rms = (sum_sq / (mix_l.len().max(1) as f64) + 1e-12).sqrt();
    let target = 10.0f64.powf(-18.0 / 20.0);
    let g = (target / cur_rms).min(8.0) as f32;
    let m_l: Vec<f32> = mix_l.iter().map(|&v| (v * g).clamp(-0.98, 0.98)).collect();
    let m_r: Vec<f32> = mix_r.iter().map(|&v| (v * g).clamp(-0.98, 0.98)).collect();
    let matched_full = out_dir.join("03_v260_rustysynth_sf2_full_matched_m18db.wav");
    write_stereo_wav(&matched_full, &m_l, &m_r, sr_out).expect("write matched full");
    println!("Wrote full SF2 mix: {}", raw_full.display());
}
