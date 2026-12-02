//! AeroStage 3D — Native Rust Multi-Track Streaming Audio & Real-Time SF2 Playback Engine
//!
//! Architecture:
//! - **Chunked Streaming Decode + Bounded Ring Buffers**: Each active separated stem
//!   (`drums`, `bass`, `guitar`, `piano`, `vocals`, `other`, plus optional DrumSep sub-stems)
//!   is decoded incrementally by a background Symphonia 0.6 feeder thread into a fixed-size
//!   4-second stereo ring buffer (~1.41 MB/stem, ~8.5 MB total for 6 stems regardless of song
//!   length — replacing hundreds of MB of full-song resident PCM!).
//! - **Real-Time Native RustySynth SF2 Scheduler & Built-in Synth Fallback**: Notes, pitch bends,
//!   mute/solo/volume, program changes, seek long-note restoration, and sample-accurate A-B loop
//!   wraps execute directly inside the native audio render path with zero JS callback dependency.
//! - **Single Authoritative Native Clock**: Sample-accurate `AtomicU64` playback clock advanced
//!   only by the native audio output thread (immune to 1s+ WebView UI freezes or screen lock).
//! - **Cross-Platform Output**:
//!   - Desktop (Windows WASAPI / macOS CoreAudio / Linux ALSA): real-time `cpal` output stream.
//!   - Android: direct JNI exports (`Java_com_aerostage_piano3d_AeroStageNativeAudio_*`) pulled
//!     directly by the independent foreground `AeroStageMediaPlaybackService` (`AudioTrack` +
//!     `MediaSession` + `PARTIAL_WAKE_LOCK`) without any WebView JS callback dependency!

use crate::cache::{DrumEvent, NoteEvent};
use crate::synth::{default_gm_program_for_inst, resolve_available_preset};
use anyhow::{anyhow, Result};
use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, SeekMode, SeekTo, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::Time;

pub const ENGINE_SAMPLE_RATE: u32 = 44100;
/// Bounded per-stem ring buffer: 4.0 seconds of stereo f32 (~1.41 MB per stem).
pub const RING_CAPACITY_FRAMES: usize = (ENGINE_SAMPLE_RATE as usize) * 4;
/// Trigger feeder refill whenever buffered audio drops below 2.5 seconds.
const RING_LOW_WATER_FRAMES: usize = (ENGINE_SAMPLE_RATE as usize) * 5 / 2;

const INST_IDS: [&str; 9] = [
    "piano", "guitar", "bass", "vocals", "strings", "brass", "woodwind", "synth", "drums",
];
const SHARED_OTHER_INSTS: [&str; 4] = ["strings", "brass", "woodwind", "synth"];

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeMixConfig {
    #[serde(default = "default_master_vol")]
    pub master_volume: f32,
    #[serde(default)]
    pub master_muted: bool,
    #[serde(default)]
    pub sources: HashMap<String, String>, // inst_id -> "stem" | "sf2" | "synth"
    #[serde(default)]
    pub volumes: HashMap<String, f32>,
    #[serde(default)]
    pub mutes: HashMap<String, bool>,
    #[serde(default)]
    pub drum_sub_mutes: HashMap<String, bool>,
    #[serde(default)]
    pub solo: Option<String>,
    #[serde(default)]
    pub programs: HashMap<String, i32>,
    #[serde(default)]
    pub has_stems: bool,
    #[serde(default)]
    pub hybrid_mode: bool,
}

fn default_master_vol() -> f32 {
    0.82
}

impl Default for NativeMixConfig {
    fn default() -> Self {
        let mut sources = HashMap::new();
        let mut volumes = HashMap::new();
        let mut mutes = HashMap::new();
        let mut programs = HashMap::new();
        for &id in &INST_IDS {
            sources.insert(id.to_string(), "sf2".to_string());
            volumes.insert(id.to_string(), 1.0);
            mutes.insert(id.to_string(), false);
            let (_, prog, _, _, _) = default_gm_program_for_inst(id);
            programs.insert(id.to_string(), prog);
        }
        Self {
            master_volume: 0.82,
            master_muted: false,
            sources,
            volumes,
            mutes,
            drum_sub_mutes: HashMap::new(),
            solo: None,
            programs,
            has_stems: false,
            hybrid_mode: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct NativeSongPayload {
    pub title: String,
    #[serde(default)]
    pub artist: String,
    pub duration: f32,
    #[serde(default = "default_bpm")]
    pub bpm: f32,
    #[serde(default)]
    pub stem_paths: HashMap<String, String>,
    #[serde(default)]
    pub sf2_path: Option<String>,
    #[serde(default)]
    pub tracks: HashMap<String, Vec<NoteEvent>>,
    #[serde(default)]
    pub drums: Vec<DrumEvent>,
    #[serde(default)]
    pub mix: NativeMixConfig,
}

fn default_bpm() -> f32 {
    120.0
}

#[derive(Debug, Clone, Serialize)]
pub struct NativePlaybackState {
    pub active: bool,
    pub playing: bool,
    pub position_sec: f64,
    pub duration_sec: f64,
    pub playback_rate: f32,
    pub loop_a: Option<f64>,
    pub loop_b: Option<f64>,
    pub backend: String,
    pub title: String,
    pub artist: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct NativeAudioTelemetry {
    pub active: bool,
    pub backend: String,
    pub sample_rate: u32,
    pub playing: bool,
    pub position_sec: f64,
    pub underrun_count: u64,
    pub rust_underrun_count: u64,
    pub device_underrun_supported: bool,
    pub device_underrun_count: Option<u64>,
    pub device_short_write_count: u64,
    pub device_zero_write_count: u64,
    pub device_write_error_count: u64,
    pub device_last_write_error_code: i32,
    pub audio_thread_exception_count: u64,
    pub audio_thread_last_error: String,
    pub callback_count: u64,
    pub callback_p95_us: u64,
    pub callback_max_us: u64,
    pub estimated_ram_bytes: u64,
    pub buffered_frames_min: usize,
    pub active_stem_streams: usize,
    pub active_sf2_voices: u32,
    pub rustysynth_internal_steals: Option<u64>,
    pub builtin_voice_steals: u64,
    pub loop_wrap_count: u64,
    pub seek_restore_count: u64,
}

// =============================================================================
// 1. BOUNDED CIRCULAR STEREO RING BUFFER + SYMPHONIA CHUNKED STREAMING DECODER
// =============================================================================
struct BoundedStereoRing {
    data: Vec<f32>, // length = capacity_frames * 2 (interleaved L, R)
    cap_frames: usize,
    read_idx: usize,
    write_idx: usize,
    len_frames: usize,
    eof: bool,
    seek_gen: u64,
}

impl BoundedStereoRing {
    fn new(cap_frames: usize) -> Self {
        Self {
            data: vec![0.0f32; cap_frames * 2],
            cap_frames,
            read_idx: 0,
            write_idx: 0,
            len_frames: 0,
            eof: false,
            seek_gen: 0,
        }
    }

    fn clear_for_seek(&mut self, next_gen: u64) {
        self.read_idx = 0;
        self.write_idx = 0;
        self.len_frames = 0;
        self.eof = false;
        self.seek_gen = next_gen;
    }

    fn free_frames(&self) -> usize {
        self.cap_frames.saturating_sub(self.len_frames)
    }

    fn push_stereo(&mut self, left: &[f32], right: &[f32]) -> usize {
        let n = left.len().min(right.len()).min(self.free_frames());
        for i in 0..n {
            let base = self.write_idx * 2;
            self.data[base] = left[i];
            self.data[base + 1] = right[i];
            self.write_idx += 1;
            if self.write_idx == self.cap_frames {
                self.write_idx = 0;
            }
        }
        self.len_frames += n;
        n
    }

    /// Mixes `out_frames` stereo frames (advancing `src_frames` in the ring buffer for playback rate)
    /// into `out_interleaved` scaled by `gain`. Returns `(src_frames_read, hit_underrun)`.
    fn pop_mix_add_rate(
        &mut self,
        out_interleaved: &mut [f32],
        out_frames: usize,
        src_frames: usize,
        gain: f32,
    ) -> (usize, bool) {
        if src_frames == out_frames {
            return self.pop_mix_add(out_interleaved, out_frames, gain);
        }
        let avail = self.len_frames.min(src_frames);
        if gain.abs() > 1e-5 && avail > 0 && out_frames > 0 {
            let step = (avail as f64) / (out_frames as f64);
            let last = avail.saturating_sub(1);
            for i in 0..out_frames {
                let pos = i as f64 * step;
                let idx0 = (pos as usize).min(last);
                let idx1 = (idx0 + 1).min(last);
                let frac = (pos - idx0 as f64) as f32;
                let b0 = ((self.read_idx + idx0) % self.cap_frames) * 2;
                let b1 = ((self.read_idx + idx1) % self.cap_frames) * 2;
                let l = self.data[b0] * (1.0 - frac) + self.data[b1] * frac;
                let r = self.data[b0 + 1] * (1.0 - frac) + self.data[b1 + 1] * frac;
                out_interleaved[i * 2] += l * gain;
                out_interleaved[i * 2 + 1] += r * gain;
            }
        }
        self.read_idx = (self.read_idx + avail) % self.cap_frames;
        self.len_frames -= avail;
        let underrun = avail < src_frames && !self.eof;
        (avail, underrun)
    }

    fn pop_mix_add(&mut self, out_interleaved: &mut [f32], frames: usize, gain: f32) -> (usize, bool) {
        let avail = self.len_frames.min(frames);
        if gain.abs() > 1e-5 {
            for i in 0..avail {
                let base = self.read_idx * 2;
                out_interleaved[i * 2] += self.data[base] * gain;
                out_interleaved[i * 2 + 1] += self.data[base + 1] * gain;
                self.read_idx += 1;
                if self.read_idx == self.cap_frames {
                    self.read_idx = 0;
                }
            }
        } else {
            self.read_idx = (self.read_idx + avail) % self.cap_frames;
        }
        self.len_frames -= avail;
        let underrun = avail < frames && !self.eof;
        (avail, underrun)
    }

    fn ram_bytes(&self) -> usize {
        self.data.capacity() * std::mem::size_of::<f32>()
    }
}

struct OpenSymphoniaStream {
    format: Box<dyn symphonia::core::formats::FormatReader>,
    decoder: Box<dyn symphonia::core::codecs::audio::AudioDecoder>,
    track_id: u32,
    src_sr: u32,
    interleaved_scratch: Vec<f32>,
    pending_l: Vec<f32>,
    pending_r: Vec<f32>,
    pending_off: usize,
    decoded_frames_44k: u64,
}

fn build_streaming_codec_registry() -> CodecRegistry {
    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Fallback);
    codecs
}

fn open_symphonia_stream(path: &Path) -> Result<OpenSymphoniaStream> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(&ext.to_ascii_lowercase());
    }
    let format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;
    let codecs = build_streaming_codec_registry();
    let dec_opts = AudioDecoderOptions::default();

    let mut selected = None;
    if let Some(tr) = format.default_track(TrackType::Audio) {
        if let Some(ap) = tr.codec_params.as_ref().and_then(|p| p.audio()) {
            if let Ok(dec) = codecs.make_audio_decoder(ap, &dec_opts) {
                selected = Some((tr.id, ap.sample_rate.unwrap_or(ENGINE_SAMPLE_RATE), dec));
            }
        }
    }
    if selected.is_none() {
        for tr in format.tracks() {
            if let Some(ap) = tr.codec_params.as_ref().and_then(|p| p.audio()) {
                if let Ok(dec) = codecs.make_audio_decoder(ap, &dec_opts) {
                    selected = Some((tr.id, ap.sample_rate.unwrap_or(ENGINE_SAMPLE_RATE), dec));
                    break;
                }
            }
        }
    }
    let (track_id, src_sr, decoder) =
        selected.ok_or_else(|| anyhow!("无法打开分轨音频解码流: {}", path.display()))?;
    Ok(OpenSymphoniaStream {
        format,
        decoder,
        track_id,
        src_sr: src_sr.max(8000),
        interleaved_scratch: Vec::with_capacity(8192),
        pending_l: Vec::new(),
        pending_r: Vec::new(),
        pending_off: 0,
        decoded_frames_44k: 0,
    })
}

fn linear_resample_chunk(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr || src_sr == 0 {
        return input.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = input.len().saturating_sub(1);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(last);
        let frac = (pos - idx as f64) as f32;
        let next = (idx + 1).min(last);
        out.push(input[idx] * (1.0 - frac) + input[next] * frac);
    }
    out
}

impl OpenSymphoniaStream {
    /// Decodes one packet into `pending_l` / `pending_r` at `ENGINE_SAMPLE_RATE`. Returns `false` on EOF.
    fn decode_next_packet(&mut self) -> bool {
        self.pending_l.clear();
        self.pending_r.clear();
        self.pending_off = 0;

        loop {
            let packet = match self.format.next_packet() {
                Ok(Some(p)) => p,
                Ok(None) => return false,
                Err(SymphoniaError::IoError(_)) => return false,
                Err(SymphoniaError::ResetRequired) => {
                    self.decoder.reset();
                    continue;
                }
                Err(_) => return false,
            };
            if packet.track_id != self.track_id {
                continue;
            }
            let decoded: GenericAudioBufferRef<'_> = match self.decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(_) => return false,
            };
            let spec = decoded.spec();
            if spec.rate() > 0 {
                self.src_sr = spec.rate();
            }
            let ch = spec.channels().count().max(1);
            if decoded.frames() == 0 {
                continue;
            }
            self.interleaved_scratch.clear();
            decoded.copy_to_vec_interleaved(&mut self.interleaved_scratch);

            let mut l = Vec::with_capacity(decoded.frames());
            let mut r = Vec::with_capacity(decoded.frames());
            match ch {
                1 => {
                    for &s in &self.interleaved_scratch {
                        l.push(s);
                        r.push(s);
                    }
                }
                _ => {
                    for frame in self.interleaved_scratch.chunks_exact(ch) {
                        l.push(frame[0]);
                        r.push(frame[1]);
                    }
                }
            }
            if self.src_sr != ENGINE_SAMPLE_RATE {
                l = linear_resample_chunk(&l, self.src_sr, ENGINE_SAMPLE_RATE);
                r = linear_resample_chunk(&r, self.src_sr, ENGINE_SAMPLE_RATE);
            }
            self.decoded_frames_44k += l.len() as u64;
            self.pending_l = l;
            self.pending_r = r;
            return true;
        }
    }

    fn seek_to_frame(&mut self, path: &Path, target_frame_44k: u64) {
        self.pending_l.clear();
        self.pending_r.clear();
        self.pending_off = 0;
        let target_sec = (target_frame_44k as f64 / ENGINE_SAMPLE_RATE as f64).max(0.0);
        let seek_time = Time::try_from_secs_f64(target_sec).unwrap_or_default();
        let seek_ok = self
            .format
            .seek(
                SeekMode::Accurate,
                SeekTo::Time {
                    time: seek_time,
                    track_id: Some(self.track_id),
                },
            )
            .or_else(|_| {
                self.format.seek(
                    SeekMode::Coarse,
                    SeekTo::Time {
                        time: seek_time,
                        track_id: Some(self.track_id),
                    },
                )
            })
            .is_ok();
        if seek_ok {
            self.decoder.reset();
            self.decoded_frames_44k = target_frame_44k;
            return;
        }
        // Fallback for non-indexed streams: reopen cleanly and skip ahead
        if let Ok(mut fresh) = open_symphonia_stream(path) {
            let mut skipped = 0u64;
            while skipped < target_frame_44k {
                if !fresh.decode_next_packet() {
                    break;
                }
                let pkt_len = fresh.pending_l.len() as u64;
                if skipped + pkt_len > target_frame_44k {
                    fresh.pending_off = (target_frame_44k - skipped) as usize;
                    break;
                }
                skipped += pkt_len;
                fresh.pending_l.clear();
                fresh.pending_r.clear();
            }
            fresh.decoded_frames_44k = target_frame_44k;
            *self = fresh;
        }
    }
}

struct LoopLeadIn {
    start_frame: u64,
    left: Vec<f32>,
    right: Vec<f32>,
}

struct StemStreamSlot {
    stem_key: String,
    path: PathBuf,
    ring: Arc<Mutex<BoundedStereoRing>>,
    loop_lead_in: Arc<Mutex<Option<LoopLeadIn>>>,
}

struct FeederShared {
    seek_gen: AtomicU64,
    seek_target_frame: AtomicU64,
    /// When true, feeder appends decoded audio AFTER the pre-populated ring contents
    /// instead of clearing the ring (used for zero-underrun instant A-B loop wraps!).
    seek_append_mode: AtomicBool,
    shutdown: AtomicBool,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    ready_lock: Mutex<u64>,
    ready_cv: Condvar,
}

struct StemFeederGroup {
    slots: Vec<StemStreamSlot>,
    shared: Arc<FeederShared>,
    handle: Option<JoinHandle<()>>,
}

impl StemFeederGroup {
    fn start(stem_paths: &HashMap<String, String>) -> Self {
        let mut slots = Vec::new();
        for (k, p_str) in stem_paths {
            let p = PathBuf::from(p_str);
            if p.is_file() {
                slots.push(StemStreamSlot {
                    stem_key: k.clone(),
                    path: p,
                    ring: Arc::new(Mutex::new(BoundedStereoRing::new(RING_CAPACITY_FRAMES))),
                    loop_lead_in: Arc::new(Mutex::new(None)),
                });
            }
        }

        let shared = Arc::new(FeederShared {
            seek_gen: AtomicU64::new(1),
            seek_target_frame: AtomicU64::new(0),
            seek_append_mode: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            ready_lock: Mutex::new(0),
            ready_cv: Condvar::new(),
        });

        let thread_slots: Vec<(PathBuf, Arc<Mutex<BoundedStereoRing>>)> = slots
            .iter()
            .map(|s| (s.path.clone(), Arc::clone(&s.ring)))
            .collect();
        let sh = Arc::clone(&shared);

        let handle = if !thread_slots.is_empty() {
            thread::Builder::new()
                .name("aerostage-stem-feeder".into())
                .spawn(move || {
                    let mut decoders: Vec<Option<OpenSymphoniaStream>> = thread_slots
                        .iter()
                        .map(|(p, _)| open_symphonia_stream(p).ok())
                        .collect();
                    let mut last_gen = 0u64;

                    while !sh.shutdown.load(Ordering::Relaxed) {
                        let cur_gen = sh.seek_gen.load(Ordering::Acquire);
                        if cur_gen != last_gen {
                            let target = sh.seek_target_frame.load(Ordering::Acquire);
                            let append_mode = sh.seek_append_mode.load(Ordering::Acquire);
                            for (i, (path, ring)) in thread_slots.iter().enumerate() {
                                if !append_mode {
                                    if let Ok(mut r) = ring.lock() {
                                        r.clear_for_seek(cur_gen);
                                    }
                                }
                                if let Some(dec) = decoders[i].as_mut() {
                                    dec.seek_to_frame(path, target);
                                } else {
                                    decoders[i] = open_symphonia_stream(path).ok();
                                    if let Some(dec) = decoders[i].as_mut() {
                                        dec.seek_to_frame(path, target);
                                    }
                                }
                            }
                            last_gen = cur_gen;
                            // Prime ~0.50s immediately before signaling seek ready (~43 RT callbacks of headroom)
                            let prime_target = (ENGINE_SAMPLE_RATE as usize) / 2;
                            for (i, (_, ring)) in thread_slots.iter().enumerate() {
                                Self::fill_slot(decoders[i].as_mut(), ring, prime_target, cur_gen, &sh);
                            }
                            if let Ok(mut rg) = sh.ready_lock.lock() {
                                *rg = cur_gen;
                                sh.ready_cv.notify_all();
                            }
                        }

                        let mut did_work = false;
                        for (i, (_, ring)) in thread_slots.iter().enumerate() {
                            if sh.seek_gen.load(Ordering::Acquire) != last_gen {
                                break;
                            }
                            let need_fill = ring
                                .lock()
                                .map(|r| !r.eof && r.len_frames < RING_LOW_WATER_FRAMES)
                                .unwrap_or(false);
                            if need_fill {
                                Self::fill_slot(
                                    decoders[i].as_mut(),
                                    ring,
                                    RING_CAPACITY_FRAMES - 2048,
                                    last_gen,
                                    &sh,
                                );
                                did_work = true;
                            }
                        }

                        if !did_work && !sh.shutdown.load(Ordering::Relaxed) {
                            if let Ok(guard) = sh.wake_lock.lock() {
                                let _ = sh.wake_cv.wait_timeout(guard, Duration::from_millis(12));
                            }
                        }
                    }
                })
                .ok()
        } else {
            None
        };

        let group = Self {
            slots,
            shared,
            handle,
        };
        group.wait_seek_ready(1, Duration::from_millis(250));
        group
    }

    fn fill_slot(
        dec_opt: Option<&mut OpenSymphoniaStream>,
        ring: &Arc<Mutex<BoundedStereoRing>>,
        target_fill: usize,
        expected_gen: u64,
        sh: &FeederShared,
    ) {
        let Some(dec) = dec_opt else {
            if let Ok(mut r) = ring.lock() {
                r.eof = true;
            }
            return;
        };
        loop {
            if sh.shutdown.load(Ordering::Relaxed)
                || sh.seek_gen.load(Ordering::Acquire) != expected_gen
            {
                return;
            }
            let (cur_len, free) = match ring.lock() {
                Ok(r) => {
                    if r.seek_gen != expected_gen || r.eof {
                        return;
                    }
                    (r.len_frames, r.free_frames())
                }
                Err(_) => return,
            };
            if cur_len >= target_fill || free < 512 {
                return;
            }

            if dec.pending_off >= dec.pending_l.len() {
                if !dec.decode_next_packet() {
                    if let Ok(mut r) = ring.lock() {
                        if r.seek_gen == expected_gen {
                            r.eof = true;
                        }
                    }
                    return;
                }
            }
            let avail_pkt = dec.pending_l.len().saturating_sub(dec.pending_off);
            if avail_pkt == 0 {
                continue;
            }
            if let Ok(mut r) = ring.lock() {
                if r.seek_gen != expected_gen {
                    return;
                }
                let pushed = r.push_stereo(
                    &dec.pending_l[dec.pending_off..],
                    &dec.pending_r[dec.pending_off..],
                );
                dec.pending_off += pushed;
                if pushed == 0 {
                    return;
                }
            }
        }
    }

    fn clear_loop_lead_in(&self) {
        for slot in &self.slots {
            if let Ok(mut cache) = slot.loop_lead_in.lock() {
                *cache = None;
            }
        }
    }

    /// Zero-blocking instant A-B loop wrap for the real-time audio callback:
    /// pushes the pre-decoded 1.25s Loop-A lead-in straight into every ring buffer and
    /// schedules the background feeder thread to seek asynchronously to `loop_a + lead_len`.
    fn instant_loop_wrap(&self, loop_a_frame: u64) -> bool {
        if self.slots.is_empty() {
            return true;
        }
        // Check if all slots have a matching pre-decoded lead-in
        let mut lead_len_opt: Option<usize> = None;
        for slot in &self.slots {
            let ok = slot
                .loop_lead_in
                .try_lock()
                .ok()
                .and_then(|g| g.as_ref().filter(|c| c.start_frame == loop_a_frame && !c.left.is_empty()).map(|c| c.left.len()));
            match ok {
                Some(n) => {
                    lead_len_opt = Some(lead_len_opt.map_or(n, |cur| cur.min(n)));
                }
                None => return false,
            }
        }
        let lead_len = lead_len_opt.unwrap_or(0);
        if lead_len < 4096 {
            return false;
        }
        self.shared
            .seek_target_frame
            .store(loop_a_frame + lead_len as u64, Ordering::Release);
        self.shared.seek_append_mode.store(true, Ordering::Release);
        let next_gen = self.shared.seek_gen.fetch_add(1, Ordering::AcqRel) + 1;
        for slot in &self.slots {
            if let (Ok(mut r), Ok(c_guard)) = (slot.ring.try_lock(), slot.loop_lead_in.try_lock()) {
                r.clear_for_seek(next_gen);
                if let Some(lead) = c_guard.as_ref() {
                    let n = lead_len.min(lead.left.len());
                    r.push_stereo(&lead.left[..n], &lead.right[..n]);
                }
            }
        }
        self.shared.wake_cv.notify_all();
        true
    }

    fn request_seek(&self, target_frame: u64, wait_ms: u64) {
        if self.slots.is_empty() {
            return;
        }
        self.shared
            .seek_target_frame
            .store(target_frame, Ordering::Release);
        self.shared.seek_append_mode.store(false, Ordering::Release);
        let next_gen = self.shared.seek_gen.fetch_add(1, Ordering::AcqRel) + 1;
        // Immediately clear rings so stale pre-seek samples are never played while feeder seeks
        for slot in &self.slots {
            if let Ok(mut r) = slot.ring.lock() {
                r.clear_for_seek(next_gen);
            }
        }
        self.shared.wake_cv.notify_all();
        if wait_ms > 0 {
            self.wait_seek_ready(next_gen, Duration::from_millis(wait_ms));
        }
    }

    /// Launches a non-blocking seek and returns `(shared, target_gen)` so caller can wait
    /// WITHOUT holding `NativeAudioEngine::inner` mutex (preventing RT callback contention!).
    fn start_seek_async(&self, target_frame: u64) -> Option<(Arc<FeederShared>, u64)> {
        if self.slots.is_empty() {
            return None;
        }
        self.shared
            .seek_target_frame
            .store(target_frame, Ordering::Release);
        self.shared.seek_append_mode.store(false, Ordering::Release);
        let next_gen = self.shared.seek_gen.fetch_add(1, Ordering::AcqRel) + 1;
        for slot in &self.slots {
            if let Ok(mut r) = slot.ring.lock() {
                r.clear_for_seek(next_gen);
            }
        }
        self.shared.wake_cv.notify_all();
        Some((Arc::clone(&self.shared), next_gen))
    }

    fn wait_shared_seek_ready(shared: &FeederShared, target_gen: u64, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        if let Ok(mut rg) = shared.ready_lock.lock() {
            while *rg < target_gen {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                match shared.ready_cv.wait_timeout(rg, deadline - now) {
                    Ok((guard, _)) => rg = guard,
                    Err(_) => break,
                }
            }
        }
    }

    fn wait_seek_ready(&self, target_gen: u64, timeout: Duration) {
        if self.slots.is_empty() {
            return;
        }
        let deadline = Instant::now() + timeout;
        if let Ok(mut guard) = self.shared.ready_lock.lock() {
            while *guard < target_gen {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                match self.shared.ready_cv.wait_timeout(guard, rem) {
                    Ok((g, _)) => guard = g,
                    Err(_) => break,
                }
            }
        }
    }

    fn wake(&self) {
        self.shared.wake_cv.notify_all();
    }

    fn total_ram_bytes(&self) -> u64 {
        self.slots
            .iter()
            .filter_map(|s| s.ring.lock().ok().map(|r| r.ram_bytes() as u64))
            .sum()
    }

    fn min_buffered_frames(&self) -> usize {
        self.slots
            .iter()
            .filter_map(|s| s.ring.lock().ok().map(|r| r.len_frames))
            .min()
            .unwrap_or(0)
    }
}

impl Drop for StemFeederGroup {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.wake_cv.notify_all();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// =============================================================================
// 2. REAL-TIME NATIVE SYNTH SCHEDULER (RUSTYSYNTH SF2 + LIGHTWEIGHT BUILTIN)
// =============================================================================
#[derive(Debug, Clone)]
struct CompiledNote {
    inst_idx: usize,
    midi: u8,
    start_frame: u64,
    end_frame: u64,
    vel_midi: i32,
    vel_f32: f32,
    drum_kind: Option<String>,
}

struct BuiltinVoice {
    inst_idx: usize,
    midi: u8,
    phase: f32,
    freq: f32,
    vel: f32,
    end_frame: u64,
    release_env: f32,
    releasing: bool,
    steal_fade: f32,
    stealing: bool,
    is_drum: bool,
    noise_seed: u32,
}

struct LiveBuiltinSynth {
    voices: Vec<BuiltinVoice>,
    max_voices: usize,
    steal_count: u64,
}

impl LiveBuiltinSynth {
    fn new(max_voices: usize) -> Self {
        Self {
            voices: Vec::with_capacity(max_voices),
            max_voices,
            steal_count: 0,
        }
    }

    fn clear(&mut self) {
        self.voices.clear();
    }

    fn trigger(&mut self, inst_idx: usize, midi: u8, vel: f32, end_frame: u64, is_drum: bool) {
        if self.voices.len() >= self.max_voices {
            // Release-first voice stealing with smooth de-click
            if let Some(pos) = self.voices.iter().position(|v| v.releasing) {
                self.voices.remove(pos);
            } else if !self.voices.is_empty() {
                self.voices.remove(0);
            }
            self.steal_count += 1;
        }
        let freq = 440.0 * 2.0f32.powf((midi as f32 - 69.0) / 12.0);
        self.voices.push(BuiltinVoice {
            inst_idx,
            midi,
            phase: 0.0,
            freq,
            vel: vel.clamp(0.05, 1.0),
            end_frame,
            release_env: 1.0,
            releasing: false,
            steal_fade: 1.0,
            stealing: false,
            is_drum,
            noise_seed: (midi as u32).wrapping_mul(1103515245).wrapping_add(12345),
        });
    }

    fn render_add(
        &mut self,
        out_interleaved: &mut [f32],
        frames: usize,
        cur_frame: u64,
        track_gains: &[f32; 9],
    ) {
        let inv_sr = 1.0 / ENGINE_SAMPLE_RATE as f32;
        let rel_step = 1.0 / (0.14 * ENGINE_SAMPLE_RATE as f32);
        let steal_step = 1.0 / (0.012 * ENGINE_SAMPLE_RATE as f32);
        let mut i = 0usize;
        while i < self.voices.len() {
            let v = &mut self.voices[i];
            let g = track_gains[v.inst_idx];
            let pan = match v.inst_idx {
                0 => -0.08f32,
                1 => -0.25,
                2 => 0.0,
                3 => 0.0,
                4 => 0.30,
                5 => 0.20,
                6 => -0.20,
                7 => 0.24,
                _ => 0.0,
            };
            let g_l = g * (0.5 * (1.0 - pan)).sqrt() * 0.22;
            let g_r = g * (0.5 * (1.0 + pan)).sqrt() * 0.22;
            let mut alive = true;

            for f in 0..frames {
                let sample_frame = cur_frame + f as u64;
                if sample_frame >= v.end_frame {
                    v.releasing = true;
                }
                if v.releasing {
                    v.release_env -= rel_step;
                    if v.release_env <= 0.0005 {
                        alive = false;
                        break;
                    }
                }
                if v.stealing {
                    v.steal_fade -= steal_step;
                    if v.steal_fade <= 0.0005 {
                        alive = false;
                        break;
                    }
                }

                let sig = if v.is_drum {
                    if v.midi <= 36 {
                        let env = v.release_env.powi(2);
                        let f_sweep = 48.0 + 110.0 * env;
                        v.phase = (v.phase + f_sweep * inv_sr) % 1.0;
                        (v.phase * std::f32::consts::TAU).sin() * env * 1.6
                    } else {
                        v.noise_seed = v.noise_seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let n = ((v.noise_seed >> 9) as f32 / 8388608.0) - 1.0;
                        n * v.release_env * 0.85
                    }
                } else {
                    v.phase = (v.phase + v.freq * inv_sr) % 1.0;
                    let p = v.phase * std::f32::consts::TAU;
                    // Lightweight rich harmonic sum
                    (p.sin() + 0.45 * (2.0 * p).sin() + 0.22 * (3.0 * p).sin()) * 0.62
                };

                let amp = sig * v.vel * v.release_env * v.steal_fade;
                out_interleaved[f * 2] += amp * g_l;
                out_interleaved[f * 2 + 1] += amp * g_r;
            }
            if !alive {
                self.voices.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }
}

struct ActiveSongState {
    title: String,
    artist: String,
    duration_frames: u64,
    notes: Vec<CompiledNote>,
    next_note_idx: usize,
    active_sf2_notes: Vec<(i32, i32, u64)>, // (channel, midi, off_frame)
    sf2_ram_bytes: u64,
    sf2_synth: Option<Synthesizer>,
    sf2_left: Vec<f32>,
    sf2_right: Vec<f32>,
    builtin: LiveBuiltinSynth,
    feeder: Option<StemFeederGroup>,
    mix: NativeMixConfig,
    last_programs: [i32; 9],
}

impl ActiveSongState {
    fn channel_for_inst(inst_idx: usize) -> i32 {
        if inst_idx == 8 {
            9
        } else {
            inst_idx as i32
        }
    }

    fn apply_sf2_channel_mix(&mut self) {
        if self.sf2_synth.is_none() {
            return;
        }
        let mut params = [(0i32, 0i32, 64i32, 0i32, 0i32); 9];
        for (idx, &id) in INST_IDS.iter().enumerate() {
            let ch = Self::channel_for_inst(idx);
            let (_, def_prog, pan, base_cc7, rev) = default_gm_program_for_inst(id);
            let prog = self.mix.programs.get(id).copied().unwrap_or(def_prog).clamp(0, 127);
            let src = self.effective_source(id);
            let audible = self.is_inst_audible(id);
            let vol = self.mix.volumes.get(id).copied().unwrap_or(1.0).clamp(0.0, 1.5);
            let eff_gain = if audible && src == "sf2" {
                vol
            } else if audible && src == "stem" && self.mix.hybrid_mode {
                vol * 0.38
            } else {
                0.0
            };
            let cc7 = ((base_cc7 as f32 * eff_gain).round() as i32).clamp(0, 127);
            params[idx] = (ch, prog, pan, cc7, rev);
        }
        if let Some(synth) = self.sf2_synth.as_mut() {
            for (idx, &(ch, prog, pan, cc7, rev)) in params.iter().enumerate() {
                if idx < 8 && self.last_programs[idx] != prog {
                    synth.process_midi_message(ch, 0xC0, prog, 0);
                    self.last_programs[idx] = prog;
                }
                synth.process_midi_message(ch, 0xB0, 10, pan);
                synth.process_midi_message(ch, 0xB0, 7, cc7);
                synth.process_midi_message(ch, 0xB0, 91, rev);
            }
        }
    }

    fn effective_source(&self, inst_id: &str) -> &str {
        if let Some(s) = self.mix.sources.get(inst_id) {
            if s == "stem" && self.mix.has_stems {
                return "stem";
            }
            if s == "sf2" {
                return if self.sf2_synth.is_some() { "sf2" } else { "synth" };
            }
            if s == "synth" {
                return "synth";
            }
        }
        if self.mix.has_stems {
            "stem"
        } else if self.sf2_synth.is_some() {
            "sf2"
        } else {
            "synth"
        }
    }

    fn is_inst_audible(&self, inst_id: &str) -> bool {
        if let Some(solo) = self.mix.solo.as_deref() {
            if solo.starts_with("drum:") {
                return inst_id == "drums";
            }
            return solo == inst_id;
        }
        !self.mix.mutes.get(inst_id).copied().unwrap_or(false)
    }

    fn compute_stem_gain(&self, stem_key: &str) -> f32 {
        if !self.mix.has_stems {
            return 0.0;
        }
        let mix_scale = if self.mix.hybrid_mode { 0.85 } else { 1.0 };
        let vol = |id: &str| self.mix.volumes.get(id).copied().unwrap_or(1.0).clamp(0.0, 1.5);

        if matches!(stem_key, "kick" | "snare" | "hihat" | "drums_other") {
            if self.effective_source("drums") != "stem" {
                return 0.0;
            }
            let sub_muted = self.mix.drum_sub_mutes.get(stem_key).copied().unwrap_or(false);
            let audible = if let Some(solo) = self.mix.solo.as_deref() {
                if solo == "drums" {
                    !sub_muted
                } else if let Some(piece) = solo.strip_prefix("drum:") {
                    piece == stem_key
                } else {
                    false
                }
            } else {
                !self.mix.mutes.get("drums").copied().unwrap_or(false) && !sub_muted
            };
            return if audible { vol("drums") * mix_scale } else { 0.0 };
        }

        if stem_key == "other" {
            if self.mix.solo.as_deref().map(|s| s.starts_with("drum:")).unwrap_or(false) {
                return 0.0;
            }
            let mut max_v = 0.0f32;
            let mut any_aud = false;
            for &id in &SHARED_OTHER_INSTS {
                if self.effective_source(id) == "stem" && self.is_inst_audible(id) {
                    any_aud = true;
                    max_v = max_v.max(vol(id));
                }
            }
            return if any_aud { max_v * mix_scale } else { 0.0 };
        }

        if self.effective_source(stem_key) != "stem" {
            return 0.0;
        }
        if self.is_inst_audible(stem_key) {
            vol(stem_key) * mix_scale
        } else {
            0.0
        }
    }

    fn all_notes_off(&mut self) {
        if let Some(synth) = self.sf2_synth.as_mut() {
            synth.note_off_all(true);
        }
        self.active_sf2_notes.clear();
        self.builtin.clear();
    }

    fn reset_cursor_and_restore_long_notes(&mut self, frame: u64) -> u64 {
        self.all_notes_off();
        self.next_note_idx = self.notes.partition_point(|n| n.start_frame < frame);
        let mut restored = 0u64;
        if frame > 441 {
            // Scan backward for any sustained melodic notes spanning across `frame`!
            let scan_start = self.next_note_idx.saturating_sub(128);
            for i in scan_start..self.next_note_idx {
                let n = &self.notes[i];
                if n.inst_idx == 8 {
                    continue; // never re-trigger past drum hits
                }
                if n.start_frame < frame && n.end_frame > frame + (ENGINE_SAMPLE_RATE as u64 / 16) {
                    let inst_id = INST_IDS[n.inst_idx];
                    if !self.is_inst_audible(inst_id) {
                        continue;
                    }
                    let src = self.effective_source(inst_id);
                    if src == "sf2" {
                        if let Some(synth) = self.sf2_synth.as_mut() {
                            let ch = Self::channel_for_inst(n.inst_idx);
                            let v = ((n.vel_midi as f32) * 0.88).round().clamp(16.0, 127.0) as i32;
                            synth.note_on(ch, n.midi as i32, v);
                            self.active_sf2_notes.push((ch, n.midi as i32, n.end_frame));
                            restored += 1;
                        }
                    } else if src == "synth" {
                        self.builtin.trigger(
                            n.inst_idx,
                            n.midi,
                            n.vel_f32 * 0.88,
                            n.end_frame,
                            false,
                        );
                        restored += 1;
                    }
                }
            }
        }
        restored
    }
}

// =============================================================================
// 3. UNIFIED NATIVE AUDIO ENGINE (DESKTOP CPAL + ANDROID JNI)
// =============================================================================
pub struct NativeAudioEngine {
    inner: Mutex<Option<ActiveSongState>>,
    playing: AtomicBool,
    position_frames: AtomicU64,
    duration_frames: AtomicU64,
    rate_x1000: AtomicU32,
    loop_a_frame: AtomicI64,
    loop_b_frame: AtomicI64,
    master_vol_x1000: AtomicU32,
    master_muted: AtomicBool,
    backend_name: Mutex<String>,

    // Telemetry
    underrun_count: AtomicU64,
    device_underrun_supported: AtomicBool,
    device_underrun_count: AtomicU64,
    device_short_write_count: AtomicU64,
    device_zero_write_count: AtomicU64,
    device_write_error_count: AtomicU64,
    device_last_write_error_code: AtomicI32,
    audio_thread_exception_count: AtomicU64,
    audio_thread_last_error: Mutex<String>,
    callback_count: AtomicU64,
    callback_max_us: AtomicU64,
    callback_ring_us: Mutex<Vec<u64>>,
    loop_wrap_count: AtomicU64,
    seek_restore_count: AtomicU64,
    active_sf2_voices: AtomicU32,
    sf2_cache: Mutex<Option<(PathBuf, u64, Arc<SoundFont>)>>,

    // Desktop cpal output thread holder
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    cpal_started: AtomicBool,
}

static GLOBAL_ENGINE: OnceLock<Arc<NativeAudioEngine>> = OnceLock::new();

pub fn global_native_audio() -> Arc<NativeAudioEngine> {
    Arc::clone(GLOBAL_ENGINE.get_or_init(|| Arc::new(NativeAudioEngine::new())))
}

impl NativeAudioEngine {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(None),
            playing: AtomicBool::new(false),
            position_frames: AtomicU64::new(0),
            duration_frames: AtomicU64::new(0),
            rate_x1000: AtomicU32::new(1000),
            loop_a_frame: AtomicI64::new(-1),
            loop_b_frame: AtomicI64::new(-1),
            master_vol_x1000: AtomicU32::new(820),
            master_muted: AtomicBool::new(false),
            backend_name: Mutex::new(
                if cfg!(target_os = "android") {
                    "android_audiotrack_jni".into()
                } else {
                    "cpal_native".into()
                },
            ),
            underrun_count: AtomicU64::new(0),
            device_underrun_supported: AtomicBool::new(false),
            device_underrun_count: AtomicU64::new(0),
            device_short_write_count: AtomicU64::new(0),
            device_zero_write_count: AtomicU64::new(0),
            device_write_error_count: AtomicU64::new(0),
            device_last_write_error_code: AtomicI32::new(0),
            audio_thread_exception_count: AtomicU64::new(0),
            audio_thread_last_error: Mutex::new(String::new()),
            callback_count: AtomicU64::new(0),
            callback_max_us: AtomicU64::new(0),
            callback_ring_us: Mutex::new(Vec::with_capacity(256)),
            loop_wrap_count: AtomicU64::new(0),
            seek_restore_count: AtomicU64::new(0),
            active_sf2_voices: AtomicU32::new(0),
            sf2_cache: Mutex::new(None),
            #[cfg(not(any(target_os = "android", target_os = "ios")))]
            cpal_started: AtomicBool::new(false),
        }
    }

    pub fn load_song(&self, payload: NativeSongPayload) -> Result<NativePlaybackState> {
        self.playing.store(false, Ordering::Release);
        self.position_frames.store(0, Ordering::Release);
        self.loop_a_frame.store(-1, Ordering::Release);
        self.loop_b_frame.store(-1, Ordering::Release);

        let dur_sec = (payload.duration as f64).max(1.0);
        let duration_frames = (dur_sec * ENGINE_SAMPLE_RATE as f64).round() as u64;
        self.duration_frames.store(duration_frames, Ordering::Release);

        // Compile all 9 instrument tracks into a single frame-sorted schedule
        let mut compiled = Vec::new();
        for (idx, &id) in INST_IDS.iter().enumerate() {
            if id == "drums" {
                for d in &payload.drums {
                    let st = (d.time.max(0.0) as f64 * ENGINE_SAMPLE_RATE as f64).round() as u64;
                    let dur = (d.duration.max(0.08) as f64 * ENGINE_SAMPLE_RATE as f64).round() as u64;
                    compiled.push(CompiledNote {
                        inst_idx: 8,
                        midi: d.midi,
                        start_frame: st,
                        end_frame: st + dur,
                        vel_midi: ((d.velocity * 127.0).round() as i32).clamp(20, 127),
                        vel_f32: d.velocity.clamp(0.1, 1.0),
                        drum_kind: Some(d.kind.clone()),
                    });
                }
            } else if let Some(list) = payload.tracks.get(id) {
                for n in list {
                    let st = (n.time.max(0.0) as f64 * ENGINE_SAMPLE_RATE as f64).round() as u64;
                    let dur = (n.duration.max(0.04) as f64 * ENGINE_SAMPLE_RATE as f64).round() as u64;
                    compiled.push(CompiledNote {
                        inst_idx: idx,
                        midi: n.midi,
                        start_frame: st,
                        end_frame: st + dur,
                        vel_midi: ((n.velocity * 127.0).round() as i32).clamp(16, 127),
                        vel_f32: n.velocity.clamp(0.1, 1.0),
                        drum_kind: None,
                    });
                }
            }
        }
        compiled.sort_by_key(|n| (n.start_frame, n.inst_idx, n.midi));

        // Load (or reuse cached) real-time RustySynth SF2 if provided and valid
        let mut sf2_synth: Option<Synthesizer> = None;
        let mut sf2_ram_bytes = 0u64;
        if let Some(p_str) = payload.sf2_path.as_deref() {
            let p = PathBuf::from(p_str);
            let cached_sf: Option<(u64, Arc<SoundFont>)> = self
                .sf2_cache
                .lock()
                .ok()
                .and_then(|g| g.as_ref().filter(|(cp, _, _)| cp == &p).map(|(_, sz, sf)| (*sz, Arc::clone(sf))));
            let loaded_sf = if let Some(hit) = cached_sf {
                Some(hit)
            } else if p.is_file() {
                File::open(&p).ok().and_then(|mut f| {
                    let sz = f.metadata().map(|m| m.len()).unwrap_or(0);
                    SoundFont::new(&mut f).ok().map(|sf| {
                        let arc = Arc::new(sf);
                        if let Ok(mut cg) = self.sf2_cache.lock() {
                            *cg = Some((p.clone(), sz, Arc::clone(&arc)));
                        }
                        (sz, arc)
                    })
                })
            } else {
                None
            };
            if let Some((sz, sf_arc)) = loaded_sf {
                sf2_ram_bytes = sz;
                let settings = SynthesizerSettings::new(ENGINE_SAMPLE_RATE as i32);
                if let Ok(mut syn) = Synthesizer::new(&sf_arc, &settings) {
                    for (idx, &id) in INST_IDS.iter().enumerate() {
                        if idx < 8 {
                            let (_, def_p, _, _, _) = default_gm_program_for_inst(id);
                            let req_p = payload.mix.programs.get(id).copied().unwrap_or(def_p);
                            let (res_p, _) = resolve_available_preset(&sf_arc, false, req_p);
                            syn.process_midi_message(idx as i32, 0xC0, res_p, 0);
                        }
                    }
                    sf2_synth = Some(syn);
                }
            }
        }

        // Start bounded chunked streaming decoders for any present stems (~1.41 MB/stem)
        let feeder = if !payload.stem_paths.is_empty() {
            Some(StemFeederGroup::start(&payload.stem_paths))
        } else {
            None
        };

        let mut mix = payload.mix;
        mix.has_stems = feeder.as_ref().map(|f| !f.slots.is_empty()).unwrap_or(false);
        self.master_vol_x1000.store(
            (mix.master_volume.clamp(0.0, 1.25) * 1000.0).round() as u32,
            Ordering::Release,
        );
        self.master_muted.store(mix.master_muted, Ordering::Release);

        let max_v = if cfg!(target_os = "android") { 28 } else { 64 };
        let mut song_state = ActiveSongState {
            title: payload.title,
            artist: payload.artist,
            duration_frames,
            notes: compiled,
            next_note_idx: 0,
            active_sf2_notes: Vec::with_capacity(64),
            sf2_ram_bytes,
            sf2_synth,
            sf2_left: vec![0.0f32; 2048],
            sf2_right: vec![0.0f32; 2048],
            builtin: LiveBuiltinSynth::new(max_v),
            feeder,
            mix,
            last_programs: [-1; 9],
        };
        song_state.apply_sf2_channel_mix();

        if let Ok(mut guard) = self.inner.lock() {
            *guard = Some(song_state);
        }

        #[cfg(not(any(target_os = "android", target_os = "ios")))]
        {
            self.ensure_desktop_output_started();
        }

        Ok(self.get_state())
    }

    pub fn update_mix(&self, mut mix: NativeMixConfig) {
        self.master_vol_x1000.store(
            (mix.master_volume.clamp(0.0, 1.25) * 1000.0).round() as u32,
            Ordering::Release,
        );
        self.master_muted.store(mix.master_muted, Ordering::Release);
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(st) = guard.as_mut() {
                mix.has_stems = st.feeder.as_ref().map(|f| !f.slots.is_empty()).unwrap_or(false);
                st.mix = mix;
                st.apply_sf2_channel_mix();
            }
        }
    }

    pub fn play(&self) {
        let dur = self.duration_frames.load(Ordering::Acquire);
        if dur == 0 {
            return;
        }
        let pos = self.position_frames.load(Ordering::Acquire);
        if pos >= dur.saturating_sub(4410) {
            self.seek_sec(0.0);
        } else if let Ok(mut guard) = self.inner.lock() {
            if let Some(st) = guard.as_mut() {
                let restored = st.reset_cursor_and_restore_long_notes(pos);
                if restored > 0 {
                    self.seek_restore_count.fetch_add(restored, Ordering::Relaxed);
                }
            }
        }
        self.playing.store(true, Ordering::Release);
    }

    pub fn pause(&self) {
        self.playing.store(false, Ordering::Release);
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(st) = guard.as_mut() {
                st.all_notes_off();
            }
        }
    }

    pub fn toggle_play(&self) -> bool {
        if self.playing.load(Ordering::Acquire) {
            self.pause();
            false
        } else {
            self.play();
            true
        }
    }

    pub fn seek_sec(&self, sec: f64) {
        let dur_f = self.duration_frames.load(Ordering::Acquire);
        let clamped_sec = sec.clamp(0.0, dur_f as f64 / ENGINE_SAMPLE_RATE as f64);
        let target_frame = (clamped_sec * ENGINE_SAMPLE_RATE as f64).round() as u64;
        // Temporarily mute RT progression during disk seek so RT callback never pops half-empty rings
        // and never contends on `self.inner` mutex!
        let was_playing = self.playing.swap(false, Ordering::AcqRel);
        self.position_frames.store(target_frame, Ordering::Release);

        let async_wait = if let Ok(mut guard) = self.inner.lock() {
            if let Some(st) = guard.as_mut() {
                let w = st.feeder.as_ref().and_then(|f| f.start_seek_async(target_frame));
                let restored = st.reset_cursor_and_restore_long_notes(target_frame);
                if restored > 0 {
                    self.seek_restore_count.fetch_add(restored, Ordering::Relaxed);
                }
                w
            } else {
                None
            }
        } else {
            None
        };

        // Wait for Symphonia feeder to prime new position OUTSIDE `self.inner` mutex!
        if let Some((sh, target_gen)) = async_wait {
            StemFeederGroup::wait_shared_seek_ready(&sh, target_gen, Duration::from_millis(350));
        }
        if was_playing {
            self.playing.store(true, Ordering::Release);
        }
    }

    pub fn set_rate(&self, rate: f32) {
        let clamped = rate.clamp(0.25, 2.5);
        self.rate_x1000
            .store((clamped * 1000.0).round() as u32, Ordering::Release);
    }

    pub fn set_loop(&self, loop_a: Option<f64>, loop_b: Option<f64>) {
        match (loop_a, loop_b) {
            (Some(a), Some(b)) if b > a + 0.05 => {
                let a_frame = (a.max(0.0) * ENGINE_SAMPLE_RATE as f64).round() as i64;
                let b_frame = (b.max(0.0) * ENGINE_SAMPLE_RATE as f64).round() as i64;
                // Pre-decode 1.25s Loop-A lead-in off the audio thread so loop wraps have 0 underruns!
                let slot_infos: Vec<(PathBuf, Arc<Mutex<Option<LoopLeadIn>>>)> = self
                    .inner
                    .lock()
                    .ok()
                    .and_then(|g| {
                        g.as_ref().and_then(|st| {
                            st.feeder.as_ref().map(|f| {
                                f.slots
                                    .iter()
                                    .map(|s| (s.path.clone(), Arc::clone(&s.loop_lead_in)))
                                    .collect()
                            })
                        })
                    })
                    .unwrap_or_default();
                let target_a = a_frame.max(0) as u64;
                let lead_frames = (ENGINE_SAMPLE_RATE as usize) * 5 / 4;
                for (path, cache_arc) in slot_infos {
                    if let Ok(mut dec) = open_symphonia_stream(&path) {
                        dec.seek_to_frame(&path, target_a);
                        let mut left = Vec::with_capacity(lead_frames);
                        let mut right = Vec::with_capacity(lead_frames);
                        while left.len() < lead_frames {
                            if dec.pending_off >= dec.pending_l.len() && !dec.decode_next_packet() {
                                break;
                            }
                            let take = (lead_frames - left.len())
                                .min(dec.pending_l.len().saturating_sub(dec.pending_off));
                            if take == 0 {
                                continue;
                            }
                            left.extend_from_slice(&dec.pending_l[dec.pending_off..dec.pending_off + take]);
                            right.extend_from_slice(&dec.pending_r[dec.pending_off..dec.pending_off + take]);
                            dec.pending_off += take;
                        }
                        if let Ok(mut c) = cache_arc.lock() {
                            *c = Some(LoopLeadIn {
                                start_frame: target_a,
                                left,
                                right,
                            });
                        }
                    }
                }
                self.loop_a_frame.store(a_frame, Ordering::Release);
                self.loop_b_frame.store(b_frame, Ordering::Release);
            }
            _ => {
                self.loop_a_frame.store(-1, Ordering::Release);
                self.loop_b_frame.store(-1, Ordering::Release);
                if let Ok(guard) = self.inner.lock() {
                    if let Some(st) = guard.as_ref() {
                        if let Some(feeder) = st.feeder.as_ref() {
                            feeder.clear_loop_lead_in();
                        }
                    }
                }
            }
        }
    }

    pub fn get_state(&self) -> NativePlaybackState {
        let pos_f = self.position_frames.load(Ordering::Acquire);
        let dur_f = self.duration_frames.load(Ordering::Acquire);
        let la = self.loop_a_frame.load(Ordering::Acquire);
        let lb = self.loop_b_frame.load(Ordering::Acquire);
        let backend = self
            .backend_name
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|_| "native".into());
        let (active, title, artist) = self
            .inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|s| (true, s.title.clone(), s.artist.clone())))
            .unwrap_or((false, String::new(), String::new()));

        NativePlaybackState {
            active,
            playing: self.playing.load(Ordering::Acquire),
            position_sec: pos_f as f64 / ENGINE_SAMPLE_RATE as f64,
            duration_sec: dur_f as f64 / ENGINE_SAMPLE_RATE as f64,
            playback_rate: self.rate_x1000.load(Ordering::Acquire) as f32 / 1000.0,
            loop_a: if la >= 0 {
                Some(la as f64 / ENGINE_SAMPLE_RATE as f64)
            } else {
                None
            },
            loop_b: if lb >= 0 {
                Some(lb as f64 / ENGINE_SAMPLE_RATE as f64)
            } else {
                None
            },
            backend,
            title,
            artist,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_device_diagnostics(
        &self,
        supported: bool,
        underrun_count: u64,
        short_writes: u64,
        zero_writes: u64,
        write_error_count: u64,
        last_write_error_code: i32,
        thread_exception_count: u64,
        last_thread_error: Option<String>,
    ) {
        self.device_underrun_supported.store(supported, Ordering::Release);
        if supported {
            self.device_underrun_count.store(underrun_count, Ordering::Release);
        }
        self.device_short_write_count.store(short_writes, Ordering::Release);
        self.device_zero_write_count.store(zero_writes, Ordering::Release);
        self.device_write_error_count.store(write_error_count, Ordering::Release);
        self.device_last_write_error_code.store(last_write_error_code, Ordering::Release);
        self.audio_thread_exception_count.store(thread_exception_count, Ordering::Release);
        if let Some(err) = last_thread_error {
            if !err.is_empty() {
                if let Ok(mut g) = self.audio_thread_last_error.lock() {
                    *g = err;
                }
            }
        }
    }

    pub fn get_telemetry(&self) -> NativeAudioTelemetry {
        let backend = self
            .backend_name
            .lock()
            .map(|s| s.clone())
            .unwrap_or_else(|_| "native".into());
        let (active, ram_bytes, min_buf, n_streams, steals) = self
            .inner
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref().map(|s| {
                    let feeder_ram = s.feeder.as_ref().map(|f| f.total_ram_bytes()).unwrap_or(0);
                    let min_b = s.feeder.as_ref().map(|f| f.min_buffered_frames()).unwrap_or(0);
                    let cnt = s.feeder.as_ref().map(|f| f.slots.len()).unwrap_or(0);
                    (true, feeder_ram + s.sf2_ram_bytes, min_b, cnt, s.builtin.steal_count)
                })
            })
            .unwrap_or((false, 0, 0, 0, 0));

        let p95 = self
            .callback_ring_us
            .lock()
            .ok()
            .map(|ring| {
                if ring.is_empty() {
                    return 0;
                }
                let mut sorted = ring.clone();
                sorted.sort_unstable();
                sorted[(sorted.len() * 95 / 100).min(sorted.len() - 1)]
            })
            .unwrap_or(0);

        let rust_underruns = self.underrun_count.load(Ordering::Relaxed);
        let dev_supported = self.device_underrun_supported.load(Ordering::Acquire);
        let dev_underruns = if dev_supported {
            Some(self.device_underrun_count.load(Ordering::Acquire))
        } else {
            None
        };
        let last_thread_err = self
            .audio_thread_last_error
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default();

        NativeAudioTelemetry {
            active,
            backend,
            sample_rate: ENGINE_SAMPLE_RATE,
            playing: self.playing.load(Ordering::Acquire),
            position_sec: self.position_frames.load(Ordering::Acquire) as f64
                / ENGINE_SAMPLE_RATE as f64,
            underrun_count: rust_underruns,
            rust_underrun_count: rust_underruns,
            device_underrun_supported: dev_supported,
            device_underrun_count: dev_underruns,
            device_short_write_count: self.device_short_write_count.load(Ordering::Acquire),
            device_zero_write_count: self.device_zero_write_count.load(Ordering::Acquire),
            device_write_error_count: self.device_write_error_count.load(Ordering::Acquire),
            device_last_write_error_code: self.device_last_write_error_code.load(Ordering::Acquire),
            audio_thread_exception_count: self.audio_thread_exception_count.load(Ordering::Acquire),
            audio_thread_last_error: last_thread_err,
            callback_count: self.callback_count.load(Ordering::Relaxed),
            callback_p95_us: p95,
            callback_max_us: self.callback_max_us.load(Ordering::Relaxed),
            estimated_ram_bytes: ram_bytes,
            buffered_frames_min: min_buf,
            active_stem_streams: n_streams,
            active_sf2_voices: self.active_sf2_voices.load(Ordering::Relaxed),
            rustysynth_internal_steals: None,
            builtin_voice_steals: steals,
            loop_wrap_count: self.loop_wrap_count.load(Ordering::Relaxed),
            seek_restore_count: self.seek_restore_count.load(Ordering::Relaxed),
        }
    }

    /// Core real-time stereo PCM renderer (`44.1 kHz`, interleaved `[L0, R0, L1, R1, ...]`).
    /// Called directly by desktop `cpal` callback, Android `AudioTrack` JNI thread, and
    /// deterministic unit/integration tests!
    pub fn render_block(&self, out_interleaved: &mut [f32]) -> usize {
        let t0 = Instant::now();
        let frames = out_interleaved.len() / 2;
        out_interleaved.fill(0.0);

        if frames == 0 || !self.playing.load(Ordering::Acquire) {
            return frames;
        }

        let mut guard = match self.inner.try_lock() {
            Ok(g) => g,
            Err(_) => {
                // Contended lock during song reload — output clean silence rather than blocking RT thread
                self.underrun_count.fetch_add(1, Ordering::Relaxed);
                return frames;
            }
        };
        let Some(song) = guard.as_mut() else {
            return frames;
        };

        let mut cur_frame = self.position_frames.load(Ordering::Acquire);
        let dur_frames = song.duration_frames;
        let la = self.loop_a_frame.load(Ordering::Acquire);
        let lb = self.loop_b_frame.load(Ordering::Acquire);

        // 1. Sample-accurate A-B Loop wrap strictly on the native audio clock!
        if la >= 0 && lb > la + 2205 && cur_frame >= lb as u64 {
            let target = la as u64;
            cur_frame = target;
            self.position_frames.store(target, Ordering::Release);
            if let Some(feeder) = song.feeder.as_ref() {
                if !feeder.instant_loop_wrap(target) {
                    feeder.request_seek(target, 0);
                }
            }
            let restored = song.reset_cursor_and_restore_long_notes(target);
            self.loop_wrap_count.fetch_add(1, Ordering::Relaxed);
            if restored > 0 {
                self.seek_restore_count.fetch_add(restored, Ordering::Relaxed);
            }
        }

        // 2. End-of-song check
        if dur_frames > 0 && cur_frame >= dur_frames {
            self.playing.store(false, Ordering::Release);
            song.all_notes_off();
            return frames;
        }

        let rate = self.rate_x1000.load(Ordering::Relaxed) as f64 / 1000.0;
        let advance = ((frames as f64) * rate).round().max(1.0) as u64;
        let block_end_frame = cur_frame + advance;

        // 3. Mix bounded chunked stems from ring buffers (rate-adapted when rate != 1.0)
        let mut any_underrun = false;
        if let Some(feeder) = song.feeder.as_ref() {
            let has_drum_subs = feeder.slots.iter().any(|s| s.stem_key == "kick");
            for slot in &feeder.slots {
                if has_drum_subs && slot.stem_key == "drums" {
                    continue;
                }
                let gain = song.compute_stem_gain(&slot.stem_key);
                if let Ok(mut ring) = slot.ring.lock() {
                    let (_, under) = ring.pop_mix_add_rate(out_interleaved, frames, advance as usize, gain);
                    if under && gain > 0.001 {
                        any_underrun = true;
                    }
                }
            }
            feeder.wake();
        }
        if any_underrun {
            self.underrun_count.fetch_add(1, Ordering::Relaxed);
        }

        // 4. Fire scheduled NoteOffs and NoteOns in `[cur_frame, block_end_frame)`
        // 4a. Pending SF2 note-offs
        if let Some(synth) = song.sf2_synth.as_mut() {
            let mut k = 0usize;
            while k < song.active_sf2_notes.len() {
                if song.active_sf2_notes[k].2 <= block_end_frame {
                    let (ch, m, _) = song.active_sf2_notes.swap_remove(k);
                    synth.note_off(ch, m);
                } else {
                    k += 1;
                }
            }
        }

        // 4b. Upcoming NoteOns
        while song.next_note_idx < song.notes.len()
            && song.notes[song.next_note_idx].start_frame < block_end_frame
        {
            let n = &song.notes[song.next_note_idx];
            song.next_note_idx += 1;
            if n.start_frame + 2205 < cur_frame {
                continue;
            }
            let inst_id = INST_IDS[n.inst_idx];
            if !song.is_inst_audible(inst_id) {
                continue;
            }
            if n.inst_idx == 8 {
                if let Some(dk) = n.drum_kind.as_deref() {
                    let piece = match dk {
                        "kick" => "kick",
                        "snare" => "snare",
                        _ => "hihat",
                    };
                    if song.mix.drum_sub_mutes.get(piece).copied().unwrap_or(false) {
                        continue;
                    }
                    if let Some(solo) = song.mix.solo.as_deref() {
                        if let Some(sp) = solo.strip_prefix("drum:") {
                            if sp != piece {
                                continue;
                            }
                        }
                    }
                }
            }
            let src = song.effective_source(inst_id);
            let trigger_synth_or_sf2 =
                src == "sf2" || src == "synth" || (src == "stem" && song.mix.hybrid_mode);
            if !trigger_synth_or_sf2 {
                continue;
            }
            if src == "sf2" || (src == "stem" && song.mix.hybrid_mode && song.sf2_synth.is_some()) {
                if let Some(synth) = song.sf2_synth.as_mut() {
                    let ch = ActiveSongState::channel_for_inst(n.inst_idx);
                    synth.note_on(ch, n.midi as i32, n.vel_midi);
                    song.active_sf2_notes.push((ch, n.midi as i32, n.end_frame));
                }
            } else {
                song.builtin
                    .trigger(n.inst_idx, n.midi, n.vel_f32, n.end_frame, n.inst_idx == 8);
            }
        }

        // 5. Render real-time RustySynth SF2 block and mix additively
        if let Some(synth) = song.sf2_synth.as_mut() {
            if song.sf2_left.len() < frames {
                song.sf2_left.resize(frames, 0.0);
                song.sf2_right.resize(frames, 0.0);
            }
            let l_buf = &mut song.sf2_left[..frames];
            let r_buf = &mut song.sf2_right[..frames];
            l_buf.fill(0.0);
            r_buf.fill(0.0);
            synth.render(l_buf, r_buf);
            let sf2_gain = 2.65f32;
            for i in 0..frames {
                out_interleaved[i * 2] += l_buf[i] * sf2_gain;
                out_interleaved[i * 2 + 1] += r_buf[i] * sf2_gain;
            }
            self.active_sf2_voices
                .store(song.active_sf2_notes.len() as u32, Ordering::Relaxed);
        }

        // 6. Render real-time built-in fallback synth voices
        let mut builtin_gains = [0.0f32; 9];
        for (idx, &id) in INST_IDS.iter().enumerate() {
            if song.is_inst_audible(id) && song.effective_source(id) == "synth" {
                builtin_gains[idx] = song.mix.volumes.get(id).copied().unwrap_or(1.0);
            }
        }
        song.builtin
            .render_add(out_interleaved, frames, cur_frame, &builtin_gains);

        // 7. Apply master volume + transparent soft limiter
        let master = if self.master_muted.load(Ordering::Relaxed) {
            0.0f32
        } else {
            self.master_vol_x1000.load(Ordering::Relaxed) as f32 / 1000.0
        };
        for s in out_interleaved.iter_mut() {
            let y = *s * master;
            let a = y.abs();
            *s = if a <= 0.88 {
                y
            } else {
                y.signum() * (0.88 + 0.09 * ((a - 0.88) / 0.09).tanh())
            };
        }

        // 8. Advance authoritative native playback clock
        self.position_frames
            .store((cur_frame + advance).min(dur_frames), Ordering::Release);

        // 9. Record callback timing telemetry
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.callback_count.fetch_add(1, Ordering::Relaxed);
        self.callback_max_us.fetch_max(elapsed_us, Ordering::Relaxed);
        if let Ok(mut ring) = self.callback_ring_us.try_lock() {
            if ring.len() >= 256 {
                ring.remove(0);
            }
            ring.push(elapsed_us);
        }

        frames
    }

    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    pub fn ensure_desktop_output_started(&self) {
        if self
            .cpal_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        thread::Builder::new()
            .name("aerostage-cpal-host".into())
            .spawn(|| {
                let eng = global_native_audio();
                if let Err(err) = run_cpal_desktop_output_loop(Arc::clone(&eng)) {
                    eprintln!("[AeroStage NativeAudio] cpal output unavailable: {err}");
                    if let Ok(mut bn) = eng.backend_name.lock() {
                        *bn = "cpal_unavailable".into();
                    }
                    eng.cpal_started.store(false, Ordering::Release);
                }
            })
            .ok();
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn run_cpal_desktop_output_loop(engine: Arc<NativeAudioEngine>) -> Result<()> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .or_else(|| host.output_devices().ok().and_then(|mut it| it.next()))
        .ok_or_else(|| anyhow!("未检测到默认音频输出设备"))?;
    let def_cfg = device.default_output_config()?;
    let dev_sr = def_cfg.sample_rate().0;
    let dev_ch = def_cfg.channels() as usize;
    let sample_fmt = def_cfg.sample_format();
    let cfg: cpal::StreamConfig = def_cfg.into();

    if let Ok(mut bn) = engine.backend_name.lock() {
        *bn = format!("cpal_{dev_sr}Hz_{dev_ch}ch");
    }

    let eng = Arc::clone(&engine);
    let ratio = ENGINE_SAMPLE_RATE as f64 / dev_sr.max(8000) as f64;
    let err_fn = |err| eprintln!("[AeroStage NativeAudio] stream error: {err}");

    let render_adapted = move |out_frames: usize, scratch: &mut Vec<f32>| {
        let src_frames = ((out_frames as f64 * ratio).ceil() as usize).max(1);
        if scratch.len() < src_frames * 2 {
            scratch.resize(src_frames * 2, 0.0);
        }
        eng.render_block(&mut scratch[..src_frames * 2]);
        src_frames
    };

    let mut scratch = vec![0.0f32; 4096];
    let stream = match sample_fmt {
        cpal::SampleFormat::F32 => device.build_output_stream(
            &cfg,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                let out_frames = data.len() / dev_ch.max(1);
                let src_frames = render_adapted(out_frames, &mut scratch);
                let last_s = src_frames.saturating_sub(1);
                for f in 0..out_frames {
                    let pos = f as f64 * ratio;
                    let idx = (pos as usize).min(last_s);
                    let frac = (pos - idx as f64) as f32;
                    let next = (idx + 1).min(last_s);
                    let l = scratch[idx * 2] * (1.0 - frac) + scratch[next * 2] * frac;
                    let r = scratch[idx * 2 + 1] * (1.0 - frac) + scratch[next * 2 + 1] * frac;
                    if dev_ch == 1 {
                        data[f] = 0.5 * (l + r);
                    } else {
                        data[f * dev_ch] = l;
                        data[f * dev_ch + 1] = r;
                        for c in 2..dev_ch {
                            data[f * dev_ch + c] = 0.0;
                        }
                    }
                }
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_output_stream(
            &cfg,
            move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                let out_frames = data.len() / dev_ch.max(1);
                let src_frames = render_adapted(out_frames, &mut scratch);
                let last_s = src_frames.saturating_sub(1);
                for f in 0..out_frames {
                    let pos = f as f64 * ratio;
                    let idx = (pos as usize).min(last_s);
                    let l = (scratch[idx * 2].clamp(-1.0, 1.0) * 32767.0) as i16;
                    let r = (scratch[idx * 2 + 1].clamp(-1.0, 1.0) * 32767.0) as i16;
                    if dev_ch == 1 {
                        data[f] = ((l as i32 + r as i32) / 2) as i16;
                    } else {
                        data[f * dev_ch] = l;
                        data[f * dev_ch + 1] = r;
                        for c in 2..dev_ch {
                            data[f * dev_ch + c] = 0;
                        }
                    }
                }
            },
            err_fn,
            None,
        )?,
        _ => {
            return Err(anyhow!("不支持的音频输出样本格式: {sample_fmt:?}"));
        }
    };

    stream.play()?;
    // Keep the cpal stream alive for the process lifetime on its dedicated host thread
    loop {
        thread::sleep(Duration::from_secs(60));
    }
}

// =============================================================================
// 4. ANDROID DIRECT JNI BRIDGE (INDEPENDENT OF WEBVIEW JS CALLBACKS!)
// =============================================================================
#[cfg(target_os = "android")]
mod android_jni {
    use super::*;
    use jni::objects::{JClass, JFloatArray, JString};
    use jni::sys::{jboolean, jdouble, jfloat, jint, jlong};
    use jni::JNIEnv;

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeRenderStereoPcm(
        mut env: JNIEnv,
        _class: JClass,
        out_array: JFloatArray,
        frames: jint,
    ) -> jint {
        let f = frames.max(0) as usize;
        if f == 0 {
            return 0;
        }
        let mut buf = vec![0.0f32; f * 2];
        global_native_audio().render_block(&mut buf);
        if env.set_float_array_region(&out_array, 0, &buf).is_err() {
            return 0;
        }
        f as jint
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativePlay(
        _env: JNIEnv,
        _class: JClass,
    ) {
        global_native_audio().play();
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativePause(
        _env: JNIEnv,
        _class: JClass,
    ) {
        global_native_audio().pause();
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeTogglePlay(
        _env: JNIEnv,
        _class: JClass,
    ) -> jboolean {
        if global_native_audio().toggle_play() {
            1
        } else {
            0
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeSeekSec(
        _env: JNIEnv,
        _class: JClass,
        sec: jdouble,
    ) {
        global_native_audio().seek_sec(sec);
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeIsPlaying(
        _env: JNIEnv,
        _class: JClass,
    ) -> jboolean {
        if global_native_audio().playing.load(Ordering::Acquire) {
            1
        } else {
            0
        }
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeGetPositionMs(
        _env: JNIEnv,
        _class: JClass,
    ) -> jlong {
        let frames = global_native_audio().position_frames.load(Ordering::Acquire);
        ((frames as f64 / ENGINE_SAMPLE_RATE as f64) * 1000.0).round() as jlong
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeGetDurationMs(
        _env: JNIEnv,
        _class: JClass,
    ) -> jlong {
        let frames = global_native_audio().duration_frames.load(Ordering::Acquire);
        ((frames as f64 / ENGINE_SAMPLE_RATE as f64) * 1000.0).round() as jlong
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeGetRate(
        _env: JNIEnv,
        _class: JClass,
    ) -> jfloat {
        global_native_audio().rate_x1000.load(Ordering::Acquire) as f32 / 1000.0
    }

    #[no_mangle]
    pub extern "system" fn Java_com_aerostage_piano3d_AeroStageNativeAudio_nativeReportDeviceDiagnostics(
        mut env: JNIEnv,
        _class: JClass,
        device_underruns: jlong,
        short_writes: jlong,
        zero_writes: jlong,
        write_errors: jlong,
        last_write_error_code: jint,
        thread_exceptions: jlong,
        last_thread_error: JString,
    ) {
        let err_msg = if !last_thread_error.is_null() {
            env.get_string(&last_thread_error).ok().map(|s| s.into())
        } else {
            None
        };
        global_native_audio().update_device_diagnostics(
            device_underruns >= 0,
            device_underruns.max(0) as u64,
            short_writes.max(0) as u64,
            zero_writes.max(0) as u64,
            write_errors.max(0) as u64,
            last_write_error_code,
            thread_exceptions.max(0) as u64,
            err_msg,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_decode::write_stereo_wav;

    #[test]
    fn bounded_chunked_streaming_seek_loop_and_long_note_restore() {
        // Create two 6-second test WAV stems (guitar = 440Hz, bass = 110Hz)
        let base = std::env::temp_dir().join(format!("aerostage_native_audio_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let sr = ENGINE_SAMPLE_RATE;
        let len = (sr as usize) * 6;
        let mut g_l = vec![0.0f32; len];
        let mut b_l = vec![0.0f32; len];
        for i in 0..len {
            let t = i as f32 / sr as f32;
            g_l[i] = 0.35 * (std::f32::consts::TAU * 440.0 * t).sin();
            b_l[i] = 0.35 * (std::f32::consts::TAU * 110.0 * t).sin();
        }
        let g_path = base.join("guitar.wav");
        let b_path = base.join("bass.wav");
        write_stereo_wav(&g_path, &g_l, &g_l, sr).unwrap();
        write_stereo_wav(&b_path, &b_l, &b_l, sr).unwrap();

        let mut stem_paths = HashMap::new();
        stem_paths.insert("guitar".to_string(), g_path.to_string_lossy().to_string());
        stem_paths.insert("bass".to_string(), b_path.to_string_lossy().to_string());

        let mut tracks = HashMap::new();
        tracks.insert(
            "piano".to_string(),
            vec![NoteEvent {
                midi: 60,
                time: 0.5,
                duration: 4.5, // Long 4.5s note spanning [0.5s, 5.0s]
                velocity: 0.85,
                ..Default::default()
            }],
        );

        let mut mix = NativeMixConfig::default();
        mix.sources.insert("guitar".into(), "stem".into());
        mix.sources.insert("bass".into(), "stem".into());
        mix.sources.insert("piano".into(), "synth".into());

        let engine = NativeAudioEngine::new();
        engine
            .load_song(NativeSongPayload {
                title: "Native Stability Test".into(),
                artist: "AeroStage".into(),
                duration: 6.0,
                bpm: 120.0,
                stem_paths,
                sf2_path: None,
                tracks,
                drums: vec![],
                mix,
            })
            .unwrap();

        // 1. Verify bounded ring buffer RAM (2 stems * 4s stereo f32 <= 3.2 MB total!)
        let tele0 = engine.get_telemetry();
        assert_eq!(tele0.active_stem_streams, 2);
        assert!(
            tele0.estimated_ram_bytes <= 3_500_000,
            "Expected bounded RAM <= 3.5MB, got {}",
            tele0.estimated_ram_bytes
        );

        // 2. Verify seek into the middle of the 4.5s long piano note (t=2.5s) restores it!
        engine.seek_sec(2.5);
        engine.play();
        let mut block = vec![0.0f32; 1024]; // 512 stereo frames
        let mut energy = 0.0f32;
        for _ in 0..10 {
            engine.render_block(&mut block);
            energy += block.iter().map(|s| s * s).sum::<f32>();
        }
        assert!(energy > 0.1, "Expected audible audio after seek & long-note restore, energy={energy}");
        let tele1 = engine.get_telemetry();
        assert!(tele1.seek_restore_count >= 1, "Expected long note restored on seek, got {}", tele1.seek_restore_count);

        // 3. Verify A-B loop wraps cleanly on native audio clock
        engine.set_loop(Some(1.0), Some(1.3));
        engine.seek_sec(1.0);
        for _ in 0..45 {
            engine.render_block(&mut block);
        }
        let tele2 = engine.get_telemetry();
        assert!(tele2.loop_wrap_count >= 1, "Expected A-B loop wrap >= 1, got {}", tele2.loop_wrap_count);
        let st = engine.get_state();
        assert!(st.position_sec >= 0.99 && st.position_sec <= 1.35, "Position escaped loop: {}", st.position_sec);
        assert_eq!(tele2.underrun_count, 0, "Expected 0 underruns on bounded stream, got {}", tele2.underrun_count);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn device_diagnostics_separation_and_reporting() {
        let engine = NativeAudioEngine::new();
        let t0 = engine.get_telemetry();
        assert_eq!(t0.rust_underrun_count, 0);
        assert!(!t0.device_underrun_supported);
        assert_eq!(t0.device_underrun_count, None);
        assert_eq!(t0.rustysynth_internal_steals, None);

        engine.update_device_diagnostics(
            true,
            7,
            3,
            1,
            2,
            -6,
            1,
            Some("AudioTrack ERROR_DEAD_OBJECT (-6)".to_string()),
        );
        let t1 = engine.get_telemetry();
        assert_eq!(t1.rust_underrun_count, 0);
        assert!(t1.device_underrun_supported);
        assert_eq!(t1.device_underrun_count, Some(7));
        assert_eq!(t1.device_short_write_count, 3);
        assert_eq!(t1.device_zero_write_count, 1);
        assert_eq!(t1.device_write_error_count, 2);
        assert_eq!(t1.device_last_write_error_code, -6);
        assert_eq!(t1.audio_thread_exception_count, 1);
        assert_eq!(t1.audio_thread_last_error, "AudioTrack ERROR_DEAD_OBJECT (-6)");
        assert_eq!(t1.rustysynth_internal_steals, None);
    }
}
