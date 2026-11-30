use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const CACHE_SCHEMA_VERSION: u32 = 4;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NoteEvent {
    pub midi: u8,
    pub time: f32,
    pub duration: f32,
    pub velocity: f32,
    /// Optional RipX-style continuous pitch/amplitude ribbon: `[[dt_sec, pitch_offset_semitones, amp_0_1], ...]`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_curve: Option<Vec<[f32; 3]>>,
    /// Detector activation / analysis confidence (`0.0..1.0`), kept strictly separate from physical velocity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Separate per-note loudness contour `[[dt_sec, amp_0_1], ...]` for sustained notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amplitude_envelope: Option<Vec<[f32; 2]>>,
    /// Honest timbre classification hint (`"strings" | "synth" | "uncertain"`) for shared `other` stem notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timbre_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrumEvent {
    #[serde(rename = "type")]
    pub kind: String, // "kick" | "snare" | "hihat" | "tom_high" | "tom_low" | "crash" | "ride"
    pub midi: u8,
    pub time: f32,
    pub duration: f32,
    pub velocity: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StemPaths {
    pub drums: String,
    pub bass: String,
    pub guitar: String,
    pub piano: String,
    pub vocals: String,
    pub other: String,
}

impl StemPaths {
    pub fn all_exist(&self) -> bool {
        [
            &self.drums,
            &self.bass,
            &self.guitar,
            &self.piano,
            &self.vocals,
            &self.other,
        ]
        .iter()
        .all(|p| !p.is_empty() && Path::new(p).exists())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrumSubStemPaths {
    #[serde(default)]
    pub kick: String,
    #[serde(default)]
    pub snare: String,
    #[serde(default)]
    pub hihat: String,
    #[serde(default)]
    pub drums_other: String,
}

/// High-density unquantized RipX harmonic partial ribbon extracted directly from real stem audio.
/// Brightness scales dynamically with local loudness (`amp`), completely decoupled from clean MIDI export!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RipxPartial {
    pub inst: String,     // "vocals" | "guitar" | "piano" | "bass" | "strings" | "synth"
    pub t: f32,           // start time (sec)
    pub d: f32,           // duration (sec)
    pub m: f32,           // mean continuous MIDI pitch
    pub v: f32,           // peak normalized loudness (0.0..1.0)
    pub c: Vec<[f32; 3]>, // [[dt_sec, continuous_midi, local_amp_0_1], ...]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisResult {
    pub schema_version: u32,
    pub song_hash: String,
    pub title: String,
    pub duration: f32,
    pub bpm: f32,
    /// Beat 1 phase offset in seconds `[0, 60/bpm)` so exported MIDI lands squarely on DAW bar lines.
    #[serde(default)]
    pub beat_offset: f32,
    pub mode: String,        // "htdemucs_6s" | "fast_dsp" | "remote_gpu_bs_roformer"
    pub accelerator: String, // "DirectML" | "CoreML" | "NNAPI" | "CPU" | "Rust DSP"
    pub stems: StemPaths,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drum_stems: Option<DrumSubStemPaths>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ripx_partials: Vec<RipxPartial>,
    pub piano: Vec<NoteEvent>,
    pub guitar: Vec<NoteEvent>,
    pub bass: Vec<NoteEvent>,
    pub vocals: Vec<NoteEvent>,
    pub strings: Vec<NoteEvent>,
    pub brass: Vec<NoteEvent>,
    pub woodwind: Vec<NoteEvent>,
    pub synth: Vec<NoteEvent>,
    pub drums: Vec<DrumEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedSongSummary {
    pub song_hash: String,
    pub title: String,
    pub duration: f32,
    pub bpm: f32,
    pub mode: String,
    pub accelerator: String,
    pub note_count: usize,
}

/// Fast collision-resistant fingerprint: file size + head 64KB + middle 64KB + tail 64KB
pub fn compute_fast_file_hash(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)?;
    let len = meta.len();
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    hasher.update(len.to_le_bytes());

    let mut buf = vec![0u8; 65536];
    let n = f.read(&mut buf)?;
    hasher.update(&buf[..n]);

    if len > 196_608 {
        f.seek(SeekFrom::Start(len / 2))?;
        let m = f.read(&mut buf)?;
        hasher.update(&buf[..m]);
    }

    if len > 65536 {
        f.seek(SeekFrom::End(-(65536i64.min(len as i64))))?;
        let t = f.read(&mut buf)?;
        hasher.update(&buf[..t]);
    }

    Ok(hex::encode(hasher.finalize())[..20].to_string())
}

pub fn songs_cache_root(base_cache: &Path) -> PathBuf {
    base_cache.join("aerostage_songs")
}

pub fn song_cache_dir(base_cache: &Path, cache_key: &str) -> PathBuf {
    songs_cache_root(base_cache).join(cache_key)
}

pub fn load_cached_result(base_cache: &Path, cache_key: &str) -> Option<AnalysisResult> {
    let meta_path = song_cache_dir(base_cache, cache_key).join("analysis.json");
    let raw = fs::read_to_string(meta_path).ok()?;
    let parsed: AnalysisResult = serde_json::from_str(&raw).ok()?;
    if parsed.schema_version != CACHE_SCHEMA_VERSION {
        return None;
    }
    if !parsed.stems.all_exist() {
        return None;
    }
    Some(parsed)
}

/// Fast zero-dependency RFC 4648 Base64 decoder for Android/Desktop cross-WebView binary IPC.
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    const TABLE: [i8; 256] = {
        let mut t = [-1i8; 256];
        let mut i = 0u8;
        while i < 26 {
            t[(b'A' + i) as usize] = i as i8;
            t[(b'a' + i) as usize] = (i + 26) as i8;
            i += 1;
        }
        let mut d = 0u8;
        while d < 10 {
            t[(b'0' + d) as usize] = (d + 52) as i8;
            d += 1;
        }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t[b'-' as usize] = 62; // URL-safe tolerance
        t[b'_' as usize] = 63;
        t
    };

    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let mut acc = 0u32;
    let mut bits = 0u8;

    for &b in bytes {
        if b == b'=' {
            break;
        }
        if b.is_ascii_whitespace() {
            continue;
        }
        let v = TABLE[b as usize];
        if v < 0 {
            anyhow::bail!("Base64 数据包含非法字符");
        }
        acc = (acc << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Atomically writes bytes to `dest` by writing a sibling `.tmp` file, flushing to disk, and renaming.
/// Prevents half-written / corrupted stems or JSON if the phone app is interrupted mid-transfer.
pub fn write_bytes_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("cache_file")
    );
    let tmp_path = dest.with_file_name(tmp_name);
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, dest)?;
    Ok(())
}

pub fn save_cached_result(base_cache: &Path, result: &AnalysisResult) -> Result<()> {
    let dir = song_cache_dir(base_cache, &result.song_hash);
    fs::create_dir_all(&dir)?;
    let raw = serde_json::to_vec(result)?;
    write_bytes_atomic(&dir.join("analysis.json"), &raw)?;
    Ok(())
}

pub fn list_cached_songs(base_cache: &Path) -> Vec<CachedSongSummary> {
    let root = songs_cache_root(base_cache);
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut list = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path().join("analysis.json");
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(res) = serde_json::from_str::<AnalysisResult>(&raw) else {
            continue;
        };
        if res.schema_version != CACHE_SCHEMA_VERSION || !res.stems.all_exist() {
            continue;
        }
        let note_count = res.piano.len()
            + res.guitar.len()
            + res.bass.len()
            + res.vocals.len()
            + res.strings.len()
            + res.brass.len()
            + res.woodwind.len()
            + res.synth.len()
            + res.drums.len();
        list.push(CachedSongSummary {
            song_hash: res.song_hash,
            title: res.title,
            duration: res.duration,
            bpm: res.bpm,
            mode: res.mode,
            accelerator: res.accelerator,
            note_count,
        });
    }
    list.sort_by(|a, b| a.title.cmp(&b.title));
    list
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total += dir_size_bytes(&p);
        } else if let Ok(meta) = p.metadata() {
            total += meta.len();
        }
    }
    total
}

pub fn clear_song_cache(base_cache: &Path) -> Result<u64> {
    let root = songs_cache_root(base_cache);
    if !root.exists() {
        return Ok(0);
    }
    let freed = dir_size_bytes(&root);
    fs::remove_dir_all(&root)?;
    Ok(freed)
}

pub fn rename_cached_song(base_cache: &Path, cache_key: &str, new_title: &str) -> Result<AnalysisResult> {
    let trimmed = new_title.trim();
    if trimmed.is_empty() {
        anyhow::bail!("歌曲名称不能为空");
    }
    let mut parsed = load_cached_result(base_cache, cache_key)
        .ok_or_else(|| anyhow::anyhow!("未找到该曲目的离线缓存"))?;
    parsed.title = trimmed.chars().take(120).collect();
    save_cached_result(base_cache, &parsed)?;
    Ok(parsed)
}

pub fn delete_cached_song(base_cache: &Path, cache_key: &str) -> Result<u64> {
    let dir = song_cache_dir(base_cache, cache_key);
    if !dir.exists() {
        return Ok(0);
    }
    let freed = dir_size_bytes(&dir);
    fs::remove_dir_all(&dir)?;
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_persists_stems_and_analysis_without_leaving_tmp() {
        let base = std::env::temp_dir().join(format!(
            "aerostage_atomic_cache_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let hash = "test1234567890_gpu";
        let dir = song_cache_dir(&base, hash);

        let mut stem_paths = Vec::new();
        for name in ["drums", "bass", "guitar", "piano", "vocals", "other"] {
            let p = dir.join(format!("{name}.mp3"));
            write_bytes_atomic(&p, b"FAKE_MP3_BYTES").expect("atomic stem write");
            assert!(p.exists());
            assert!(!dir.join(format!("{name}.mp3.tmp")).exists());
            stem_paths.push(p.to_string_lossy().to_string());
        }

        let res = AnalysisResult {
            schema_version: CACHE_SCHEMA_VERSION,
            song_hash: hash.to_string(),
            title: "RTX 4060 Studio Test".to_string(),
            duration: 120.0,
            bpm: 124.0,
            beat_offset: 0.125,
            mode: "remote_gpu_bs_roformer".to_string(),
            accelerator: "RTX 4060 8GB (FP16)".to_string(),
            stems: StemPaths {
                drums: stem_paths[0].clone(),
                bass: stem_paths[1].clone(),
                guitar: stem_paths[2].clone(),
                piano: stem_paths[3].clone(),
                vocals: stem_paths[4].clone(),
                other: stem_paths[5].clone(),
            },
            drum_stems: None,
            ripx_partials: vec![],
            piano: vec![],
            guitar: vec![NoteEvent {
                midi: 64,
                time: 1.0,
                duration: 0.5,
                velocity: 0.85,
                pitch_curve: Some(vec![[0.0, 0.0, 0.7], [0.25, 0.18, 1.0], [0.5, -0.05, 0.5]]),
                ..Default::default()
            }],
            bass: vec![],
            vocals: vec![],
            strings: vec![],
            brass: vec![],
            woodwind: vec![],
            synth: vec![],
            drums: vec![],
        };

        save_cached_result(&base, &res).expect("atomic analysis save");
        assert!(!dir.join("analysis.json.tmp").exists());

        let loaded = load_cached_result(&base, hash).expect("load cached result");
        assert_eq!(loaded.title, "RTX 4060 Studio Test");
        assert_eq!(loaded.guitar.len(), 1);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn base64_decoder_roundtrips_binary_payloads() {
        assert_eq!(decode_base64("SGVsbG8h").unwrap(), b"Hello!");
        assert_eq!(decode_base64("AAEC/f7/").unwrap(), vec![0, 1, 2, 253, 254, 255]);
        assert_eq!(decode_base64("TWE=").unwrap(), b"Ma");
        assert_eq!(decode_base64("TQ==").unwrap(), b"M");
    }
}
