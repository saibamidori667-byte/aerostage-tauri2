use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const CACHE_SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteEvent {
    pub midi: u8,
    pub time: f32,
    pub duration: f32,
    pub velocity: f32,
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
pub struct AnalysisResult {
    pub schema_version: u32,
    pub song_hash: String,
    pub title: String,
    pub duration: f32,
    pub bpm: f32,
    pub mode: String,        // "htdemucs_6s" | "fast_dsp"
    pub accelerator: String, // "DirectML" | "CoreML" | "NNAPI" | "CPU" | "Rust DSP"
    pub stems: StemPaths,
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

pub fn save_cached_result(base_cache: &Path, result: &AnalysisResult) -> Result<()> {
    let dir = song_cache_dir(base_cache, &result.song_hash);
    fs::create_dir_all(&dir)?;
    let raw = serde_json::to_string(result)?;
    fs::write(dir.join("analysis.json"), raw)?;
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
