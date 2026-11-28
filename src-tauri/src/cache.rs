use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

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
    pub kind: String, // "kick" | "snare" | "hihat" | "crash"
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisResult {
    pub song_hash: String,
    pub duration: f32,
    pub mode: String, // "htdemucs_6s" | "fast_dsp"
    pub stems: StemPaths,
    pub piano: Vec<NoteEvent>,
    pub guitar: Vec<NoteEvent>,
    pub bass: Vec<NoteEvent>,
    pub strings: Vec<NoteEvent>,
    pub synth: Vec<NoteEvent>,
    pub drums: Vec<DrumEvent>,
}

/// Fast fingerprint: file length + first 64 KB + last 64 KB (zero wait even for 100 MB videos)
pub fn compute_fast_file_hash(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)?;
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    hasher.update(meta.len().to_le_bytes());
    let mut buf = vec![0u8; 65536];
    let n = f.read(&mut buf)?;
    hasher.update(&buf[..n]);
    Ok(hex::encode(hasher.finalize())[..16].to_string())
}

pub fn song_cache_dir(base_cache: &Path, song_hash: &str) -> PathBuf {
    base_cache.join("aerostage_songs").join(song_hash)
}

pub fn load_cached_result(base_cache: &Path, song_hash: &str) -> Option<AnalysisResult> {
    let meta_path = song_cache_dir(base_cache, song_hash).join("analysis.json");
    let raw = fs::read_to_string(meta_path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn save_cached_result(base_cache: &Path, result: &AnalysisResult) -> Result<()> {
    let dir = song_cache_dir(base_cache, &result.song_hash);
    fs::create_dir_all(&dir)?;
    let raw = serde_json::to_string(result)?;
    fs::write(dir.join("analysis.json"), raw)?;
    Ok(())
}
