use anyhow::{anyhow, Result};
use flate2::read::DeflateDecoder;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct ImportModelReport {
    pub imported_files: Vec<String>,
    pub has_demucs: bool,
    pub has_basic_pitch: bool,
    pub total_mb: f32,
}

fn read_u16_le(slice: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([slice[off], slice[off + 1]])
}

fn read_u32_le(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

fn stream_copy_atomic<R: Read>(mut reader: R, dest: &Path) -> Result<u64> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
    );
    let tmp_path = dest.with_file_name(tmp_name);
    let written = {
        let mut out = File::create(&tmp_path)?;
        let mut buf = vec![0u8; 256 * 1024];
        let mut total = 0u64;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            total += n as u64;
        }
        out.sync_all()?;
        total
    };
    fs::rename(&tmp_path, dest)?;
    Ok(written)
}

fn classify_model_dest(entry_name: &str, uncompressed_size: u64, cache_root: &Path) -> Option<(PathBuf, String)> {
    let norm = entry_name.replace('\\', "/");
    if norm.ends_with('/') || norm.contains("__MACOSX/") {
        return None;
    }
    let file_name = norm.rsplit('/').next()?.trim();
    if file_name.is_empty() || file_name.starts_with('.') {
        return None;
    }
    let lower = file_name.to_lowercase();

    if lower.ends_with(".onnx") {
        let is_bp = lower.contains("basic_pitch")
            || lower.contains("basic-pitch")
            || lower == "nmp.onnx"
            || (uncompressed_size > 0 && uncompressed_size < 5 * 1024 * 1024 && !lower.contains("demucs"));
        if is_bp {
            return Some((
                cache_root.join("basic_pitch_nmp.onnx"),
                "basic_pitch_nmp.onnx".to_string(),
            ));
        }
        return Some((
            cache_root.join("htdemucs_6s.onnx"),
            "htdemucs_6s.onnx".to_string(),
        ));
    }

    // Optional Windows DirectML runtime DLLs bundled inside a PC model pack zip
    #[cfg(target_os = "windows")]
    if lower.ends_with(".dll") && (lower.contains("onnxruntime") || lower.contains("directml")) {
        return Some((
            cache_root.join("ort").join(file_name),
            format!("ort/{file_name}"),
        ));
    }

    None
}

struct ZipEntryMeta {
    name: String,
    method: u16,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
}

fn parse_zip_central_directory(file: &mut File) -> Result<Vec<ZipEntryMeta>> {
    let file_len = file.metadata()?.len();
    if file_len < 22 {
        return Err(anyhow!("无效的 ZIP 压缩包（文件过小）"));
    }

    let tail_len = file_len.min(65536 + 22) as usize;
    let tail_start = file_len - tail_len as u64;
    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)?;

    // Scan backwards for End of Central Directory signature 0x06054b50
    let mut eocd_pos: Option<usize> = None;
    for i in (0..=(tail_len - 22)).rev() {
        if read_u32_le(&tail, i) == 0x0605_4b50 {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| anyhow!("不是有效的 ZIP 压缩包（未找到中央目录）"))?;

    let entry_count = read_u16_le(&tail, eocd + 10) as usize;
    let cd_size = read_u32_le(&tail, eocd + 12) as usize;
    let cd_offset = read_u32_le(&tail, eocd + 16) as u64;

    if cd_offset + cd_size as u64 > file_len {
        return Err(anyhow!("ZIP 压缩包结构损坏或已截断"));
    }

    file.seek(SeekFrom::Start(cd_offset))?;
    let mut cd = vec![0u8; cd_size];
    file.read_exact(&mut cd)?;

    let mut entries = Vec::with_capacity(entry_count);
    let mut pos = 0usize;
    while pos + 46 <= cd.len() {
        if read_u32_le(&cd, pos) != 0x0201_4b50 {
            break;
        }
        let method = read_u16_le(&cd, pos + 10);
        let compressed_size = read_u32_le(&cd, pos + 20) as u64;
        let uncompressed_size = read_u32_le(&cd, pos + 24) as u64;
        let name_len = read_u16_le(&cd, pos + 28) as usize;
        let extra_len = read_u16_le(&cd, pos + 30) as usize;
        let comment_len = read_u16_le(&cd, pos + 32) as usize;
        let local_header_offset = read_u32_le(&cd, pos + 42) as u64;

        let name_start = pos + 46;
        let name_end = (name_start + name_len).min(cd.len());
        let name = String::from_utf8_lossy(&cd[name_start..name_end]).to_string();

        entries.push(ZipEntryMeta {
            name,
            method,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });

        pos = name_end + extra_len + comment_len;
    }

    Ok(entries)
}

fn is_zip_file(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("zip"))
        .unwrap_or(false)
    {
        return true;
    }
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() {
            return magic == [0x50, 0x4b, 0x03, 0x04];
        }
    }
    false
}

/// Imports either a single `.onnx` model file or a `.zip` AI model pack archive
/// (extracting `htdemucs_6s.onnx`, `basic_pitch_nmp.onnx`, and optional Windows ORT DLLs)
/// atomically into `cache_root` with minimal memory footprint (< 2 MB).
pub fn import_model_or_zip(source_path: &Path, cache_root: &Path) -> Result<ImportModelReport> {
    if !source_path.is_file() {
        return Err(anyhow!("找不到文件: {}", source_path.display()));
    }
    fs::create_dir_all(cache_root)?;

    let mut imported_files = Vec::new();
    let mut total_bytes = 0u64;

    if is_zip_file(source_path) {
        let mut zip_file = File::open(source_path)?;
        let entries = parse_zip_central_directory(&mut zip_file)?;

        for entry in entries {
            let Some((dest, label)) =
                classify_model_dest(&entry.name, entry.uncompressed_size, cache_root)
            else {
                continue;
            };

            zip_file.seek(SeekFrom::Start(entry.local_header_offset))?;
            let mut lfh = [0u8; 30];
            zip_file.read_exact(&mut lfh)?;
            if read_u32_le(&lfh, 0) != 0x0403_4b50 {
                return Err(anyhow!("ZIP 条目头校验失败: {}", entry.name));
            }
            let l_name_len = read_u16_le(&lfh, 26) as u64;
            let l_extra_len = read_u16_le(&lfh, 28) as u64;
            zip_file.seek(SeekFrom::Current((l_name_len + l_extra_len) as i64))?;

            let limited = (&mut zip_file).take(entry.compressed_size);
            let written = match entry.method {
                0 => stream_copy_atomic(limited, &dest)?,
                8 => {
                    let decoder = DeflateDecoder::new(limited);
                    stream_copy_atomic(decoder, &dest)?
                }
                other => {
                    return Err(anyhow!(
                        "不支持的 ZIP 压缩方式 (method={other})，请使用标准 ZIP/Deflate 压缩包"
                    ));
                }
            };

            total_bytes += written;
            imported_files.push(label);
        }

        if imported_files.is_empty() {
            return Err(anyhow!(
                "压缩包内未找到 .onnx 模型文件（需包含 htdemucs_6s.onnx 或 basic_pitch_nmp.onnx）"
            ));
        }
    } else {
        let file_name = source_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("htdemucs_6s.onnx");
        let file_size = source_path.metadata()?.len();
        let (dest, label) = classify_model_dest(file_name, file_size, cache_root).unwrap_or_else(|| {
            (
                cache_root.join("htdemucs_6s.onnx"),
                "htdemucs_6s.onnx".to_string(),
            )
        });
        let reader = File::open(source_path)?;
        total_bytes += stream_copy_atomic(reader, &dest)?;
        imported_files.push(label);
    }

    Ok(ImportModelReport {
        imported_files,
        has_demucs: cache_root.join("htdemucs_6s.onnx").is_file(),
        has_basic_pitch: cache_root.join("basic_pitch_nmp.onnx").is_file(),
        total_mb: total_bytes as f32 / 1_048_576.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::DeflateEncoder;
    use flate2::Compression;

    fn build_test_zip(files: &[(&str, &[u8], u16)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data, method) in files {
            let local_off = out.len() as u32;
            let comp = if method == 8 {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(data).unwrap();
                enc.finish().unwrap()
            } else {
                data.to_vec()
            };
            let name_b = name.as_bytes();
            // Local file header
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // crc unused by streaming extractor
            out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_b);
            out.extend_from_slice(&comp);

            // Central directory header
            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_off = out.len() as u32;
        let cd_len = cd.len() as u32;
        out.extend_from_slice(&cd);
        // EOCD
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn imports_deflated_and_stored_model_pack_zip() {
        let base = std::env::temp_dir().join(format!("aerostage_zip_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let demucs_payload = b"FAKE_HTDEMUCS_ONNX_WEIGHTS_1234567890".repeat(200);
        let bp_payload = b"FAKE_BASIC_PITCH_ONNX_WEIGHTS".repeat(50);
        let zip_bytes = build_test_zip(&[
            ("AeroStage-Models/README.txt", b"hello", 0),
            ("AeroStage-Models/htdemucs_6s.onnx", &demucs_payload, 8),
            ("AeroStage-Models/basic_pitch_nmp.onnx", &bp_payload, 0),
        ]);
        let zip_path = base.join("AeroStage3D-AI-ModelPack-6stems.zip");
        fs::write(&zip_path, &zip_bytes).unwrap();

        let cache_dir = base.join("cache");
        let report = import_model_or_zip(&zip_path, &cache_dir).expect("import zip");
        assert!(report.has_demucs);
        assert!(report.has_basic_pitch);
        assert_eq!(report.imported_files.len(), 2);
        assert_eq!(fs::read(cache_dir.join("htdemucs_6s.onnx")).unwrap(), demucs_payload);
        assert_eq!(fs::read(cache_dir.join("basic_pitch_nmp.onnx")).unwrap(), bp_payload);
        assert!(!cache_dir.join("htdemucs_6s.onnx.tmp").exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn imports_single_onnx_file_atomically() {
        let base = std::env::temp_dir().join(format!("aerostage_onnx_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let src = base.join("htdemucs_6s_fp16weights.onnx");
        let payload = b"SINGLE_ONNX_MODEL_BYTES";
        fs::write(&src, payload).unwrap();

        let cache_dir = base.join("cache");
        let report = import_model_or_zip(&src, &cache_dir).expect("import onnx");
        assert!(report.has_demucs);
        assert_eq!(fs::read(cache_dir.join("htdemucs_6s.onnx")).unwrap(), payload);

        let _ = fs::remove_dir_all(&base);
    }
}
