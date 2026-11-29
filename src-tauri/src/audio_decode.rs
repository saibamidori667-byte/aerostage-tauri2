use anyhow::{anyhow, Result};
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub struct DecodedStereoAudio {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

/// Resolves `ffmpeg` executable on desktop, including newly WinGet-installed paths not yet in inherited PATH.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn resolve_ffmpeg_binary() -> Option<std::path::PathBuf> {
    if let Ok(env_p) = std::env::var("AEROSTAGE_FFMPEG_BIN") {
        let p = std::path::PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut probe = std::process::Command::new("ffmpeg");
    probe
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        probe.creation_flags(0x0800_0000);
    }
    if probe.status().map(|s| s.success()).unwrap_or(false) {
        return Some(std::path::PathBuf::from("ffmpeg"));
    }

    #[cfg(target_os = "windows")]
    {
        let local_app = std::env::var("LOCALAPPDATA").unwrap_or_default();
        let user_prof = std::env::var("USERPROFILE").unwrap_or_default();
        let direct = [
            std::path::PathBuf::from(&local_app)
                .join("Microsoft")
                .join("WinGet")
                .join("Links")
                .join("ffmpeg.exe"),
            std::path::PathBuf::from(r"C:\ffmpeg\bin\ffmpeg.exe"),
            std::path::PathBuf::from(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
            std::path::PathBuf::from(&user_prof)
                .join("scoop")
                .join("shims")
                .join("ffmpeg.exe"),
        ];
        for cand in direct {
            if cand.is_file() {
                return Some(cand);
            }
        }
        // Scan WinGet Packages folder for Gyan.FFmpeg*\*\bin\ffmpeg.exe
        let winget_pkgs = std::path::PathBuf::from(&local_app)
            .join("Microsoft")
            .join("WinGet")
            .join("Packages");
        if let Ok(entries) = std::fs::read_dir(&winget_pkgs) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_lowercase();
                if !name.contains("ffmpeg") {
                    continue;
                }
                if let Ok(subs) = std::fs::read_dir(e.path()) {
                    for s in subs.flatten() {
                        let cand = s.path().join("bin").join("ffmpeg.exe");
                        if cand.is_file() {
                            return Some(cand);
                        }
                    }
                }
            }
        }
    }

    None
}

/// Checks if `ffmpeg` CLI is available on desktop for extended formats (AVI/WMV/FLV/AC3/WMA/APE/TS/etc.)
pub fn check_ffmpeg_available() -> bool {
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    {
        resolve_ffmpeg_binary().is_some()
    }
    #[cfg(any(target_os = "android", target_os = "ios"))]
    {
        false
    }
}

/// Decodes audio or video files into stereo f32 at 44.1 kHz:
/// 1. Pure-Rust Symphonia 0.6 + symphonia-opus (MP3/WAV/FLAC/OGG/OPUS/M4A/AAC/ALAC/AIFF/CAF/MP4/MOV/MKV/WebM/3GP)
/// 2. Desktop automatic FFmpeg fallback for exotic containers/codecs (AVI/WMV/FLV/TS/AC3/DTS/WMA/AMR/APE/WV/RMVB)
pub fn decode_media_to_44100_stereo(path: &Path) -> Result<DecodedStereoAudio> {
    match decode_with_symphonia(path) {
        Ok(audio) if !audio.left.is_empty() => Ok(audio),
        Ok(_) => {
            #[cfg(not(any(target_os = "android", target_os = "ios")))]
            if let Ok(audio) = decode_with_ffmpeg_fallback(path) {
                return Ok(audio);
            }
            Err(anyhow!("媒体文件中未提取到有效音频样本"))
        }
        Err(sym_err) => {
            #[cfg(not(any(target_os = "android", target_os = "ios")))]
            if let Ok(audio) = decode_with_ffmpeg_fallback(path) {
                return Ok(audio);
            }
            Err(anyhow!(
                "无法解码该音视频格式（Symphonia: {sym_err}）。桌面端安装 FFmpeg 可解锁 AVI/WMV/FLV/AC3/WMA/APE 等扩展格式。"
            ))
        }
    }
}

fn build_codec_registry() -> CodecRegistry {
    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    // Register 100% pure-Rust Opus decoder for OGG/WebM/MKV/MP4/OPUS streams
    codecs.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Fallback);
    codecs
}

fn decode_with_symphonia(path: &Path) -> Result<DecodedStereoAudio> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "mp4"
                | "m4a"
                | "m4b"
                | "m4v"
                | "mov"
                | "3gp"
                | "mp3"
                | "mp2"
                | "mp1"
                | "wav"
                | "wave"
                | "flac"
                | "ogg"
                | "oga"
                | "opus"
                | "webm"
                | "mkv"
                | "mka"
                | "aac"
                | "alac"
                | "aiff"
                | "aif"
                | "caf"
        ) {
            hint.with_extension(&lower);
        }
    }

    let mut format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;

    let codecs = build_codec_registry();
    let dec_opts = AudioDecoderOptions::default();

    // Pick default audio track first, then scan all tracks for the first decodable audio stream
    let mut selected: Option<(u32, u32, Box<dyn symphonia::core::codecs::audio::AudioDecoder>)> =
        None;

    if let Some(default_track) = format.default_track(TrackType::Audio) {
        if let Some(audio_params) = default_track.codec_params.as_ref().and_then(|p| p.audio()) {
            if let Ok(dec) = codecs.make_audio_decoder(audio_params, &dec_opts) {
                selected = Some((
                    default_track.id,
                    audio_params.sample_rate.unwrap_or(44100),
                    dec,
                ));
            }
        }
    }

    if selected.is_none() {
        for track in format.tracks() {
            if let Some(audio_params) = track.codec_params.as_ref().and_then(|p| p.audio()) {
                if let Ok(dec) = codecs.make_audio_decoder(audio_params, &dec_opts) {
                    selected = Some((track.id, audio_params.sample_rate.unwrap_or(44100), dec));
                    break;
                }
            }
        }
    }

    let (track_id, mut src_sr, mut decoder) =
        selected.ok_or_else(|| anyhow!("未在媒体文件中找到可解码的音频轨道"))?;

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::IoError(_)) => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded: GenericAudioBufferRef<'_> = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };

        let spec = decoded.spec();
        if spec.rate() > 0 {
            src_sr = spec.rate();
        }
        let ch = spec.channels().count().max(1);
        if decoded.frames() == 0 {
            continue;
        }

        interleaved.clear();
        decoded.copy_to_vec_interleaved(&mut interleaved);
        downmix_interleaved_to_stereo(&interleaved, ch, &mut left, &mut right);
    }

    if left.is_empty() {
        return Err(anyhow!("音频解码完成但未产出样本数据"));
    }

    if src_sr != 44100 {
        left = lanczos_resample(&left, src_sr, 44100);
        right = lanczos_resample(&right, src_sr, 44100);
    }

    Ok(DecodedStereoAudio {
        sample_rate: 44100,
        left,
        right,
    })
}

/// ITU-R BS.775 multi-channel downmix (supports mono, stereo, 2.1, quad, 5.1, 7.1)
fn downmix_interleaved_to_stereo(
    samples: &[f32],
    ch: usize,
    left: &mut Vec<f32>,
    right: &mut Vec<f32>,
) {
    match ch {
        1 => {
            for &s in samples {
                left.push(s);
                right.push(s);
            }
        }
        2 => {
            for frame in samples.chunks_exact(2) {
                left.push(frame[0]);
                right.push(frame[1]);
            }
        }
        3 => {
            for frame in samples.chunks_exact(3) {
                let c = frame[2] * 0.7071;
                left.push((frame[0] + c).clamp(-1.0, 1.0));
                right.push((frame[1] + c).clamp(-1.0, 1.0));
            }
        }
        4 => {
            for frame in samples.chunks_exact(4) {
                left.push(((frame[0] + frame[2]) * 0.7071).clamp(-1.0, 1.0));
                right.push(((frame[1] + frame[3]) * 0.7071).clamp(-1.0, 1.0));
            }
        }
        _ => {
            for frame in samples.chunks_exact(ch) {
                let fl = frame[0];
                let fr = frame[1];
                let fc = frame.get(2).copied().unwrap_or(0.0);
                let lfe = frame.get(3).copied().unwrap_or(0.0);
                let sl = frame.get(4).copied().unwrap_or(0.0);
                let sr = frame.get(5).copied().unwrap_or(0.0);
                let bl = frame.get(6).copied().unwrap_or(0.0);
                let br = frame.get(7).copied().unwrap_or(0.0);
                let l = (fl + 0.7071 * fc + 0.35 * lfe + 0.7071 * sl + 0.5 * bl) * 0.65;
                let r = (fr + 0.7071 * fc + 0.35 * lfe + 0.7071 * sr + 0.5 * br) * 0.65;
                left.push(l.clamp(-1.0, 1.0));
                right.push(r.clamp(-1.0, 1.0));
            }
        }
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn decode_with_ffmpeg_fallback(path: &Path) -> Result<DecodedStereoAudio> {
    let ffmpeg_bin = resolve_ffmpeg_binary().ok_or_else(|| anyhow!("未检测到 FFmpeg"))?;

    let tmp_name = format!(
        "aerostage_ffmpeg_{}_{}.wav",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let tmp_wav = std::env::temp_dir().join(tmp_name);

    let status = std::process::Command::new(&ffmpeg_bin)
        .args(["-nostdin", "-v", "error", "-y", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le"])
        .arg(&tmp_wav)
        .status()?;

    if !status.success() || !tmp_wav.exists() {
        let _ = std::fs::remove_file(&tmp_wav);
        return Err(anyhow!("FFmpeg 转码失败"));
    }

    let decoded = read_stereo_wav_i16(&tmp_wav);
    let _ = std::fs::remove_file(&tmp_wav);
    decoded
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn read_stereo_wav_i16(path: &Path) -> Result<DecodedStereoAudio> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = reader
        .samples::<i16>()
        .filter_map(|s| s.ok())
        .map(|s| s as f32 / 32768.0)
        .collect();
    let mut left = Vec::with_capacity(raw.len() / ch);
    let mut right = Vec::with_capacity(raw.len() / ch);
    downmix_interleaved_to_stereo(&raw, ch, &mut left, &mut right);
    if spec.sample_rate != 44100 {
        left = lanczos_resample(&left, spec.sample_rate, 44100);
        right = lanczos_resample(&right, spec.sample_rate, 44100);
    }
    Ok(DecodedStereoAudio {
        sample_rate: 44100,
        left,
        right,
    })
}

/// Lanczos-3 windowed-sinc resampler for clean anti-aliased sample-rate conversion
pub fn lanczos_resample(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == dst_sr || src_sr == 0 || dst_sr == 0 {
        return input.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let a: i64 = 3;
    let scale = if ratio > 1.0 { 1.0 / ratio } else { 1.0 };
    let support = (a as f64 / scale).ceil() as i64;
    let n = input.len() as i64;
    let mut out = Vec::with_capacity(out_len);

    let sinc = |x: f64| -> f64 {
        if x.abs() < 1e-8 {
            1.0
        } else {
            let px = std::f64::consts::PI * x;
            px.sin() / px
        }
    };

    for i in 0..out_len {
        let center = i as f64 * ratio;
        let base = center.floor() as i64;
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        let k_start = (base - support).max(0);
        let k_end = (base + support).min(n - 1);
        for k in k_start..=k_end {
            let d = (k as f64 - center) * scale;
            if d.abs() < a as f64 {
                let w = sinc(d) * sinc(d / a as f64);
                sum += input[k as usize] as f64 * w;
                wsum += w;
            }
        }
        let sample = if wsum.abs() > 1e-9 { sum / wsum } else { 0.0 };
        out.push((sample as f32).clamp(-1.0, 1.0));
    }
    out
}

pub fn write_stereo_wav(path: &Path, left: &[f32], right: &[f32], sr: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for (&l, &r) in left.iter().zip(right.iter()) {
        writer.write_sample((l.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        writer.write_sample((r.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_surround_51_preserves_stereo_balance() {
        let samples = vec![0.5f32, 0.25, 0.4, 0.2, 0.3, 0.1];
        let mut l = Vec::new();
        let mut r = Vec::new();
        downmix_interleaved_to_stereo(&samples, 6, &mut l, &mut r);
        assert_eq!(l.len(), 1);
        assert_eq!(r.len(), 1);
        assert!(l[0] > r[0]);
        assert!(l[0] <= 1.0 && l[0] >= -1.0);
    }

    #[test]
    fn lanczos_resample_preserves_length_and_dc() {
        let input = vec![0.5f32; 4800]; // 0.1s at 48kHz
        let resampled = lanczos_resample(&input, 48000, 44100);
        assert!((resampled.len() as i32 - 4410).abs() <= 2);
        let mid = resampled[resampled.len() / 2];
        assert!((mid - 0.5).abs() < 0.02, "mid sample was {mid}");
    }
}
