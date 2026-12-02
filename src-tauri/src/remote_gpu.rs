//! Native Rust Tokio HTTP/1.1 pipeline for the Remote GPU Server.
//!
//! Runs completely inside Rust background threads (outside the Android WebView JS runtime),
//! so locking the phone screen or switching to another App NEVER freezes upload, polling,
//! or stem downloads! Uses pure `tokio::net::TcpStream` with zero OpenSSL/C-TLS dependencies
//! to keep Android NDK cross-compilation and offline builds 100% clean.

use crate::audio_decode::{detect_drm_encrypted_file, resolve_clean_display_title};
use crate::cache::{
    compute_fast_file_hash, load_cached_result, save_cached_result, song_cache_dir,
    write_bytes_atomic, AnalysisResult, DrumEvent, DrumSubStemPaths, NoteEvent, RipxPartial,
    StemPaths, CACHE_SCHEMA_VERSION,
};
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::rustls::pki_types::ServerName;
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use tokio_rustls::TlsConnector;

#[derive(Debug, Clone)]
pub struct ParsedHttpUrl {
    pub use_tls: bool,
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

/// Parses an `http://` or `https://` URL (`http[s]://host[:port][/prefix]`).
pub fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl> {
    let trimmed = raw.trim().trim_end_matches('/');
    let (use_tls, default_port, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, 443u16, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, 80u16, r)
    } else {
        bail!("原生加速传输仅支持 http:// 或 https:// 地址");
    };
    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/').to_string()),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        bail!("远程 GPU 地址缺少主机名");
    }
    let (host, port) = if authority.starts_with('[') {
        // IPv6 literal `[::1]:8765`
        let end_bracket = authority
            .find(']')
            .ok_or_else(|| anyhow!("无效的 IPv6 地址格式"))?;
        let h = authority[1..end_bracket].to_string();
        let after = &authority[end_bracket + 1..];
        let p = if let Some(ps) = after.strip_prefix(':') {
            ps.parse::<u16>().context("无效的端口号")?
        } else {
            default_port
        };
        (h, p)
    } else if let Some(colon) = authority.rfind(':') {
        let h = authority[..colon].to_string();
        let p = authority[colon + 1..].parse::<u16>().context("无效的端口号")?;
        (h, p)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() {
        bail!("远程 GPU 地址主机名为空");
    }
    Ok(ParsedHttpUrl {
        use_tls,
        host,
        port,
        base_path,
    })
}

fn shared_tls_config() -> Arc<ClientConfig> {
    static TLS_CFG: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    Arc::clone(TLS_CFG.get_or_init(|| {
        let mut root_store = RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let cfg = ClientConfig::builder()
            .with_root_certificates(root_store)
            .with_no_client_auth();
        Arc::new(cfg)
    }))
}

enum HttpTransport {
    Plain(TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl HttpTransport {
    async fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.write_all(buf).await,
            Self::Tls(s) => s.write_all(buf).await,
        }
    }

    async fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.flush().await,
            Self::Tls(s) => s.flush().await,
        }
    }

    async fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf).await,
            Self::Tls(s) => s.read(buf).await,
        }
    }
}

pub struct HttpResponse {
    pub status: u16,
    #[allow(dead_code)]
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_crlf])
            .context("chunked 编码长度头非 UTF-8")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_line, 16)
            .with_context(|| format!("无效的 chunked 长度: {size_line}"))?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            break;
        }
        if pos + chunk_len > raw.len() {
            bail!("HTTP chunked 响应体被意外截断");
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if pos + 2 <= raw.len() && &raw[pos..pos + 2] == b"\r\n" {
            pos += 2;
        }
    }
    Ok(out)
}

/// Performs a single HTTP/1.1 or HTTPS request over Tokio `TcpStream` (+ `rustls` when TLS).
pub async fn http_request(
    parsed: &ParsedHttpUrl,
    method: &str,
    rel_path: &str,
    extra_headers: &[(&str, String)],
    body: Option<&[u8]>,
    io_timeout: Duration,
) -> Result<HttpResponse> {
    let parsed_owned = parsed.clone();
    let method_owned = method.to_string();
    let rel_owned = rel_path.to_string();
    let headers_owned: Vec<(String, String)> = extra_headers
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect();
    let body_owned = body.map(|b| b.to_vec());

    Box::pin(async move {
        let mut resp = http_request_once(
            &parsed_owned,
            &method_owned,
            &rel_owned,
            &headers_owned,
            body_owned.as_deref(),
            io_timeout,
        )
        .await?;

        // Follow 1 redirect for GET/HEAD cloud edge responses (e.g. Modal / CDN redirects)
        if (method_owned.eq_ignore_ascii_case("GET") || method_owned.eq_ignore_ascii_case("HEAD"))
            && matches!(resp.status, 301 | 302 | 307 | 308)
        {
            if let Some(loc) = resp.headers.get("location").cloned() {
                if let Ok(redir_parsed) = parse_http_url(&loc) {
                    resp = http_request_once(
                        &redir_parsed,
                        &method_owned,
                        "",
                        &headers_owned,
                        None,
                        io_timeout,
                    )
                    .await?;
                }
            }
        }
        Ok(resp)
    })
    .await
}

async fn http_request_once(
    parsed: &ParsedHttpUrl,
    method: &str,
    rel_path: &str,
    extra_headers: &[(String, String)],
    body: Option<&[u8]>,
    io_timeout: Duration,
) -> Result<HttpResponse> {
    let addr = if parsed.host.contains(':') {
        format!("[{}]:{}", parsed.host, parsed.port)
    } else {
        format!("{}:{}", parsed.host, parsed.port)
    };
    let is_default_port = (!parsed.use_tls && parsed.port == 80) || (parsed.use_tls && parsed.port == 443);
    let host_header = if is_default_port {
        if parsed.host.contains(':') {
            format!("[{}]", parsed.host)
        } else {
            parsed.host.clone()
        }
    } else {
        addr.clone()
    };

    let full_path = if parsed.base_path.is_empty() && rel_path.is_empty() {
        "/".to_string()
    } else {
        format!("{}{}", parsed.base_path, rel_path)
    };

    let fut = async {
        let tcp = tokio::time::timeout(Duration::from_secs(15), TcpStream::connect(&addr))
            .await
            .map_err(|_| anyhow!("连接远程 GPU 服务超时（{addr}）"))?
            .with_context(|| format!("无法连接到远程 GPU 服务（{addr}），请确认服务端已启动"))?;

        let mut stream = if parsed.use_tls {
            let server_name = ServerName::try_from(parsed.host.clone())
                .map_err(|_| anyhow!("无效的 HTTPS 主机名: {}", parsed.host))?;
            let connector = TlsConnector::from(shared_tls_config());
            let tls = tokio::time::timeout(Duration::from_secs(15), connector.connect(server_name, tcp))
                .await
                .map_err(|_| anyhow!("HTTPS TLS 握手超时（{addr}）"))?
                .with_context(|| format!("HTTPS TLS 握手失败（{addr}）"))?;
            HttpTransport::Tls(Box::new(tls))
        } else {
            HttpTransport::Plain(tcp)
        };

        let mut head = format!(
            "{method} {full_path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\nAccept: */*\r\n"
        );
        for (k, v) in extra_headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(b) = body {
            head.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        head.push_str("\r\n");

        stream.write_all(head.as_bytes()).await?;
        if let Some(b) = body {
            // Write large uploads in 256 KB slices so Tokio yields cleanly on mobile
            for chunk in b.chunks(256 * 1024) {
                stream.write_all(chunk).await?;
            }
        }
        stream.flush().await?;

        let mut raw = Vec::with_capacity(8192);
        // MUST be heap-allocated (Vec) instead of `[0u8; 32768]` on the stack!
        // A 32 KB array inside an `async fn` inflates every caller's Future state machine
        // (and Tauri's `invoke_handler` on Windows' 1 MB UI thread stack) -> 0xc00000fd stack overflow!
        let mut tmp = vec![0u8; 32768];
        let mut header_end: Option<usize> = None;
        let mut content_len: Option<usize> = None;

        loop {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&tmp[..n]);
            if header_end.is_none() {
                if let Some(hend) = find_header_end(&raw) {
                    header_end = Some(hend);
                    let hdr_str = String::from_utf8_lossy(&raw[..hend]);
                    for line in hdr_str.lines().skip(1) {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse::<usize>().ok();
                            }
                        }
                    }
                }
            }
            if let (Some(hend), Some(clen)) = (header_end, content_len) {
                if raw.len() >= hend + 4 + clen {
                    break;
                }
            }
        }

        let hend = header_end.ok_or_else(|| anyhow!("远程 4060 返回无效的 HTTP 响应头"))?;
        let hdr_text = std::str::from_utf8(&raw[..hend]).context("HTTP 响应头不是有效 UTF-8")?;
        let mut lines = hdr_text.lines();
        let status_line = lines.next().ok_or_else(|| anyhow!("HTTP 响应缺少状态行"))?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| anyhow!("无法解析 HTTP 状态码: {status_line}"))?;

        let mut headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }

        let body_slice = &raw[hend + 4..];
        let is_chunked = headers
            .get("transfer-encoding")
            .map(|v| v.to_ascii_lowercase().contains("chunked"))
            .unwrap_or(false);

        let body = if is_chunked {
            decode_chunked_body(body_slice)?
        } else if let Some(clen) = content_len {
            let avail = body_slice.len().min(clen);
            body_slice[..avail].to_vec()
        } else {
            body_slice.to_vec()
        };

        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    };

    tokio::time::timeout(io_timeout, fut)
        .await
        .map_err(|_| anyhow!("4060 网络请求超时（>{}s）", io_timeout.as_secs()))?
}

fn build_multipart_upload(
    boundary: &str,
    filename: &str,
    file_bytes: &[u8],
    title: &str,
    stem_format: &str,
    transcription_mode: &str,
) -> Vec<u8> {
    let safe_fname: String = filename
        .chars()
        .map(|c| {
            if matches!(c, '"' | '\r' | '\n' | '/' | '\\') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let mut out = Vec::with_capacity(file_bytes.len() + 1024);

    // field: title
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"title\"\r\n\r\n{title}\r\n"
        )
        .as_bytes(),
    );
    // field: stem_format
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"stem_format\"\r\n\r\n{stem_format}\r\n"
        )
        .as_bytes(),
    );
    // field: transcription_mode
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"transcription_mode\"\r\n\r\n{transcription_mode}\r\n"
        )
        .as_bytes(),
    );
    // field: file
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{safe_fname}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    out.extend_from_slice(file_bytes);
    out.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    out
}

#[derive(Debug, Deserialize)]
struct SubmitResponse {
    job_id: String,
    #[serde(default)]
    stem_format: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RemoteJobResult {
    #[serde(default)]
    title: Option<String>,
    duration: f32,
    bpm: f32,
    #[serde(default)]
    beat_offset: f32,
    mode: String,
    accelerator: String,
    stems: HashMap<String, String>,
    #[serde(default)]
    drum_stems: Option<HashMap<String, String>>,
    #[serde(default)]
    ripx_partials: Vec<RipxPartial>,
    #[serde(default)]
    piano: Vec<NoteEvent>,
    #[serde(default)]
    guitar: Vec<NoteEvent>,
    #[serde(default)]
    bass: Vec<NoteEvent>,
    #[serde(default)]
    vocals: Vec<NoteEvent>,
    #[serde(default)]
    strings: Vec<NoteEvent>,
    #[serde(default)]
    brass: Vec<NoteEvent>,
    #[serde(default)]
    woodwind: Vec<NoteEvent>,
    #[serde(default)]
    synth: Vec<NoteEvent>,
    #[serde(default)]
    drums: Vec<DrumEvent>,
}

#[derive(Debug, Deserialize)]
struct JobPollResponse {
    status: String,
    #[serde(default)]
    stage: String,
    #[serde(default)]
    seq: u64,
    #[serde(default)]
    progress: f32,
    #[serde(default)]
    message: String,
    #[serde(default)]
    stem_format: Option<String>,
    #[serde(default)]
    gpu_name: Option<String>,
    #[serde(default)]
    result: Option<RemoteJobResult>,
    #[serde(default)]
    error: Option<String>,
}

static CANCEL_REQUESTED: AtomicBool = AtomicBool::new(false);
static ACTIVE_REMOTE_JOB: OnceLock<Mutex<Option<(String, String, String)>>> = OnceLock::new();

fn active_job_slot() -> &'static Mutex<Option<(String, String, String)>> {
    ACTIVE_REMOTE_JOB.get_or_init(|| Mutex::new(None))
}

struct ActiveJobGuard;

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        if let Ok(mut slot) = active_job_slot().lock() {
            *slot = None;
        }
    }
}

pub async fn cancel_active_remote_job() -> Result<bool> {
    CANCEL_REQUESTED.store(true, Ordering::SeqCst);
    let target = {
        let mut slot = active_job_slot()
            .lock()
            .map_err(|_| anyhow!("active remote job lock poisoned"))?;
        slot.take()
    };
    if let Some((base_url, token, job_id)) = target {
        let parsed = parse_http_url(&base_url)?;
        let headers = auth_headers(&token);
        let _ = http_request(
            &parsed,
            "POST",
            &format!("/api/jobs/{job_id}/cancel"),
            &headers,
            Some(&[]),
            Duration::from_secs(5),
        )
        .await;
        return Ok(true);
    }
    Ok(false)
}

fn auth_headers(token: &str) -> Vec<(&'static str, String)> {
    let t = token.trim();
    if t.is_empty() {
        Vec::new()
    } else {
        vec![
            ("Authorization", format!("Bearer {t}")),
            ("X-API-Token", t.to_string()),
        ]
    }
}

/// Runs the entire 4060 GPU pipeline inside Rust Tokio (upload -> poll -> download stems -> atomic AppCache commit).
/// Completely immune to Android WebView JS timer/fetch freezing when the screen locks or App goes to background!
pub async fn run_remote_gpu_pipeline<F>(
    cache_root: &Path,
    file_path: &Path,
    base_url: &str,
    token: &str,
    stem_format: &str,
    transcription_mode: &str,
    provided_title: Option<&str>,
    mut emit_progress: F,
) -> Result<AnalysisResult>
where
    F: FnMut(f32, &str),
{
    CANCEL_REQUESTED.store(false, Ordering::SeqCst);
    let _job_guard = ActiveJobGuard;

    if let Some(drm_label) = detect_drm_encrypted_file(file_path) {
        bail!(
            "该文件为平台加密格式（{drm_label}），请导入未加密的标准音视频（如 MP3 / FLAC / WAV / M4A / MP4）。"
        );
    }

    let parsed = parse_http_url(base_url)?;
    let fmt = if stem_format.eq_ignore_ascii_case("ogg") {
        "ogg"
    } else {
        "mp3"
    };
    let t_mode = match transcription_mode.trim().to_ascii_lowercase().as_str() {
        "dettato_mix" => "dettato_mix",
        "yourmt3_mix" => "yourmt3_mix",
        "muscriptor_mix" => "muscriptor_mix",
        _ => "stems_default",
    };

    emit_progress(0.02, "正在校验文件指纹与离线缓存...");
    let path_for_hash = file_path.to_path_buf();
    let provided_owned = provided_title.map(|s| s.to_string());
    let mode_suffix = if t_mode == "stems_default" {
        "gpu".to_string()
    } else {
        format!("gpu_{t_mode}")
    };
    let (song_hash, clean_title) = tokio::task::spawn_blocking(move || -> Result<(String, String)> {
        let base_hash = compute_fast_file_hash(&path_for_hash)?;
        let hash = format!("{base_hash}_{mode_suffix}");
        let title = resolve_clean_display_title(&path_for_hash, provided_owned.as_deref());
        Ok((hash, title))
    })
    .await
    .map_err(|e| anyhow!("{e}"))??;

    if let Some(cached) = load_cached_result(cache_root, &song_hash) {
        // Reserve 90%..100% for audio stream initialization so progress never regresses from 100% -> 73%!
        emit_progress(0.90, "命中远程 GPU 离线缓存，正在加载音轨准备播放...");
        return Ok(cached);
    }

    if CANCEL_REQUESTED.load(Ordering::SeqCst) {
        bail!("任务已取消");
    }

    emit_progress(0.05, "正在读取本地音视频并上传至远程 GPU（Rust 后台线程保活）...");
    let file_path_owned = file_path.to_path_buf();
    let file_bytes = tokio::task::spawn_blocking(move || std::fs::read(&file_path_owned))
        .await
        .map_err(|e| anyhow!("{e}"))?
        .context("读取本地音视频失败")?;

    let ext = file_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("mp3");
    let upload_name = format!("{clean_title}.{ext}");
    let boundary = format!(
        "AeroStageBoundary{:016x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1)
    );
    let multipart_body = build_multipart_upload(&boundary, &upload_name, &file_bytes, &clean_title, fmt, t_mode);
    drop(file_bytes);

    let mut headers = auth_headers(token);
    headers.push((
        "Content-Type",
        format!("multipart/form-data; boundary={boundary}"),
    ));

    let submit_resp = http_request(
        &parsed,
        "POST",
        "/api/analyze",
        &headers,
        Some(&multipart_body),
        Duration::from_secs(300),
    )
    .await?;
    drop(multipart_body);

    if submit_resp.status < 200 || submit_resp.status >= 300 {
        let detail = String::from_utf8_lossy(&submit_resp.body);
        bail!("远程 GPU 上传失败 (HTTP {}): {}", submit_resp.status, detail.trim());
    }
    let submitted: SubmitResponse =
        serde_json::from_slice(&submit_resp.body).context("解析远程 GPU 任务提交响应失败")?;
    let job_id = submitted.job_id;
    if let Ok(mut slot) = active_job_slot().lock() {
        *slot = Some((base_url.to_string(), token.to_string(), job_id.clone()));
    }
    if CANCEL_REQUESTED.load(Ordering::SeqCst) {
        let _ = cancel_active_remote_job().await;
        bail!("任务已取消");
    }
    let mut final_fmt = submitted.stem_format.unwrap_or_else(|| fmt.to_string());

    let mut last_emitted_p = 0.09f32;
    let mut last_server_seq = 0u64;
    emit_progress(last_emitted_p, "上传完成，远程 GPU 正在后台执行四阶段高精分离与扒谱...");

    let poll_headers = auth_headers(token);
    let mut consecutive_errors = 0u32;
    let remote_res: RemoteJobResult = loop {
        if CANCEL_REQUESTED.load(Ordering::SeqCst) {
            bail!("任务已取消");
        }
        tokio::time::sleep(Duration::from_millis(850)).await;
        if CANCEL_REQUESTED.load(Ordering::SeqCst) {
            bail!("任务已取消");
        }
        match http_request(
            &parsed,
            "GET",
            &format!("/api/jobs/{job_id}"),
            &poll_headers,
            None,
            Duration::from_secs(20),
        )
        .await
        {
            Ok(resp) => {
                if resp.status == 404 {
                    bail!("远程 GPU 服务端任务已过期或不存在");
                }
                if resp.status < 200 || resp.status >= 300 {
                    consecutive_errors += 1;
                    if consecutive_errors >= 6 {
                        let detail = String::from_utf8_lossy(&resp.body);
                        bail!("轮询远程 GPU 进度失败 (HTTP {}): {}", resp.status, detail.trim());
                    }
                    continue;
                }
                consecutive_errors = 0;
                let state: JobPollResponse =
                    serde_json::from_slice(&resp.body).context("解析远程 GPU 任务进度 JSON 失败")?;
                if let Some(f) = state.stem_format {
                    final_fmt = f;
                }
                let is_fresh_seq = state.seq == 0 || state.seq >= last_server_seq;
                if state.seq > last_server_seq {
                    last_server_seq = state.seq;
                }
                let mapped_p = (0.09 + state.progress.clamp(0.0, 1.0) * 0.65).max(last_emitted_p);
                let _stage_hint = &state.stage;
                if is_fresh_seq {
                    last_emitted_p = mapped_p;
                    let gpu_label = state.gpu_name.as_deref().filter(|s| !s.is_empty()).unwrap_or("远程 GPU");
                    let default_msg = format!("{gpu_label} 正在分离与高精扒谱...");
                    let msg = if state.message.is_empty() {
                        default_msg.as_str()
                    } else {
                        state.message.as_str()
                    };
                    emit_progress(last_emitted_p, msg);
                }

                match state.status.as_str() {
                    "completed" => {
                        break state
                            .result
                            .ok_or_else(|| anyhow!("远程 GPU 任务完成但未返回乐谱数据"))?;
                    }
                    "cancelled" => {
                        bail!("任务已取消");
                    }
                    "failed" => {
                        bail!(
                            "{}",
                            state
                                .error
                                .or_else(|| if state.message.is_empty() { None } else { Some(state.message) })
                                .unwrap_or_else(|| "远程 GPU 服务端解析失败".to_string())
                        );
                    }
                    _ => {}
                }
            }
            Err(err) => {
                consecutive_errors += 1;
                if consecutive_errors >= 8 {
                    return Err(err.context("远程 GPU 进度轮询连续中断"));
                }
                // Keep monotonic `last_emitted_p` instead of jumping to an arbitrary 0.50!
                emit_progress(
                    last_emitted_p,
                    &format!("网络波动，正在自动重连远程 GPU（第 {consecutive_errors} 次）..."),
                );
                tokio::time::sleep(Duration::from_millis(1200)).await;
            }
        }
    };

    let stem_ext = if final_fmt.eq_ignore_ascii_case("ogg") {
        "ogg"
    } else {
        "mp3"
    };
    let song_dir = song_cache_dir(cache_root, &song_hash);

    // Download 6 main stems sequentially directly to disk via atomic rename (OOM-safe on Android!)
    let main_stems = ["drums", "bass", "guitar", "piano", "vocals", "other"];
    let mut local_paths: HashMap<String, String> = HashMap::new();
    for (idx, &stem_name) in main_stems.iter().enumerate() {
        if CANCEL_REQUESTED.load(Ordering::SeqCst) {
            bail!("任务已取消");
        }
        let pct = (0.75 + 0.12 * ((idx as f32 + 0.5) / main_stems.len() as f32)).max(last_emitted_p);
        last_emitted_p = pct;
        emit_progress(
            pct,
            &format!("正在回传并原子写入第 {}/6 条原声分轨 ({stem_name})...", idx + 1),
        );
        let rel = remote_res
            .stems
            .get(stem_name)
            .cloned()
            .unwrap_or_else(|| format!("/api/files/{job_id}/{stem_name}"));
        let resp = http_request(&parsed, "GET", &rel, &poll_headers, None, Duration::from_secs(120))
            .await
            .with_context(|| format!("下载分轨 {stem_name} 失败"))?;
        if resp.status < 200 || resp.status >= 300 || resp.body.is_empty() {
            bail!("下载远程分轨 {stem_name} 失败 (HTTP {}, {} bytes)", resp.status, resp.body.len());
        }
        let dest = song_dir.join(format!("{stem_name}.{stem_ext}"));
        let dest_clone = dest.clone();
        let bytes = resp.body;
        tokio::task::spawn_blocking(move || write_bytes_atomic(&dest_clone, &bytes))
            .await
            .map_err(|e| anyhow!("{e}"))??;
        local_paths.insert(stem_name.to_string(), dest.to_string_lossy().to_string());
    }

    // Download optional DrumSep sub-stems (kick / snare / hihat / drums_other) directly to disk
    let mut local_drum_stems: Option<DrumSubStemPaths> = None;
    if let Some(remote_drums) = remote_res.drum_stems.as_ref() {
        let kit_names = ["kick", "snare", "hihat", "drums_other"];
        let mut kit_paths: HashMap<String, String> = HashMap::new();
        for (idx, &k_name) in kit_names.iter().enumerate() {
            let Some(rel) = remote_drums.get(k_name) else {
                continue;
            };
            let pct = (0.87 + 0.03 * ((idx as f32 + 1.0) / kit_names.len() as f32)).max(last_emitted_p);
            last_emitted_p = pct;
            emit_progress(pct, &format!("正在保存 DrumSep 鼓件子轨 ({k_name})..."));
            if let Ok(resp) =
                http_request(&parsed, "GET", rel, &poll_headers, None, Duration::from_secs(90)).await
            {
                if resp.status >= 200 && resp.status < 300 && !resp.body.is_empty() {
                    let dest = song_dir.join(format!("{k_name}.{stem_ext}"));
                    let dest_clone = dest.clone();
                    let bytes = resp.body;
                    if tokio::task::spawn_blocking(move || write_bytes_atomic(&dest_clone, &bytes))
                        .await
                        .ok()
                        .and_then(|r| r.ok())
                        .is_some()
                    {
                        kit_paths.insert(k_name.to_string(), dest.to_string_lossy().to_string());
                    }
                }
            }
        }
        if !kit_paths.is_empty() {
            local_drum_stems = Some(DrumSubStemPaths {
                kick: kit_paths.remove("kick").unwrap_or_default(),
                snare: kit_paths.remove("snare").unwrap_or_default(),
                hihat: kit_paths.remove("hihat").unwrap_or_default(),
                drums_other: kit_paths.remove("drums_other").unwrap_or_default(),
            });
        }
    }

    last_emitted_p = last_emitted_p.max(0.90);
    emit_progress(last_emitted_p, "正在原子提交乐谱与离线缓存索引...");
    let final_title = if !clean_title.is_empty() {
        clean_title
    } else {
        remote_res.title.unwrap_or_else(|| "远程曲目".to_string())
    };
    let result = AnalysisResult {
        schema_version: CACHE_SCHEMA_VERSION,
        song_hash,
        title: final_title,
        duration: remote_res.duration,
        bpm: remote_res.bpm,
        beat_offset: remote_res.beat_offset,
        mode: remote_res.mode,
        accelerator: if remote_res.accelerator.trim().is_empty() {
            "远程 GPU".to_string()
        } else {
            remote_res.accelerator.clone()
        },
        stems: StemPaths {
            drums: local_paths.remove("drums").unwrap_or_default(),
            bass: local_paths.remove("bass").unwrap_or_default(),
            guitar: local_paths.remove("guitar").unwrap_or_default(),
            piano: local_paths.remove("piano").unwrap_or_default(),
            vocals: local_paths.remove("vocals").unwrap_or_default(),
            other: local_paths.remove("other").unwrap_or_default(),
        },
        drum_stems: local_drum_stems,
        ripx_partials: remote_res.ripx_partials,
        piano: remote_res.piano,
        guitar: remote_res.guitar,
        bass: remote_res.bass,
        vocals: remote_res.vocals,
        strings: remote_res.strings,
        brass: remote_res.brass,
        woodwind: remote_res.woodwind,
        synth: remote_res.synth,
        drums: remote_res.drums,
    };

    if !result.stems.all_exist() {
        bail!("远程分轨写入不完整，无法提交离线缓存");
    }

    let cache_root_owned: PathBuf = cache_root.to_path_buf();
    let res_clone = result.clone();
    tokio::task::spawn_blocking(move || save_cached_result(&cache_root_owned, &res_clone))
        .await
        .map_err(|e| anyhow!("{e}"))??;

    // Reserve 92%..100% for audio playback engine initialization so UI never jumps 100% -> 73%!
    emit_progress(0.92, "高精分轨已原子缓存，正在初始化播放器音轨...");
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lan_and_ipv6_http_urls() {
        let u1 = parse_http_url("http://192.168.1.100:8765/").unwrap();
        assert!(!u1.use_tls);
        assert_eq!(u1.host, "192.168.1.100");
        assert_eq!(u1.port, 8765);
        assert_eq!(u1.base_path, "");

        let u2 = parse_http_url("http://[::1]:9000/gpu").unwrap();
        assert!(!u2.use_tls);
        assert_eq!(u2.host, "::1");
        assert_eq!(u2.port, 9000);
        assert_eq!(u2.base_path, "/gpu");

        let u3 = parse_http_url("https://demo--aerostage-gpu-cloud-web-app.modal.run/").unwrap();
        assert!(u3.use_tls);
        assert_eq!(u3.host, "demo--aerostage-gpu-cloud-web-app.modal.run");
        assert_eq!(u3.port, 443);
        assert_eq!(u3.base_path, "");

        assert!(parse_http_url("ftp://example.com").is_err());
    }

    #[test]
    fn decodes_http_chunked_transfer_encoding() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let decoded = decode_chunked_body(raw).unwrap();
        assert_eq!(decoded, b"hello world");
    }

    #[test]
    fn async_futures_stay_small_for_windows_ui_stack() {
        let u = parse_http_url("http://127.0.0.1:8765").unwrap();
        let req_fut = http_request(&u, "GET", "/health", &[], None, Duration::from_secs(5));
        let pipe_fut = run_remote_gpu_pipeline(
            Path::new("."),
            Path::new("a.mp3"),
            "http://127.0.0.1:8765",
            "",
            "mp3",
            "stems_default",
            None,
            |_, _| {},
        );
        let req_sz = std::mem::size_of_val(&req_fut);
        let pipe_sz = std::mem::size_of_val(&pipe_fut);
        eprintln!("http_request future = {req_sz} bytes, run_remote_gpu_pipeline future = {pipe_sz} bytes");
        assert!(req_sz <= 4096, "http_request future too large: {req_sz} bytes");
        assert!(pipe_sz <= 8192, "run_remote_gpu_pipeline future too large: {pipe_sz} bytes");
    }
}
