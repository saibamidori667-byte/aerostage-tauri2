use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::Mutex;
use tauri::{AppHandle, Manager};

const SERVER_SCRIPT_FILES: &[&str] = &[
    "server.py",
    "dsp_utils.py",
    "separators.py",
    "transcribers.py",
    "musicology.py",
    "test_pipeline.py",
    "requirements.txt",
    "install_4060.ps1",
    "start_4060.ps1",
    "start_4060.bat",
    "README.md",
];

pub struct LocalGpuServerState {
    pub child: Mutex<Option<Child>>,
    pub last_port: AtomicU16,
    pub last_token: Mutex<Option<String>>,
    pub auto_stop_on_exit: AtomicBool,
}

impl Default for LocalGpuServerState {
    fn default() -> Self {
        Self {
            child: Mutex::new(None),
            last_port: AtomicU16::new(8765),
            last_token: Mutex::new(None),
            auto_stop_on_exit: AtomicBool::new(true),
        }
    }
}

impl Drop for LocalGpuServerState {
    fn drop(&mut self) {
        if self.auto_stop_on_exit.load(Ordering::Relaxed) {
            handle_app_exit(self);
        }
    }
}

pub fn set_auto_stop_on_exit(state: &LocalGpuServerState, enabled: bool) {
    state.auto_stop_on_exit.store(enabled, Ordering::Relaxed);
}

#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn handle_app_exit(_state: &LocalGpuServerState) {}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn handle_app_exit(state: &LocalGpuServerState) {
    if !state.auto_stop_on_exit.load(Ordering::Relaxed) {
        return;
    }
    let port = state.last_port.load(Ordering::Relaxed);
    stop_server_inner(state, port, true);
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalGpuServerStatus {
    pub supported: bool,
    pub scripts_bundled: bool,
    pub installed: bool,
    pub running: bool,
    pub managed_by_app: bool,
    pub auto_stop_on_exit: bool,
    pub work_dir: String,
    pub log_path: String,
    pub local_url: String,
    pub lan_urls: Vec<String>,
}

#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn get_status(_app: &AppHandle, state: &LocalGpuServerState, port: u16) -> LocalGpuServerStatus {
    LocalGpuServerStatus {
        supported: false,
        scripts_bundled: false,
        installed: false,
        running: false,
        managed_by_app: false,
        auto_stop_on_exit: state.auto_stop_on_exit.load(Ordering::Relaxed),
        work_dir: String::new(),
        log_path: String::new(),
        local_url: format!("http://127.0.0.1:{port}"),
        lan_urls: Vec::new(),
    }
}

#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn launch_installer(_app: &AppHandle, _proxy: Option<String>, _port: u16) -> Result<String, String> {
    Err("一键部署本机 RTX 4060 环境仅支持 Windows / 桌面端；手机端请填写 4060 电脑的局域网地址连接。".to_string())
}

#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn start_server(
    _app: &AppHandle,
    _state: &LocalGpuServerState,
    _token: Option<String>,
    _proxy: Option<String>,
    _port: u16,
    _bp_path: Option<PathBuf>,
) -> Result<LocalGpuServerStatus, String> {
    Err("移动端不支持启动本机 4060 服务端，请连接局域网 PC 服务端。".to_string())
}

#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn stop_server(
    _app: &AppHandle,
    state: &LocalGpuServerState,
    port: u16,
    _token: Option<String>,
) -> Result<LocalGpuServerStatus, String> {
    Ok(get_status(_app, state, port))
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn resolve_bundled_scripts_dir(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(res_dir) = app.path().resource_dir() {
        for cand in [
            res_dir.join("resources").join("gpu-server"),
            res_dir.join("gpu-server"),
        ] {
            if cand.join("server.py").is_file() {
                return Some(cand);
            }
        }
    }
    for rel in ["gpu-server", "../gpu-server"] {
        let p = PathBuf::from(rel);
        if p.join("server.py").is_file() {
            return Some(p.canonicalize().unwrap_or(p));
        }
    }
    None
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn venv_python_path(work_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        work_dir.join(".venv").join("Scripts").join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        work_dir.join(".venv").join("bin").join("python")
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn resolve_work_dir(app: &AppHandle) -> Result<PathBuf, String> {
    // In dev mode, if repo's gpu-server/.venv already exists, reuse it cleanly
    for rel in ["gpu-server", "../gpu-server"] {
        let p = PathBuf::from(rel);
        if p.join("server.py").is_file() && venv_python_path(&p).is_file() {
            return Ok(p.canonicalize().unwrap_or(p));
        }
    }
    let app_data = app.path().app_data_dir().map_err(|e| e.to_string())?;
    Ok(app_data.join("gpu-server"))
}

/// Extracts `SERVER_VERSION = "x.y.z-pro"` from a `server.py` file text.
#[allow(dead_code)]
fn extract_server_version_from_str(text: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("SERVER_VERSION") {
            let after_eq = rest.trim_start().strip_prefix('=')?.trim();
            let quote = after_eq.chars().next()?;
            if quote == '"' || quote == '\'' {
                let inner = &after_eq[1..];
                if let Some(end) = inner.find(quote) {
                    let ver = inner[..end].trim();
                    if !ver.is_empty() {
                        return Some(ver.to_string());
                    }
                }
            }
        }
    }
    None
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn extract_server_version(server_py: &Path) -> Option<String> {
    let text = std::fs::read_to_string(server_py).ok()?;
    extract_server_version_from_str(&text)
}

/// Parses AeroStage `/health` HTTP response body and returns its `version` ONLY if it is
/// genuinely AeroStage's GPU server (verified by presence of `separator_model` / `pipeline_tier`).
#[allow(dead_code)]
fn parse_aerostage_health_version(http_response: &str) -> Option<String> {
    let body = http_response
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .unwrap_or(http_response);
    let val: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    let obj = val.as_object()?;
    if !obj.contains_key("separator_model") && !obj.contains_key("pipeline_tier") {
        return None;
    }
    obj.get("version")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn probe_running_aerostage_version(port: u16, token: Option<&str>) -> Option<String> {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(450)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let mut req = format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n");
    if let Some(t) = token.map(str::trim).filter(|s| !s.is_empty()) {
        req.push_str(&format!("Authorization: Bearer {t}\r\nX-API-Token: {t}\r\n"));
    }
    req.push_str("Connection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::with_capacity(4096);
    let _ = stream.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    parse_aerostage_health_version(&text)
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn sync_scripts_to_work_dir(src_dir: &Path, work_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(work_dir).map_err(|e| format!("创建目录失败: {e}"))?;
    let src_canon = src_dir.canonicalize().ok();
    let dst_canon = work_dir.canonicalize().ok();
    if src_canon.is_some() && src_canon == dst_canon {
        return Ok(());
    }

    // If bundled SERVER_VERSION differs from AppData SERVER_VERSION (e.g. after upgrading AeroStage 3D),
    // force-sync ALL scripts regardless of file mtime so NSIS/UTC timestamps never leave stale scripts!
    let src_ver = extract_server_version(&src_dir.join("server.py"));
    let dst_ver = extract_server_version(&work_dir.join("server.py"));
    let force_upgrade = src_ver.is_some() && src_ver != dst_ver;

    for &fname in SERVER_SCRIPT_FILES {
        let src = src_dir.join(fname);
        if src.is_file() {
            let dst = work_dir.join(fname);
            let should_copy = force_upgrade
                || match (
                    src.metadata().and_then(|m| m.modified()),
                    dst.metadata().and_then(|m| m.modified()),
                ) {
                    (Ok(src_t), Ok(dst_t)) => src_t > dst_t,
                    _ => true,
                };
            if should_copy {
                std::fs::copy(&src, &dst)
                    .map_err(|e| format!("同步脚本 {fname} 失败: {e}"))?;
            }
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn is_local_port_open(port: u16) -> bool {
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

/// Parses Windows `netstat -ano -p tcp` output and extracts unique listening PIDs on `port`.
#[allow(dead_code)]
fn parse_netstat_listening_pids(netstat_out: &str, port: u16) -> Vec<u32> {
    let suffix = format!(":{port}");
    let mut pids = Vec::new();
    for line in netstat_out.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        // Format: TCP 0.0.0.0:8765 0.0.0.0:0 LISTENING 20228
        if parts.len() < 5 || !parts[0].eq_ignore_ascii_case("TCP") {
            continue;
        }
        let local_addr = parts[1];
        let state = parts[3];
        if !state.eq_ignore_ascii_case("LISTENING") {
            continue;
        }
        if !local_addr.ends_with(&suffix) {
            continue;
        }
        if let Ok(pid) = parts[4].parse::<u32>() {
            if pid > 0 && !pids.contains(&pid) {
                pids.push(pid);
            }
        }
    }
    pids
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn kill_process_tree(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        use std::process::Command;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
    }
    #[cfg(not(target_os = "windows"))]
    {
        use std::process::Command;
        let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).output();
    }
}

/// Safely terminates an orphaned AeroStage GPU server listening on `port` (e.g. a child `Python311\python.exe`
/// worker left behind by a prior crash or older version). Only runs after verifying `GET /health` belongs
/// to AeroStage so unrelated services on that port are never touched!
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn kill_orphan_aerostage_on_port(port: u16, token: Option<&str>) {
    if !is_local_port_open(port) {
        return;
    }
    if probe_running_aerostage_version(port, token).is_none() {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        use std::process::Command;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        if let Ok(out) = Command::new("netstat")
            .args(["-ano", "-p", "tcp"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            for pid in parse_netstat_listening_pids(&text, port) {
                kill_process_tree(pid);
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        use std::process::Command;
        if let Ok(out) = Command::new("lsof")
            .args(["-t", &format!("-iTCP:{port}"), "-sTCP:LISTEN"])
            .output()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Ok(pid) = line.trim().parse::<u32>() {
                    kill_process_tree(pid);
                }
            }
        }
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn stop_server_inner(state: &LocalGpuServerState, port: u16, include_orphan: bool) {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut child) = guard.take() {
            let pid = child.id();
            kill_process_tree(pid);
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    if include_orphan {
        let tok = state.last_token.lock().ok().and_then(|g| g.clone());
        kill_orphan_aerostage_on_port(port, tok.as_deref());
    }
    // Wait briefly (up to 1.5s) for TCP port release so immediate restart never hits EADDRINUSE
    for _ in 0..15 {
        if !is_local_port_open(port) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn detect_lan_ipv4_urls(port: u16) -> Vec<String> {
    use std::net::{IpAddr, UdpSocket};
    let mut urls = Vec::new();
    for probe in ["192.168.1.1:80", "10.0.0.1:80", "8.8.8.8:80"] {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            if sock.connect(probe).is_ok() {
                if let Ok(addr) = sock.local_addr() {
                    if let IpAddr::V4(v4) = addr.ip() {
                        if !v4.is_loopback() && !v4.is_link_local() && !v4.is_unspecified() {
                            let u = format!("http://{v4}:{port}");
                            if !urls.contains(&u) {
                                urls.push(u);
                            }
                        }
                    }
                }
            }
        }
    }
    urls
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn is_managed_child_alive(state: &LocalGpuServerState) -> bool {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(child) = guard.as_mut() {
            match child.try_wait() {
                Ok(None) => return true,
                _ => {
                    *guard = None;
                }
            }
        }
    }
    false
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn get_status(app: &AppHandle, state: &LocalGpuServerState, port: u16) -> LocalGpuServerStatus {
    state.last_port.store(port, Ordering::Relaxed);
    let work_dir = resolve_work_dir(app).unwrap_or_default();
    let scripts_bundled = resolve_bundled_scripts_dir(app).is_some() || work_dir.join("server.py").is_file();
    let installed = venv_python_path(&work_dir).is_file() && work_dir.join(".installed_ok").is_file();
    let managed = is_managed_child_alive(state);
    let running = managed || is_local_port_open(port);

    LocalGpuServerStatus {
        supported: true,
        scripts_bundled,
        installed,
        running,
        managed_by_app: managed,
        auto_stop_on_exit: state.auto_stop_on_exit.load(Ordering::Relaxed),
        work_dir: work_dir.to_string_lossy().to_string(),
        log_path: work_dir.join("gpu_server.log").to_string_lossy().to_string(),
        local_url: format!("http://127.0.0.1:{port}"),
        lan_urls: detect_lan_ipv4_urls(port),
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn launch_installer(app: &AppHandle, proxy: Option<String>, port: u16) -> Result<String, String> {
    use std::process::Command;

    let src_dir = resolve_bundled_scripts_dir(app)
        .ok_or_else(|| "未在安装包或项目目录中找到 gpu-server 脚本资源".to_string())?;
    let work_dir = resolve_work_dir(app)?;
    sync_scripts_to_work_dir(&src_dir, &work_dir)?;

    #[cfg(target_os = "windows")]
    {
        let script = work_dir.join("install_4060.ps1");
        if !script.is_file() {
            return Err(format!("未找到安装脚本: {}", script.display()));
        }
        let mut ps_args = format!(
            "-NoProfile -ExecutionPolicy Bypass -File \"{}\" -Port {}",
            script.display(),
            port
        );
        if let Some(p) = proxy.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let safe_p = p.replace('"', "");
            ps_args.push_str(&format!(" -Proxy \"{safe_p}\""));
        }

        // Launch a visible PowerShell window so user can monitor live PyTorch CUDA 12.4 download progress.
        // Use raw_arg on Windows so paths containing spaces are preserved verbatim.
        use std::os::windows::process::CommandExt;
        let full_cmd = format!(
            "/C start \"AeroStage 3D RTX 4060 Deploy\" powershell {ps_args}"
        );
        Command::new("cmd")
            .raw_arg(&full_cmd)
            .current_dir(&work_dir)
            .spawn()
            .map_err(|e| format!("启动安装终端失败: {e}"))?;

        Ok(work_dir.to_string_lossy().to_string())
    }

    #[cfg(not(target_os = "windows"))]
    {
        let _ = (proxy, port);
        Err(format!(
            "脚本已同步至 {}，请在该目录运行 python3 -m venv .venv && pip install -r requirements.txt",
            work_dir.display()
        ))
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn start_server(
    app: &AppHandle,
    state: &LocalGpuServerState,
    token: Option<String>,
    proxy: Option<String>,
    port: u16,
    bp_path: Option<PathBuf>,
) -> Result<LocalGpuServerStatus, String> {
    use std::fs::File;
    use std::process::{Command, Stdio};

    state.last_port.store(port, Ordering::Relaxed);
    if let Ok(mut tok_guard) = state.last_token.lock() {
        *tok_guard = token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
    }
    let work_dir = resolve_work_dir(app)?;
    let bundled_dir = resolve_bundled_scripts_dir(app);
    let bundled_ver = bundled_dir
        .as_deref()
        .and_then(|d| extract_server_version(&d.join("server.py")));

    if is_managed_child_alive(state) || is_local_port_open(port) {
        let running_ver = probe_running_aerostage_version(port, token.as_deref());
        let needs_restart_upgrade =
            bundled_ver.is_some() && running_ver.is_some() && bundled_ver != running_ver;
        if needs_restart_upgrade {
            // Automatically shut down stale older-version 4060 server tree, sync upgraded scripts & restart!
            stop_server_inner(state, port, true);
        } else {
            return Ok(get_status(app, state, port));
        }
    }

    if let Some(src_dir) = bundled_dir {
        sync_scripts_to_work_dir(&src_dir, &work_dir)?;
    }

    let py = venv_python_path(&work_dir);
    if !py.is_file() {
        return Err(
            "本机 4060 CUDA 运行环境尚未部署，请先点击「一键部署 4060 环境」完成安装。".to_string(),
        );
    }

    let log_file = work_dir.join("gpu_server.log");
    let stdout_f = File::create(&log_file).map_err(|e| format!("创建日志文件失败: {e}"))?;
    let stderr_f = stdout_f
        .try_clone()
        .map_err(|e| format!("打开日志句柄失败: {e}"))?;

    let mut cmd = Command::new(&py);
    cmd.args([
        "-m",
        "uvicorn",
        "server:app",
        "--host",
        "0.0.0.0",
        "--port",
        &port.to_string(),
    ])
    .current_dir(&work_dir)
    .env(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True,max_split_size_mb:128",
    )
    .env("AEROSTAGE_FP16", "1")
    .env("PYTHONUNBUFFERED", "1")
    .stdout(Stdio::from(stdout_f))
    .stderr(Stdio::from(stderr_f));

    if let Some(bp) = bp_path {
        if bp.is_file() {
            cmd.env("AEROSTAGE_BASIC_PITCH_ONNX", bp);
        }
    }
    if let Some(ff) = crate::audio_decode::resolve_ffmpeg_binary() {
        if ff.is_file() {
            cmd.env("AEROSTAGE_FFMPEG_BIN", &ff);
            if let Some(parent) = ff.parent() {
                let cur_path = std::env::var("PATH").unwrap_or_default();
                let sep = if cfg!(target_os = "windows") { ";" } else { ":" };
                cmd.env("PATH", format!("{}{sep}{cur_path}", parent.display()));
            }
        }
    }
    if let Some(t) = token.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        cmd.env("AEROSTAGE_API_TOKEN", t);
    }
    if let Some(p) = proxy.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        cmd.env("HTTP_PROXY", p).env("HTTPS_PROXY", p);
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("启动本机 4060 GPU 服务失败: {e}"))?;

    if let Ok(mut guard) = state.child.lock() {
        *guard = Some(child);
    }

    Ok(get_status(app, state, port))
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn stop_server(
    app: &AppHandle,
    state: &LocalGpuServerState,
    port: u16,
    token: Option<String>,
) -> Result<LocalGpuServerStatus, String> {
    state.last_port.store(port, Ordering::Relaxed);
    if let Some(t) = token.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(mut tok_guard) = state.last_token.lock() {
            *tok_guard = Some(t.to_string());
        }
    }
    stop_server_inner(state, port, true);
    Ok(get_status(app, state, port))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_server_version_from_python_source() {
        let src = "# header\nSERVER_VERSION = \"2.4.4-pro\"\nSERVER_PORT = 8765\n";
        assert_eq!(
            extract_server_version_from_str(src).as_deref(),
            Some("2.4.4-pro")
        );
    }

    #[test]
    fn parses_aerostage_health_version_only() {
        let ok = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\",\"version\":\"2.4.0-pro\",\"separator_model\":\"BS-RoFormer-SW\"}";
        assert_eq!(
            parse_aerostage_health_version(ok).as_deref(),
            Some("2.4.0-pro")
        );
        let foreign = "HTTP/1.1 200 OK\r\n\r\n{\"version\":\"1.0.0\"}";
        assert!(parse_aerostage_health_version(foreign).is_none());
    }

    #[test]
    fn parses_netstat_listening_pids_for_port() {
        let sample = "\
  TCP    0.0.0.0:8765           0.0.0.0:0              LISTENING       20228\n\
  TCP    127.0.0.1:8765         127.0.0.1:51234        ESTABLISHED     20228\n\
  TCP    0.0.0.0:18765          0.0.0.0:0              LISTENING       99999\n\
  TCP    [::]:8765              [::]:0                 LISTENING       13352\n";
        let pids = parse_netstat_listening_pids(sample, 8765);
        assert_eq!(pids, vec![20228, 13352]);
    }
}
