use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Child;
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

#[derive(Default)]
pub struct LocalGpuServerState {
    pub child: Mutex<Option<Child>>,
}

impl Drop for LocalGpuServerState {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut c) = guard.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalGpuServerStatus {
    pub supported: bool,
    pub scripts_bundled: bool,
    pub installed: bool,
    pub running: bool,
    pub managed_by_app: bool,
    pub work_dir: String,
    pub log_path: String,
    pub local_url: String,
    pub lan_urls: Vec<String>,
}

#[cfg(any(target_os = "android", target_os = "ios"))]
pub fn get_status(_app: &AppHandle, _state: &LocalGpuServerState, port: u16) -> LocalGpuServerStatus {
    LocalGpuServerStatus {
        supported: false,
        scripts_bundled: false,
        installed: false,
        running: false,
        managed_by_app: false,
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
pub fn stop_server(_app: &AppHandle, _state: &LocalGpuServerState, port: u16) -> Result<LocalGpuServerStatus, String> {
    Ok(get_status(_app, _state, port))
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

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn sync_scripts_to_work_dir(src_dir: &Path, work_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(work_dir).map_err(|e| format!("创建目录失败: {e}"))?;
    let src_canon = src_dir.canonicalize().ok();
    let dst_canon = work_dir.canonicalize().ok();
    if src_canon.is_some() && src_canon == dst_canon {
        return Ok(());
    }
    for &fname in SERVER_SCRIPT_FILES {
        let src = src_dir.join(fname);
        if src.is_file() {
            let dst = work_dir.join(fname);
            // Skip overwriting if user hot-patched a newer script in work_dir than the bundled copy
            let should_copy = match (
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
                Ok(Some(_)) | Err(_) => {
                    *guard = None;
                }
            }
        }
    }
    false
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
pub fn get_status(app: &AppHandle, state: &LocalGpuServerState, port: u16) -> LocalGpuServerStatus {
    let bundled = resolve_bundled_scripts_dir(app);
    let work_dir = resolve_work_dir(app).unwrap_or_default();
    let installed = venv_python_path(&work_dir).is_file() && work_dir.join("server.py").is_file();
    let managed = is_managed_child_alive(state);
    let running = managed || is_local_port_open(port);

    LocalGpuServerStatus {
        supported: true,
        scripts_bundled: bundled.is_some() || work_dir.join("server.py").is_file(),
        installed,
        running,
        managed_by_app: managed,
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

    if is_managed_child_alive(state) || is_local_port_open(port) {
        return Ok(get_status(app, state, port));
    }

    let work_dir = resolve_work_dir(app)?;
    if let Some(src_dir) = resolve_bundled_scripts_dir(app) {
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
) -> Result<LocalGpuServerStatus, String> {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    Ok(get_status(app, state, port))
}
