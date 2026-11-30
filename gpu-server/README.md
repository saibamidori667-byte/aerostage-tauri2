# AeroStage 3D — 商业级高精度 RTX 4060 8GB 远程 GPU 服务端

本目录是独立运行在 **Windows + NVIDIA RTX 4060 8GB**（或任意 CUDA GPU / 云端显卡）上的专业音频分离与扒谱服务端，**不会被打包进 Android APK**。

采用对标 **RipX DAW / Klangio** 的 **四阶段串行高精度流水线**，每阶段结束立刻 `del model; gc.collect(); torch.cuda.empty_cache()` 清空显存，配合全局 `asyncio.Lock` 单任务锁与强制 CUDA **FP16 半精度**，峰值显存稳控在 **5 GB 以内**（8 GB 显存绝不 OOM）。

---

## 四阶段串行流水线架构（RTX 4060 8GB 显存预算）

| 阶段 | 模型与算法 | 显存管理与精度亮点 |
|---|---|---|
| **阶段 1：SOTA 6 轨音源分离** | **`BS-RoFormer-SW`**（优先，CUDA FP16）<br>未装权重自动日志降级 **`htdemucs_6s`** | 峰值 ~3.8–4.5 GB；大幅提升重失真电吉他与鼓点剥离度；随后执行 **120–4500 Hz 鼓→电吉他 HPSS 能量守恒回流**，结束立刻清空显存 |
| **阶段 2：专器专用高精扒谱** | - **1 秒活跃窗口 P95 RMS 门控**（`-26 dB` / 人声 `-22.5 dB`，避免间奏短钢琴被误判为空轨）+ 峰值归一化 + `-35 dB`（钢琴 `-42 dB`）动态噪声门<br>- **钢琴**：字节 **`piano_transcription_inference`**（CUDA **FP32**，仅占 0.7GB 显存且杜绝 FP16 NaN；首次运行自动经 Python `urllib` 下载 165MB Zenodo 权重，支持代理）<br>- **吉他/贝斯/人声/合成器**：**`YourMT3+`**（可选 CUDA FP16，未配权重优雅回退 **`Basic Pitch ONNX`**）；`other` 持续滑音/警报扫频自动归入 `synth`，≥450ms 稳态长音归 `strings`<br>- **鼓组**：可选 **`DrumSep`** 拆子轨 / **SFM 频谱平坦度**多频段自适应检测（底鼓 `36`/军鼓 `38` 重拍力度动态 **`75–115`**，镲片适度控频防过密） | 串行接力，每跑完一个模型立刻 `del + empty_cache()`，峰值稳控 < 3.5 GB；空轨自动同步剔除 RipX 泛音细线 |
| **阶段 3：商业级音乐学后处理** | - **`librosa.beat.beat_track`** / **`BeatNet`** 真实 BPM + **第 1 拍相位偏移（`beat_offset`）对齐**<br>- **1/16 音符网格 75% 柔性量化**（对齐小节线且保留 25% 真人律动）<br>- **钢琴彻底关闭同音高连音合并**并保留 **14ms 回弹间隙**（完美还原《Rush E》高速连击）；吉他收紧至 `<=30ms`；弦乐/人声/贝斯/合成器保留连音合并 + 50ms 跨轨同音去重<br>- **Krumhansl-Schmuckler 调性检测** + 离调短弱毛刺清洗（自动豁免连续滑音/警报扫频） | 纯 CPU 毫秒级完成，导出 MIDI 自动对齐第 1 拍并写入真实 `Set Tempo`，直接拖入 FL Studio / Ableton 严丝合缝 |
| **阶段 4：压缩分轨回传** | FFmpeg 压制 6 条 **192kbps MP3 / OGG** | 手机端自动原子回存至离线缓存（`.tmp → rename`），断开 Wi-Fi 也能 0 秒秒播 |

---

## Windows + RTX 4060 8GB 一键安装指南

### 1. 安装 FFmpeg（解码全格式音视频 + 压制 192kbps MP3/OGG）
```powershell
winget install Gyan.FFmpeg
```
安装完成后重开 PowerShell，确认 `ffmpeg -version` 正常输出。

### 2. 创建 Python 3.10 / 3.11 虚拟环境并安装 PyTorch CUDA 12.4 + 服务端依赖

> 如国内网络需要代理（例如 `7892`），安装前先设置：
> ```powershell
> $env:HTTP_PROXY="http://127.0.0.1:7892"
> $env:HTTPS_PROXY="http://127.0.0.1:7892"
> ```

```powershell
cd d:\aerostage-tauri2-main\gpu-server
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) 安装适配 RTX 4060 的 PyTorch CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2) 安装商业级四阶段流水线核心依赖（BS-RoFormer-SW + ByteDance Piano + librosa + Basic Pitch）
pip install -r requirements.txt
```

### 3. 可选 SOTA 进阶增强（按需选装，不装也能自动优雅回退）

- **启用 YourMT3+（抗重失真电吉他/多乐器 SOTA 转录）**：
  ```powershell
  git clone https://github.com/mimbres/YourMT3.git C:\AI\YourMT3
  # 按 YourMT3 官方文档下载权重后设置环境变量：
  $env:AEROSTAGE_YOURMT3_DIR="C:\AI\YourMT3"
  ```
- **启用 DrumSep（单独把鼓轨拆成底鼓/军鼓/嗵鼓/踩镲/吊镲 6 子轨）**：
  ```powershell
  $env:AEROSTAGE_ENABLE_DRUMSEP="1"
  ```
- **启用 BeatNet 深度学习节拍跟踪**：
  ```powershell
  pip install BeatNet
  ```

### 4. 一键启动服务端（监听 `0.0.0.0:8765`）

- **方式 A（推荐，双击或命令行一键启动，自动打印手机局域网 IP + 8GB 显存防碎片参数）**：
  - 直接双击 **`start_4060.bat`**
  - 或 PowerShell 运行：`.\start_4060.ps1`
- **方式 B（手动 uvicorn 启动）**：
  ```powershell
  $env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
  $env:AEROSTAGE_FP16="1"
  uvicorn server:app --host 0.0.0.0 --port 8765
  ```

常用可选环境变量：
```powershell
$env:AEROSTAGE_API_TOKEN="my-4060-token"       # 可选：访问令牌（App 填同一个即可）
$env:AEROSTAGE_SEPARATOR="auto"                # auto | bs_roformer_sw | htdemucs_6s
$env:AEROSTAGE_BS_ROFORMER_MODEL="BS-Roformer-SW.ckpt"
$env:AEROSTAGE_STEM_FORMAT="mp3"               # mp3 | ogg（均 192kbps）
```

### 5. 放行 Windows 防火墙并连接 App（手机 & PC 均可直连）

```powershell
# 管理员 PowerShell 放行 TCP 8765（手机局域网连接必需）
New-NetFirewallRule -DisplayName "AeroStage GPU Server 8765" -Direction Inbound -LocalPort 8765 -Protocol TCP -Action Allow
```

- **PC 本机直连**：在桌面端 AeroStage 3D 点击顶部 **「引擎设置」→「远程 GPU 高精引擎」**，地址填 **`http://127.0.0.1:8765`**。
- **手机局域网直连**：手机与电脑连同一 Wi-Fi，地址填启动脚本打印的局域网 IP（例如 **`http://192.168.1.100:8765`**），点击 **「测试连接」** 即可直观看到当前是 **SOTA 档**还是 **降级档**，以及各模型就绪状态！

---

## HTTP 接口规范（完全向后兼容 `aerostage-tauri2`）

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 返回显卡型号、显存、FP16 状态、`pipeline_tier`（`SOTA`/`hybrid`/`fallback`）、当前实际启用的分离模型与各乐器转录模型明细、队列忙碌状态 |
| `POST /api/analyze` | `multipart/form-data` 上传音视频 `file`（+ 可选 `title`、`stem_format`），返回 `{ "job_id": "..." }` |
| `GET /api/jobs/{job_id}` | 返回细分阶段 `stage`、`progress`、`message` 及最终 JSON（兼容 `AnalysisResult`，新增真实 `bpm`、`key`、`beat_tracker` 字段） |
| `GET /api/files/{job_id}/{stem_name}` | 返回 192kbps 压缩单轨音频（`drums`/`bass`/`guitar`/`piano`/`vocals`/`other`） |
