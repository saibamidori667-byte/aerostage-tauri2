# AeroStage 3D — 商业级高精度远程 GPU 服务端（本地 CUDA / Modal 云端）

本目录是独立运行在 **Windows/Linux CUDA 显卡（如 RTX 4060 8GB+）** 或 **Modal Serverless 云端 GPU（L4 / A10 / A10G 24GB）** 上的专业音频分离与扒谱服务端，**不会被打包进 Android APK**。

- 如需免本机显卡一键部署到 Modal 云端（适配 \$30/月赠金），请直接查看 **[Modal 云端部署与排障指南 (`MODAL_DEPLOY.md`)](./MODAL_DEPLOY.md)**。
- 本地版采用对标 **RipX DAW / Klangio** 的 **四阶段串行高精度流水线**，每阶段结束立刻 `del model; gc.collect(); torch.cuda.empty_cache()` 清空显存，配合 `asyncio.Lock` 单任务锁与强制 CUDA **FP16 半精度**，8GB 显存峰值稳控在 **5 GB 以内**（绝不 OOM）。

---

## 四阶段串行流水线架构

| 阶段 | 模型与算法 | 显存管理与精度亮点 |
|---|---|---|
| **阶段 1：SOTA 6 轨音源分离** | **`BS-RoFormer-SW`**（优先，CUDA FP16）<br>未装权重自动日志降级 **`htdemucs_6s`** | 8GB 显卡默认 `batch_size=1, overlap=4`（峰值 ~3.8–4.5 GB）；24GB 云端 GPU 可通过环境变量开启 `batch_size=6, overlap=4` 满精度加速；随后执行 **120–4500 Hz 鼓→电吉他 HPSS 能量守恒回流** |
| **阶段 2：专器专用高精扒谱** | **默认分轨专模（`stems_default`）**：<br>- **1 秒活跃窗口 P95 RMS 门控** + 峰值归一化 + 动态噪声门<br>- **钢琴**：字节 **`piano_transcription_inference`**（CUDA **FP32**，仅占 0.7GB 显存且杜绝 FP16 NaN）<br>- **吉他/贝斯/人声/合成器**：**`YourMT3+`**（CUDA FP16）或 **`Basic Pitch ONNX`**<br>- **鼓组**：**`DrumSep`** 拆子轨 / **SFM 频谱平坦度**多频段自适应检测<br><br>**整曲混音模式（保留原始未量化时间与 GM 音色）**：<br>- `yourmt3_mix`：**YourMT3+**（`YPTF.MoE+Multi` via `mt3-infer`）<br>- `dettato_mix`：**Dettato 2.0.1**<br>- `muscriptor_mix`：**MuScriptor medium**（需 HF 授权） | 串行接力，每跑完一个模型立刻 `del + empty_cache()`；空轨自动同步剔除 RipX 泛音细线；整曲模式保留原始起止时间、GM 乐器号与完整鼓轨 |
| **阶段 3：商业级音乐学后处理** | - **`librosa.beat.beat_track`** / **`BeatNet`** 真实 BPM + **第 1 拍相位偏移（`beat_offset`）对齐**<br>- 钢琴关闭同音高连音合并并保留 14ms 回弹间隙（适配《Rush E》高速连击）<br>- **Krumhansl-Schmuckler 调性检测** + 离调短弱毛刺清洗 | 纯 CPU 毫秒级完成，导出 MIDI 自动对齐第 1 拍并写入真实 `Set Tempo` |
| **阶段 4：并行压缩分轨回传** | `ThreadPoolExecutor` 多线程调用 FFmpeg 并行压制 6 条 **192kbps MP3/OGG**（及可选 4 条 128kbps DrumSep 子轨） | 输出阶段分段耗时 `stage_timings`；客户端自动原子回存至离线缓存（`.tmp → rename`），断网也可秒播 |

---

## Windows 本机 CUDA 一键安装与启动指南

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

# 1) 安装适配 CUDA 12.4 的 PyTorch
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# 2) 安装商业级四阶段流水线核心依赖（BS-RoFormer-SW + ByteDance Piano + librosa + Basic Pitch）
pip install -r requirements.txt
```

### 3. 可选 SOTA 进阶增强（按需选装）

- **启用整曲 `YourMT3+` 与 `Dettato 2.0`**：
  ```powershell
  pip install "mt3-infer>=0.2.0" "dettato>=2.0.0" "transformers>=4.46.0,<4.58.0"
  ```
- **启用 DrumSep（单独把鼓轨拆成底鼓/军鼓/踩镲/其他 4 子轨）**：
  ```powershell
  $env:AEROSTAGE_ENABLE_DRUMSEP="1"
  ```
- **启用 BeatNet 深度学习节拍跟踪**：
  ```powershell
  pip install BeatNet
  ```

### 4. 一键启动服务端（监听 `0.0.0.0:8765`）

- **方式 A（推荐，双击或命令行一键启动，自动打印局域网 IP + 8GB 显存防碎片参数）**：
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
$env:AEROSTAGE_API_TOKEN="my-gpu-token"         # 可选：访问令牌（App 填同一个即可）
$env:AEROSTAGE_SEPARATOR="auto"                 # auto | bs_roformer_sw | htdemucs_6s
$env:AEROSTAGE_BS_ROFORMER_MODEL="BS-Roformer-SW.ckpt"
$env:AEROSTAGE_MODEL_DIR="/path/to/models"      # 统一权重缓存目录（兼容 AUDIO_SEPARATOR_MODEL_DIR）
$env:AEROSTAGE_PIANO_CKPT="/path/to/piano.pth"  # ByteDance 钢琴权重路径
$env:MT3_CHECKPOINT_DIR="/path/to/mt3_ckpts"    # YourMT3+ 权重缓存目录
$env:AEROSTAGE_ROFORMER_BATCH="1"               # 8GB 显卡建议 1；24GB 云端可设 6
$env:AEROSTAGE_ROFORMER_OVERLAP="4"             # 分块重叠次数（默认 4 保证满精度）
$env:AEROSTAGE_DRUMSEP_BATCH="1"                # 8GB 显卡建议 1；24GB 云端可设 6
$env:AEROSTAGE_DRUMSEP_OVERLAP="4"              # 分块重叠次数（默认 4）
$env:AEROSTAGE_STEM_FORMAT="mp3"                # mp3 | ogg（均 192kbps）
```

### 5. 放行 Windows 防火墙并连接 App（手机 & PC 均可直连）

```powershell
# 管理员 PowerShell 放行 TCP 8765（手机局域网连接必需）
New-NetFirewallRule -DisplayName "AeroStage GPU Server 8765" -Direction Inbound -LocalPort 8765 -Protocol TCP -Action Allow
```

- **PC 本机直连**：在桌面端 AeroStage 3D 点击顶部 **「引擎设置」→「远程 GPU 高精引擎」**，地址填 **`http://127.0.0.1:8765`**。
- **手机局域网直连**：手机与电脑连同一 Wi-Fi，地址填启动脚本打印的局域网 IP（例如 **`http://192.168.1.100:8765`**），点击 **「测试连接」** 即可直观查看当前实际显卡型号、模型就绪状态与档位。

---

## HTTP 接口规范（本地服务端与 Modal 云端网关完全一致）

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 返回实际 `gpu_name`、显存、FP16 状态、`pipeline_tier`（`SOTA`/`hybrid`/`fallback`）、`has_yourmt3`、`has_dettato`、`available_wholemix_modes`、`active_models_badge` 与队列忙碌状态 |
| `POST /api/analyze` | `multipart/form-data` 上传 `file`（+ 可选 `title`、`stem_format`、`transcription_mode`），返回 `{ "job_id", "status", "stem_format", "transcription_mode", "gpu_name" }` |
| `GET /api/jobs` | 返回最近 50 条任务列表及状态摘要 |
| `GET /api/jobs/{job_id}` | 返回细分阶段 `stage`、`progress`、`message`、`gpu_name`、`queue_position` 及最终 JSON（含 `bpm`、`key`、`beat_tracker`、`stage_timings`） |
| `POST /api/jobs/{job_id}/cancel` | 协同取消排队中或运行中的任务并释放资源 |
| `DELETE /api/jobs/{job_id}` | 取消任务并清理临时工作目录 |
| `GET /api/files/{job_id}/{stem_name}` | 返回 192kbps 压缩单轨（`drums`/`bass`/`guitar`/`piano`/`vocals`/`other`）或 128kbps DrumSep 子轨（`kick`/`snare`/`hihat`/`drums_other`） |
