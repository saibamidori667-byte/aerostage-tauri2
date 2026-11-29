# AeroStage 3D — RTX 4060 8GB 远程 GPU 高精服务端

本目录是独立部署在桌面显卡电脑（推荐 **NVIDIA RTX 4060 8GB** 及以上，或任意云端 CUDA GPU）上的 Python FastAPI 推理服务端，**不会被打包进 Android APK**。

手机端 App 在局域网内连接本服务后，约 **20–35 秒**即可完成 **BS-RoFormer-SW** 6 轨录音室级分离 + 高精多轨扒谱，并自动把 6 条 192kbps 压缩分轨（MP3/OGG）与乐谱 JSON **原子回存**至手机离线缓存；断开家里 Wi-Fi 后手机也能 **0 算力秒播** 4060 算出来的顶级版本。

---

## 核心特性（针对 8 GB 显存防 OOM 专门优化）

- **全局单任务锁（`asyncio.Lock`）**：同一时间仅允许 1 首曲目占用 GPU，多请求自动排队，杜绝并发爆显存。
- **强制 CUDA FP16 半精度**：开启 `torch.amp.autocast('cuda', dtype=torch.float16)` 与 `audio-separator` `use_autocast=True`。
- **模型串行接力 + 用完即清显存**：
  1. 先运行 6 轨 SOTA 分离 **BS-RoFormer-SW**（支持环境变量切换/回退 `htdemucs_6s`）
  2. 立刻 `del model; gc.collect(); torch.cuda.empty_cache()` 释放显存
  3. 执行 **鼓轨 → 电吉他 120–4500 Hz HPSS 谐波回流**（严格左右声道能量守恒）
  4. 再串行运行高精扒谱（Basic Pitch ONNX / 可选字节 `piano_transcription_inference`），复用全部 4 项精调规则（-26 dB / 人声 -22.5 dB 能量门、鼓点 SFM 防爆 + 52–116 动态力度、连音合并、跨轨 50ms 去重、不硬凑铜管/木管）
  5. 峰值显存稳定控制在 **5 GB 以内**。

---

## Windows RTX 4060 一键安装与启动

### 1. 安装 FFmpeg（用于全格式音视频解码与 192kbps MP3/OGG 压制）

```powershell
winget install Gyan.FFmpeg
```
安装完成后重开终端，确认 `ffmpeg -version` 正常输出。

### 2. 创建 Python 3.10 / 3.11 虚拟环境并安装依赖

> 如国内网络需要代理（例如 `http://127.0.0.1:7892`），可先执行：
> ```powershell
> $env:HTTP_PROXY="http://127.0.0.1:7892"
> $env:HTTPS_PROXY="http://127.0.0.1:7892"
> ```

```powershell
cd gpu-server
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) 优先安装 CUDA 12.4 版 PyTorch（适配 RTX 4060）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2) 安装服务端与 SOTA 分离/扒谱依赖
pip install -r requirements.txt
```

> 可选：如需启用字节跳动高精钢琴扒谱模型，额外执行：
> ```powershell
> pip install piano-transcription-inference
> ```

### 3. 启动服务端（监听 `0.0.0.0:8765`）

```powershell
# 基础启动（局域网免密直连）
python server.py

# 或使用 uvicorn 启动
uvicorn server:app --host 0.0.0.0 --port 8765
```

如需设置访问 Token 或切换分离模型，可通过环境变量配置：

```powershell
# 可选：开启访问 Token（手机端「引擎设置」填同一个 Token）
$env:AEROSTAGE_API_TOKEN="my-secret-4060"

# 可选：强制指定分离模型（auto | bs_roformer_sw | htdemucs_6s）
$env:AEROSTAGE_SEPARATOR="auto"

# 可选：压缩回传格式（mp3 | ogg，默认 mp3 192kbps）
$env:AEROSTAGE_STEM_FORMAT="mp3"

python server.py
```

### 4. 放行 Windows 防火墙端口并查看局域网 IP

```powershell
# 以管理员身份放行 TCP 8765（局域网手机连接必需）
New-NetFirewallRule -DisplayName "AeroStage GPU Server 8765" -Direction Inbound -LocalPort 8765 -Protocol TCP -Action Allow

# 查看本机局域网 IPv4 地址（例如 192.168.1.100）
ipconfig
```

### 5. 手机端连接方式

1. 确保手机与 RTX 4060 电脑连接在**同一个 Wi-Fi / 局域网**。
2. 打开手机端 AeroStage 3D → 点击顶部工具栏 **「引擎设置」**。
3. 切换为 **「远程 GPU 高精引擎（RTX 4060）」**。
4. 填写服务地址，例如：`http://192.168.1.100:8765`（如设置了 Token 一并填入）。
5. 点击 **「测试连接」**，看到显卡型号（如 `NVIDIA GeForce RTX 4060`）与 **空闲就绪** 后即可导入音视频。
6. 解析完成后会自动原子回存至手机离线缓存；此后哪怕外出断开 Wi-Fi，也可在「本地缓存曲库」0 秒秒播 4060 版本！

---

## HTTP 接口规范

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 返回显卡型号、显存（GB）、FP16 状态、当前分离/扒谱模型与队列是否忙碌 |
| `POST /api/analyze` | `multipart/form-data` 上传 `file`（及可选 `title`、`stem_format`），返回 `{ "job_id": "..." }` |
| `GET /api/jobs/{job_id}` | 返回进度（`0.0–1.0`）、状态（`queued/processing/completed/failed`）及与 App `AnalysisResult` 一致的最终 JSON |
| `GET /api/files/{job_id}/{stem_name}` | 返回 192kbps 压缩单轨音频（`drums`/`bass`/`guitar`/`piano`/`vocals`/`other`） |
