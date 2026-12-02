# AeroStage 3D — Modal 云端 Serverless GPU 部署与排障指南（\$30/月赠金版）

本目录的 [`modal_app.py`](./modal_app.py) 采用 **纯异步 CPU 网关 + 按需 24GB GPU 自动候补分离架构**：
- **CPU 网关（`$0` GPU）**：通过 `@modal.asgi_app()` 处理 `/health`、音频上传 `/api/analyze`、任务列表/轮询 `/api/jobs`、任务取消 `/api/jobs/{id}/cancel` 与分轨下载 `/api/files/{id}/{stem}`，全部使用 Modal `.aio()` 异步接口，绝不阻塞事件循环。
- **按需 GPU Worker（`gpu=["L4", "A10", "A10G"]`，`max_containers=2`，`scaledown_window=45`）**：仅在有解析任务时拉起 24GB CUDA 显卡，支持 L4 缺货时自动无缝候补至 A10 / A10G，空闲 **45 秒后自动缩容为 0**；支持批量并发与协同取消。
- **持久化 `modal.Volume`**：
  - `aerostage-models`（挂载 `/models`）：缓存 `BS-RoFormer-SW.ckpt`、`htdemucs_6s`、ByteDance Piano（`note_F1=0.9677_pedal_F1=0.9186.pth`）、`YourMT3+`（`/models/mt3_checkpoints`）与 `Dettato 2.0`（`/models/hf`），冷启动免重复下载。
  - `aerostage-jobs`（挂载 `/jobs`）：在 CPU 网关与 GPU Worker 之间交换上传音频、压缩分轨与大型 `result.json`（卸载出 `modal.Dict`，避免密集曲目触发 Dict 体积限制）。
- **实测表现**（2 分钟 MP3，NVIDIA A10）：`stems_default` 默认四阶段高精模式约 **93 秒**（`overlap=4, batch_size=6` 满精度 + Stage 4 并行 MP3 压制）；`yourmt3_mix` 整曲模式约 **62 秒**；单曲成本约 **\$0.01–\$0.02**。

---

## 镜像依赖与精度/速度关键配置

- **基础环境**：Debian Slim (Python 3.11) + `ffmpeg` + `git` + `git-lfs`（`mt3_infer` 拉取 HuggingFace LFS 权重必需）+ `libsndfile1`。
- **CUDA 12.4 版本锁定**：`torch==2.5.1+cu124`、`torchaudio==2.5.1+cu124`、`torchvision==0.20.1+cu124`、`onnxruntime-gpu>=1.20.0,<1.22.0`（CUDA 12 轮子，确保 BasicPitch ONNX 启用 `CUDAExecutionProvider`）、`transformers>=4.46.0,<4.58.0`（兼容 `mt3_infer` T5Attention shim）、`mt3-infer>=0.2.0`、`dettato>=2.0.0`。
- **构建期预检**：镜像构建末尾自动执行全模块 CPU 导入预检（`torch`、`torchaudio`、`onnxruntime`、`audio_separator`、`demucs`、`piano_transcription_inference`、`mt3_infer`、`dettato`、`dsp_utils`、`musicology`、`separators`、`transcribers`、`server`），任何依赖或符号不匹配会在部署阶段直接拦截。
- **不降精度提速参数**（仅云端 24GB GPU 环境变量覆盖，本地 8GB 显卡仍保持 `batch_size=1`）：
  - `AEROSTAGE_ROFORMER_OVERLAP=4`、`AEROSTAGE_ROFORMER_BATCH=6`
  - `AEROSTAGE_DRUMSEP_OVERLAP=4`、`AEROSTAGE_DRUMSEP_BATCH=6`
  - 推理启用 `torch.backends.cudnn.benchmark = True` 与 `torch.set_float32_matmul_precision("high")`（TF32），Stage 4 使用 `ThreadPoolExecutor` 并行压制 MP3/OGG。

---

## 3 步上线部署

### 1. 安装并登录 Modal
```bash
pip install modal
modal setup
```
按提示在浏览器完成账号授权登录（本机生成 `~/.modal.toml`）。

### 2. 创建公网鉴权 Secret（防赠金被盗刷）
```bash
modal secret create aerostage-secret AEROSTAGE_API_TOKEN=把这里换成你的强随机Token
```
> 网关默认**强鉴权**（未配置 Secret 时返回 HTTP 503，防止公网裸奔消耗赠金）。

### 3. 预热模型缓存 & 部署上线
```bash
# 推荐：首次提前将 BS-RoFormer-SW / HTDemucs / ByteDance Piano / YourMT3+ / Dettato 写入云端 Volume
modal run gpu-server/modal_app.py

# 若暂时不需要预热 YourMT3+ 与 Dettato，可加参数跳过：
# modal run gpu-server/modal_app.py --no-include-yourmt3

# 正式部署并获取公网 HTTPS 入口地址
modal deploy gpu-server/modal_app.py
```
部署成功后终端会输出公网地址：
```text
https://<你的workspace>--aerostage-gpu-cloud-web-app.modal.run
```

---

## 支持的转录模式与 HTTP 接口

- **`transcription_mode`**：
  - `stems_default`：BS-RoFormer-SW 6 轨分离 + ByteDance 钢琴 + YourMT3+/BasicPitch 旋律 + DrumSep 鼓件细分 + 音乐学精修。
  - `yourmt3_mix`：BS-RoFormer-SW 分轨 + YourMT3+（`YPTF.MoE+Multi`）整曲多乐器原始未量化转录（保留 GM 乐器号与鼓轨）。
  - `dettato_mix`：BS-RoFormer-SW 分轨 + Dettato 2.0 整曲转录（轻量高精、保留同音高双声部）。

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 返回当前最近一次实际运行的 `gpu_name`（如 `NVIDIA L4` / `NVIDIA A10`）、`has_yourmt3`、`has_dettato`、`max_concurrency`、`active_models_badge` |
| `POST /api/analyze` | `multipart/form-data` 上传 `file`、`title`、`stem_format`（`mp3`/`ogg`）、`transcription_mode`，返回 `job_id` |
| `GET /api/jobs` | 返回最近 50 条任务状态列表（用于队列监控与生命周期管理） |
| `GET /api/jobs/{job_id}` | 轮询任务阶段、进度与 `gpu_name`；完成后自动从 `/jobs/{job_id}/result.json` 加载完整 `result`（含 `stage_timings`） |
| `POST /api/jobs/{job_id}/cancel` | 协同取消任务并调用 `FunctionCall.cancel.aio()` 终止云端容器执行 |
| `DELETE /api/jobs/{job_id}` | 取消任务、清理 `/jobs/{job_id}` 目录并从索引移除 |
| `GET /api/files/{job_id}/{stem_name}` | 下载 192kbps 压缩分轨或 DrumSep 子轨 |

---

## 在 AeroStage 客户端（手机 / 电脑）连接

1. 打开 AeroStage 3D → 顶部「引擎设置」→ 算力模式选 **「远程 GPU 高精引擎」**。
2. 填入 `https://...modal.run` 地址与你设置的 `AEROSTAGE_API_TOKEN`（如为本地局域网，填 `http://<电脑IP>:8765`）。
3. 点击 **「测试连接」** 即可自动识别并展示云端实际分配到的显卡型号；支持**多选文件/批量拖拽排队**、**转入后台队列**以及**单任务取消**。客户端内置纯 Rust `rustls` HTTPS 原生后台传输，手机息屏锁屏也不会中断上传或下载。

---

## 运维监控与故障排查（Troubleshooting）

### 1. Windows 代理导致 `modal` CLI 报 `Could not connect to the Modal server`
Modal CLI 使用 `grpclib` 直连 `api.modal.com:443`。如果终端环境变量里设置了本地 HTTP 代理（如 `HTTP_PROXY=http://127.0.0.1:7892`），`grpclib` 会握手超时；而开启 TUN 模式时可直接清空代理变量：
```powershell
Remove-Item Env:HTTP_PROXY,Env:HTTPS_PROXY,Env:ALL_PROXY,Env:http_proxy,Env:https_proxy,Env:all_proxy -ErrorAction SilentlyContinue
$env:NO_PROXY = "*"
modal app list
```
而使用 `curl.exe` 访问公网 `https://...modal.run` 接口时，若未开 TUN 仅用本地代理端口，可加 `-x http://127.0.0.1:7892`。

### 2. 常用日志与状态排查命令
```powershell
# 查看应用状态
modal app list

# 实时查看网关与 GPU Worker 日志（带时间戳）
modal app logs aerostage-gpu-cloud --timestamps

# 查看当前活跃容器与模型/任务 Volume 内容
modal container list
modal volume ls aerostage-models
modal volume ls aerostage-jobs
```

### 3. 历史典型故障定位记录（已在当前版本修复）
- **`POST /api/analyze` 返回 HTTP 500（纯文本 `Internal Server Error`）**：原因为 `modal_app.py` 使用 `from __future__ import annotations` 配合函数内局部导入 `UploadFile`，导致 FastAPI/Pydantic v2 解析 `ForwardRef('UploadFile')` 失败。已移除延迟注解并在网关中直接通过 `await request.form()` 解析上传表单。
- **GPU 容器启动即退出（`ImportError` / 函数签名不匹配）**：曾因 `server.py` 与 `musicology.py` 之间 `track_beats_and_bpm` / `detect_key_krumhansl_schmuckler` 签名不一致导致运行期崩溃。现已在镜像构建期加入全模块导入预检，并将 Worker 全部初始化逻辑纳入 `try/except`，任何异常均会写回 `job_store` 而不会让客户端永久卡在 `queued`。
- **`YourMT3+` 下载失败**：`mt3_infer` 内部通过 `git lfs` 克隆权重，镜像已补装 `git-lfs` 并执行 `git lfs install`。
- **`onnxruntime-gpu` 找不到 `libcublasLt.so.13`**：`onnxruntime-gpu>=1.22` 默认要求 CUDA 13，已锁定 `onnxruntime-gpu>=1.20.0,<1.22.0` 匹配 `torch 2.5.1+cu124`。
