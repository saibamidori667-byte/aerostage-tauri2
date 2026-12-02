# AeroStage 3D v2.7 — Tauri 2.0 跨端 9 乐器可视化演奏台（本地离线 + 远程/云端 GPU 双引擎）

一套代码编译 **Windows / macOS / Linux / Android / iOS**，端侧支持 **100% 离线**（Three.js 与 Tailwind CSS 全部本地打包，零外部 CDN 依赖），并可无缝切换至 **远程局域网显卡或 Modal 云端 Serverless GPU** 执行商业级音源分离与多乐器转录；集成 **3D 舞台 / 2D 多轨编曲 / RipX 88 键连续弯音丝带三视图**、**批量多文件排队解析**，以及深度适配的**手机横竖屏与多点触控交互**。

## 核心升级与特性

### 1. 9 大乐器全编解析与三视图可视化
- **钢琴 (Piano)**：中心 61 键 3D 舞台钢琴 + 渐变下落音符柱 + 键面交互弹奏（关闭同音高强制合并，完整还原《Rush E》等高速密集连击）
- **电吉他 (Guitar)**：左前 6 弦指板 + 自动把位分配 + 琴弦振动特效
- **贝斯 (Bass)**：左后 4 弦贝斯指板 + 8192 点 FFT 抛物线插值低频高精度拾音（精准覆盖 E1 41.2Hz）
- **人声 / 主唱 (Vocals)**：中心声场共振光环 + 12 柱人声频谱弧（独立映射 `vocals` 音轨，不再混入弦乐）
- **弦乐 (Strings)**：右前 8 弦竖琴/提琴光桥 + 动态演奏琴弓
- **铜管 (Brass)**：左上方 5 管金色号角阵列 + 声波脉冲环
- **木管 / 长笛 (Woodwind)**：右上方 8 管水晶排笛 + 上升气流光柱
- **合成器 (Synth)**：顶部 16 柱霓虹水晶拱门
- **架子鼓 (7 件套 Drums)**：支持 **底鼓 Kick / 军鼓 Snare / 踩镲 Hi-Hat / 高音桶鼓 High Tom / 落地桶鼓 Low Tom / 叮叮镲 Ride / 吊镲 Crash**（远程模式支持 DrumSep 物理子轨独立 M/S）
- **三视图无缝切换**：3D 舞台（`InstancedMesh` 零 GC 高帧率渲染）、2D 多轨钢琴窗、**RipX 连续弯音丝带视图**（支持单音试听、移调与静音编辑）。

### 2. 全格式音视频 & MIDI / SoundFont 支持
- **纯 Rust 跨平台原生解码（Symphonia 0.6 + `symphonia-opus`）**：Windows / macOS / Linux / Android / iOS 全端原生支持 `MP3 / WAV / FLAC / OGG / OPUS / M4A / AAC / ALAC / AIFF / CAF / MP4 / MOV / MKV / WebM / 3GP`；支持 5.1 / 7.1 环绕声自动立体声下混 + Lanczos-3 抗混叠重采样。
- **桌面端 FFmpeg 自动回退**：若本机已安装 `ffmpeg`，自动无缝解锁 `AVI / WMV / FLV / TS / M2TS / RMVB / WMA / AMR / AC3 / DTS / APE / WV` 等扩展封装与编码。
- **多轨 MIDI & SF2 SoundFont**：支持 `.mid / .midi / .kar` 导入（128 种 GM 音色精准路由到 9 乐器）、**一键导出 9 轨标准 `.mid`**，以及通过 Rust `rustysynth` 加载本地 `.sf2` 音色库离线渲染高拟真音频。

### 3. 本地离线 AI + 远程/云端 GPU 双引擎（支持批量排队与动态显卡识别）
- **端侧本地离线引擎**：
  - 硬件推理后端：Windows `DirectML`、macOS/iOS `CoreML`、Android `NNAPI` 均带安全 CPU 回退；ONNX Runtime 对齐至 **1.22.x**。
  - **两级端侧模型**：分轨默认拉取 `htdemucs_6s_fp16weights.onnx`（130 MB），未装模型自动切至纯 Rust **极速 DSP 6 轨引擎**；扒谱集成 **Basic Pitch (`basic_pitch_nmp.onnx`, 225 KB)**。
- **远程 / 云端 GPU 高精引擎（[`gpu-server/`](./gpu-server/README.md) & [`MODAL_DEPLOY.md`](./gpu-server/MODAL_DEPLOY.md)）**：
  - 支持连接 **本机/局域网 NVIDIA CUDA 显卡** 或 **Modal Serverless 云端 GPU（`L4 / A10 / A10G` 自动候补，空闲 45 秒自动缩容至 0）**。
  - 内置 **4 种转录模式**：`stems_default`（`BS-RoFormer-SW` 6 轨 + `ByteDance Piano` + `YourMT3+/BasicPitch` + `DrumSep`）、`yourmt3_mix`（`YourMT3+ YPTF.MoE+Multi` 整曲保留 GM 轨与原始时间）、`dettato_mix`（`Dettato 2.0` 整曲）、`muscriptor_mix`。
  - **动态显卡识别**：自动从 `/health`、任务进度与结果中读取真实运行显卡型号（如 `NVIDIA L4`、`NVIDIA A10`、`RTX 4060`）并实时刷新 UI 徽章。
  - **批量排队与生命周期管理**：支持文件选择器多选与多文件拖拽入队，顶部「队列」抽屉查看进度、切入后台队列、单任务取消与全部取消；原生客户端通过 Rust `rustls` Tokio 后台线程保活传输，手机锁屏切后台不中断。
- **真正 6 轨零串音播放 & 练习工具**：支持静音（Mute）、独奏（Solo）、独立推子（0%–150%）、`AI原声 / 9乐器合成 / 混合` 切换、**0.5x – 1.5x 倍速**、**A-B 区间循环**、**实时和弦识别与 BPM 显示**、**本地缓存 0 秒秒播**。

### 4. 手机横竖屏深度适配
- 四边 `env(safe-area-inset-*)` 全面适配刘海屏与挖孔屏。
- `ResizeObserver` + `orientationchange` 动态计算顶栏/底栏高度，确保 9 乐器全景不裁切。
- 手机横屏自动切换紧凑模式，支持一键折叠乐器栏与**沉浸全屏观演模式（隐藏 HUD）**。

## 快速开始

### 1. 安装依赖（国内环境可配合代理端口 7892）
```bash
npm install --proxy http://127.0.0.1:7892 --https-proxy http://127.0.0.1:7892
npm run icons
```

### 2. （可选）拉取离线 AI 模型与 Windows ONNX Runtime 1.22.1
不下载模型也可直接使用内置「Rust 极速 DSP 6 轨引擎」；如需端侧高精度 **HTDemucs 6轨 (FP16 130MB) + Spotify Basic Pitch (225KB)**：
```bash
# Node.js 跨平台一键准备（推荐，Windows 无需 Python）
npm run prepare:models -- --proxy http://127.0.0.1:7892

# 或仅下载 225KB Basic Pitch + DirectML 运行时（跳过 130MB 分轨模型）
npm run prepare:models -- --proxy http://127.0.0.1:7892 --skip-demucs
```

### 3. （可选）部署远程 GPU / Modal 云端按需服务
- 本机/局域网 CUDA 显卡部署：见 [`gpu-server/README.md`](./gpu-server/README.md)
- Modal Serverless 云端按需 GPU 部署与排障：见 [`gpu-server/MODAL_DEPLOY.md`](./gpu-server/MODAL_DEPLOY.md)

### 4. 桌面端开发与打包
```bash
npm run tauri dev
npm run tauri build
```

### 5. 手机端（Android / iOS）
```bash
# Android（需 Android Studio & NDK）
npm run tauri android init
npm run tauri android build -- --apk --target aarch64

# iOS（需 macOS + Xcode）
npm run tauri ios init
npm run tauri ios dev
```
