# AeroStage 3D v2.0 — Tauri 2.0 跨端全离线 9 乐器可视化演奏台

一套代码编译 **Windows / macOS / Linux / Android / iOS**，真正 **100% 离线**（Three.js 与 Tailwind CSS 全部本地打包，零外部 CDN 依赖），支持多格式音视频与 MIDI 导入、**AI 6 轨分轨 + 本地极速 DSP 双引擎**、**9 大乐器 3D 舞台 & 2D 多轨编曲视图**，以及深度适配的**手机横竖屏与多点触控交互**。

## 核心升级与特性

### 1. 9 大乐器全编解析与可视化
- **钢琴 (Piano)**：中心 61 键 3D 舞台钢琴 + 渐变下落音符柱 + 键面交互弹奏
- **电吉他 (Guitar)**：左前 6 弦指板 + 自动把位分配 + 琴弦振动特效
- **贝斯 (Bass)**：左后 4 弦贝斯指板 + 8192 点 FFT 抛物线插值低频高精度拾音（精准覆盖 E1 41.2Hz）
- **人声 / 主唱 (Vocals)**：中心声场共振光环 + 12 柱人声频谱弧（独立映射 `vocals` 音轨，不再混入弦乐）
- **弦乐 (Strings)**：右前 8 弦竖琴/提琴光桥 + 动态演奏琴弓
- **铜管 (Brass)**：左上方 5 管金色号角阵列 + 声波脉冲环（基于 `other` 音轨泛音丰富度与起音特征分离）
- **木管 / 长笛 (Woodwind)**：右上方 8 管水晶排笛 + 上升气流光柱（基于纯基频高音区特征分离）
- **合成器 (Synth)**：顶部 16 柱霓虹水晶拱门
- **架子鼓 (7 件套 Drums)**：升级支持 **底鼓 Kick / 军鼓 Snare / 踩镲 Hi-Hat / 高音桶鼓 High Tom / 落地桶鼓 Low Tom / 叮叮镲 Ride / 吊镲 Crash**

### 2. 全格式音视频 & MIDI / SoundFont 支持
- **纯 Rust 跨平台原生解码（Symphonia 0.6 + `symphonia-opus`）**：Windows / macOS / Linux / Android / iOS 全端原生支持 `MP3 / WAV / FLAC / OGG / OPUS / M4A / AAC / ALAC / AIFF / CAF / MP4 / MOV / MKV / WebM / 3GP`；支持 5.1 / 7.1 环绕声自动立体声下混 + Lanczos-3 抗混叠重采样。
- **桌面端 FFmpeg 自动回退**：若本机已安装 `ffmpeg`，自动无缝解锁 `AVI / WMV / FLV / TS / M2TS / RMVB / WMA / AMR / AC3 / DTS / APE / WV` 等扩展封装与编码。
- **多轨 MIDI & SF2 SoundFont**：支持 `.mid / .midi / .kar` 导入（128 种 GM 音色精准路由到 9 乐器）、**一键导出 9 轨标准 `.mid`**，以及通过 Rust `rustysynth` 加载本地 `.sf2` 音色库离线渲染高拟真音频。

### 3. 硬件加速 + 神经扒谱（Basic Pitch）+ 极速免模型双引擎
- **真实注册硬件推理后端**：Windows 自动注册 `DirectML`，macOS/iOS 注册 `CoreML (subgraphs)`，Android 注册 `NNAPI (FP16)`，均带安全 CPU 回退；ONNX Runtime 依赖与 `ort = "=2.0.0-rc.10"` 全面对齐至 **1.22.x**（Android `onnxruntime-android-1.22.0.aar` / Windows DirectML `1.22.1`）。
- **两级端侧 AI 模型（专为手机减负提质）**：
  - **分轨层**：默认拉取 `htdemucs_6s_fp16weights.onnx`（**130 MB**，比原 FP32 246 MB 体积直接减半，精度等价）；未装模型时自动切换纯 Rust **极速 DSP 6 轨引擎**（2 分钟歌曲 2 秒内完成）。
  - **扒谱层**：集成 Spotify ICASSP 2022 **Basic Pitch 神经多音轨转录模型**（`basic_pitch_nmp.onnx`，仅 **225 KB**！），用深度学习 CNN 替代传统 FFT 峰值拾音，大幅消除泛音误判与碎音符，手机端秒级运行。
- **真正 6 轨零串音播放**：支持实时静音（Mute）、独奏（Solo）、独立音量推子（0%–150%）以及 `AI原声分轨 / 9乐器合成 / 原声+合成` 三种混音模式切换。
- **练习工具**：支持 **0.5x – 1.5x 倍速播放**、**A-B 区间循环**、**实时和弦识别与 BPM 显示**、**本地缓存曲库 0 秒秒播**。

### 4. 手机横竖屏深度适配
- 四边 `env(safe-area-inset-*)` 全面适配刘海屏与挖孔屏。
- `ResizeObserver` + `orientationchange` 动态计算顶栏/底栏高度，2D 视图与 3D 视锥体距离自动适配竖屏（如 9:19.5）与超窄高度横屏，确保 9 乐器全景不裁切。
- 手机横屏自动切换紧凑模式，支持一键折叠乐器栏与**沉浸全屏观演模式（隐藏 HUD）**。
- 完整多点触控：3D 舞台单指旋转 + 双指捏合缩放 + 点击琴键弹奏；2D 多轨视图支持标尺拖动跳转 + 轨道平移 + 双指捏合缩放时间刻度。

## 快速开始

### 1. 安装依赖（国内环境可配合代理端口 7892）
```bash
npm install --proxy http://127.0.0.1:7892 --https-proxy http://127.0.0.1:7892
npm run icons
```

### 2. （可选）拉取离线 AI 模型与 Windows ONNX Runtime 1.22.1
不下载模型也可直接使用内置「Rust 极速 DSP 6 轨引擎」；如需最高精度 **HTDemucs 6轨 (FP16 130MB) + Spotify Basic Pitch 神经扒谱 (225KB)**（Windows 无需 Python，直接用 Node 脚本一键拉取模型 + DirectML 1.22.1 DLL）：
```bash
# Node.js 跨平台一键准备（推荐，Windows 无需 Python）
npm run prepare:models -- --proxy http://127.0.0.1:7892

# 或仅下载 225KB Basic Pitch + DirectML 运行时（跳过 130MB 分轨模型）
npm run prepare:models -- --proxy http://127.0.0.1:7892 --skip-demucs

# Python 版（Linux/macOS/CI）
python3 scripts/prepare_models.py --proxy http://127.0.0.1:7892
```

### 3. 桌面端开发与打包
```bash
npm run tauri dev
npm run tauri build
```

### 4. 手机端（Android / iOS）
```bash
# Android（需 Android Studio & NDK）
npm run tauri android init
npm run tauri android build -- --apk --target aarch64

# iOS（需 macOS + Xcode）
npm run tauri ios init
npm run tauri ios dev
```
