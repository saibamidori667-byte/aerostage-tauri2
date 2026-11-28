# AeroStage 3D — Tauri 2.0 跨端全离线多乐器可视化演奏台

一套代码编译 **Windows / macOS / Linux / Android / iOS**，零服务器、零 API，支持任意音视频（MP4/MP3/WAV/FLAC/M4A）与 MIDI 导入，采用 **中负载温控分片 AI 6 轨分离（`htdemucs_6s.onnx`）** + **3D 6 乐器舞台 & 2D 多轨高亮视图**。

## 手机端中负载控温策略（2–3 分钟内处理完一首歌）
- **硬件加速优先**：iOS/macOS 自动启用 CoreML，Android 启用 NNAPI，Windows 启用 DirectML。
- **7.8 秒分片流式推理 + Overlap-Add**：峰值内存稳定在几百 MB，不爆手机内存。
- **CPU 线程限流 + 片段间歇**：`src-tauri/src/separator.rs` 默认将 `intra_threads` 限制为核心数的一半（上限 4 核），移动端每片间歇 45ms，防止 SoC 满载撞温控墙。
- **SHA-256 本地哈希缓存**：同一首歌首次解析完即缓存在 App 缓存目录，第二次打开 0 算力秒播。

## 快速开始

### 1. 安装依赖与拉取 6 轨模型
```bash
npm install
python3 scripts/prepare_models.py
```

### 2. 桌面端开发与打包
```bash
npm run tauri dev
npm run tauri build
```

### 3. 手机端（Android / iOS）初始化与真机运行
```bash
# Android（需本机安装 Android Studio & NDK）
npm run tauri android init
npm run tauri android dev
npm run tauri android build

# iOS（需 macOS + Xcode）
npm run tauri ios init
npm run tauri ios dev
```
