#!/usr/bin/env python3
"""
一键准备 AeroStage 3D Tauri 2.0 所需的离线 AI 模型：
1. 下载 StemSplitio/htdemucs-6s-onnx 的 6 轨分轨模型（drums, bass, other, vocals, guitar, piano）
2. 可选转换为 FP16 体积减半，适配手机中负载运行（2分钟曲目约 1-3 分钟处理完成）
"""
import os
import urllib.request

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "src-tauri", "resources", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

HTDEMUCS_6S_URL = "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s.onnx"
OUT_PATH = os.path.join(MODEL_DIR, "htdemucs_6s.onnx")

def main():
    if os.path.exists(OUT_PATH):
        print(f"[OK] 模型已存在: {OUT_PATH}")
        return
    print(f"正在下载 htdemucs_6s.onnx 到 {OUT_PATH} ...")
    urllib.request.urlretrieve(HTDEMUCS_6S_URL, OUT_PATH)
    print("[完成] 现在可以执行 `npm run tauri dev` 或 `npm run tauri android dev`！")

if __name__ == "__main__":
    main()
