#!/usr/bin/env python3
"""
一键准备 AeroStage 3D Tauri 2.0 所需的离线 AI 模型：
1. 下载 StemSplitio/htdemucs-6s-onnx 的 6 轨分轨模型（默认 FP16 权重 130MB，适配手机体积；--fp32 可切 246MB 全精度）
2. 下载 Spotify Basic Pitch 神经多音轨扒谱模型（basic_pitch_nmp.onnx，仅 225 KB，手机秒跑）
3. 支持代理配置（自动读取 HTTP_PROXY/HTTPS_PROXY，或通过 --proxy http://127.0.0.1:7892 指定）
"""
import argparse
import os
import sys
import urllib.request

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(ROOT_DIR, "src-tauri", "resources", "models")

HTDEMUCS_FP16_URL = "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx"
HTDEMUCS_FP32_URL = "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s.onnx"
BASIC_PITCH_URL = "https://raw.githubusercontent.com/spotify/basic-pitch/main/basic_pitch/saved_models/icassp_2022/nmp.onnx"

DEMUCS_OUT = os.path.join(MODEL_DIR, "htdemucs_6s.onnx")
BP_OUT = os.path.join(MODEL_DIR, "basic_pitch_nmp.onnx")


def build_opener(proxy: str | None):
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        return urllib.request.build_opener(handler)
    return urllib.request.build_opener()


def download_with_progress(url: str, dest: str, proxy: str | None = None):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp_path = dest + ".part"
    opener = build_opener(proxy)
    req = urllib.request.Request(url, headers={"User-Agent": "AeroStage3D-ModelFetcher/2.0"})

    with opener.open(req, timeout=60) as resp, open(tmp_path, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        chunk_size = 512 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                sys.stdout.write(f"\r下载进度: {pct:5.1f}% ({done/1048576:.2f} / {total/1048576:.2f} MB)")
            else:
                sys.stdout.write(f"\r已下载: {done/1048576:.2f} MB")
            sys.stdout.flush()
    print()
    os.replace(tmp_path, dest)


def main():
    parser = argparse.ArgumentParser(description="准备 AeroStage 3D 离线 AI 模型")
    parser.add_argument(
        "--proxy",
        default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY"),
        help="HTTP/HTTPS 代理地址，例如 http://127.0.0.1:7892",
    )
    parser.add_argument("--fp32", action="store_true", help="下载 FP32 全精度 htdemucs_6s.onnx (246MB) 而非 FP16 (130MB)")
    parser.add_argument("--skip-demucs", action="store_true", help="跳过 htdemucs_6s，仅下载 225KB Basic Pitch 神经扒谱模型")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    args = parser.parse_args()

    if args.proxy:
        print(f"使用代理: {args.proxy}")

    if not os.path.exists(BP_OUT) or args.force:
        print(f"正在下载 Spotify Basic Pitch 神经扒谱模型 (225 KB) -> {BP_OUT} ...")
        download_with_progress(BASIC_PITCH_URL, BP_OUT, args.proxy)
    else:
        print(f"[OK] Basic Pitch 模型已存在: {BP_OUT}")

    if not args.skip_demucs:
        if not os.path.exists(DEMUCS_OUT) or args.force:
            url = HTDEMUCS_FP32_URL if args.fp32 else HTDEMUCS_FP16_URL
            label = "FP32 (246 MB)" if args.fp32 else "FP16 权重版 (130 MB，推荐手机)"
            print(f"正在下载 htdemucs_6s [{label}] -> {DEMUCS_OUT} ...")
            download_with_progress(url, DEMUCS_OUT, args.proxy)
        else:
            size_mb = os.path.getsize(DEMUCS_OUT) / 1048576.0
            print(f"[OK] HTDemucs 模型已存在: {DEMUCS_OUT} ({size_mb:.1f} MB)")

    print("[完成] 现在可以执行 `npm run tauri dev` 或 `npm run tauri android build`！")


if __name__ == "__main__":
    main()
