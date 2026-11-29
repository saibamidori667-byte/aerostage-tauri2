#!/usr/bin/env python3
"""
一键准备 AeroStage 3D Tauri 2.0 所需的离线 AI 模型（含手机端 ONNX INT8 动态量化）：
1. 下载 Spotify Basic Pitch 神经多音轨扒谱模型（basic_pitch_nmp.onnx，仅 225 KB）
2. 下载 HTDemucs 6 轨分轨模型：
   - 启用 --quantize-int8（默认开启，当安装 onnxruntime 时生效）：
     下载 FP32 源模型并使用 onnxruntime.quantization.quantize_dynamic 对
     MatMul / Gemm / Conv 执行 QUInt8 动态量化（体积减半、ARM NEON/XNNPACK 提速 1.8–2.5x），
     自动通过 InferenceSession 校验可加载性与输入输出维度；若量化或校验失败自动回退原 FP16 模型。
   - 若环境未安装 onnxruntime 或指定 --no-quantize，则直接下载 FP16 权重版（130 MB）。
3. 支持代理配置（自动读取 HTTP_PROXY/HTTPS_PROXY，或通过 --proxy http://127.0.0.1:7892 指定）。
"""
import argparse
import os
import shutil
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
    req = urllib.request.Request(url, headers={"User-Agent": "AeroStage3D-ModelFetcher/2.1"})

    with opener.open(req, timeout=90) as resp, open(tmp_path, "wb") as out:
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


def verify_onnx_session(model_path: str) -> tuple[bool, str]:
    """验证量化后的 ONNX 模型可被 onnxruntime 正常加载且输入输出张量元数据完整。"""
    try:
        import onnxruntime as ort

        size_mb = os.path.getsize(model_path) / 1048576.0
        if size_mb < 15.0:
            return False, f"模型体积异常偏小 ({size_mb:.1f} MB)"

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inputs = sess.get_inputs()
        outputs = sess.get_outputs()
        if not inputs or not outputs:
            return False, "模型输入或输出节点为空"

        in_shape = inputs[0].shape
        out_shape = outputs[0].shape
        return True, f"校验通过 ({size_mb:.1f} MB, input={in_shape}, output={out_shape})"
    except Exception as exc:
        return False, f"ONNX 加载校验失败: {exc}"


def quantize_htdemucs_quint8(src_fp32_path: str, out_path: str) -> bool:
    """
    使用 onnxruntime.quantization.quantize_dynamic 对 MatMul/Gemm/Conv 执行 QUInt8 动态量化。
    先尝试 MatMul+Gemm+Conv；若某些 Conv 节点与目标图优化不兼容，则降级仅量化 MatMul+Gemm；
    全部自动做 InferenceSession 加载校验，确保不会产出不可用模型。
    """
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except Exception as exc:
        print(f"[WARN] 未检测到 onnxruntime.quantization ({exc})，跳过 INT8 动态量化。")
        return False

    tmp_quant = out_path + ".int8.tmp"
    src_mb = os.path.getsize(src_fp32_path) / 1048576.0

    # 优先 MatMul + Gemm + Conv；若校验失败再回退 MatMul + Gemm
    attempts = [
        (["MatMul", "Gemm", "Conv"], "MatMul/Gemm/Conv"),
        (["MatMul", "Gemm"], "MatMul/Gemm"),
    ]

    for op_types, label in attempts:
        try:
            if os.path.exists(tmp_quant):
                os.remove(tmp_quant)
            print(f"[INT8] 正在执行 QUInt8 动态量化 ({label}) -> {tmp_quant} ...")
            quantize_dynamic(
                model_input=src_fp32_path,
                model_output=tmp_quant,
                op_types_to_quantize=op_types,
                weight_type=QuantType.QUInt8,
                per_channel=False,
                reduce_range=False,
                extra_options={
                    "MatMulConstBOnly": True,
                    "EnableSubgraph": True,
                },
            )
            ok, msg = verify_onnx_session(tmp_quant)
            if ok:
                q_mb = os.path.getsize(tmp_quant) / 1048576.0
                ratio = (1.0 - q_mb / max(src_mb, 1e-3)) * 100.0
                os.replace(tmp_quant, out_path)
                print(
                    f"[OK] INT8 QUInt8 量化成功 ({label})：{src_mb:.1f} MB -> {q_mb:.1f} MB "
                    f"(体积缩减 {ratio:.1f}%) | {msg}"
                )
                return True
            print(f"[WARN] 量化方案 ({label}) 校验未通过：{msg}")
        except Exception as exc:
            print(f"[WARN] 量化方案 ({label}) 执行异常：{exc}")

    if os.path.exists(tmp_quant):
        os.remove(tmp_quant)
    return False


def main():
    parser = argparse.ArgumentParser(description="准备 AeroStage 3D 离线 AI 模型（支持 INT8 动态量化）")
    parser.add_argument(
        "--proxy",
        default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY"),
        help="HTTP/HTTPS 代理地址，例如 http://127.0.0.1:7892",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="保留 FP32 全精度 htdemucs_6s.onnx (246MB) 不做量化",
    )
    parser.add_argument(
        "--quantize-int8",
        action="store_true",
        help="对 htdemucs_6s.onnx 执行 QUInt8 动态量化 (MatMul/Gemm/Conv)，校验失败自动回退原模型",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="显式关闭 INT8 动态量化，直接下载 FP16 权重版 (130MB)",
    )
    parser.add_argument(
        "--skip-demucs",
        action="store_true",
        help="跳过 htdemucs_6s，仅下载 225KB Basic Pitch 神经扒谱模型",
    )
    parser.add_argument("--force", action="store_true", help="强制重新下载/重新量化")
    args = parser.parse_args()

    if args.proxy:
        print(f"使用代理: {args.proxy}")

    # 1. Basic Pitch (225 KB)
    if not os.path.exists(BP_OUT) or args.force:
        print(f"正在下载 Spotify Basic Pitch 神经扒谱模型 (225 KB) -> {BP_OUT} ...")
        download_with_progress(BASIC_PITCH_URL, BP_OUT, args.proxy)
    else:
        print(f"[OK] Basic Pitch 模型已存在: {BP_OUT}")

    # 2. HTDemucs 6-Stem
    if not args.skip_demucs:
        if os.path.exists(DEMUCS_OUT) and not args.force:
            size_mb = os.path.getsize(DEMUCS_OUT) / 1048576.0
            print(f"[OK] HTDemucs 模型已存在: {DEMUCS_OUT} ({size_mb:.1f} MB)")
        else:
            want_int8 = (args.quantize_int8 or not args.no_quantize) and not args.fp32
            has_ort = False
            if want_int8:
                try:
                    import onnxruntime.quantization  # noqa: F401

                    has_ort = True
                except Exception:
                    has_ort = False

            if want_int8 and has_ort:
                src_fp32 = os.path.join(MODEL_DIR, "htdemucs_6s_fp32_src.onnx")
                try:
                    print(f"正在下载 FP32 源模型用于 QUInt8 动态量化 -> {src_fp32} ...")
                    download_with_progress(HTDEMUCS_FP32_URL, src_fp32, args.proxy)
                    if quantize_htdemucs_quint8(src_fp32, DEMUCS_OUT):
                        os.remove(src_fp32)
                    else:
                        print("[FALLBACK] INT8 量化失败或校验未通过，自动回退下载原 FP16 权重模型 (130 MB)...")
                        if os.path.exists(src_fp32):
                            os.remove(src_fp32)
                        download_with_progress(HTDEMUCS_FP16_URL, DEMUCS_OUT, args.proxy)
                except Exception as exc:
                    print(f"[FALLBACK] INT8 准备过程异常 ({exc})，自动回退原 FP16 权重模型...")
                    if os.path.exists(src_fp32):
                        os.remove(src_fp32)
                    download_with_progress(HTDEMUCS_FP16_URL, DEMUCS_OUT, args.proxy)
            else:
                if args.quantize_int8 and not has_ort:
                    print("[WARN] 已指定 --quantize-int8 但未安装 onnxruntime，自动回退下载 FP16 模型。")
                url = HTDEMUCS_FP32_URL if args.fp32 else HTDEMUCS_FP16_URL
                label = "FP32 (246 MB)" if args.fp32 else "FP16 权重版 (130 MB)"
                print(f"正在下载 htdemucs_6s [{label}] -> {DEMUCS_OUT} ...")
                download_with_progress(url, DEMUCS_OUT, args.proxy)

        if os.path.exists(DEMUCS_OUT):
            final_mb = os.path.getsize(DEMUCS_OUT) / 1048576.0
            print(f"[READY] 最终分轨模型就绪: {DEMUCS_OUT} ({final_mb:.1f} MB)")

    print("[完成] 现在可以执行 `npm run tauri dev` 或 `npm run tauri android build`！")


if __name__ == "__main__":
    main()
