"""
AeroStage 3D GPU Server — Stage 1 SOTA 6-Stem Separation & Optional DrumSep Sub-Stem Separation
===============================================================================================
- Primary:  BS-RoFormer-SW (via `audio-separator` or `bs-roformer-infer`) under CUDA FP16 autocast
- Fallback: PyTorch `htdemucs_6s` under CUDA FP16 autocast (split=True, peak VRAM < 4.5 GB)
- Safety:   Pure SciPy STFT HPSS + Mid/Side fallback (never crashes)
- Optional: DrumSep (`MDX23C-DrumSep-aufr33-jarredou.ckpt`) splitting drums into kick/snare/toms/hh/ride/crash
Every model is deleted & CUDA VRAM purged immediately after inference via `release_gpu_memory()`.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy import ndimage, signal

from dsp_utils import (
    STEM_ORDER,
    USE_FP16,
    align_stems_length,
    read_stereo_wav,
    release_gpu_memory,
    write_stereo_wav,
)

logger = logging.getLogger("aerostage-gpu-server.separators")

SEPARATOR_PREF = os.environ.get("AEROSTAGE_SEPARATOR", "auto").strip().lower()
BS_ROFORMER_MODEL = os.environ.get("AEROSTAGE_BS_ROFORMER_MODEL", "BS-Roformer-SW.ckpt").strip()
BS_ROFORMER_CONFIG = os.environ.get("AEROSTAGE_BS_ROFORMER_CONFIG", "").strip()
MODEL_CACHE_DIR = (
    os.environ.get("AEROSTAGE_MODEL_DIR", "").strip()
    or os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "").strip()
)
ROFORMER_BATCH = max(1, int(os.environ.get("AEROSTAGE_ROFORMER_BATCH", "1")))
ROFORMER_OVERLAP = max(1, int(os.environ.get("AEROSTAGE_ROFORMER_OVERLAP", "4")))
DRUMSEP_BATCH = max(1, int(os.environ.get("AEROSTAGE_DRUMSEP_BATCH", "1")))
DRUMSEP_OVERLAP = max(1, int(os.environ.get("AEROSTAGE_DRUMSEP_OVERLAP", "4")))

# DrumSep (6-piece physical drum sub-stem splitter: kick/snare/hh/toms/ride/crash)
# Enabled by default on RTX 4060 (gracefully falls back to SFM adaptive detector if unavailable)
ENABLE_DRUMSEP = os.environ.get("AEROSTAGE_ENABLE_DRUMSEP", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
DRUMSEP_MODEL = os.environ.get(
    "AEROSTAGE_DRUMSEP_MODEL", "MDX23C-DrumSep-aufr33-jarredou.ckpt"
).strip()


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def get_separator_capabilities() -> Dict[str, Any]:
    has_audio_sep = _has_module("audio_separator")
    has_bs_infer = _has_module("bs_roformer_infer")
    has_demucs = _has_module("demucs")

    if SEPARATOR_PREF in ("htdemucs_6s", "demucs"):
        model = "htdemucs_6s" if has_demucs else "Fast DSP Fallback"
        tier = "fallback"
    elif has_audio_sep:
        model = f"BS-RoFormer-SW ({BS_ROFORMER_MODEL})"
        tier = "SOTA"
    elif has_bs_infer:
        model = "BS-RoFormer-SW (bs-roformer-infer)"
        tier = "SOTA"
    elif has_demucs:
        model = "htdemucs_6s (降级兜底)"
        tier = "fallback"
    else:
        model = "Fast DSP Fallback (降级兜底)"
        tier = "fallback"

    drum_sep = (
        f"DrumSep ({DRUMSEP_MODEL})"
        if (ENABLE_DRUMSEP and has_audio_sep)
        else "Multi-Band SFM Adaptive Detector"
    )
    return {
        "separator_model": model,
        "separator_tier": tier,
        "has_bs_roformer": has_audio_sep or has_bs_infer,
        "has_htdemucs_6s": has_demucs,
        "drum_separator_model": drum_sep,
    }


def _match_stem_key(filename: str) -> Optional[str]:
    low = filename.lower()
    # Explicit parenthesized tags emitted by audio-separator e.g. "input_(Guitar)_BS-Roformer-SW.wav"
    for key in STEM_ORDER:
        if f"({key})" in low or f"_{key}." in low or f"-{key}." in low:
            return key
    for key in STEM_ORDER:
        if key in low:
            return key
    return None


from contextlib import contextmanager
import time


@contextmanager
def _capture_tqdm_progress(
    p_start: float,
    p_end: float,
    prefix: str,
    on_progress: Callable[[float, str], None],
):
    """
    Safely hooks `tqdm.tqdm` during `audio-separator` chunk loops so the client displays
    real chunk-by-chunk progress (e.g. `推理分块 14/36 (39%)`) instead of appearing frozen!
    """
    try:
        import tqdm as tqdm_mod
        import tqdm.auto as tqdm_auto
    except Exception:
        yield
        return

    orig_tqdm = tqdm_mod.tqdm
    orig_auto = tqdm_auto.tqdm
    state = {"last_emit": 0.0}

    class _ProgressHookTqdm(orig_tqdm):  # type: ignore
        def update(self, n=1):
            res = super().update(n)
            try:
                tot = self.total
                cur = self.n
                now = time.monotonic()
                if tot and tot >= 2 and (cur >= tot or now - state["last_emit"] >= 0.35):
                    state["last_emit"] = now
                    frac = max(0.0, min(1.0, float(cur) / float(tot)))
                    pct = int(round(frac * 100))
                    on_progress(
                        p_start + (p_end - p_start) * frac,
                        f"{prefix}：推理分块 {int(cur)}/{int(tot)} ({pct}%)...",
                    )
            except Exception:
                pass
            return res

    tqdm_mod.tqdm = _ProgressHookTqdm
    tqdm_auto.tqdm = _ProgressHookTqdm
    try:
        yield
    finally:
        tqdm_mod.tqdm = orig_tqdm
        tqdm_auto.tqdm = orig_auto


def separate_with_bs_roformer_audio_separator(
    wav_path: Path,
    work_dir: Path,
    target_len: int,
    on_progress: Callable[[float, str], None],
) -> Tuple[Dict[str, np.ndarray], str, str]:
    """Runs 6-stem BS-RoFormer-SW via python-audio-separator under CUDA FP16 autocast."""
    from audio_separator.separator import Separator

    sep_out = work_dir / "bs_roformer_out"
    sep_out.mkdir(parents=True, exist_ok=True)

    on_progress(0.14, f"阶段 1/4 · BS-RoFormer-SW 6轨分离：正在加载 {BS_ROFORMER_MODEL} (FP16)...")
    sep_kwargs: Dict[str, Any] = {
        "output_dir": str(sep_out),
        "output_format": "WAV",
        "use_autocast": USE_FP16,
        # batch_size=1 keeps RTX 4060 8GB VRAM safely under ~4.2 GB; cloud 24GB GPUs override via env
        "mdxc_params": {
            "segment_size": 256,
            "overlap": ROFORMER_OVERLAP,
            "batch_size": ROFORMER_BATCH,
        },
    }
    if MODEL_CACHE_DIR:
        sep_kwargs["model_file_dir"] = MODEL_CACHE_DIR

    def _run_sep(use_amp: bool) -> list:
        kw = dict(sep_kwargs)
        kw["use_autocast"] = use_amp
        sep = Separator(**kw)
        try:
            sep.load_model(model_filename=BS_ROFORMER_MODEL)
            label = f"阶段 1/4 · BS-RoFormer-SW 6轨分离 ({'FP16' if use_amp else 'FP32'})"
            on_progress(0.20, f"{label}：开始音频分块推理...")
            with _capture_tqdm_progress(0.20, 0.42, label, on_progress):
                return sep.separate(str(wav_path))
        finally:
            del sep
            release_gpu_memory()

    used_fp16 = bool(USE_FP16)
    try:
        output_files = _run_sep(used_fp16)
    except Exception as amp_exc:
        if used_fp16:
            logger.warning("BS-RoFormer-SW FP16 推理异常（可能 FP16 溢出 NaN），自动切换 FP32 安全重试: %s", amp_exc)
            used_fp16 = False
            output_files = _run_sep(False)
        else:
            raise

    stems: Dict[str, np.ndarray] = {}
    for rel_or_abs in output_files:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = sep_out / p
        matched = _match_stem_key(p.name)
        if matched and p.is_file():
            audio, sr = read_stereo_wav(p)
            if sr != 44100:
                audio = signal.resample_poly(audio, 44100, sr, axis=1).astype(np.float32)
            stems[matched] = audio

    if len(stems) < 4:
        raise RuntimeError(
            f"BS-RoFormer-SW 返回有效分轨不足 4 条（实际仅匹配 {list(stems.keys())}）"
        )

    shutil.rmtree(sep_out, ignore_errors=True)
    prec_tag = "FP16" if used_fp16 else "FP32"
    logger.info(
        "[Stage1 Separation] model=BS-RoFormer-SW (audio-separator) | weights=%s | precision=%s | tracks=%s | fallback_reason=none",
        BS_ROFORMER_MODEL,
        prec_tag,
        sorted(stems.keys()),
    )
    return align_stems_length(stems, target_len), "remote_gpu_bs_roformer", f"BS-RoFormer-SW ({prec_tag})"


def separate_with_bs_roformer_infer(
    wav_path: Path,
    work_dir: Path,
    target_len: int,
    on_progress: Callable[[float, str], None],
) -> Tuple[Dict[str, np.ndarray], str, str]:
    """Alternative BS-RoFormer-SW runner if `bs_roformer_infer` package is installed."""
    import torch
    from bs_roformer_infer import BSRoformerSeparator  # type: ignore

    sep_out = work_dir / "bs_infer_out"
    sep_out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    used_fp16 = bool(USE_FP16 and device == "cuda")

    on_progress(
        0.16,
        f"阶段 1/4 · BS-RoFormer-SW 6轨分离：通过 bs-roformer-infer 加载权重 ({'FP16' if used_fp16 else 'FP32'})...",
    )
    sep = BSRoformerSeparator(
        checkpoint=BS_ROFORMER_MODEL,
        config=BS_ROFORMER_CONFIG or None,
        device=device,
        use_fp16=used_fp16,
    )
    try:
        on_progress(
            0.26,
            f"阶段 1/4 · BS-RoFormer-SW 6轨分离：{device.upper()} {'FP16' if used_fp16 else 'FP32'} 推理中...",
        )
        raw_out = sep.separate(str(wav_path), output_dir=str(sep_out))
    finally:
        del sep
        release_gpu_memory()

    stems: Dict[str, np.ndarray] = {}
    if isinstance(raw_out, dict):
        for k, v in raw_out.items():
            matched = _match_stem_key(k)
            if not matched:
                continue
            if isinstance(v, (str, Path)) and Path(v).is_file():
                arr, sr = read_stereo_wav(Path(v))
                if sr != 44100:
                    arr = signal.resample_poly(arr, 44100, sr, axis=1).astype(np.float32)
                stems[matched] = arr
            elif isinstance(v, np.ndarray):
                stems[matched] = v.astype(np.float32)
    elif isinstance(raw_out, (list, tuple)):
        for p in raw_out:
            fp = Path(p)
            matched = _match_stem_key(fp.name)
            if matched and fp.is_file():
                arr, sr = read_stereo_wav(fp)
                if sr != 44100:
                    arr = signal.resample_poly(arr, 44100, sr, axis=1).astype(np.float32)
                stems[matched] = arr

    if len(stems) < 4:
        raise RuntimeError(f"bs-roformer-infer 输出分轨不完整: {list(stems.keys())}")
    shutil.rmtree(sep_out, ignore_errors=True)
    prec_tag = "FP16" if used_fp16 else "FP32"
    logger.info(
        "[Stage1 Separation] model=BS-RoFormer-SW (bs-roformer-infer) | weights=%s | config=%s | device=%s | precision=%s | tracks=%s",
        BS_ROFORMER_MODEL,
        BS_ROFORMER_CONFIG or "(default)",
        device,
        prec_tag,
        sorted(stems.keys()),
    )
    return align_stems_length(stems, target_len), "remote_gpu_bs_roformer", f"BS-RoFormer-SW ({prec_tag})"


def separate_with_htdemucs_6s_torch(
    stereo: np.ndarray,
    on_progress: Callable[[float, str], None],
) -> Tuple[Dict[str, np.ndarray], str, str]:
    """Automatic fallback: PyTorch `htdemucs_6s` under CUDA FP16 autocast with strict VRAM cleanup."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and USE_FP16

    on_progress(
        0.18,
        f"阶段 1/4 · htdemucs_6s 兜底 6轨分离：加载权重 ({device.type.upper()}{' FP16' if use_amp else ''})...",
    )
    model = get_model("htdemucs_6s")
    model.to(device)
    model.eval()
    source_names = list(model.sources)

    try:
        on_progress(0.28, "阶段 1/4 · htdemucs_6s 6轨分离：分段 FP16 推理中...")
        wav_tensor = torch.from_numpy(stereo).unsqueeze(0).to(device)
        with torch.inference_mode():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    estimates = apply_model(
                        model,
                        wav_tensor,
                        shifts=1,
                        split=True,
                        overlap=0.10,
                        progress=False,
                        device=device,
                    )
            else:
                estimates = apply_model(
                    model,
                    wav_tensor,
                    shifts=1,
                    split=True,
                    overlap=0.10,
                    progress=False,
                    device=device,
                )
        est_np = estimates[0].float().cpu().numpy()
        del wav_tensor, estimates
    finally:
        del model
        release_gpu_memory()

    stems: Dict[str, np.ndarray] = {}
    for idx, name in enumerate(source_names):
        if name in STEM_ORDER:
            stems[name] = est_np[idx]
    return (
        align_stems_length(stems, stereo.shape[1]),
        "remote_gpu_htdemucs_6s",
        f"htdemucs_6s ({'CUDA FP16' if use_amp else device.type.upper()})",
    )


def separate_with_fast_dsp_py(stereo: np.ndarray) -> Tuple[Dict[str, np.ndarray], str, str]:
    """Zero-model safety-net fallback so the server never crashes even without weights."""
    sr = 44100
    f, _, z_l = signal.stft(stereo[0], fs=sr, nperseg=2048, noverlap=1536)
    _, _, z_r = signal.stft(stereo[1], fs=sr, nperseg=2048, noverlap=1536)
    mag = 0.5 * (np.abs(z_l) + np.abs(z_r))
    h = ndimage.median_filter(mag, size=(1, 13))
    p = ndimage.median_filter(mag, size=(17, 1))
    perc = (p**2) / (p**2 + h**2 + 1e-12)
    harm = 1.0 - perc

    mid_l = 0.5 * (z_l + z_r)
    side_l = 0.5 * (z_l - z_r)
    side_ratio = np.abs(side_l) / (np.abs(mid_l) + np.abs(side_l) + 1e-12)

    freq = f[:, None]
    w_drums = perc * np.where((freq < 180) | (freq > 1800), 1.0, 0.45)
    w_bass = harm * np.where(freq < 220, 1.0, 0.05)
    w_vocals = harm * np.where((freq >= 220) & (freq <= 3200), 1.0 - side_ratio, 0.05)
    w_guitar = harm * np.where((freq >= 150) & (freq <= 3800), side_ratio, 0.05)
    w_piano = harm * np.where((freq >= 220) & (freq <= 4200), 0.35, 0.05)
    w_other = harm * np.where(freq > 1200, 0.65, 0.15)
    ws = [w_drums, w_bass, w_guitar, w_piano, w_vocals, w_other]
    w_sum = sum(ws) + 1e-12

    stems: Dict[str, np.ndarray] = {}
    for name, w in zip(STEM_ORDER, ws):
        m = w / w_sum
        _, xl = signal.istft(z_l * m, fs=sr, nperseg=2048, noverlap=1536)
        _, xr = signal.istft(z_r * m, fs=sr, nperseg=2048, noverlap=1536)
        stems[name] = np.stack([xl, xr], axis=0).astype(np.float32)

    return align_stems_length(stems, stereo.shape[1]), "remote_gpu_dsp_fallback", "Fast DSP Fallback"


LAST_SEPARATION_REPORT: Dict[str, Any] = {}


def get_last_separation_report() -> Dict[str, Any]:
    return dict(LAST_SEPARATION_REPORT)


def run_stage1_separation(
    wav_path: Path,
    stereo: np.ndarray,
    work_dir: Path,
    on_progress: Callable[[float, str], None],
    report_out: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, np.ndarray], str, str]:
    """
    Stage 1 Orchestrator: BS-RoFormer-SW -> htdemucs_6s -> Fast DSP.
    Guaranteed to call `release_gpu_memory()` before returning and records structured
    diagnostics (loaded model, weights, output tracks, and every fallback reason).
    """
    global LAST_SEPARATION_REPORT
    target_len = stereo.shape[1]
    want_roformer = SEPARATOR_PREF in ("auto", "bs_roformer_sw", "bs-roformer-sw", "roformer")
    want_demucs = SEPARATOR_PREF in ("auto", "htdemucs_6s", "demucs")
    fallback_reasons: list[str] = []

    def _record_and_return(
        stems: Dict[str, np.ndarray],
        mode_name: str,
        sep_label: str,
        backend: str,
        weights: str,
    ) -> Tuple[Dict[str, np.ndarray], str, str]:
        global LAST_SEPARATION_REPORT
        rep = {
            "requested_pref": SEPARATOR_PREF,
            "loaded_model": sep_label,
            "backend": backend,
            "weights": weights,
            "output_tracks": sorted(stems.keys()),
            "fallback_reasons": list(fallback_reasons),
            "degraded": bool(fallback_reasons) or mode_name != "remote_gpu_bs_roformer",
        }
        LAST_SEPARATION_REPORT = rep
        if report_out is not None:
            report_out.clear()
            report_out.update(rep)
        logger.info(
            "[Stage1 Summary] model=%s | backend=%s | weights=%s | tracks=%s | fallback=%s",
            rep["loaded_model"],
            rep["backend"],
            rep["weights"],
            rep["output_tracks"],
            "; ".join(fallback_reasons) if fallback_reasons else "none",
        )
        return stems, mode_name, sep_label

    if want_roformer:
        has_as = _has_module("audio_separator")
        has_bsi = _has_module("bs_roformer_infer")
        if has_as:
            try:
                stems, mode, label = separate_with_bs_roformer_audio_separator(
                    wav_path, work_dir, target_len, on_progress
                )
                return _record_and_return(stems, mode, label, "audio-separator", BS_ROFORMER_MODEL)
            except Exception as exc:
                reason = f"audio-separator({BS_ROFORMER_MODEL}) failed: {exc}"
                fallback_reasons.append(reason)
                logger.warning("BS-RoFormer-SW (audio-separator) 不可用，尝试备用入口/降级: %s", exc)
                release_gpu_memory()
        else:
            fallback_reasons.append("audio-separator module not installed")

        if has_bsi:
            try:
                stems, mode, label = separate_with_bs_roformer_infer(
                    wav_path, work_dir, target_len, on_progress
                )
                return _record_and_return(stems, mode, label, "bs-roformer-infer", BS_ROFORMER_MODEL)
            except Exception as exc:
                reason = f"bs-roformer-infer({BS_ROFORMER_MODEL}) failed: {exc}"
                fallback_reasons.append(reason)
                logger.warning("BS-RoFormer-SW (bs-roformer-infer) 不可用，自动降级 htdemucs_6s: %s", exc)
                release_gpu_memory()
        elif not has_as:
            fallback_reasons.append("bs-roformer-infer module not installed")
            logger.info("未安装 audio-separator / bs-roformer-infer，自动降级到 htdemucs_6s。")

    if want_demucs:
        try:
            stems, mode, label = separate_with_htdemucs_6s_torch(stereo, on_progress)
            return _record_and_return(stems, mode, label, "demucs.pretrained", "htdemucs_6s")
        except Exception as exc:
            reason = f"htdemucs_6s failed: {exc}"
            fallback_reasons.append(reason)
            logger.warning("htdemucs_6s 不可用，自动降级到 Fast DSP: %s", exc)
            release_gpu_memory()

    on_progress(0.28, "阶段 1/4 · 未检测到深度学习分离权重，启用频谱分轨兜底...")
    stems, mode, label = separate_with_fast_dsp_py(stereo)
    return _record_and_return(stems, mode, label, "scipy_stft_hpss", "none")


def separate_drum_sub_stems(
    drums_stereo: np.ndarray,
    work_dir: Path,
    on_progress: Callable[[float, str], None],
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
    """
    DrumSep stage: splits the isolated `drums` stem into dedicated physical kit pieces
    (kick, snare, toms, hh, ride, crash) under CUDA FP16, then immediately clears VRAM.
    Returns `(mono_pieces_for_onset_detection, stereo_4piece_kit_audio)` where
    `stereo_4piece_kit_audio` has `{kick, snare, hihat, drums_other}` aligned to `drums_stereo`
    so Desktop & Android RipX Layers can independently Mute/Solo real Kick/Snare/Hi-Hat audio!
    """
    if not ENABLE_DRUMSEP or not _has_module("audio_separator"):
        return None, None

    from audio_separator.separator import Separator

    drum_dir = work_dir / "drumsep"
    drum_dir.mkdir(parents=True, exist_ok=True)
    drum_wav = drum_dir / "drums_in.wav"
    write_stereo_wav(drum_wav, drums_stereo, 44100)

    on_progress(0.75, f"阶段 2C/4 · DrumSep 鼓件细分：正在拆分底鼓/军鼓/镲片 ({DRUMSEP_MODEL})...")
    # MDX23C-DrumSep is lightweight (< 1 GB VRAM in FP32) and prone to FP16 NaN overflow on loud transients,
    # so run DrumSep in stable FP32 (`use_autocast=False`)!
    sep_kwargs: Dict[str, Any] = {
        "output_dir": str(drum_dir),
        "output_format": "WAV",
        "use_autocast": False,
        "mdxc_params": {
            "segment_size": 256,
            "overlap": DRUMSEP_OVERLAP,
            "batch_size": DRUMSEP_BATCH,
        },
    }
    if MODEL_CACHE_DIR:
        sep_kwargs["model_file_dir"] = MODEL_CACHE_DIR

    separator = Separator(**sep_kwargs)
    try:
        separator.load_model(model_filename=DRUMSEP_MODEL)
        with _capture_tqdm_progress(0.75, 0.80, "阶段 2C/4 · DrumSep 鼓件细分", on_progress):
            files = separator.separate(str(drum_wav))
    except Exception as exc:
        logger.warning("DrumSep 鼓件细分失败，自动切回 SFM 多频段自适应检测: %s", exc)
        shutil.rmtree(drum_dir, ignore_errors=True)
        return None, None
    finally:
        del separator
        release_gpu_memory()

    target_len = drums_stereo.shape[1]

    def _align_stereo(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=0)
        if arr.shape[0] != 2 and arr.shape[1] == 2:
            arr = arr.T
        n = arr.shape[1]
        if n > target_len:
            arr = arr[:, :target_len]
        elif n < target_len:
            arr = np.pad(arr, ((0, 0), (0, target_len - n)))
        return np.ascontiguousarray(arr, dtype=np.float32)

    # Map DrumSep stem filenames to canonical drum piece keys
    piece_aliases = {
        "kick": ("kick", "bd", "bassdrum"),
        "snare": ("snare", "sd"),
        "hihat": ("hh", "hihat", "hi-hat", "hat"),
        "tom_low": ("toms", "tom", "floor"),
        "ride": ("ride",),
        "crash": ("crash", "cymbal", "overhead"),
    }
    sub_mono: Dict[str, np.ndarray] = {}
    sub_stereo_raw: Dict[str, np.ndarray] = {}
    for rel_or_abs in files:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = drum_dir / p
        if not p.is_file():
            continue
        low = p.name.lower()
        for piece, tokens in piece_aliases.items():
            if any(f"({tok})" in low or f"_{tok}" in low or tok in low for tok in tokens):
                st, sr = read_stereo_wav(p)
                if sr != 44100:
                    st = signal.resample_poly(st, 44100, sr, axis=1).astype(np.float32)
                st_al = _align_stereo(st)
                sub_stereo_raw[piece] = st_al
                sub_mono[piece] = 0.5 * (st_al[0] + st_al[1])
                break

    shutil.rmtree(drum_dir, ignore_errors=True)
    if len(sub_mono) < 2:
        return None, None

    # Build clean 4-piece physical kit stems: kick, snare, hihat, drums_other (toms + ride + crash)
    zeros = np.zeros((2, target_len), dtype=np.float32)
    kit_stereo: Dict[str, np.ndarray] = {
        "kick": sub_stereo_raw.get("kick", zeros.copy()),
        "snare": sub_stereo_raw.get("snare", zeros.copy()),
        "hihat": sub_stereo_raw.get("hihat", zeros.copy()),
    }
    other_sum = np.zeros((2, target_len), dtype=np.float32)
    for extra_k in ("tom_low", "ride", "crash"):
        if extra_k in sub_stereo_raw:
            other_sum += sub_stereo_raw[extra_k]
    kit_stereo["drums_other"] = np.clip(other_sum, -1.0, 1.0)
    return sub_mono, kit_stereo
