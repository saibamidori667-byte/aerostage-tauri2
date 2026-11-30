"""
AeroStage 3D GPU Server — Core DSP, FFmpeg I/O, CUDA VRAM Cleanup,
Drums->Guitar HPSS Harmonic Reflow, and Per-Stem RMS Gating + Peak Normalization.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy import ndimage, signal

STEM_ORDER = ("drums", "bass", "guitar", "piano", "vocals", "other")
USE_FP16 = os.environ.get("AEROSTAGE_FP16", "1").strip() not in ("0", "false", "False")


def detect_gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": "CPU (未检测到 CUDA GPU)",
        "vram_total_gb": 0.0,
        "vram_allocated_gb": 0.0,
        "vram_reserved_gb": 0.0,
        "fp16": False,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_name"] = props.name
            info["vram_total_gb"] = round(props.total_memory / (1024**3), 2)
            info["vram_allocated_gb"] = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
            info["vram_reserved_gb"] = round(torch.cuda.memory_reserved(0) / (1024**3), 2)
            info["fp16"] = USE_FP16
    except Exception:
        pass
    return info


def release_gpu_memory() -> None:
    """Strictly purge Python refs and PyTorch CUDA allocator cache between serial stages (8 GB VRAM safety)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


_CACHED_FFMPEG_BIN: str | None = None


def _discover_windows_ffmpeg() -> str | None:
    """Dynamically discovers ffmpeg.exe on Windows even if winget installed it after the parent app started."""
    if os.name != "nt":
        return None

    # 1. Read live Windows Registry User + Machine PATH (picks up winget updates without app restart)
    reg_dirs: list[str] = []
    try:
        import winreg

        for root, subkey in (
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
        ):
            try:
                with winreg.OpenKey(root, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "Path")
                    if isinstance(val, str):
                        for part in val.split(";"):
                            expanded = os.path.expandvars(part.strip().strip('"'))
                            if expanded and os.path.isdir(expanded):
                                reg_dirs.append(expanded)
            except OSError:
                continue
    except Exception:
        pass

    for d in reg_dirs:
        cand = Path(d) / "ffmpeg.exe"
        if cand.is_file():
            return str(cand)

    # 2. Scan common Windows WinGet / Chocolatey / Scoop / manual FFmpeg install locations
    local_app = os.environ.get("LOCALAPPDATA", "")
    user_prof = os.environ.get("USERPROFILE", "")
    direct_candidates = [
        Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
        Path(user_prof) / "scoop" / "shims" / "ffmpeg.exe",
    ]
    for cand in direct_candidates:
        if str(cand) and cand.is_file():
            return str(cand)

    winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
    if winget_pkgs.is_dir():
        for match in winget_pkgs.glob("*FFmpeg*/*/bin/ffmpeg.exe"):
            if match.is_file():
                return str(match)
        for match in winget_pkgs.glob("*FFmpeg*/*/*/bin/ffmpeg.exe"):
            if match.is_file():
                return str(match)

    return None


def require_ffmpeg() -> str:
    global _CACHED_FFMPEG_BIN
    if _CACHED_FFMPEG_BIN and Path(_CACHED_FFMPEG_BIN).is_file():
        return _CACHED_FFMPEG_BIN

    # Priority 1: Explicit env override
    env_ff = os.environ.get("AEROSTAGE_FFMPEG_BIN", "").strip()
    if env_ff and Path(env_ff).is_file():
        _CACHED_FFMPEG_BIN = env_ff
    else:
        # Priority 2: Current PATH -> Priority 3: Live Windows Registry & WinGet scan
        ff = shutil.which("ffmpeg") or _discover_windows_ffmpeg()
        # Priority 4: Bundled static ffmpeg inside `.venv` via imageio-ffmpeg (zero PATH issues!)
        if not ff:
            try:
                import imageio_ffmpeg  # type: ignore

                cand = imageio_ffmpeg.get_ffmpeg_exe()
                if cand and Path(cand).is_file():
                    ff = str(cand)
            except Exception:
                ff = None
        if not ff:
            raise RuntimeError(
                "未找到 ffmpeg 可执行文件。请重启 AeroStage 3D（让刚安装的 WinGet FFmpeg PATH 生效），"
                "或在 .venv 中执行 `pip install imageio-ffmpeg` / `winget install Gyan.FFmpeg`。"
            )
        _CACHED_FFMPEG_BIN = ff

    # Prepend ffmpeg parent dir to PATH so audio-separator / librosa also locate it seamlessly
    ff_dir = str(Path(_CACHED_FFMPEG_BIN).resolve().parent)
    cur_path = os.environ.get("PATH", "")
    if ff_dir and ff_dir.lower() not in cur_path.lower():
        os.environ["PATH"] = f"{ff_dir}{os.pathsep}{cur_path}"

    return _CACHED_FFMPEG_BIN


def decode_to_wav_44100_stereo(input_path: Path, out_wav: Path) -> None:
    ff = require_ffmpeg()
    cmd = [
        ff,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(f"FFmpeg 解码失败: {proc.stderr.strip()}")


def read_stereo_wav(wav_path: Path) -> Tuple[np.ndarray, int]:
    """Reads WAV into float32 shape (2, N) in [-1, 1]."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    except Exception:
        from scipy.io import wavfile

        sr, raw = wavfile.read(str(wav_path))
        if raw.dtype == np.int16:
            data = raw.astype(np.float32) / 32768.0
        elif raw.dtype == np.int32:
            data = raw.astype(np.float32) / 2147483648.0
        else:
            data = raw.astype(np.float32)
        if data.ndim == 1:
            data = np.stack([data, data], axis=1)

    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(data.T, dtype=np.float32), int(sr)


def write_stereo_wav(wav_path: Path, stereo: np.ndarray, sr: int = 44100) -> None:
    clean = np.nan_to_num(np.asarray(stereo, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clipped = np.clip(clean, -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(str(wav_path), clipped.T, sr, subtype="PCM_16")
    except Exception:
        from scipy.io import wavfile

        pcm = (clipped.T * 32767.0).astype(np.int16)
        wavfile.write(str(wav_path), sr, pcm)


def encode_stem_compressed(
    stereo: np.ndarray, out_path: Path, fmt: str = "mp3", sr: int = 44100, bitrate: str = "192k"
) -> Path:
    """Writes stereo float32 stem and compresses via FFmpeg into MP3 or OGG (atomic rename)."""
    ff = require_ffmpeg()
    tmp_wav = out_path.with_suffix(".src.wav")
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    write_stereo_wav(tmp_wav, stereo, sr)
    try:
        if fmt == "ogg":
            codec_args = ["-f", "ogg", "-c:a", "libvorbis", "-b:a", bitrate]
        else:
            codec_args = ["-f", "mp3", "-c:a", "libmp3lame", "-b:a", bitrate]
        cmd = [
            ff,
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_wav),
            "-ac",
            "2",
            "-ar",
            str(sr),
            *codec_args,
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_out.is_file():
            raise RuntimeError(f"FFmpeg 压缩分轨失败: {proc.stderr.strip()}")
        os.replace(tmp_out, out_path)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
    return out_path


def align_stems_length(stems: Dict[str, np.ndarray], target_len: int) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name in STEM_ORDER:
        arr = stems.get(name)
        if arr is None:
            out[name] = np.zeros((2, target_len), dtype=np.float32)
            continue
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
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        out[name] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def reflow_drums_harmonics_to_guitar(
    drums: np.ndarray,
    guitar: np.ndarray,
    sr: int = 44100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lightweight STFT HPSS harmonic reflow from drums -> guitar in [120 Hz, 4500 Hz].
    Recovers sustained distorted electric guitar harmonics leaked into drums while
    guaranteeing strict stereo L/R sample-by-sample energy conservation:
      drums_new + guitar_new == drums_old + guitar_old
    """
    n_samples = min(drums.shape[1], guitar.shape[1])
    if n_samples < 2048:
        return drums, guitar

    f, _, z_l = signal.stft(
        drums[0, :n_samples], fs=sr, window="hann", nperseg=2048, noverlap=1536
    )
    _, _, z_r = signal.stft(
        drums[1, :n_samples], fs=sr, window="hann", nperseg=2048, noverlap=1536
    )

    mag = 0.5 * (np.abs(z_l) + np.abs(z_r))
    h = ndimage.median_filter(mag, size=(1, 13))
    p = ndimage.median_filter(mag, size=(21, 1))

    # Smooth raised-cosine bandpass covering 120 Hz – 4500 Hz
    bw = np.zeros_like(f, dtype=np.float32)
    mask_mid = (f >= 135.0) & (f <= 4200.0)
    mask_lo = (f > 100.0) & (f < 135.0)
    mask_hi = (f > 4200.0) & (f < 4800.0)
    bw[mask_mid] = 1.0
    bw[mask_lo] = 0.5 - 0.5 * np.cos(np.pi * (f[mask_lo] - 100.0) / 35.0)
    bw[mask_hi] = 0.5 - 0.5 * np.cos(np.pi * (4800.0 - f[mask_hi]) / 600.0)

    beta = 1.10
    h2 = h * h
    bp2 = (beta * p) ** 2
    harm_mask = bw[:, None] * (h2 / (h2 + bp2 + 1e-12))

    _, hl = signal.istft(z_l * harm_mask, fs=sr, window="hann", nperseg=2048, noverlap=1536)
    _, hr = signal.istft(z_r * harm_mask, fs=sr, window="hann", nperseg=2048, noverlap=1536)
    harm = np.stack([hl[:n_samples], hr[:n_samples]], axis=0).astype(np.float32)

    drums_new = drums.copy()
    guitar_new = guitar.copy()
    drums_new[:, :n_samples] -= harm
    guitar_new[:, :n_samples] += harm
    return drums_new, guitar_new


def compute_rms(mono: np.ndarray) -> float:
    if mono.size == 0:
        return 0.0
    clean = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    val = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
    return val if math.isfinite(val) else 0.0


def compute_p95_window_rms(mono: np.ndarray, sr: int = 44100) -> float:
    """
    Computes the 95th-percentile 1-second active-window RMS of a mono signal.
    Prevents sparse bridge/intro instruments (e.g. a 12-second piano interlude in a 4-minute song)
    from being falsely silenced by whole-song average RMS dilution.
    """
    if mono.size == 0:
        return 0.0
    clean = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    win = max(1, int(sr))
    if clean.size < win * 2:
        return compute_rms(clean)

    n_full = clean.size // win
    trimmed = clean[: n_full * win].reshape(n_full, win)
    win_rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))
    rem = clean[n_full * win :]
    if rem.size >= win // 4:
        tail_r = float(np.sqrt(np.mean(rem.astype(np.float64) ** 2)))
        win_rms = np.append(win_rms, tail_r)
    win_rms = np.nan_to_num(win_rms, nan=0.0, posinf=0.0, neginf=0.0)
    val = float(np.percentile(win_rms, 95))
    return val if math.isfinite(val) else 0.0


def prepare_gated_normalized_stem(
    mono: np.ndarray,
    mix_rms: float,
    hard_cutoff_db: float = -26.0,
    normalize_peak: bool = True,
    frame_gate_db: float = -40.0,
    sr: int = 44100,
    allow_short_solo: bool = True,
) -> Dict[str, Any]:
    """
    Stage 2 pre-conditioning:
    1. Active-window P95 RMS gate (1-second windows) vs whole-mix P95 RMS:
       an instrument audible for even a brief solo/bridge is kept intact, while true empty/bleed
       stems (< hard_cutoff_db) are cleanly zeroed.
    2. Dynamic 20ms frame noise gate (1-frame holdover + 4ms smooth ramp; -35 dB default,
       -42 dB for high-dynamic-range piano so soft passages aren't cut by loud chorus peaks).
    3. Peak normalization to 0.92 for optimal neural transcriber SNR while retaining
       unnormalized `gated_raw` for true physical-energy cross-track deduplication.
    """
    if mono.size == 0 or mix_rms < 1e-6:
        empty = np.zeros(0, dtype=np.float32)
        return {
            "audio": empty,
            "gated_raw": empty,
            "rel_db": -96.0,
            "is_silent": True,
            "thresh_boost": 0.25,
        }

    clean = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    stem_rms = compute_p95_window_rms(clean, sr=sr)
    # On long tracks (>60s), also rescue dedicated instrument solos lasting 3–10 seconds
    # (which fall above the 95th percentile count) with a conservative -4 dB margin against bleed.
    win_1s = max(1, int(sr))
    if allow_short_solo and clean.size >= win_1s * 60:
        n_full = clean.size // win_1s
        w_rms = np.sqrt(np.mean(clean[: n_full * win_1s].reshape(n_full, win_1s).astype(np.float64) ** 2, axis=1))
        if w_rms.size >= 3:
            third_loudest = float(np.partition(w_rms, -3)[-3])
            stem_rms = max(stem_rms, third_loudest * 0.631)  # -4 dB safety margin

    rel_db = 20.0 * math.log10((stem_rms + 1e-9) / (mix_rms + 1e-9))
    if stem_rms < 1e-4 or rel_db < hard_cutoff_db:
        empty = np.zeros(0, dtype=np.float32)
        return {
            "audio": empty,
            "gated_raw": empty,
            "rel_db": rel_db,
            "is_silent": True,
            "thresh_boost": 0.25,
        }

    if rel_db < -17.0:
        t = max(0.0, min(1.0, (-17.0 - rel_db) / max(1.0, -17.0 - hard_cutoff_db)))
        thresh_boost = 0.04 + 0.14 * t
    else:
        thresh_boost = 0.0

    # Dynamic 20ms frame noise gate anchored to P98 frame RMS (so a single loud transient
    # in the chorus never pushes the gate above quiet verse vocals/arpeggios!)
    win = 882  # 20ms @ 44.1 kHz
    n_frames = (clean.size + win - 1) // win
    padded = np.pad(clean, (0, n_frames * win - clean.size))
    frames = padded.reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    if frame_rms.size >= 10:
        ref_rms = float(np.percentile(frame_rms, 98))
    else:
        ref_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0

    gate = max(ref_rms * (10.0 ** (frame_gate_db / 20.0)), mix_rms * (10.0 ** (-48.0 / 20.0)))
    active = frame_rms >= gate
    if n_frames > 1:
        active_dilated = active.copy()
        active_dilated[1:] |= active[:-1]
        active_dilated[:-1] |= active[1:]
        active = active_dilated

    gain = np.repeat(active.astype(np.float32), win)[: clean.size]
    kernel = np.ones(176, dtype=np.float32) / 176.0  # 4ms smooth ramp
    gain = np.convolve(gain, kernel, mode="same")
    gated_raw = (clean * gain).astype(np.float32)

    if normalize_peak:
        abs_sig = np.abs(gated_raw)
        nz = abs_sig[abs_sig > 1e-4]
        # P99.5 normalization + smooth tanh ceiling prevents a single 1ms click from crushing whole-stem SNR
        ref_peak = float(np.percentile(nz, 99.5)) if nz.size >= 256 else (float(np.max(abs_sig)) if abs_sig.size else 0.0)
        if ref_peak > 1e-4:
            # Cap boost to +18 dB so quiet residual stems don't get over-amplified into noise.
            # C^1 soft-knee limiter: 100% linear (zero harmonic distortion) up to 0.80,
            # smooth tanh ceiling up to 0.98 for rare spikes above P99.5.
            scale = min(8.0, 0.88 / ref_peak)
            scaled = gated_raw * scale
            abs_s = np.abs(scaled)
            knee = 0.80
            headroom = 0.18
            audio_norm = np.where(
                abs_s <= knee,
                scaled,
                np.sign(scaled) * (knee + headroom * np.tanh((abs_s - knee) / headroom)),
            ).astype(np.float32)
        else:
            audio_norm = gated_raw
    else:
        audio_norm = gated_raw

    return {
        "audio": audio_norm,
        "gated_raw": gated_raw,
        "rel_db": rel_db,
        "is_silent": False,
        "thresh_boost": thresh_boost,
    }
