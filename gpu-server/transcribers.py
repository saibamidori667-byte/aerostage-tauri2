"""
AeroStage 3D GPU Server — Stage 2 Specialized Per-Instrument High-Precision Transcribers
========================================================================================
Each instrument stem uses its best-in-class model in strict serial GPU relay (peak VRAM < 5 GB):
- Piano:  ByteDance `piano_transcription_inference` (CUDA FP16) -> Basic Pitch -> FFT
- Guitar / Bass / Vocals / Other: YourMT3+ (CUDA FP16) -> Spotify Basic Pitch ONNX -> FFT
- Drums:  Optional DrumSep sub-stem detector -> Multi-Band SFM Adaptive Detector (52–116 dynamic vel)
Every GPU model is deleted and VRAM purged via `release_gpu_memory()` before loading the next stage.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage, signal

from dsp_utils import (
    USE_FP16,
    compute_rms,
    prepare_gated_normalized_stem,
    release_gpu_memory,
    write_stereo_wav,
)
from separators import ENABLE_DRUMSEP, separate_drum_sub_stems

logger = logging.getLogger("aerostage-gpu-server.transcribers")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BP_ONNX = REPO_ROOT / "src-tauri" / "resources" / "models" / "basic_pitch_nmp.onnx"


def _resolve_bp_onnx() -> Path:
    env_p = os.environ.get("AEROSTAGE_BASIC_PITCH_ONNX", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cands = [
        DEFAULT_BP_ONNX,
        Path(__file__).resolve().parent / "basic_pitch_nmp.onnx",
        Path(__file__).resolve().parent.parent / "models" / "basic_pitch_nmp.onnx",
    ]
    # Also auto-discover Windows Tauri AppCache / installed app resource locations
    # so standalone `start_4060.ps1` / `start_4060.bat` always finds Basic Pitch ONNX.
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        la = Path(local_app)
        cands.extend(
            [
                la / "com.aerostage.piano3d" / "basic_pitch_nmp.onnx",
                la / "AeroStage 3D" / "resources" / "models" / "basic_pitch_nmp.onnx",
                la / "Programs" / "AeroStage 3D" / "resources" / "models" / "basic_pitch_nmp.onnx",
            ]
        )
    prog_files = os.environ.get("ProgramFiles", "").strip()
    if prog_files:
        cands.append(Path(prog_files) / "AeroStage 3D" / "resources" / "models" / "basic_pitch_nmp.onnx")

    for cand in cands:
        if cand.is_file():
            return cand
    return DEFAULT_BP_ONNX


BP_ONNX_PATH = _resolve_bp_onnx()

TRANSCRIBER_PREF = os.environ.get("AEROSTAGE_TRANSCRIBER", "auto").strip().lower()
YOURMT3_DIR = os.environ.get("AEROSTAGE_YOURMT3_DIR", "").strip()
YOURMT3_CKPT = os.environ.get("AEROSTAGE_YOURMT3_CKPT", "").strip()
PIANO_CKPT = os.environ.get("AEROSTAGE_PIANO_CKPT", "").strip() or None


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _has_yourmt3() -> bool:
    if YOURMT3_DIR and Path(YOURMT3_DIR).is_dir():
        return True
    return _has_module("mt3_infer") or _has_module("yourmt3")


def _has_dettato() -> bool:
    return _has_module("dettato")


def _has_muscriptor() -> bool:
    return _has_module("muscriptor")


def _bytedance_checkpoint_cached() -> bool:
    if PIANO_CKPT and Path(PIANO_CKPT).is_file():
        return True
    default_path = (
        Path.home()
        / "piano_transcription_inference_data"
        / "note_F1=0.9677_pedal_F1=0.9186.pth"
    )
    return default_path.is_file() and default_path.stat().st_size > 100 * 1024 * 1024


def get_transcriber_capabilities() -> Dict[str, Any]:
    has_bytedance = _has_module("piano_transcription_inference")
    bd_ckpt_ready = _bytedance_checkpoint_cached() if has_bytedance else False
    has_yourmt3 = _has_yourmt3()
    has_bp_onnx = BP_ONNX_PATH.is_file() and _has_module("onnxruntime")
    has_bp_pkg = _has_module("basic_pitch")

    if has_bytedance and TRANSCRIBER_PREF in ("auto", "piano_transcription"):
        piano_model = (
            "ByteDance Piano (CUDA FP32)"
            if bd_ckpt_ready
            else "ByteDance Piano (FP32 · 首次运行自动下载165MB权重)"
        )
    elif has_bp_onnx:
        piano_model = "Basic Pitch ONNX"
    elif has_bp_pkg:
        piano_model = "Basic Pitch"
    else:
        piano_model = "High-Res FFT"

    if has_yourmt3 and TRANSCRIBER_PREF in ("auto", "yourmt3"):
        melodic_model = "YourMT3+ (CUDA FP16)"
    elif has_bp_onnx:
        melodic_model = "Basic Pitch ONNX"
    elif has_bp_pkg:
        melodic_model = "Basic Pitch"
    else:
        melodic_model = "High-Res FFT (兜底)"

    drums_model = (
        "DrumSep + Adaptive Peak"
        if (ENABLE_DRUMSEP and _has_module("audio_separator"))
        else "SFM Multi-Band Adaptive"
    )

    if has_bytedance and has_yourmt3:
        tier = "SOTA"
    elif has_bytedance or has_yourmt3 or has_bp_onnx or has_bp_pkg:
        tier = "hybrid"
    else:
        tier = "fallback"

    summary = f"Piano:{piano_model.split(' ')[0]} | Melodic:{melodic_model.split(' ')[0]} | Drums:{drums_model.split(' ')[0]}"
    has_dettato = _has_dettato()
    has_muscriptor = _has_muscriptor()
    available_wholemix = ["stems_default"]
    if has_dettato:
        available_wholemix.append("dettato_mix")
    if has_yourmt3:
        available_wholemix.append("yourmt3_mix")
    if has_muscriptor:
        available_wholemix.append("muscriptor_mix")
    return {
        "transcriber_model": summary,
        "transcriber_tier": tier,
        "transcriber_models": {
            "piano": piano_model,
            "melodic": melodic_model,
            "drums": drums_model,
            "wholemix": available_wholemix,
        },
        "has_bytedance_piano": has_bytedance,
        "bytedance_checkpoint_ready": bd_ckpt_ready,
        "has_yourmt3": has_yourmt3,
        "has_dettato": has_dettato,
        "has_muscriptor": has_muscriptor,
        "available_wholemix_modes": available_wholemix,
        "has_basic_pitch": has_bp_onnx or has_bp_pkg,
    }


# =============================================================================
# 1. DEDICATED PIANO: BYTEDANCE PIANO TRANSCRIPTION (CUDA FP16)
# =============================================================================
BYTEDANCE_PIANO_URL = (
    "https://zenodo.org/records/4034264/files/"
    "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
)


def _ensure_bytedance_piano_checkpoint() -> Optional[str]:
    """
    On Windows, `piano_transcription_inference` tries to call Linux `wget` CLI to fetch its
    165 MB checkpoint and fails with `'wget' is not recognized`.
    Pre-download cleanly via Python `urllib.request` (honoring HTTP_PROXY/HTTPS_PROXY) into
    `~/piano_transcription_inference_data/note_F1=0.9677_pedal_F1=0.9186.pth`.
    """
    if PIANO_CKPT and Path(PIANO_CKPT).is_file():
        return PIANO_CKPT

    default_path = (
        Path.home()
        / "piano_transcription_inference_data"
        / "note_F1=0.9677_pedal_F1=0.9186.pth"
    )
    if default_path.is_file() and default_path.stat().st_size > 100 * 1024 * 1024:
        return str(default_path)

    try:
        import urllib.request

        default_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = default_path.with_suffix(".pth.part")
        logger.info("正在通过 Python 下载字节钢琴转录权重 (165 MB) -> %s ...", default_path)
        req = urllib.request.Request(
            BYTEDANCE_PIANO_URL, headers={"User-Agent": "AeroStage3D-GPUServer/2.2"}
        )
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(512 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if tmp_path.stat().st_size > 100 * 1024 * 1024:
            os.replace(tmp_path, default_path)
            logger.info("字节钢琴转录权重下载完成: %s", default_path)
            return str(default_path)
        tmp_path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("自动下载字节钢琴权重失败（将自动回退 Basic Pitch）: %s", exc)
    return None


def transcribe_piano_bytedance(mono_44100: np.ndarray) -> Optional[List[Dict[str, Any]]]:
    """
    Runs ByteDance `piano_transcription_inference` (Kong et al., 2021) under CUDA FP16
    with pedal/velocity modeling, then immediately deletes model & purges CUDA VRAM.
    """
    if TRANSCRIBER_PREF not in ("auto", "piano_transcription"):
        return None
    try:
        import torch
        from piano_transcription_inference import PianoTranscription, sample_rate as pt_sr
    except Exception:
        return None

    ckpt_path = _ensure_bytedance_piano_checkpoint()
    if not ckpt_path:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    transcriptor = None
    try:
        clean_mono = np.nan_to_num(mono_44100, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        audio_16k = signal.resample_poly(clean_mono, int(pt_sr), 44100).astype(np.float32)
        audio_16k = np.nan_to_num(audio_16k, nan=0.0, posinf=0.0, neginf=0.0)
        # ByteDance Piano uses ~0.7 GB VRAM in FP32 and runs in ~1.2s on RTX 4060;
        # FP32 avoids torchlibrosa STFT/CRNN FP16 NaN overflow ("cannot convert float NaN to integer").
        transcriptor = PianoTranscription(device=device, checkpoint_path=ckpt_path)
        with torch.inference_mode():
            res = transcriptor.transcribe(audio_16k, midi_path=None)

        notes: List[Dict[str, Any]] = []
        for ev in res.get("est_note_events", []):
            raw_m = float(ev.get("midi_note", float("nan")))
            raw_t0 = float(ev.get("onset_time", float("nan")))
            raw_t1 = float(ev.get("offset_time", float("nan")))
            raw_v = float(ev.get("velocity", 80.0))
            if not (math.isfinite(raw_m) and math.isfinite(raw_t0) and math.isfinite(raw_t1)):
                continue
            if not math.isfinite(raw_v):
                raw_v = 80.0
            midi = int(round(raw_m))
            if 24 <= midi <= 103:
                t0 = max(0.0, raw_t0)
                dur = max(0.040, min(8.0, raw_t1 - t0))
                vel = max(0.24, min(0.98, raw_v / 127.0))
                notes.append(
                    {
                        "midi": midi,
                        "time": round(t0, 4),
                        "duration": round(dur, 4),
                        "velocity": round(vel, 4),
                    }
                )
        notes.sort(key=lambda n: n["time"])
        return notes
    except Exception as exc:
        logger.warning("ByteDance piano_transcription_inference 执行失败，自动回退: %s", exc)
        return None
    finally:
        if transcriptor is not None:
            del transcriptor
        release_gpu_memory()


# =============================================================================
# 2. DEDICATED MELODIC (GUITAR/BASS/VOCALS/OTHER): YOURMT3+ (CUDA FP16)
# =============================================================================
class YourMT3Session:
    """
    Adapter for YourMT3+ (https://github.com/mimbres/YourMT3) running in CUDA FP16.
    Supports either:
      - An installed `yourmt3` package exposing `transcribe_audio(path)` / `YourMT3Wrapper`
      - A local clone pointed to by `AEROSTAGE_YOURMT3_DIR` (+ optional `AEROSTAGE_YOURMT3_CKPT`)
    Gracefully raises ImportError/RuntimeError if unavailable so Basic Pitch fallback runs seamlessly.
    """

    def __init__(self) -> None:
        import torch

        if YOURMT3_DIR and Path(YOURMT3_DIR).is_dir():
            for p in (YOURMT3_DIR, str(Path(YOURMT3_DIR) / "amt" / "src")):
                if p not in sys.path and Path(p).is_dir():
                    sys.path.insert(0, p)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_amp = self.device == "cuda" and USE_FP16
        self._mode = ""
        self._model: Any = None
        self._transcribe_fn: Any = None

        # Path A: official YourMT3 repo (`amt/src/model_helper.py` + `infer.py`)
        try:
            from model_helper import load_model_checkpoint  # type: ignore
            import infer as ymt3_infer  # type: ignore

            ckpt_args = YOURMT3_CKPT.split() if YOURMT3_CKPT else [
                "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops@last.ckpt",
                "-p",
                "2024",
                "-tk",
                "mc13_full_plus_256",
                "-dec",
                "multi-t5",
                "-nl",
                "26",
                "-eh",
                "16",
                "-bd",
                "1",
                "-pr",
                "bf16-mixed" if self.use_amp else "32",
            ]
            self._model = load_model_checkpoint(args=ckpt_args, device=self.device)
            self._transcribe_fn = ymt3_infer.transcribe
            self._mode = "repo"
            return
        except Exception:
            pass

        # Path B: pip-packaged `yourmt3` wrapper if installed
        import yourmt3  # type: ignore

        if hasattr(yourmt3, "YourMT3"):
            self._model = yourmt3.YourMT3(
                checkpoint=YOURMT3_CKPT or None,
                device=self.device,
                fp16=self.use_amp,
            )
            self._mode = "pkg"
            return
        raise RuntimeError("未检测到可用的 YourMT3+ 推理入口或权重")

    def transcribe_stem(
        self,
        mono_44100: np.ndarray,
        min_midi: int,
        max_midi: int,
        max_polyphony: int,
        work_dir: Path,
        tag: str,
    ) -> List[Dict[str, Any]]:
        import torch

        tmp_wav = work_dir / f"ymt3_{tag}.wav"
        stereo = np.stack([mono_44100, mono_44100], axis=0)
        write_stereo_wav(tmp_wav, stereo, 44100)
        try:
            with torch.inference_mode():
                if self._mode == "repo":
                    audio_info = {
                        "filepath": str(tmp_wav),
                        "track_name": tag,
                        "sample_rate": 44100,
                        "duration": float(mono_44100.size) / 44100.0,
                    }
                    if self.use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            midi_path = self._transcribe_fn(self._model, audio_info)
                    else:
                        midi_path = self._transcribe_fn(self._model, audio_info)
                    notes = _read_midi_file_notes(Path(midi_path), min_midi, max_midi)
                else:
                    raw = self._model.transcribe(str(tmp_wav))
                    notes = [
                        {
                            "midi": int(n["midi"]),
                            "time": round(float(n["time"]), 4),
                            "duration": round(max(0.085, min(6.0, float(n["duration"]))), 4),
                            "velocity": round(max(0.28, min(0.96, float(n.get("velocity", 0.78)))), 4),
                        }
                        for n in raw
                        if min_midi <= int(n["midi"]) <= max_midi
                    ]
        finally:
            tmp_wav.unlink(missing_ok=True)

        return _enforce_polyphony(
            suppress_bass_overtone_ghosts(notes) if tag == "bass" else notes,
            max_polyphony,
            prefer_low_fundamental=(tag == "bass"),
        )

    def close(self) -> None:
        self._model = None
        self._transcribe_fn = None
        release_gpu_memory()


def _read_midi_file_notes(midi_path: Path, min_midi: int, max_midi: int) -> List[Dict[str, Any]]:
    """Parses a MIDI file produced by YourMT3+ / external transcribers into NoteEvent dicts."""
    if not midi_path.is_file():
        return []
    try:
        import pretty_midi  # type: ignore

        pm = pretty_midi.PrettyMIDI(str(midi_path))
        notes: List[Dict[str, Any]] = []
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                if min_midi <= n.pitch <= max_midi:
                    dur = max(0.085, min(6.0, float(n.end - n.start)))
                    notes.append(
                        {
                            "midi": int(n.pitch),
                            "time": round(float(n.start), 4),
                            "duration": round(dur, 4),
                            "velocity": round(max(0.28, min(0.96, float(n.velocity) / 127.0)), 4),
                        }
                    )
        notes.sort(key=lambda x: x["time"])
        return notes
    except Exception:
        return []


def suppress_bass_overtone_ghosts(notes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Removes false-positive harmonic overtone ghosts on rich/distorted bass stems BEFORE
    polyphony capping so overtones can NEVER steal slots and kill the real low fundamental:
      - Tier A: Direct 2nd/3rd/4th/5th harmonics (+12, +19, +24, +28 semitones)
      - Tier B: Folded 5th harmonic (+16 semitones, e.g. D2 -> F#3) when clearly softer than root
      - Tier C: Brief weak high-register bleed (diff >= 7 on low fundamental <= 48, dur <= 0.28s,
                vel <= 0.62 and <= 78% of root velocity) — preserves loud bass chords/double-stops!
    """
    if len(notes) <= 1:
        return notes

    kept: List[Dict[str, Any]] = []
    for i, hi in enumerate(notes):
        hi_m = int(hi["midi"])
        hi_t = float(hi["time"])
        hi_d = float(hi["duration"])
        hi_v = float(hi["velocity"])
        is_ghost = False
        for j, lo in enumerate(notes):
            if i == j:
                continue
            lo_m = int(lo["midi"])
            diff = hi_m - lo_m
            if lo_m > 52 or diff <= 0:
                continue
            lo_t = float(lo["time"])
            lo_d = float(lo["duration"])
            lo_v = float(lo["velocity"])
            # Overtone starts near the fundamental attack or rings during the fundamental sustain
            if hi_t < lo_t - 0.060 or hi_t > lo_t + lo_d + 0.030:
                continue
            near_attack = abs(hi_t - lo_t) <= 0.060
            if diff in (12, 19, 24, 28):
                shorter_or_similar = hi_d <= lo_d * 0.88 + 0.09
                not_much_louder = hi_v <= lo_v + (0.12 if near_attack else 0.06)
                if shorter_or_similar and not_much_louder:
                    is_ghost = True
                    break
            elif diff == 16:
                # Folded 5th harmonic (major 10th, e.g. D2=38 -> F#3=54)
                if hi_d <= lo_d * 0.95 + 0.08 and hi_v <= lo_v - 0.05:
                    is_ghost = True
                    break
            elif lo_m <= 48 and diff >= 7:
                # Weak brief bleed/overtone riding on a low fundamental (never touches loud bass chords)
                if hi_d <= 0.28 and hi_v <= 0.62 and (
                    hi_v <= lo_v * 0.78 or (hi_v <= 0.56 and hi_v <= lo_v * 0.88)
                ):
                    is_ghost = True
                    break
        if not is_ghost:
            kept.append(hi)
    return kept


def _enforce_polyphony(
    notes: List[Dict[str, Any]],
    max_polyphony: int,
    prefer_low_fundamental: bool = False,
) -> List[Dict[str, Any]]:
    """
    Salience-ranked polyphony culling (`velocity * duration` + low-fundamental bonus for bass).
    Prevents a weak 100ms overtone/bleed note that arrived 3ms earlier from stealing a slot
    and deleting a loud 1.5s fundamental note!
    """
    if len(notes) <= max_polyphony:
        out = list(notes)
        out.sort(key=lambda n: (float(n["time"]), int(n["midi"])))
        return out

    def _salience(n: Dict[str, Any]) -> float:
        vel = max(0.05, float(n["velocity"]))
        dur = max(0.04, min(1.8, float(n["duration"])))
        score = vel * (0.50 + 0.50 * math.sqrt(dur))
        if prefer_low_fundamental:
            # Strongly favor genuine bass fundamentals (E1..G2) over upper harmonic artifacts
            low_bonus = max(0.0, min(1.0, (56.0 - float(n["midi"])) / 28.0))
            score *= 1.0 + 0.45 * low_bonus
        return score

    ranked = sorted(notes, key=lambda n: (-_salience(n), float(n["time"])))
    filtered: List[Dict[str, Any]] = []
    for n in ranked:
        t0 = float(n["time"])
        t1 = t0 + float(n["duration"])
        # Check concurrency at this note's onset (+20ms) and midpoint so overlapping chords respect cap
        probe_a = min(t1, t0 + 0.025)
        probe_b = t0 + float(n["duration"]) * 0.5
        c_a = sum(
            1
            for prev in filtered
            if float(prev["time"]) <= probe_a and float(prev["time"]) + float(prev["duration"]) > probe_a
        )
        c_b = sum(
            1
            for prev in filtered
            if float(prev["time"]) <= probe_b and float(prev["time"]) + float(prev["duration"]) > probe_b
        )
        if max(c_a, c_b) < max_polyphony:
            filtered.append(n)
    filtered.sort(key=lambda n: (float(n["time"]), int(n["midi"])))
    return filtered


# =============================================================================
# 3. BASIC PITCH ONNX (HYSTERESIS DECODER) + HIGH-RES FFT FALLBACK
# =============================================================================
def _extract_basic_pitch_curve(
    note_frames: np.ndarray,
    contour_frames: Optional[np.ndarray],
    p: int,
    t_start: int,
    t_end: int,
    frame_sec: float,
    peak_vel: float,
) -> Optional[List[List[float]]]:
    """
    Extracts compact RipX-style continuous pitch/amplitude ribbon `[[dt, semitone_offset, amp], ...]`
    from Basic Pitch's 264-bin fine contour matrix (3 bins/semitone) + note activation envelope.
    """
    n_len = t_end - t_start
    if n_len < 3:
        return None

    inv_peak = 1.0 / max(0.15, float(peak_vel))
    raw_amp = np.clip(note_frames[t_start:t_end, p] * inv_peak, 0.18, 1.0).astype(np.float32)
    raw_off = np.zeros(n_len, dtype=np.float32)

    if contour_frames is not None and contour_frames.shape[1] >= 264:
        center = p * 3 + 1
        b_lo = max(0, center - 4)
        b_hi = min(263, center + 4)
        sub = contour_frames[t_start:t_end, b_lo : b_hi + 1].astype(np.float32)
        w = sub * sub
        bins = np.arange(b_lo, b_hi + 1, dtype=np.float32) - float(center)
        den = np.sum(w, axis=1)
        valid = den > 1e-4
        if np.any(valid):
            raw_off[valid] = np.clip((np.sum(w[valid] * bins, axis=1) / den[valid]) / 3.0, -1.25, 1.25)

    # 3-tap smoothing removes 1-frame jitter while preserving 5-7 Hz vibrato & bends
    sm_off = raw_off.copy()
    sm_amp = raw_amp.copy()
    if n_len >= 3:
        sm_off[1:-1] = 0.25 * raw_off[:-2] + 0.50 * raw_off[1:-1] + 0.25 * raw_off[2:]
        sm_amp[1:-1] = 0.25 * raw_amp[:-2] + 0.50 * raw_amp[1:-1] + 0.25 * raw_amp[2:]

    step = max(3, int(math.ceil(n_len / 40.0)))
    idxs = list(range(0, n_len, step))
    if idxs[-1] != n_len - 1 and (n_len - 1 - idxs[-1]) * frame_sec > 0.015:
        idxs.append(n_len - 1)

    return [
        [round(float(i * frame_sec), 3), round(float(sm_off[i]), 3), round(float(sm_amp[i]), 2)]
        for i in idxs
    ]


def attach_audio_envelope_curves(
    notes: List[Dict[str, Any]],
    mono_44100: np.ndarray,
    sr: int = 44100,
) -> List[Dict[str, Any]]:
    """
    Attaches real stem-derived amplitude breathing + micro-pitch contour curves to notes
    produced by transcribers that don't emit Basic Pitch's contour matrix (e.g., ByteDance Piano, YourMT3+).
    """
    if not notes or mono_44100.size < 2048:
        return notes
    missing = [n for n in notes if not n.get("pitch_curve")]
    if not missing:
        return notes

    hop = 1024  # ~23.2 ms
    win = 2048
    n_frames = max(1, (mono_44100.size - win) // hop + 1)
    # Fast RMS envelope per hop frame
    clean_mono = np.nan_to_num(mono_44100, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    strided = np.lib.stride_tricks.sliding_window_view(clean_mono, win)[::hop]
    rms_env = np.sqrt(np.mean(strided.astype(np.float32) ** 2, axis=1) + 1e-10)
    frame_sec = hop / float(sr)

    for n in missing:
        t0 = float(n["time"])
        dur = float(n["duration"])
        if not (math.isfinite(t0) and math.isfinite(dur)) or dur < 0.06:
            continue
        f0 = max(0, min(n_frames - 1, int(t0 / frame_sec)))
        f1 = max(f0 + 2, min(n_frames, int((t0 + dur) / frame_sec) + 1))
        seg = rms_env[f0:f1]
        pk = float(np.max(seg)) if seg.size else 1.0
        norm = np.clip(seg / max(1e-5, pk), 0.18, 1.0)
        step = max(1, int(math.ceil(norm.size / 32.0)))
        idxs = list(range(0, norm.size, step))
        if idxs[-1] != norm.size - 1:
            idxs.append(norm.size - 1)
        curve = [
            [
                round(min(dur, float(i * frame_sec)), 3),
                0.0,
                round(float(norm[i]), 2),
            ]
            for i in idxs
        ]
        n["pitch_curve"] = curve
    return notes


def decode_basic_pitch_posteriorgrams(
    note_frames: np.ndarray,
    onset_frames: np.ndarray,
    contour_frames: Optional[np.ndarray],
    frame_sec: float,
    min_midi: int,
    max_midi: int,
    onset_thresh: float,
    frame_thresh: float,
    max_polyphony: int,
    piano_strict_onset: bool = False,
    is_bass: bool = False,
) -> List[Dict[str, Any]]:
    n_frames = note_frames.shape[0]
    if n_frames < 4:
        return []

    p_min = max(0, min(87, min_midi - 21))
    p_max = max(0, min(87, max_midi - 21))
    # Piano rapid repeated strikes (e.g. Rush E) need short minimum duration (~46ms) and strict onset splitting
    min_note_frames = 4 if piano_strict_onset else 8
    energy_tol = 4 if piano_strict_onset else 6
    sustain_thresh = max(0.16, frame_thresh * 0.72)

    used = np.zeros((n_frames, 88), dtype=bool)
    notes: List[Dict[str, Any]] = []

    for p in range(p_min, p_max + 1):
        t = 1
        while t + 1 < n_frames:
            ov = float(onset_frames[t, p])
            if (
                ov < onset_thresh
                or ov < float(onset_frames[t - 1, p])
                or ov < float(onset_frames[t + 1, p])
                or used[t, p]
            ):
                t += 1
                continue
            end = t + 1
            misses = 0
            peak_vel = max(ov, float(note_frames[t, p]))
            re_thresh = min(0.82, onset_thresh * 1.05) if piano_strict_onset else min(0.90, onset_thresh * 1.25)
            while end < n_frames:
                cur_on = float(onset_frames[end, p])
                if piano_strict_onset:
                    is_re_peak = (
                        end > t + 3
                        and cur_on >= re_thresh
                        and cur_on >= float(onset_frames[end - 1, p])
                        and (end + 1 >= n_frames or cur_on >= float(onset_frames[end + 1, p]))
                    )
                    if is_re_peak:
                        break
                elif (
                    end > t + 7
                    and cur_on >= re_thresh
                    and cur_on >= float(onset_frames[end - 1, p])
                    and float(note_frames[end - 1, p]) < sustain_thresh * 1.15
                ):
                    break
                nv = float(note_frames[end, p])
                if nv >= sustain_thresh:
                    if nv > peak_vel:
                        peak_vel = nv
                    misses = 0
                else:
                    misses += 1
                    if misses > energy_tol:
                        break
                end += 1
            clean_end = max(t + 1, end - misses)
            if clean_end - t >= min_note_frames:
                used[t:clean_end, p] = True
                curve = _extract_basic_pitch_curve(
                    note_frames, contour_frames, p, t, clean_end, frame_sec, peak_vel
                )
                item: Dict[str, Any] = {
                    "midi": int(p + 21),
                    "time": round(float(t * frame_sec), 4),
                    "duration": round(min(6.0, float((clean_end - t) * frame_sec)), 4),
                    "velocity": round(max(0.32, min(0.96, peak_vel)), 4),
                }
                if curve:
                    item["pitch_curve"] = curve
                notes.append(item)
            t = max(t + 1, clean_end)

    legato_thresh = min(0.82, frame_thresh + 0.09)
    for p in range(p_min, p_max + 1):
        t = 0
        while t < n_frames:
            if used[t, p] or float(note_frames[t, p]) < legato_thresh:
                t += 1
                continue
            end = t + 1
            misses = 0
            peak_vel = float(note_frames[t, p])
            while end < n_frames and not used[end, p]:
                if piano_strict_onset and end > t + 3:
                    cur_on = float(onset_frames[end, p])
                    if (
                        cur_on >= onset_thresh
                        and cur_on >= float(onset_frames[end - 1, p])
                        and (end + 1 >= n_frames or cur_on >= float(onset_frames[end + 1, p]))
                    ):
                        break
                nv = float(note_frames[end, p])
                if nv >= sustain_thresh:
                    if nv > peak_vel:
                        peak_vel = nv
                    misses = 0
                else:
                    misses += 1
                    if misses > energy_tol:
                        break
                end += 1
            clean_end = max(t + 1, end - misses)
            if clean_end - t >= min_note_frames + 3:
                curve = _extract_basic_pitch_curve(
                    note_frames, contour_frames, p, t, clean_end, frame_sec, peak_vel
                )
                item2: Dict[str, Any] = {
                    "midi": int(p + 21),
                    "time": round(float(t * frame_sec), 4),
                    "duration": round(min(6.0, float((clean_end - t) * frame_sec)), 4),
                    "velocity": round(max(0.30, min(0.94, peak_vel * 0.92)), 4),
                }
                if curve:
                    item2["pitch_curve"] = curve
                notes.append(item2)
            t = max(t + 1, clean_end)

    if is_bass:
        notes = suppress_bass_overtone_ghosts(notes)
    return _enforce_polyphony(notes, max_polyphony, prefer_low_fundamental=is_bass)


class BasicPitchOnnxTranscriber:
    """Runs Spotify Basic Pitch 225KB ONNX directly via ONNX Runtime (CUDA or CPU)."""

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(str(model_path), providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        outputs = self.session.get_outputs()
        idx_88 = [
            (i, o.name)
            for i, o in enumerate(outputs)
            if o.name.endswith(":1") or o.name.endswith(":2") or (len(o.shape) == 3 and o.shape[-1] == 88)
        ]
        self.note_idx = next((i for i, n in idx_88 if n.endswith(":1") or "note" in n), 1)
        self.onset_idx = next((i for i, n in idx_88 if n.endswith(":2") or "onset" in n), 0)
        self.contour_idx: Optional[int] = next(
            (
                i
                for i, o in enumerate(outputs)
                if "contour" in o.name or (len(o.shape) == 3 and o.shape[-1] == 264)
            ),
            None,
        )
        if self.contour_idx is None and len(outputs) >= 3:
            self.contour_idx = next(
                (i for i in range(len(outputs)) if i not in (self.note_idx, self.onset_idx)),
                None,
            )

    def transcribe(
        self,
        mono_44100: np.ndarray,
        min_midi: int,
        max_midi: int,
        onset_thresh: float,
        frame_thresh: float,
        max_polyphony: int,
        piano_strict_onset: bool = False,
        is_bass: bool = False,
    ) -> List[Dict[str, Any]]:
        if mono_44100.size < 4096:
            return []
        audio_22k = signal.resample_poly(mono_44100, 1, 2).astype(np.float32)

        win_samples = 43844
        hop_frames = 172
        overlap_frames = 30
        half_ov = overlap_frames // 2
        valid_frames = hop_frames - overlap_frames  # 142 interior frames per window
        fft_hop = 256
        # EXACT sample-aligned stride: 142 kept frames * 256 samples/frame = 36,352 samples.
        # Eliminates the previous 188-sample/chunk (+0.52%, ~0.7–1.0s/3min) cumulative timing drift!
        hop_samples = valid_frames * fft_hop
        pad_front = half_ov * fft_hop

        padded = np.pad(audio_22k, (pad_front, win_samples))
        starts = list(range(0, audio_22k.size, hop_samples)) or [0]

        a_chunks: List[np.ndarray] = []
        b_chunks: List[np.ndarray] = []
        contour_chunks: List[np.ndarray] = []

        for b0 in range(0, len(starts), 24):
            batch_starts = starts[b0 : b0 + 24]
            batch = np.zeros((len(batch_starts), win_samples, 1), dtype=np.float32)
            for bi, st in enumerate(batch_starts):
                seg = padded[st : st + win_samples]
                batch[bi, : seg.size, 0] = seg
            outs = self.session.run(None, {self.input_name: batch})
            raw_a = outs[self.note_idx]
            raw_b = outs[self.onset_idx]
            a_chunks.append(raw_a[:, half_ov : hop_frames - half_ov, :].reshape(-1, 88))
            b_chunks.append(raw_b[:, half_ov : hop_frames - half_ov, :].reshape(-1, 88))
            if self.contour_idx is not None and self.contour_idx < len(outs):
                cf = outs[self.contour_idx]
                if cf.ndim == 3 and cf.shape[-1] == 264:
                    contour_chunks.append(cf[:, half_ov : hop_frames - half_ov, :].reshape(-1, 264))

        all_a = np.concatenate(a_chunks, axis=0)
        all_b = np.concatenate(b_chunks, axis=0)
        all_contours = np.concatenate(contour_chunks, axis=0) if contour_chunks else None
        max_valid = min(all_a.shape[0], int(math.ceil(audio_22k.size / fft_hop)))
        all_a = all_a[:max_valid]
        all_b = all_b[:max_valid]
        # Decide note vs onset orientation using FULL-TRACK activation sum so silent intros never flip outputs!
        sum_a = float(np.sum(all_a))
        sum_b = float(np.sum(all_b))
        swapped = sum_b > 1e-3 and sum_b > sum_a * 1.15
        all_notes, all_onsets = (all_b, all_a) if swapped else (all_a, all_b)
        contours_slice = (
            all_contours[:max_valid]
            if (all_contours is not None and all_contours.shape[0] >= max_valid)
            else None
        )
        return decode_basic_pitch_posteriorgrams(
            all_notes,
            all_onsets,
            contours_slice,
            fft_hop / 22050.0,
            min_midi,
            max_midi,
            onset_thresh,
            frame_thresh,
            max_polyphony,
            piano_strict_onset=piano_strict_onset,
            is_bass=is_bass,
        )


def transcribe_fft_fallback(
    mono_44100: np.ndarray,
    min_midi: int,
    max_midi: int,
    max_polyphony: int,
) -> List[Dict[str, Any]]:
    if mono_44100.size < 8192:
        return []
    sr = 44100.0
    f, times, z = signal.stft(mono_44100, fs=sr, window="hann", nperseg=8192, noverlap=6144)
    mags = np.abs(z)
    min_hz = 440.0 * (2.0 ** ((min_midi - 69.5) / 12.0))
    max_hz = 440.0 * (2.0 ** ((max_midi - 68.5) / 12.0))
    valid_bins = np.where((f >= max(32.0, min_hz)) & (f <= min(4200.0, max_hz)))[0]
    if valid_bins.size == 0:
        return []

    active: Dict[int, List[float]] = {}
    notes: List[Dict[str, Any]] = []
    for fi, t in enumerate(times):
        col = mags[:, fi]
        sub = col[valid_bins]
        thresh = max(float(np.mean(sub)) * 3.8, 0.012)
        cands: Dict[int, float] = {}
        for b in valid_bins:
            if 1 <= b < col.size - 1 and col[b] > thresh and col[b] >= col[b - 1] and col[b] >= col[b + 1]:
                m = int(round(69.0 + 12.0 * math.log2(f[b] / 440.0)))
                if min_midi <= m <= max_midi and col[b] > cands.get(m, 0.0):
                    cands[m] = float(col[b])
        top = sorted(cands.items(), key=lambda x: -x[1])[:max_polyphony]
        frame_set = set()
        for m, v in top:
            frame_set.add(m)
            vel = max(0.32, min(0.95, v / (thresh * 2.8)))
            if m in active:
                active[m][1] = max(active[m][1], vel)
                active[m][2] = 0.0
            else:
                active[m] = [float(t), vel, 0.0]
        for m in list(active.keys()):
            if m not in frame_set:
                active[m][2] += 1.0
                if active[m][2] > 1.0:
                    dur = float(t) - active[m][0]
                    if dur >= 0.09:
                        notes.append(
                            {
                                "midi": m,
                                "time": round(active[m][0], 4),
                                "duration": round(min(4.0, dur), 4),
                                "velocity": round(active[m][1], 4),
                            }
                        )
                    del active[m]
    notes.sort(key=lambda n: n["time"])
    return notes


# =============================================================================
# 4. DRUMS: OPTIONAL DRUMSEP SUB-STEM DETECTOR & SFM MULTI-BAND DETECTOR
# =============================================================================
def _finalize_drum_hits(raw_hits: List[Dict[str, Any]], track_dur: float) -> List[Dict[str, Any]]:
    """
    Shared anti-spam concurrency cap (30ms <= 3) + density ceiling + tiered dynamic velocity mapping:
    - Heavy backbeat pieces (Kick 36 / Snare 38): 75–115 (top accents up to 120)
    - Hi-Hat / Ride / Toms / Crash: 48–96 (top accents up to 108) for crisp groove hierarchy
    """
    if not raw_hits:
        return []

    raw_hits.sort(key=lambda h: -h["prio"])
    kept: List[Dict[str, Any]] = []
    for h in raw_hits:
        if sum(1 for o in kept if abs(o["time"] - h["time"]) <= 0.030) < 3:
            kept.append(h)

    max_hits = max(12, int(math.ceil(max(1.0, track_dur) * 8.5)))
    if len(kept) > max_hits:
        core = [h for h in kept if h["core"]]
        sec = sorted([h for h in kept if not h["core"]], key=lambda x: -x["prio"])
        kept = core + sec[: max(0, max_hits - len(core))]

    strengths = np.array([h["strength"] for h in kept], dtype=np.float32)
    q10 = float(np.percentile(strengths, 10))
    q95 = max(q10 + 1e-4, float(np.percentile(strengths, 95)))
    q995 = max(q95 + 1e-4, float(np.percentile(strengths, 99.5)))

    events: List[Dict[str, Any]] = []
    for h in kept:
        s = float(h["strength"])
        midi = int(h["midi"])
        is_backbeat = midi in (36, 38)
        lo_v, hi_v, top_v = (75.0, 115.0, 120.0) if is_backbeat else (48.0, 96.0, 108.0)
        if s <= q95:
            ratio = max(0.0, min(1.0, (s - q10) / (q95 - q10)))
            midi_vel = lo_v + ratio * (hi_v - lo_v)
        else:
            ratio = max(0.0, min(1.0, (s - q95) / (q995 - q95)))
            midi_vel = hi_v + ratio * (top_v - hi_v)
        events.append(
            {
                "type": h["type"],
                "midi": midi,
                "time": round(float(h["time"]), 4),
                "duration": round(float(h["duration"]), 4),
                "velocity": round(max(46.0, min(120.0, midi_vel)) / 127.0, 4),
            }
        )
    events.sort(key=lambda e: e["time"])
    return events


def extract_drums_from_sub_stems(sub_stems: Dict[str, np.ndarray], sr: int = 44100) -> List[Dict[str, Any]]:
    """High-precision per-piece onset detector when DrumSep has isolated individual drum kit stems."""
    piece_cfg = {
        "kick": (36, 0.18, 0.095, 1.95, True, 1.38),
        "snare": (38, 0.16, 0.105, 2.00, True, 1.30),
        "hihat": (42, 0.10, 0.095, 2.15, False, 0.90),
        "tom_low": (43, 0.20, 0.190, 2.15, False, 0.92),
        "ride": (51, 0.22, 0.220, 2.40, False, 0.80),
        "crash": (49, 0.34, 0.700, 2.45, False, 1.02),
    }
    fft_size, hop = 2048, 512
    frame_sec = hop / float(sr)
    raw_hits: List[Dict[str, Any]] = []
    max_dur = 1.0

    for piece, mono in sub_stems.items():
        if piece not in piece_cfg or mono.size < fft_size or compute_rms(mono) < 3e-4:
            continue
        max_dur = max(max_dur, mono.size / float(sr))
        midi, dur, cd, k_std, is_core, prio_w = piece_cfg[piece]
        _, _, z = signal.stft(mono, fs=sr, window="hann", nperseg=fft_size, noverlap=fft_size - hop, boundary=None)
        mags = np.abs(z) * (fft_size / 2.0)
        flux = np.sum(np.maximum(0.0, np.diff(mags, axis=1, prepend=mags[:, :1])), axis=0)
        flux[0] = 0.0
        pos = flux[flux > 0.0]
        if pos.size < 4:
            continue
        p75 = float(np.percentile(pos, 75))
        p95 = max(1e-3, float(np.percentile(pos, 95)))
        gf = max(p75 * 1.50, p95 * 0.30, 4.0)
        mean = ndimage.uniform_filter1d(flux.astype(np.float64), size=71, mode="nearest")
        mean_sq = ndimage.uniform_filter1d(flux.astype(np.float64) ** 2, size=71, mode="nearest")
        std = np.sqrt(np.maximum(0.0, mean_sq - mean * mean))
        th_arr = np.maximum(mean + k_std * std, gf)

        last_t = -10.0
        for fi in range(1, flux.size - 1):
            v = float(flux[fi])
            t = fi * frame_sec
            if v > float(th_arr[fi]) and v >= float(flux[fi - 1]) and v >= float(flux[fi + 1]) and (t - last_t) >= cd:
                raw_hits.append(
                    {
                        "type": piece,
                        "midi": midi,
                        "time": t,
                        "duration": dur,
                        "strength": v / p95,
                        "prio": (v / float(th_arr[fi])) * prio_w,
                        "core": is_core,
                    }
                )
                last_t = t

    return _finalize_drum_hits(raw_hits, max_dur)


def _spectral_flatness_band(mags: np.ndarray, b_lo: int, b_hi: int) -> np.ndarray:
    sub = (mags[b_lo : b_hi + 1, :].astype(np.float64) ** 2) + 1e-12
    arith = np.mean(sub, axis=0)
    geom = np.exp(np.mean(np.log(sub), axis=0))
    return np.clip(np.where(arith > 1e-11, geom / arith, 0.0), 0.0, 1.0).astype(np.float32)


def extract_drum_events_sfm(drums_mono: np.ndarray, sr: int = 44100) -> List[Dict[str, Any]]:
    """Anti-spam SFM-filtered multi-band adaptive drum detector with 52–116 quantile dynamic velocities."""
    if drums_mono.size < 2048 or compute_rms(drums_mono) < 2e-4:
        return []

    fft_size, hop = 2048, 512
    _, _, z = signal.stft(drums_mono, fs=sr, window="hann", nperseg=fft_size, noverlap=fft_size - hop, boundary=None)
    mags = np.abs(z) * (fft_size / 2.0)
    num_frames = mags.shape[1]
    if num_frames < 5:
        return []

    bin_hz = sr / float(fft_size)
    half = mags.shape[0]
    hz_to_bin = lambda hz: max(1, min(half - 1, int(round(hz / bin_hz))))

    kick_lo, kick_hi = hz_to_bin(35.0), hz_to_bin(125.0)
    ltom_lo, ltom_hi = hz_to_bin(125.0), hz_to_bin(220.0)
    snare_b_lo, snare_b_hi = hz_to_bin(180.0), hz_to_bin(850.0)
    htom_lo, htom_hi = hz_to_bin(220.0), hz_to_bin(480.0)
    crack_lo, crack_hi = hz_to_bin(1800.0), hz_to_bin(5500.0)
    ride_lo, ride_hi = hz_to_bin(3400.0), hz_to_bin(6500.0)
    hat_lo, hat_hi = hz_to_bin(6800.0), hz_to_bin(16000.0)

    diff = np.maximum(0.0, np.diff(mags, axis=1, prepend=mags[:, :1]))

    def band_fe(lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray]:
        return np.sum(diff[lo : hi + 1, :], axis=0), np.sum(mags[lo : hi + 1, :], axis=0)

    kf, ke = band_fe(kick_lo, kick_hi)
    ltf, lte = band_fe(ltom_lo, ltom_hi)
    sbf, sbe = band_fe(snare_b_lo, snare_b_hi)
    htf, hte = band_fe(htom_lo, htom_hi)
    crf, cre = band_fe(crack_lo, crack_hi)
    rf, re = band_fe(ride_lo, ride_hi)
    hf, he = band_fe(hat_lo, hat_hi)

    snare_f = np.where((crf > 2.2) & (sbf > 2.0) & (crf >= sbf * 0.20), sbf * 0.45 + crf * 0.70, 0.0)
    crash_f = np.where((rf > 6.5) & (hf > 6.5), rf + hf, 0.0)

    flux = np.stack([kf, ltf, snare_f, htf, hf, rf, crash_f], axis=0).astype(np.float32)
    flux[:, 0] = 0.0
    band_e = np.stack([ke, lte, sbe + cre, hte, he, re, re + he], axis=0).astype(np.float32)

    sfm_snare = _spectral_flatness_band(mags, crack_lo, crack_hi)
    sfm_hat = _spectral_flatness_band(mags, hat_lo, hat_hi)
    sfm_tom = _spectral_flatness_band(mags, ltom_lo, htom_hi)

    min_abs = [4.5, 6.5, 8.0, 6.5, 5.6, 8.2, 20.0]
    p95_ratios = [0.30, 0.38, 0.42, 0.38, 0.35, 0.45, 0.64]
    cooldowns = [0.095, 0.190, 0.105, 0.190, 0.095, 0.220, 0.700]
    std_mult = [2.05, 2.35, 2.40, 2.35, 2.30, 2.55, 2.65]

    p95_flux = np.ones(7, dtype=np.float32)
    local_th = np.zeros_like(flux)
    for c in range(7):
        pos_vals = flux[c][flux[c] > 0.0]
        if pos_vals.size == 0:
            local_th[c] = float("inf")
            continue
        p75 = float(np.percentile(pos_vals, 75))
        p95 = max(1e-3, float(np.percentile(pos_vals, 95)))
        p95_flux[c] = p95
        gf = max(p75 * 1.55, p95 * p95_ratios[c], min_abs[c])
        mean = ndimage.uniform_filter1d(flux[c].astype(np.float64), size=71, mode="nearest")
        mean_sq = ndimage.uniform_filter1d((flux[c].astype(np.float64)) ** 2, size=71, mode="nearest")
        std = np.sqrt(np.maximum(0.0, mean_sq - mean * mean))
        local_th[c] = np.maximum(mean + std_mult[c] * std, gf).astype(np.float32)

    frame_sec = hop / float(sr)
    last_t = [-10.0] * 7
    raw_hits: List[Dict[str, Any]] = []

    for fi in range(1, num_frames - 1):
        t = fi * frame_sec
        kicked = snared = crashed = False

        def is_pk(c: int) -> bool:
            v = flux[c, fi]
            return v > 0.0 and v >= flux[c, fi - 1] and v >= flux[c, fi + 1]

        if is_pk(0) and t - last_t[0] >= cooldowns[0]:
            v, th = float(flux[0, fi]), float(local_th[0, fi])
            if v > th and (v / (float(band_e[0, fi]) + 1e-4)) >= 0.20:
                raw_hits.append(
                    {"type": "kick", "midi": 36, "time": t, "duration": 0.18, "strength": v / p95_flux[0], "prio": (v / th) * 1.32, "core": True}
                )
                last_t[0] = t
                kicked = True

        if is_pk(2) and t - last_t[2] >= cooldowns[2]:
            v, th = float(flux[2, fi]), float(local_th[2, fi])
            sfm = float(sfm_snare[fi])
            if v > th and 0.22 <= sfm <= 0.82 and (v / (float(band_e[2, fi]) + 1e-4)) >= 0.26:
                raw_hits.append(
                    {"type": "snare", "midi": 38, "time": t, "duration": 0.16, "strength": v / p95_flux[2], "prio": (v / th) * 1.25, "core": True}
                )
                last_t[2] = t
                snared = True

        if not kicked and is_pk(1) and t - last_t[1] >= cooldowns[1] and t - last_t[0] >= 0.035:
            v, th = float(flux[1, fi]), float(local_th[1, fi])
            if v > th and v > float(flux[0, fi]) * 1.15 and float(sfm_tom[fi]) <= 0.46 and (v / (float(band_e[1, fi]) + 1e-4)) >= 0.30:
                raw_hits.append(
                    {"type": "tom_low", "midi": 43, "time": t, "duration": 0.20, "strength": v / p95_flux[1], "prio": (v / th) * 0.90, "core": False}
                )
                last_t[1] = t

        if not snared and is_pk(3) and t - last_t[3] >= cooldowns[3] and t - last_t[2] >= 0.035:
            v, th = float(flux[3, fi]), float(local_th[3, fi])
            if v > th and float(sfm_tom[fi]) <= 0.45 and float(sfm_snare[fi]) < 0.20 and (v / (float(band_e[3, fi]) + 1e-4)) >= 0.30:
                raw_hits.append(
                    {"type": "tom_high", "midi": 48, "time": t, "duration": 0.18, "strength": v / p95_flux[3], "prio": (v / th) * 0.88, "core": False}
                )
                last_t[3] = t

        if is_pk(6) and t - last_t[6] >= cooldowns[6]:
            v, th = float(flux[6, fi]), float(local_th[6, fi])
            if v > th * 1.50 and v > float(p95_flux[6]) * 0.85 and float(sfm_hat[fi]) >= 0.24 and (v / (float(band_e[6, fi]) + 1e-4)) >= 0.32:
                raw_hits.append(
                    {"type": "crash", "midi": 49, "time": t, "duration": 0.34, "strength": v / p95_flux[6], "prio": (v / th) * 1.05, "core": False}
                )
                last_t[6] = last_t[4] = last_t[5] = t
                crashed = True

        if not crashed and is_pk(4) and t - last_t[4] >= cooldowns[4]:
            v, th = float(flux[4, fi]), float(local_th[4, fi])
            if v > th and float(sfm_hat[fi]) >= 0.20 and (v / (float(band_e[4, fi]) + 1e-4)) >= 0.28:
                raw_hits.append(
                    {"type": "hihat", "midi": 42, "time": t, "duration": 0.10, "strength": v / p95_flux[4], "prio": (v / th) * 0.90, "core": False}
                )
                last_t[4] = t

        if not crashed and is_pk(5) and t - last_t[5] >= cooldowns[5] and t - last_t[4] >= 0.035:
            v, th = float(flux[5, fi]), float(local_th[5, fi])
            if v > th and v > float(flux[4, fi]) * 1.35 and float(sfm_snare[fi]) >= 0.20 and (v / (float(band_e[5, fi]) + 1e-4)) >= 0.30:
                raw_hits.append(
                    {"type": "ride", "midi": 51, "time": t, "duration": 0.22, "strength": v / p95_flux[5], "prio": (v / th) * 0.80, "core": False}
                )
                last_t[5] = t

    return _finalize_drum_hits(raw_hits, drums_mono.size / float(sr))


def extract_ripx_partials_for_stem(
    mono_44100: np.ndarray,
    inst_name: str,
    min_midi: float,
    max_midi: float,
    max_partials_per_frame: int = 7,
    sr: int = 44100,
) -> List[Dict[str, Any]]:
    """
    Fast vectorized STFT multi-peak harmonic partial tracker producing dense, unquantized
    RipX-style continuous ribbons whose brightness scales with real local loudness.
    Completely separate from the clean MIDI export layer!
    """
    n_fft = 4096
    hop = 2048  # ~46.4ms
    if mono_44100.size < n_fft:
        return []
    clean_mono = np.nan_to_num(mono_44100, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    freqs, times, z = signal.stft(
        clean_mono, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None
    )
    mags = np.nan_to_num(np.abs(z), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if mags.size == 0:
        return []

    bin_hz = sr / float(n_fft)
    min_hz = 440.0 * (2.0 ** ((min_midi - 69.5) / 12.0))
    max_hz = 440.0 * (2.0 ** ((max_midi - 68.5) / 12.0))
    b_lo = max(2, int(math.floor(min_hz / bin_hz)))
    b_hi = min(mags.shape[0] - 2, int(math.ceil(max_hz / bin_hz)))
    if b_lo >= b_hi:
        return []

    band = mags[b_lo : b_hi + 1, :]
    global_peak = float(np.max(band)) if band.size else 0.0
    if not math.isfinite(global_peak) or global_peak < 1e-4:
        return []
    abs_floor = global_peak * 0.022
    inv_peak = 1.0 / global_peak

    # Vectorized local-maximum mask across all frames
    is_pk = (band >= mags[b_lo - 1 : b_hi, :]) & (band >= mags[b_lo + 1 : b_hi + 2, :])
    frame_max = np.max(band, axis=0, keepdims=True)
    is_pk &= band > np.maximum(frame_max * 0.06, abs_floor)

    active: List[Dict[str, Any]] = []
    finished: List[Dict[str, Any]] = []
    frame_sec = hop / float(sr)
    is_other = inst_name == "other"
    max_track_hz = 6000.0 if is_other else 4600.0
    max_glide_jump = 1.35 if is_other else 0.58

    def _flush(tr: Dict[str, Any]) -> None:
        pts = tr["pts"]
        dur = min(12.0, tr["last_t"] - tr["t_start"] + frame_sec)
        if len(pts) >= 2 and dur >= 0.08 and tr["peak_amp"] >= 0.04:
            pitches = [p[1] for p in pts]
            mean_m = sum(pitches) / len(pitches)
            pitch_span = max(pitches) - min(pitches)
            step = max(1, int(math.ceil(len(pts) / 42.0)))
            c = pts[::step]
            if c[-1][0] < pts[-1][0] - 0.01:
                c.append(pts[-1])
            if is_other:
                # Continuous sirens / pitch sweeps (>= 1.2 semitones) ALWAYS route to `synth`!
                routed = "synth" if (pitch_span >= 1.2 or dur < 0.45) else "strings"
            else:
                routed = inst_name
            finished.append(
                {
                    "inst": routed,
                    "t": round(tr["t_start"], 3),
                    "d": round(dur, 3),
                    "m": round(mean_m, 2),
                    "v": round(float(tr["peak_amp"] ** 0.58), 2),
                    "c": c,
                }
            )

    for fi in range(band.shape[1]):
        t = float(times[fi])
        pk_rel = np.nonzero(is_pk[:, fi])[0]
        peaks: List[Tuple[float, float]] = []
        if pk_rel.size > 0:
            vals = band[pk_rel, fi]
            if pk_rel.size > max_partials_per_frame:
                top_i = np.argpartition(vals, -max_partials_per_frame)[-max_partials_per_frame:]
                pk_rel = pk_rel[top_i]
            for rel_b in pk_rel:
                b = int(b_lo + rel_b)
                y0 = float(mags[b - 1, fi])
                y1 = float(mags[b, fi])
                y2 = float(mags[b + 1, fi])
                denom = y0 - 2.0 * y1 + y2
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-6 else 0.0
                hz = (b + delta) * bin_hz
                if 30.0 <= hz <= max_track_hz:
                    midi = 69.0 + 12.0 * math.log2(hz / 440.0)
                    if min_midi <= midi <= max_midi:
                        peaks.append((midi, y1))
            peaks.sort(key=lambda x: -x[1])

        used = [False] * len(peaks)
        for tr in active:
            best_i = -1
            best_d = max_glide_jump
            # Velocity-assisted prediction keeps rapid siren/glissando sweeps chained cleanly
            pred_m = tr["last_m"] + (0.5 * tr.get("slope", 0.0) if is_other else 0.0)
            for pi, (pm, _) in enumerate(peaks):
                if used[pi]:
                    continue
                d = min(abs(pm - tr["last_m"]), abs(pm - pred_m))
                if d < best_d:
                    best_d = d
                    best_i = pi
            if best_i >= 0:
                used[best_i] = True
                pm, pv = peaks[best_i]
                na = max(0.0, min(1.0, pv * inv_peak))
                loud = max(0.08, min(1.0, na ** 0.58))
                tr["pts"].append([round(t - tr["t_start"], 3), round(pm, 2), round(loud, 2)])
                tr["slope"] = max(-1.2, min(1.2, pm - tr["last_m"]))
                tr["last_m"] = pm
                tr["last_t"] = t
                if na > tr["peak_amp"]:
                    tr["peak_amp"] = na
                tr["misses"] = 0
            else:
                tr["misses"] += 1

        next_active: List[Dict[str, Any]] = []
        for tr in active:
            if tr["misses"] > 1 or (tr["last_t"] - tr["t_start"]) > 10.0:
                _flush(tr)
            else:
                next_active.append(tr)
        active = next_active

        for pi, (pm, pv) in enumerate(peaks):
            if used[pi]:
                continue
            na = max(0.0, min(1.0, pv * inv_peak))
            loud = max(0.08, min(1.0, na ** 0.58))
            active.append(
                {
                    "t_start": t,
                    "last_t": t,
                    "last_m": pm,
                    "slope": 0.0,
                    "peak_amp": na,
                    "misses": 0,
                    "pts": [[0.0, round(pm, 2), round(loud, 2)]],
                }
            )

    for tr in active:
        _flush(tr)
    return finished


def extract_all_ripx_partials(
    g_piano: Dict[str, Any],
    g_guitar: Dict[str, Any],
    g_bass: Dict[str, Any],
    g_vocals: Dict[str, Any],
    g_other: Dict[str, Any],
) -> List[Dict[str, Any]]:
    all_p: List[Dict[str, Any]] = []
    specs = (
        (g_vocals, "vocals", 45.0, 92.0, 5),
        (g_guitar, "guitar", 36.0, 90.0, 7),
        (g_piano, "piano", 33.0, 98.0, 7),
        (g_bass, "bass", 28.0, 62.0, 4),
        (g_other, "other", 32.0, 108.0, 8),
    )
    for g, name, lo, hi, k in specs:
        if not g["is_silent"] and g["gated_raw"].size >= 4096:
            all_p.extend(extract_ripx_partials_for_stem(g["gated_raw"], name, lo, hi, k))
    if len(all_p) > 2800:
        all_p.sort(key=lambda p: -(p["v"] * math.sqrt(max(0.05, p["d"]))))
        all_p = all_p[:2800]
    all_p.sort(key=lambda p: p["t"])
    return all_p


# =============================================================================
# 5. STAGE 2 SERIAL RELAY ORCHESTRATOR
# =============================================================================
def run_stage2_transcription(
    mix_rms: float,
    stems: Dict[str, np.ndarray],
    work_dir: Path,
    on_progress: Callable[[float, str], None],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], List[str], Dict[str, Any]]:
    """
    Runs Stage 2 strictly serialized on GPU (clearing VRAM after every model):
      2A: Piano -> ByteDance piano_transcription_inference (CUDA FP16) -> release VRAM
      2B: Guitar/Bass/Vocals/Other -> YourMT3+ (CUDA FP16) [or Basic Pitch ONNX] -> release VRAM
      2C: Drums -> Optional DrumSep sub-stem detector [or SFM adaptive detector] -> release VRAM
    Returns (raw_tracks_dict, gated_raw_monos_for_dedup, used_model_tags).
    """
    mono = {k: 0.5 * (v[0] + v[1]) for k, v in stems.items()}

    # Active-window P95 RMS gate (-26 dB instruments / -22.5 dB vocals) + peak norm + dynamic noise gate
    # Use -42 dB frame gate for piano so quiet intro/verse piano isn't chopped by loud chorus drops!
    g_piano = prepare_gated_normalized_stem(
        mono["piano"], mix_rms, -26.0, normalize_peak=True, frame_gate_db=-42.0, allow_short_solo=True
    )
    g_guitar = prepare_gated_normalized_stem(
        mono["guitar"], mix_rms, -26.0, normalize_peak=True, frame_gate_db=-34.0, allow_short_solo=True
    )
    g_bass = prepare_gated_normalized_stem(
        mono["bass"], mix_rms, -26.0, normalize_peak=True, allow_short_solo=True
    )
    g_vocals = prepare_gated_normalized_stem(
        mono["vocals"], mix_rms, -22.5, normalize_peak=True, allow_short_solo=False
    )
    g_other = prepare_gated_normalized_stem(
        mono["other"], mix_rms, -26.0, normalize_peak=True, allow_short_solo=True
    )
    g_drums = prepare_gated_normalized_stem(
        mono["drums"], mix_rms, -26.0, normalize_peak=False, allow_short_solo=True
    )

    logger.info(
        "Stem P95 active RMS (dB): drums=%.1f%s | bass=%.1f%s | guitar=%.1f%s | piano=%.1f%s | vocals=%.1f%s | other=%.1f%s",
        g_drums["rel_db"], "(GATED)" if g_drums["is_silent"] else "",
        g_bass["rel_db"], "(GATED)" if g_bass["is_silent"] else "",
        g_guitar["rel_db"], "(GATED)" if g_guitar["is_silent"] else "",
        g_piano["rel_db"], "(GATED)" if g_piano["is_silent"] else "",
        g_vocals["rel_db"], "(GATED)" if g_vocals["is_silent"] else "",
        g_other["rel_db"], "(GATED)" if g_other["is_silent"] else "",
    )

    used_tags: List[str] = []

    # -------------------------------------------------------------------------
    # Stage 2A: Dedicated ByteDance Piano Transcription (CUDA FP32 -> free VRAM)
    # -------------------------------------------------------------------------
    piano_raw: Optional[List[Dict[str, Any]]] = None
    if g_piano["is_silent"]:
        piano_raw = []
    else:
        on_progress(0.48, "阶段 2A/4 · 钢琴高精转录（ByteDance Piano CUDA FP32）...")
        piano_raw = transcribe_piano_bytedance(g_piano["audio"])
        if piano_raw is not None:
            used_tags.append("ByteDance Piano")
        release_gpu_memory()

    # -------------------------------------------------------------------------
    # Stage 2B: YourMT3+ (CUDA FP16) for Guitar/Bass/Vocals/Other -> Basic Pitch fallback
    # -------------------------------------------------------------------------
    ymt3: Optional[YourMT3Session] = None
    if TRANSCRIBER_PREF in ("auto", "yourmt3") and _has_yourmt3():
        try:
            on_progress(0.56, "阶段 2B/4 · YourMT3+ 多乐器抗失真高精转录（CUDA FP16）...")
            ymt3 = YourMT3Session()
            used_tags.append("YourMT3+")
        except Exception as exc:
            logger.warning("YourMT3+ 未就绪，优雅回退至 Basic Pitch: %s", exc)
            release_gpu_memory()
            ymt3 = None

    bp: Optional[BasicPitchOnnxTranscriber] = None
    if ymt3 is None and BP_ONNX_PATH.is_file():
        try:
            on_progress(0.58, "阶段 2B/4 · Basic Pitch 神经网络多乐器转录...")
            bp = BasicPitchOnnxTranscriber(BP_ONNX_PATH)
            used_tags.append("BasicPitch")
        except Exception as exc:
            logger.warning("Basic Pitch ONNX 加载失败，回退高分辨率 FFT: %s", exc)

    def tr_melodic(
        g: Dict[str, Any],
        tag: str,
        min_m: int,
        max_m: int,
        base_on: float,
        base_fr: float,
        poly: int,
        piano_strict: bool = False,
    ) -> List[Dict[str, Any]]:
        if g["is_silent"] or g["audio"].size < 4096:
            return []
        if ymt3 is not None and not piano_strict:
            try:
                return ymt3.transcribe_stem(g["audio"], min_m, max_m, poly, work_dir, tag)
            except Exception as exc:
                logger.warning("YourMT3+ 轨 %s 失败，尝试回退: %s", tag, exc)
        if bp is not None:
            return bp.transcribe(
                g["audio"],
                min_m,
                max_m,
                min(0.84, base_on + g["thresh_boost"]),
                min(0.74, base_fr + g["thresh_boost"] * 0.85),
                poly,
                piano_strict_onset=piano_strict,
                is_bass=(tag == "bass"),
            )
        fft_notes = transcribe_fft_fallback(g["audio"], min_m, max_m, poly)
        return suppress_bass_overtone_ghosts(fft_notes) if tag == "bass" else fft_notes

    try:
        if piano_raw is None:
            on_progress(0.56, "阶段 2B/4 · 正在转录钢琴音轨 (1/5)...")
            piano_raw = tr_melodic(g_piano, "piano", 24, 103, 0.40, 0.27, 8, piano_strict=True)

        on_progress(0.60, "阶段 2B/4 · 正在转录电吉他音轨 (2/5 · 含 HPSS 回流谐波)...")
        g_on, g_fr = (0.37, 0.26) if g_guitar["rel_db"] >= -13.0 else (0.49, 0.34)
        guitar_raw = tr_melodic(g_guitar, "guitar", 36, 86, g_on, g_fr, 5)
        on_progress(0.64, "阶段 2B/4 · 正在转录贝斯低音轨 (3/5)...")
        bass_raw = tr_melodic(g_bass, "bass", 28, 60, 0.46, 0.32, 2)

        on_progress(0.68, "阶段 2B/4 · 正在转录人声主旋律 (4/5)...")
        vocals_raw = tr_melodic(g_vocals, "vocals", 48, 88, 0.52, 0.36, 2)
        on_progress(0.72, "阶段 2B/4 · 正在转录弦乐/合成器铺底 (5/5)...")
        other_raw = tr_melodic(g_other, "other", 33, 96, 0.42, 0.30, 6)
    finally:
        if ymt3 is not None:
            ymt3.close()
        del bp
        release_gpu_memory()

    # -------------------------------------------------------------------------
    # Stage 2C: Dedicated Drums (DrumSep -> SFM Multi-Band Adaptive)
    # -------------------------------------------------------------------------
    drums_raw: List[Dict[str, Any]] = []
    drum_stereo_kit: Optional[Dict[str, np.ndarray]] = None
    if not g_drums["is_silent"]:
        sub_stems, drum_stereo_kit = separate_drum_sub_stems(stems["drums"], work_dir, on_progress)
        if sub_stems is not None:
            used_tags.append("DrumSep")
            on_progress(0.80, "阶段 2C/4 · 鼓件子轨精准起音提取与 75–115 重拍动态力度映射...")
            drums_raw = extract_drums_from_sub_stems(sub_stems, 44100)
        else:
            on_progress(0.78, "阶段 2C/4 · 鼓轨 SFM 频谱平坦度防爆检测与 75–115 重拍动态力度映射...")
            drums_raw = extract_drum_events_sfm(g_drums["gated_raw"], 44100)
        release_gpu_memory()

    # Ensure every melodic track (including ByteDance Piano / YourMT3+ / FFT) has RipX breathing ribbons
    attach_audio_envelope_curves(piano_raw, g_piano["audio"])
    attach_audio_envelope_curves(guitar_raw, g_guitar["audio"])
    attach_audio_envelope_curves(bass_raw, g_bass["audio"])
    attach_audio_envelope_curves(vocals_raw, g_vocals["audio"])
    attach_audio_envelope_curves(other_raw, g_other["audio"])

    # Dense unquantized RipX harmonic partial layer (decoupled from clean MIDI export!)
    on_progress(0.82, "阶段 2D/4 · 提取 RipX 高密度全谐波丝带层（亮度随真实响度渐变）...")
    ripx_partials = extract_all_ripx_partials(g_piano, g_guitar, g_bass, g_vocals, g_other)

    raw_tracks = {
        "piano": piano_raw,
        "guitar": guitar_raw,
        "bass": bass_raw,
        "vocals": vocals_raw,
        "other": other_raw,
        "drums": drums_raw,
    }
    gated_raw_monos = {
        "piano": g_piano["gated_raw"],
        "guitar": g_guitar["gated_raw"],
        "other": g_other["gated_raw"],
    }
    extras = {
        "ripx_partials": ripx_partials,
        "drum_stereo_kit": drum_stereo_kit,
    }
    return raw_tracks, gated_raw_monos, used_tags, extras


# =============================================================================
# 6. SWITCHABLE WHOLE-MIX MULTI-INSTRUMENT TRANSCRIPTION (RTX 4060 CUDA)
#    Supports: Dettato 2.0.1 | YourMT3+ (YPTF.MoE+Multi via mt3-infer) | MuScriptor (CC BY-NC 4.0)
#    Preserves raw unquantized note onset/offset times, GM program numbers, and drum tracks!
# =============================================================================
def map_gm_program_to_aerostage_track(program: int, is_drum: bool, name: str = "") -> str:
    if is_drum:
        return "drums"
    low = (name or "").strip().lower()
    if any(tok in low for tok in ("singing", "vocal", "voice", "choir")):
        return "vocals"
    p = int(program)
    if 0 <= p <= 15:
        return "piano"
    if 16 <= p <= 23:
        return "synth"
    if 24 <= p <= 31:
        return "guitar"
    if 32 <= p <= 39:
        return "bass"
    if 40 <= p <= 51:
        return "strings"
    if 52 <= p <= 55:
        return "vocals"
    if 56 <= p <= 63:
        return "brass"
    if 64 <= p <= 79:
        return "woodwind"
    return "synth"


def map_gm_drum_pitch_to_kind(pitch: int) -> str:
    m = int(pitch)
    if m in (35, 36):
        return "kick"
    if m in (37, 38, 39, 40):
        return "snare"
    return "hihat"


def pretty_midi_to_aerostage_tracks(
    pm: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """
    Converts a multi-instrument `pretty_midi.PrettyMIDI` into AeroStage's 9 tracks
    WITHOUT quantizing or collapsing overlapping same-pitch voices, while preserving
    each note's original GM program number and full per-program GM track summary.
    """
    tracks: Dict[str, List[Dict[str, Any]]] = {
        "piano": [],
        "guitar": [],
        "bass": [],
        "vocals": [],
        "strings": [],
        "brass": [],
        "woodwind": [],
        "synth": [],
        "drums": [],
    }
    gm_summary: List[Dict[str, Any]] = []

    for ins in pm.instruments:
        if not ins.notes:
            continue
        is_drum = bool(ins.is_drum)
        prog = 0 if is_drum else int(ins.program)
        ins_name = str(getattr(ins, "name", "") or "").strip() or (
            "Drums" if is_drum else f"GM {prog}"
        )
        dest = map_gm_program_to_aerostage_track(prog, is_drum, ins_name)
        gm_summary.append(
            {
                "name": ins_name,
                "program": None if is_drum else prog,
                "is_drum": is_drum,
                "aerostage_track": dest,
                "count": len(ins.notes),
            }
        )
        for n in ins.notes:
            t0 = max(0.0, float(n.start))
            dur = max(0.03, float(n.end) - t0)
            vel = max(0.10, min(1.0, float(n.velocity) / 127.0))
            if is_drum:
                tracks["drums"].append(
                    {
                        "type": map_gm_drum_pitch_to_kind(int(n.pitch)),
                        "midi": int(n.pitch),
                        "time": round(t0, 4),
                        "duration": round(max(0.08, min(0.35, dur)), 4),
                        "velocity": round(vel, 3),
                        "gm_program": None,
                        "gm_name": ins_name,
                    }
                )
            else:
                tracks[dest].append(
                    {
                        "midi": int(max(21, min(108, int(n.pitch)))),
                        "time": round(t0, 4),
                        "duration": round(dur, 4),
                        "velocity": round(vel, 3),
                        "gm_program": prog,
                        "gm_name": ins_name,
                        "timbre_hint": dest,
                        "confidence": 0.90,
                    }
                )

    for k in tracks:
        tracks[k].sort(key=lambda ev: (ev["time"], ev["midi"]))
    return tracks, gm_summary


def run_wholemix_transcription(
    decoded_wav: Path,
    mode: str,
    work_dir: Path,
    on_progress: Callable[[float, str], None],
) -> Tuple[Optional[Dict[str, List[Dict[str, Any]]]], Dict[str, Any]]:
    """
    Runs a switchable whole-mix multi-instrument transcription model on RTX 4060 CUDA.
    Preserves raw unquantized timing, GM program numbers, and drum tracks.
    Returns `(tracks_dict_or_None, transcription_report)`.
    """
    import pretty_midi
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    report: Dict[str, Any] = {
        "requested_mode": mode,
        "loaded_model": None,
        "weights": None,
        "device": device,
        "peak_vram_gb": 0.0,
        "raw_unquantized": True,
        "gm_tracks": [],
        "fallback_reasons": [],
        "degraded": False,
    }
    mid_out = work_dir / f"wholemix_{mode}.mid"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        if mode == "dettato_mix":
            on_progress(0.50, "阶段 2/4 · 加载整曲多乐器转录模型 Dettato 2.0 (RTX 4060 CUDA)...")
            from dettato import Dettato

            model = Dettato.from_pretrained(device)
            try:
                on_progress(0.62, "阶段 2/4 · Dettato 整曲推理（原始时间 · 保留重叠双声部与鼓轨）...")
                tr = model.transcribe(str(decoded_wav))
                tr.save_midi(str(mid_out))
                report["loaded_model"] = "Dettato 2.0.1"
                report["weights"] = "huggingface://kobimusic/dettato (~28 MB)"
                report["model_info"] = tr.info
            finally:
                del model
                release_gpu_memory()

        elif mode == "yourmt3_mix":
            on_progress(0.50, "阶段 2/4 · 加载整曲多乐器转录模型 YourMT3+ YPTF.MoE (RTX 4060 CUDA)...")
            import librosa
            from types import MethodType
            from mt3_infer import load_model
            from transformers.cache_utils import DynamicCache, EncoderDecoderCache
            from transformers.models.t5.modeling_t5 import T5LayerCrossAttention, T5LayerSelfAttention

            ckpt_dir = Path(__file__).resolve().parent / "mt3_checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MT3_CHECKPOINT_DIR", str(ckpt_dir))
            model = load_model("yourmt3", device=device)

            # Compat shim for transformers 4.46-4.57 T5Attention requiring cache_position / query_length
            def _ymt3_self_attn(
                self, hidden_states, attention_mask=None, position_bias=None,
                layer_head_mask=None, past_key_value=None, use_cache=False,
                output_attentions=False,
            ):
                past_len = past_key_value[0].shape[-2] if past_key_value is not None else 0
                cache = DynamicCache()
                if past_key_value is not None:
                    cache.update(past_key_value[0], past_key_value[1], 0)
                normed = self.layer_norm(hidden_states)
                q_len = normed.shape[1]
                cpos = torch.arange(past_len, past_len + q_len, device=normed.device)
                attention = self.SelfAttention(
                    normed,
                    mask=attention_mask,
                    position_bias=position_bias,
                    past_key_values=cache if use_cache else None,
                    query_length=past_len + q_len,
                    cache_position=cpos,
                    output_attentions=output_attentions,
                )
                hidden_states = hidden_states + self.dropout(attention[0])
                present = (cache.layers[0].keys, cache.layers[0].values) if use_cache else None
                return (hidden_states, present) + attention[1:]

            def _ymt3_cross_attn(
                self, hidden_states, key_value_states,
                attention_mask=None, position_bias=None, layer_head_mask=None,
                past_key_value=None, use_cache=False, query_length=None,
                output_attentions=False,
            ):
                cross = DynamicCache()
                if past_key_value is not None:
                    cross.update(past_key_value[0], past_key_value[1], 0)
                cache = EncoderDecoderCache(DynamicCache(), cross)
                normed = self.layer_norm(hidden_states)
                q_len = query_length or normed.shape[1]
                cpos = torch.arange(0, normed.shape[1], device=normed.device)
                attention = self.EncDecAttention(
                    normed,
                    key_value_states=key_value_states,
                    mask=attention_mask,
                    position_bias=position_bias,
                    past_key_values=cache if use_cache else None,
                    query_length=q_len,
                    cache_position=cpos,
                    output_attentions=output_attentions,
                )
                hidden_states = hidden_states + self.dropout(attention[0])
                present = (cross.layers[0].keys, cross.layers[0].values) if use_cache else None
                return (hidden_states, present) + attention[1:]

            inner_m = getattr(model, "model", None)
            if inner_m is not None:
                for mod in inner_m.modules():
                    if isinstance(mod, T5LayerSelfAttention):
                        mod.SelfAttention.layer_idx = 0
                        mod.forward = MethodType(_ymt3_self_attn, mod)
                    elif isinstance(mod, T5LayerCrossAttention):
                        mod.EncDecAttention.layer_idx = 0
                        mod.forward = MethodType(_ymt3_cross_attn, mod)

            try:
                on_progress(0.62, "阶段 2/4 · YourMT3+ 整曲推理（保留 GM 乐器号、鼓轨与原始时间）...")
                y16, _ = librosa.load(str(decoded_wav), sr=16000, mono=True)
                midi_obj = model.transcribe(y16.astype(np.float32), sr=16000)
                midi_obj.save(str(mid_out))
                report["loaded_model"] = "YourMT3+ (YPTF.MoE+Multi via mt3-infer)"
                report["weights"] = "mimbres/YourMT3 mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
            finally:
                del model
                release_gpu_memory()

        elif mode == "muscriptor_mix":
            on_progress(0.50, "阶段 2/4 · 加载整曲多乐器转录模型 MuScriptor medium (CC BY-NC 4.0)...")
            from muscriptor import TranscriptionModel

            model = TranscriptionModel.load_model("medium", device=device, dtype="float16" if device == "cuda" else "float32")
            try:
                on_progress(0.62, "阶段 2/4 · MuScriptor medium 整曲推理（保留 GM 乐器号与原始时间）...")
                try:
                    midi_bytes = model.transcribe_and_postprocess(str(decoded_wav), quantize=False)[0]
                except TypeError:
                    midi_bytes = model.transcribe_and_postprocess(str(decoded_wav))[0]
                mid_out.write_bytes(midi_bytes)
                report["loaded_model"] = "MuScriptor medium (CC BY-NC 4.0 non-commercial weights)"
                report["weights"] = "hf://MuScriptor/muscriptor-medium/model.safetensors"
            finally:
                del model
                release_gpu_memory()
        else:
            report["fallback_reasons"].append(f"unknown_mode:{mode}")
            report["degraded"] = True
            return None, report

        if torch.cuda.is_available():
            report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

        pm = pretty_midi.PrettyMIDI(str(mid_out))
        tracks, gm_summary = pretty_midi_to_aerostage_tracks(pm)
        report["gm_tracks"] = gm_summary
        on_progress(0.80, f"阶段 2/4 · {report['loaded_model']} 整曲转录完成（保留原始未量化时间与 {len(gm_summary)} 条 GM 轨）...")
        return tracks, report
    except Exception as exc:
        logger.warning("Whole-mix mode %s failed, falling back to stems_default: %s", mode, exc)
        report["fallback_reasons"].append(f"{mode}_failed:{exc}")
        report["degraded"] = True
        release_gpu_memory()
        return None, report
