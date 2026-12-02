#!/usr/bin/env python3
"""
AeroStage 3D — 商业级高精度音频分轨与扒谱 GPU 服务端（RTX 4060 8GB 专用）
==========================================================================
严格四阶段串行接力（每阶段用完立刻 `del model; gc.collect(); torch.cuda.empty_cache()`，
峰值显存稳控 < 5 GB，绝不 OOM）：
  Stage 1: BS-RoFormer-SW 6轨分离（FP16，未装权重自动降级 htdemucs_6s）+ 鼓→电吉他 HPSS 能量守恒回流
  Stage 2: 专器专用高精扒谱（-26dB 门控 + 峰值归一化 + -35dB 噪声门）
           - 钢琴: 字节 `piano_transcription_inference` (CUDA FP16)
           - 吉他/贝斯/人声/合成器: `YourMT3+` (CUDA FP16) -> 优雅回退 `Basic Pitch`
           - 鼓组: 可选 `DrumSep` 细分 -> SFM 频谱平坦度自适应检测（力度 52–116 分位映射）
  Stage 3: 商业级音乐学后处理
           - 真实 BPM & 拍点网格（`BeatNet` / `librosa.beat.beat_track`）
           - 1/16 音符网格 75% 柔性量化 + 连音合并（100/130ms）+ 50ms 跨轨去重
           - Krumhansl-Schmuckler 调性检测 + 离调短弱毛刺清洗（仅删 <120ms & vel<0.45）
  Stage 4: FFmpeg 压制 6 条 192kbps MP3/OGG 供手机端极速回传与原子离线缓存
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import os
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from scipy import signal

# Ensure sibling modules resolve cleanly regardless of working directory
SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from dsp_utils import (
    STEM_ORDER,
    compute_p95_window_rms,
    compute_rms,
    decode_to_wav_44100_stereo,
    detect_gpu_info,
    encode_stem_compressed,
    read_stereo_wav,
    reflow_drums_harmonics_to_guitar,
    release_gpu_memory,
    write_stereo_wav,
)
from musicology import (
    compute_beat_offset,
    detect_key_krumhansl_schmuckler,
    get_beat_tracker_capability,
    run_stage3_musicology,
    track_beats_and_bpm,
)
from separators import get_separator_capabilities, run_stage1_separation
from transcribers import (
    get_transcriber_capabilities,
    run_stage2_transcription,
    run_wholemix_transcription,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("aerostage-gpu-server")

# =============================================================================
# 1. SERVER CONFIGURATION
# =============================================================================
SERVER_VERSION = "2.6.0-pro"
SERVER_HOST = os.environ.get("AEROSTAGE_HOST", "0.0.0.0")
SERVER_PORT = int(os.environ.get("AEROSTAGE_PORT", "8765"))
API_TOKEN = os.environ.get("AEROSTAGE_API_TOKEN", "").strip()
DEFAULT_STEM_FORMAT = os.environ.get("AEROSTAGE_STEM_FORMAT", "mp3").strip().lower()
JOB_TTL_SECONDS = int(os.environ.get("AEROSTAGE_JOB_TTL", "1800"))
WORK_ROOT = Path(
    os.environ.get(
        "AEROSTAGE_WORK_DIR",
        os.path.join(tempfile.gettempdir(), "aerostage_gpu_jobs"),
    )
)
WORK_ROOT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. JOB STATE & GLOBAL SINGLE-JOB LOCK (8 GB VRAM OOM GUARD)
# =============================================================================
@dataclass
class JobState:
    job_id: str
    title: str
    stem_format: str
    work_dir: Path
    status: str = "queued"  # queued | processing | completed | failed | cancelled
    stage: str = "queued"
    seq: int = 0
    progress: float = 0.0
    message: str = "任务已提交，等待 GPU 单任务算力锁..."
    transcription_mode: str = "stems_default"  # stems_default | yourmt3_mix | dettato_mix | muscriptor_mix
    gpu_name: str = ""
    cancelled: bool = False
    result: Optional[Dict[str, Any]] = None
    stem_files: Dict[str, Path] = field(default_factory=dict)
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class _JobCancelledError(Exception):
    pass


JOBS: Dict[str, JobState] = {}
JOB_LOCK = asyncio.Lock()
ACTIVE_JOB_ID: Optional[str] = None
_CACHED_GPU_NAME: Optional[str] = None


def _get_runtime_gpu_name() -> str:
    global _CACHED_GPU_NAME
    if _CACHED_GPU_NAME is None:
        info = detect_gpu_info()
        _CACHED_GPU_NAME = info["gpu_name"] if info.get("cuda_available") else "CPU"
    return _CACHED_GPU_NAME


def cleanup_expired_jobs() -> None:
    now = time.time()
    for jid in list(JOBS.keys()):
        job = JOBS[jid]
        if job.status in ("completed", "failed", "cancelled") and (now - job.created_at) > JOB_TTL_SECONDS:
            shutil.rmtree(job.work_dir, ignore_errors=True)
            JOBS.pop(jid, None)


def verify_auth(
    authorization: Optional[str] = Header(default=None),
    x_api_token: Optional[str] = Header(default=None),
) -> None:
    if not API_TOKEN:
        return
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_api_token:
        token = x_api_token.strip()
    if token != API_TOKEN:
        raise HTTPException(status_code=401, detail="无效的访问 Token")


# =============================================================================
# 3. FOUR-STAGE SERIAL HIGH-PRECISION PIPELINE
# =============================================================================
def _stage_from_progress(p: float) -> str:
    if p < 0.12:
        return "stage0_decode"
    if p < 0.46:
        return "stage1_separation"
    if p < 0.83:
        return "stage2_transcription"
    if p < 0.92:
        return "stage3_musicology"
    return "stage4_export"


def _process_job_sync(
    job: JobState,
    input_path: Path,
    on_progress: Optional[Callable[[JobState], None]] = None,
) -> None:
    t0 = time.perf_counter()

    def set_progress(p: float, msg: str) -> None:
        if job.cancelled:
            raise _JobCancelledError("任务已取消")
        clamped = round(max(0.0, min(1.0, p)), 3)
        job.progress = max(job.progress, clamped)
        job.stage = _stage_from_progress(job.progress)
        job.seq += 1
        job.message = msg
        job.updated_at = time.time()
        if on_progress is not None:
            on_progress(job)

    # -------------------------------------------------------------------------
    # Stage 0: FFmpeg Decode to 44.1 kHz Stereo PCM
    # -------------------------------------------------------------------------
    t_stage0 = time.perf_counter()
    set_progress(0.05, "阶段 0/4 · FFmpeg 解封装音视频至 44.1kHz 立体声...")
    decoded_wav = job.work_dir / "input_44100.wav"
    decode_to_wav_44100_stereo(input_path, decoded_wav)

    stereo, sr = read_stereo_wav(decoded_wav)
    if sr != 44100:
        stereo = signal.resample_poly(stereo, 44100, sr, axis=1).astype(np.float32)
        sr = 44100
        write_stereo_wav(decoded_wav, stereo, sr)

    duration = float(stereo.shape[1]) / float(sr)
    mix_mono = 0.5 * (stereo[0] + stereo[1])
    mix_rms = compute_p95_window_rms(mix_mono, sr=sr)
    stage0_decode_s = round(time.perf_counter() - t_stage0, 3)

    # -------------------------------------------------------------------------
    # Stage 1: SOTA 6-Stem Separation (BS-RoFormer-SW -> htdemucs_6s fallback)
    #          + immediate VRAM purge + Drums->Guitar HPSS harmonic reflow
    # -------------------------------------------------------------------------
    t_stage1 = time.perf_counter()
    sep_report: Dict[str, Any] = {}
    stems, mode_name, sep_label = run_stage1_separation(
        decoded_wav, stereo, job.work_dir, set_progress, report_out=sep_report
    )
    release_gpu_memory()

    guitar_p95 = compute_p95_window_rms(0.5 * (stems["guitar"][0] + stems["guitar"][1]), sr=sr)
    if guitar_p95 >= max(0.002, mix_rms * (10.0 ** (-28.0 / 20.0))):
        set_progress(0.42, "阶段 1/4 · 鼓轨→电吉他 120–4500Hz HPSS 谐波回流（严格能量守恒）...")
        stems["drums"], stems["guitar"] = reflow_drums_harmonics_to_guitar(
            stems["drums"], stems["guitar"], sr
        )
    else:
        logger.info("Skip drums->guitar HPSS reflow: guitar stem inactive (p95=%.5f vs mix=%.5f)", guitar_p95, mix_rms)
    stage1_sep_s = round(time.perf_counter() - t_stage1, 3)

    # -------------------------------------------------------------------------
    # Stage 2 & 3: Either Switchable Whole-Mix Transcription (Dettato / YourMT3+ / MuScriptor)
    #              preserving RAW unquantized times + GM programs + drum track,
    #              OR default Stage 2 per-stem + Stage 3 musicology pipeline.
    # -------------------------------------------------------------------------
    transcription_report: Dict[str, Any] = {
        "requested_mode": job.transcription_mode,
        "loaded_model": "stems_default",
        "fallback_reasons": [],
        "degraded": False,
    }
    drum_stereo_kit = None
    raw_ripx_partials: list = []
    drums_mono = 0.5 * (stems["drums"][0] + stems["drums"][1])
    used_wholemix = False
    stage2_transcribe_s = 0.0
    stage3_musicology_s = 0.0

    if job.transcription_mode in ("dettato_mix", "yourmt3_mix", "muscriptor_mix"):
        t_stage2 = time.perf_counter()
        wm_tracks, wm_report = run_wholemix_transcription(
            decoded_wav, job.transcription_mode, job.work_dir, set_progress
        )
        stage2_transcribe_s = round(time.perf_counter() - t_stage2, 3)
        transcription_report = wm_report
        if wm_tracks is not None:
            used_wholemix = True
            tr_tags = [wm_report.get("loaded_model") or job.transcription_mode]
            t_stage3 = time.perf_counter()
            set_progress(0.84, "阶段 3/4 · 提取真实 BPM 节拍与调性元数据（保留整曲模型原始时间不量化）...")
            bpm, beat_times, beat_tracker = track_beats_and_bpm(
                mix_mono, drums_mono, wm_tracks.get("drums") or [], duration, sr=sr
            )
            beat_offset = compute_beat_offset(beat_times, bpm)
            key_name, _, key_conf = detect_key_krumhansl_schmuckler(wm_tracks)
            music = {
                "bpm": round(float(bpm), 1),
                "beat_offset": round(beat_offset, 4),
                "key": key_name,
                "key_confidence": round(float(key_conf), 3),
                "beat_tracker": beat_tracker,
                **wm_tracks,
            }
            release_gpu_memory()
            stage3_musicology_s = round(time.perf_counter() - t_stage3, 3)

    if not used_wholemix:
        t_stage2 = time.perf_counter()
        raw_tracks, gated_raw_monos, tr_tags, stage2_extras = run_stage2_transcription(
            mix_rms, stems, job.work_dir, set_progress
        )
        release_gpu_memory()
        stage2_transcribe_s = round(time.perf_counter() - t_stage2, 3)
        drum_stereo_kit = stage2_extras.get("drum_stereo_kit")
        raw_ripx_partials = stage2_extras.get("ripx_partials") or []
        t_stage3 = time.perf_counter()
        music = run_stage3_musicology(
            mix_mono,
            drums_mono,
            raw_tracks,
            gated_raw_monos,
            duration,
            set_progress,
            ripx_partials=raw_ripx_partials,
        )
        release_gpu_memory()
        stage3_musicology_s = round(time.perf_counter() - t_stage3, 3)

    # Strict empty-track partials synchronization: never emit unclickable ghost harmonic lines
    # for any instrument whose final note count is 0!
    active_insts = {
        inst
        for inst in ("piano", "guitar", "bass", "vocals", "strings", "brass", "woodwind", "synth")
        if len(music.get(inst) or []) > 0
    }
    filtered_ripx_partials = [p for p in raw_ripx_partials if p.get("inst") in active_insts]

    # -------------------------------------------------------------------------
    # Stage 4: Parallel FFmpeg 192kbps MP3/OGG Stem Export & Result Assembly
    # -------------------------------------------------------------------------
    t_stage4 = time.perf_counter()
    stems_dir = job.work_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    stem_urls: Dict[str, str] = {}
    drum_stem_urls: Optional[Dict[str, str]] = None

    encode_tasks = []
    for s_name in STEM_ORDER:
        out_file = stems_dir / f"{s_name}.{job.stem_format}"
        encode_tasks.append((s_name, stems[s_name], out_file, "192k", False))

    if isinstance(drum_stereo_kit, dict) and drum_stereo_kit:
        drum_stem_urls = {}
        for k_name in ("kick", "snare", "hihat", "drums_other"):
            if k_name in drum_stereo_kit:
                out_file = stems_dir / f"{k_name}.{job.stem_format}"
                encode_tasks.append((k_name, drum_stereo_kit[k_name], out_file, "128k", True))

    set_progress(
        0.92,
        f"阶段 4/4 · FFmpeg 并行压制 {len(encode_tasks)} 条 {job.stem_format.upper()} 分轨...",
    )
    max_workers = min(4, max(1, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            (
                name,
                out_file,
                is_drum_sub,
                pool.submit(
                    encode_stem_compressed,
                    audio_arr,
                    out_file,
                    job.stem_format,
                    sr,
                    bitrate,
                ),
            )
            for name, audio_arr, out_file, bitrate, is_drum_sub in encode_tasks
        ]
        for idx, (name, out_file, is_drum_sub, fut) in enumerate(futures):
            fut.result()
            job.stem_files[name] = out_file
            url = f"/api/files/{job.job_id}/{name}"
            if is_drum_sub and drum_stem_urls is not None:
                drum_stem_urls[name] = url
            else:
                stem_urls[name] = url
            pct = 0.92 + 0.07 * ((idx + 1) / max(1, len(futures)))
            set_progress(pct, f"阶段 4/4 · 已完成 {idx + 1}/{len(futures)} 条分轨压制 ({name})")

    stage4_encode_s = round(time.perf_counter() - t_stage4, 3)

    h = hashlib.sha256()
    with open(input_path, "rb") as f:
        h.update(f.read(65536))
    song_hash = f"{h.hexdigest()[:20]}_gpu"

    elapsed = time.perf_counter() - t0
    stage_timings = {
        "stage0_decode_s": stage0_decode_s,
        "stage1_sep_s": stage1_sep_s,
        "stage2_transcribe_s": stage2_transcribe_s,
        "stage3_musicology_s": stage3_musicology_s,
        "stage4_encode_s": stage4_encode_s,
        "total_s": round(elapsed, 3),
    }
    logger.info("Job %s stage_timings=%s", job.job_id, stage_timings)
    gpu = detect_gpu_info()
    gpu_tag = gpu["gpu_name"] if gpu["cuda_available"] else "CPU"
    tr_label = " + ".join(tr_tags) if tr_tags else "High-Res FFT"
    accelerator_str = f"{sep_label} + {tr_label} ({gpu_tag})"

    # Backward-compatible AnalysisResult JSON + `beat_offset`, `drum_stems`, `ripx_partials`, `key` & `beat_tracker`
    job.result = {
        "schema_version": 3,
        "song_hash": song_hash,
        "title": job.title,
        "duration": round(duration, 3),
        "bpm": music["bpm"],
        "beat_offset": music.get("beat_offset", 0.0),
        "key": music["key"],
        "key_confidence": music["key_confidence"],
        "beat_tracker": music["beat_tracker"],
        "mode": mode_name,
        "accelerator": accelerator_str,
        "stage_timings": stage_timings,
        "separation_report": sep_report,
        "transcription_mode": job.transcription_mode,
        "transcription_report": transcription_report,
        "gm_tracks": transcription_report.get("gm_tracks") or [],
        "stems": stem_urls,
        "drum_stems": drum_stem_urls,
        "ripx_partials": filtered_ripx_partials,
        "piano": music["piano"],
        "guitar": music["guitar"],
        "bass": music["bass"],
        "vocals": music["vocals"],
        "strings": music["strings"],
        "brass": music["brass"],
        "woodwind": music["woodwind"],
        "synth": music["synth"],
        "drums": music["drums"],
    }
    set_progress(
        1.0,
        f"高精解析完成（{elapsed:.1f}s · {music['bpm']:.0f} BPM · {music['key']}），正在回传离线缓存...",
    )
    logger.info(
        "Job %s completed in %.1fs | %s | BPM=%.1f | Key=%s",
        job.job_id,
        elapsed,
        accelerator_str,
        music["bpm"],
        music["key"],
    )

    decoded_wav.unlink(missing_ok=True)
    input_path.unlink(missing_ok=True)


async def _run_job_serialized(job: JobState, input_path: Path) -> None:
    global ACTIVE_JOB_ID
    async with JOB_LOCK:
        if job.cancelled:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.message = "任务已取消"
            job.updated_at = time.time()
            return
        ACTIVE_JOB_ID = job.job_id
        gpu_name = _get_runtime_gpu_name()
        job.gpu_name = gpu_name
        job.status = "processing"
        job.stage = "stage0_decode"
        job.progress = 0.02
        job.message = f"已获得 {gpu_name} 独占显存锁，启动四阶段高精度流水线..."
        job.updated_at = time.time()
        try:
            await asyncio.to_thread(_process_job_sync, job, input_path)
            if job.cancelled:
                job.status = "cancelled"
                job.stage = "cancelled"
                job.message = "任务已取消"
            else:
                job.status = "completed"
            job.updated_at = time.time()
        except _JobCancelledError:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.message = "任务已取消"
            job.updated_at = time.time()
            release_gpu_memory()
        except Exception as exc:
            logger.exception("Job %s failed", job.job_id)
            job.status = "failed"
            job.error = str(exc)
            job.message = f"解析失败: {exc}"
            job.updated_at = time.time()
            release_gpu_memory()
        finally:
            ACTIVE_JOB_ID = None


# =============================================================================
# 4. FASTAPI ROUTES
# =============================================================================
app = FastAPI(
    title="AeroStage 3D Commercial-Grade Remote GPU Server (RTX 4060 8GB)",
    version=SERVER_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", dependencies=[Depends(verify_auth)])
async def health() -> Dict[str, Any]:
    gpu = detect_gpu_info()
    sep_caps = get_separator_capabilities()
    tr_caps = get_transcriber_capabilities()
    beat_cap = get_beat_tracker_capability()

    tr_models = dict(tr_caps["transcriber_models"])
    tr_models["beat_tracker"] = beat_cap

    if sep_caps["separator_tier"] == "SOTA" and tr_caps["transcriber_tier"] in ("SOTA", "hybrid"):
        pipeline_tier = "SOTA"
    elif sep_caps["has_htdemucs_6s"] or tr_caps["has_basic_pitch"]:
        pipeline_tier = "hybrid"
    else:
        pipeline_tier = "fallback"

    sep_short = "RoFormer" if "RoFormer" in sep_caps["separator_model"] else (
        "Demucs" if "htdemucs" in sep_caps["separator_model"].lower() else "DSP"
    )
    piano_short = "ByteDance" if tr_caps.get("has_bytedance_piano") else "BasicPitch"
    mel_short = "YourMT3+" if tr_caps.get("has_yourmt3") else (
        "BasicPitch" if tr_caps.get("has_basic_pitch") else "FFT"
    )
    short_gpu = (gpu["gpu_name"] if gpu.get("cuda_available") else "CPU").replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()
    active_models_badge = f"{short_gpu} · {sep_caps['separator_model']} · Piano:{piano_short} / Melodic:{mel_short}"
    active_models_short = f"{short_gpu[:14]} · {sep_short}"

    return {
        "status": "ok",
        "version": SERVER_VERSION,
        "pipeline_tier": pipeline_tier,
        "cuda_available": gpu["cuda_available"],
        "gpu_name": gpu["gpu_name"],
        "vram_total_gb": gpu["vram_total_gb"],
        "vram_allocated_gb": gpu["vram_allocated_gb"],
        "fp16": gpu["fp16"],
        "separator_model": sep_caps["separator_model"],
        "separator_tier": sep_caps["separator_tier"],
        "drum_separator_model": sep_caps["drum_separator_model"],
        "transcriber_model": tr_caps["transcriber_model"],
        "transcriber_tier": tr_caps["transcriber_tier"],
        "transcriber_models": tr_models,
        "has_bytedance_piano": tr_caps.get("has_bytedance_piano", False),
        "bytedance_checkpoint_ready": tr_caps.get("bytedance_checkpoint_ready", False),
        "has_yourmt3": tr_caps.get("has_yourmt3", False),
        "has_dettato": tr_caps.get("has_dettato", False),
        "has_muscriptor": tr_caps.get("has_muscriptor", False),
        "available_wholemix_modes": tr_caps.get("available_wholemix_modes", ["stems_default"]),
        "has_basic_pitch": tr_caps.get("has_basic_pitch", False),
        "active_models_badge": active_models_badge,
        "active_models_short": active_models_short,
        "beat_tracker": beat_cap,
        "busy": JOB_LOCK.locked(),
        "active_job_id": ACTIVE_JOB_ID,
    }


VALID_TRANSCRIPTION_MODES = ("stems_default", "dettato_mix", "yourmt3_mix", "muscriptor_mix")


@app.post("/api/analyze", dependencies=[Depends(verify_auth)])
async def submit_analyze_job(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    stem_format: Optional[str] = Form(default=None),
    transcription_mode: Optional[str] = Form(default="stems_default"),
) -> Dict[str, Any]:
    cleanup_expired_jobs()
    job_id = uuid.uuid4().hex[:16]
    fmt = (stem_format or DEFAULT_STEM_FORMAT).strip().lower()
    if fmt not in ("mp3", "ogg"):
        fmt = "mp3"
    t_mode = (transcription_mode or "stems_default").strip().lower()
    if t_mode not in VALID_TRANSCRIPTION_MODES:
        t_mode = "stems_default"

    orig_name = Path(file.filename or "track.mp3").name
    clean_title = (title or Path(orig_name).stem or "远程曲目").strip()
    work_dir = WORK_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    input_path = work_dir / f"upload{Path(orig_name).suffix or '.bin'}"

    with open(input_path, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    await file.close()

    gpu_name = _get_runtime_gpu_name()
    job = JobState(
        job_id=job_id,
        title=clean_title,
        stem_format=fmt,
        work_dir=work_dir,
        transcription_mode=t_mode,
        gpu_name=gpu_name,
        message=f"任务已提交，等待 {gpu_name} 单任务算力锁...",
    )
    JOBS[job_id] = job
    asyncio.create_task(_run_job_serialized(job, input_path))

    return {
        "job_id": job_id,
        "status": job.status,
        "stem_format": fmt,
        "transcription_mode": t_mode,
        "gpu_name": gpu_name,
    }


@app.get("/api/jobs", dependencies=[Depends(verify_auth)])
async def list_jobs() -> Dict[str, Any]:
    ordered = sorted(JOBS.values(), key=lambda j: j.created_at, reverse=True)[:50]
    return {
        "jobs": [
            {
                "job_id": j.job_id,
                "title": j.title,
                "status": j.status,
                "stage": j.stage,
                "progress": j.progress,
                "message": j.message,
                "gpu_name": j.gpu_name or _get_runtime_gpu_name(),
                "transcription_mode": j.transcription_mode,
                "created_at": j.created_at,
                "updated_at": j.updated_at,
                "error": j.error,
            }
            for j in ordered
        ]
    }


@app.get("/api/jobs/{job_id}", dependencies=[Depends(verify_auth)])
async def get_job_status(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在或已过期清理")
    queued_ahead = sum(
        1
        for other in JOBS.values()
        if other.status == "queued" and other.created_at < job.created_at
    )
    queue_pos = (queued_ahead + (1 if JOB_LOCK.locked() and ACTIVE_JOB_ID != job.job_id else 0)) if job.status == "queued" else 0
    return {
        "job_id": job.job_id,
        "task_id": job.job_id,
        "status": job.status,
        "stage": job.stage,
        "seq": job.seq,
        "progress": job.progress,
        "message": job.message,
        "stem_format": job.stem_format,
        "gpu_name": job.gpu_name or _get_runtime_gpu_name(),
        "queue_position": queue_pos,
        "result": job.result if job.status == "completed" else None,
        "error": job.error,
    }


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(verify_auth)])
async def cancel_job_status(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在或已过期清理")
    if job.status in ("completed", "failed", "cancelled"):
        return {"job_id": job_id, "status": job.status, "cancelled": job.status == "cancelled"}
    job.cancelled = True
    if job.status == "queued":
        job.status = "cancelled"
        job.stage = "cancelled"
    job.seq += 1
    job.message = "任务已取消"
    job.updated_at = time.time()
    return {"job_id": job_id, "status": "cancelled", "cancelled": True}


@app.delete("/api/jobs/{job_id}", dependencies=[Depends(verify_auth)])
async def delete_job_status(job_id: str) -> Dict[str, Any]:
    job = JOBS.pop(job_id, None)
    if job:
        job.cancelled = True
        shutil.rmtree(job.work_dir, ignore_errors=True)
    return {"job_id": job_id, "deleted": True}


VALID_DOWNLOAD_STEMS = set(STEM_ORDER) | {"kick", "snare", "hihat", "drums_other"}


@app.get("/api/files/{job_id}/{stem_name}", dependencies=[Depends(verify_auth)])
async def download_stem_file(job_id: str, stem_name: str) -> FileResponse:
    if stem_name not in VALID_DOWNLOAD_STEMS:
        raise HTTPException(status_code=400, detail=f"非法分轨名: {stem_name}")
    job = JOBS.get(job_id)
    if not job or job.status != "completed":
        raise HTTPException(status_code=404, detail="分轨尚未就绪或任务已过期")
    path = job.stem_files.get(stem_name)
    if not path or not path.is_file():
        raise HTTPException(status_code=404, detail="分轨文件不存在")
    media_type = "audio/ogg" if job.stem_format == "ogg" else "audio/mpeg"
    return FileResponse(path=str(path), media_type=media_type, filename=path.name)


if __name__ == "__main__":
    import uvicorn

    sep_caps = get_separator_capabilities()
    tr_caps = get_transcriber_capabilities()
    logger.info(
        "AeroStage 3D Pro GPU Server v%s listening on http://%s:%d | sep=%s (%s) | tr=%s | beat=%s",
        SERVER_VERSION,
        SERVER_HOST,
        SERVER_PORT,
        sep_caps["separator_model"],
        sep_caps["separator_tier"],
        tr_caps["transcriber_model"],
        get_beat_tracker_capability(),
    )
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")
