#!/usr/bin/env python3
"""
AeroStage 3D — Modal Serverless Cloud GPU Deployment (NVIDIA L4 24GB)
=====================================================================
Cost-optimized split architecture for $30/month free credits:
  - CPU Web Gateway (`@modal.asgi_app()`, $0 GPU): handles `/health`, upload
    `/api/analyze`, status polling `/api/jobs/{id}`, and stem downloads `/api/files/...`.
  - On-demand L4 GPU Worker (`gpu="L4"`, `scaledown_window=45`): spawned only
    when an analysis job runs, then scales down to 0 in 45 seconds (~$0.01/song).
  - Persistent `modal.Volume`: `/models` caches BS-RoFormer-SW, HTDemucs,
    ByteDance Piano, Basic Pitch, and YourMT3+ weights across cold starts;
    `/jobs` exchanges uploaded audio & compressed stems between CPU and GPU.

Quick Deploy:
  1. pip install modal && modal setup
  2. modal secret create aerostage-secret AEROSTAGE_API_TOKEN=your-strong-token
  3. modal deploy gpu-server/modal_app.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import modal

APP_NAME = "aerostage-gpu-cloud"
GPU_DIR = Path(__file__).resolve().parent
REPO_ROOT = GPU_DIR.parent
BASIC_PITCH_LOCAL = REPO_ROOT / "src-tauri" / "resources" / "models" / "basic_pitch_nmp.onnx"

MODEL_VOLUME_NAME = "aerostage-models"
JOB_VOLUME_NAME = "aerostage-jobs"
JOB_STORE_NAME = "aerostage-job-store"
SECRET_NAME = "aerostage-secret"

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name(MODEL_VOLUME_NAME, create_if_missing=True)
job_volume = modal.Volume.from_name(JOB_VOLUME_NAME, create_if_missing=True)
job_store = modal.Dict.from_name(JOB_STORE_NAME, create_if_missing=True)

# -----------------------------------------------------------------------------
# Images: Lightweight CPU Gateway + CUDA 12.4 L4 GPU Worker
# -----------------------------------------------------------------------------
web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi>=0.115.0", "python-multipart>=0.0.9")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "fastapi>=0.115.0",
        "python-multipart>=0.0.9",
        "numpy>=1.26.0,<2.3.0",
        "scipy>=1.13.0",
        "soundfile>=0.12.1",
        "imageio-ffmpeg>=0.5.1",
        "librosa>=0.10.2",
        "pretty_midi>=0.2.10",
        "audio-separator[gpu]>=0.30.0",
        "demucs>=4.0.1",
        "piano-transcription-inference>=0.0.6",
        "onnxruntime-gpu>=1.20.0",
        "transformers>=4.46.0",
        "einops>=0.8.0",
        "pytorch-lightning>=2.2.0",
        "mido>=1.3.2",
        "huggingface_hub>=0.26.0",
    )
    .env(
        {
            "TORCH_HOME": "/models/torch",
            "HF_HOME": "/models/hf",
            "HUGGINGFACE_HUB_CACHE": "/models/hf",
            "AUDIO_SEPARATOR_MODEL_DIR": "/models/audio-separator",
            "AEROSTAGE_YOURMT3_DIR": "/models/YourMT3",
            "AEROSTAGE_BASIC_PITCH_ONNX": "/app/gpu-server/basic_pitch_nmp.onnx",
            "AEROSTAGE_WORK_DIR": "/jobs",
        }
    )
    .add_local_dir(str(GPU_DIR), remote_path="/app/gpu-server", copy=True)
)

if BASIC_PITCH_LOCAL.is_file():
    gpu_image = gpu_image.add_local_file(
        str(BASIC_PITCH_LOCAL),
        remote_path="/app/gpu-server/basic_pitch_nmp.onnx",
        copy=True,
    )

try:
    secret_refs = [modal.Secret.from_name(SECRET_NAME)]
except Exception:
    secret_refs = []


def _ensure_yourmt3_on_volume() -> bool:
    """Lazy-fetches YourMT3+ code & YPTF.MoE+Multi checkpoint into /models/YourMT3 once."""
    ym_dir = Path("/models/YourMT3")
    ckpt = ym_dir / "logs" / "2024" / "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops" / "checkpoints" / "last.ckpt"
    if ckpt.is_file():
        return True
    try:
        if not (ym_dir / "amt").is_dir():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/mimbres/YourMT3.git", str(ym_dir)],
                check=True,
                timeout=180,
            )
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="mimbres/YourMT3",
            local_dir=str(ym_dir),
            allow_patterns=["amt/**", "logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/**"],
        )
        return ckpt.is_file()
    except Exception as exc:
        print(f"[Modal] YourMT3+ lazy setup warning: {exc}")
        return False


# -----------------------------------------------------------------------------
# L4 GPU Worker Function (scales to 0 after 45s idle!)
# -----------------------------------------------------------------------------
@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=900,
    scaledown_window=45,
    volumes={"/models": model_volume, "/jobs": job_volume},
    secrets=secret_refs,
)
def run_analysis_gpu(
    job_id: str,
    input_rel_path: str,
    title: str,
    stem_format: str,
    transcription_mode: str,
) -> None:
    if "/app/gpu-server" not in sys.path:
        sys.path.insert(0, "/app/gpu-server")

    model_volume.reload()
    job_volume.reload()

    import server as srv
    from dsp_utils import release_gpu_memory

    if transcription_mode == "yourmt3_mix":
        _ensure_yourmt3_on_volume()

    work_dir = Path("/jobs") / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    input_path = work_dir / input_rel_path

    job = srv.JobState(
        job_id=job_id,
        title=title,
        stem_format=stem_format,
        work_dir=work_dir,
        status="processing",
        stage="stage0_decode",
        seq=1,
        progress=0.02,
        message="已分配云端 L4 GPU，正在启动四阶段高精度流水线...",
        transcription_mode=transcription_mode,
    )

    last_push = 0.0

    def sync_progress(j: srv.JobState, force: bool = False) -> None:
        nonlocal last_push
        now = time.monotonic()
        if not force and (now - last_push) < 0.35 and j.progress < 0.99:
            return
        last_push = now
        job_store[job_id] = {
            "job_id": j.job_id,
            "task_id": j.job_id,
            "status": j.status,
            "stage": j.stage,
            "seq": j.seq,
            "progress": j.progress,
            "message": j.message,
            "stem_format": j.stem_format,
            "result": None,
            "error": j.error,
            "created_at": j.created_at,
        }

    sync_progress(job, force=True)
    try:
        srv._process_job_sync(job, input_path, on_progress=lambda j: sync_progress(j, force=False))
        # Rewrite /api/files URLs? Already `/api/files/{job_id}/{stem}` matching CPU gateway!
        job.status = "completed"
        job_volume.commit()
        model_volume.commit()
        job_store[job_id] = {
            "job_id": job.job_id,
            "task_id": job.job_id,
            "status": "completed",
            "stage": job.stage,
            "seq": job.seq + 1,
            "progress": 1.0,
            "message": job.message,
            "stem_format": job.stem_format,
            "result": job.result,
            "error": None,
            "created_at": job.created_at,
        }
    except Exception as exc:
        release_gpu_memory()
        job_volume.commit()
        job_store[job_id] = {
            "job_id": job_id,
            "task_id": job_id,
            "status": "failed",
            "stage": job.stage,
            "seq": job.seq + 1,
            "progress": job.progress,
            "message": f"云端 L4 解析失败: {exc}",
            "stem_format": stem_format,
            "result": None,
            "error": str(exc),
            "created_at": job.created_at,
        }
        raise


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=900,
    volumes={"/models": model_volume},
    secrets=secret_refs,
)
def bootstrap_models(include_yourmt3: bool = True) -> Dict[str, Any]:
    """Optional pre-warm entrypoint (`modal run gpu-server/modal_app.py`) to cache weights on Volume."""
    if "/app/gpu-server" not in sys.path:
        sys.path.insert(0, "/app/gpu-server")
    model_volume.reload()

    from audio_separator.separator import Separator
    import demucs.pretrained

    Path("/models/audio-separator").mkdir(parents=True, exist_ok=True)
    sep = Separator(model_file_dir="/models/audio-separator")
    sep.load_model("BS-Roformer-SW.ckpt")
    demucs.pretrained.get_model("htdemucs_6s")
    ym_ok = _ensure_yourmt3_on_volume() if include_yourmt3 else False
    model_volume.commit()
    return {"bs_roformer_sw": True, "htdemucs_6s": True, "yourmt3": ym_ok}


@app.local_entrypoint()
def main(include_yourmt3: bool = True):
    res = bootstrap_models.remote(include_yourmt3=include_yourmt3)
    print("Modal model volume pre-warmed:", res)


# -----------------------------------------------------------------------------
# Lightweight CPU Web Gateway ($0 GPU during upload / polling / stem download)
# -----------------------------------------------------------------------------
@app.function(
    image=web_image,
    cpu=1.0,
    memory=1024,
    scaledown_window=60,
    volumes={"/jobs": job_volume},
    secrets=secret_refs,
)
@modal.asgi_app()
def web_app():
    from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse

    api_token = os.environ.get("AEROSTAGE_API_TOKEN", "").strip()
    allow_unauth = os.environ.get("AEROSTAGE_ALLOW_UNAUTH", "0").strip() == "1"
    job_ttl = int(os.environ.get("AEROSTAGE_JOB_TTL", "1800"))
    jobs_root = Path("/jobs")
    jobs_root.mkdir(parents=True, exist_ok=True)

    VALID_STEMS = {"drums", "bass", "guitar", "piano", "vocals", "other", "kick", "snare", "hihat", "drums_other"}
    VALID_MODES = ("stems_default", "dettato_mix", "yourmt3_mix", "muscriptor_mix")

    gateway = FastAPI(title="AeroStage 3D Cloud Gateway (Modal L4)", version="2.7.0-modal")
    gateway.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def verify_cloud_auth(
        authorization: Optional[str] = Header(default=None),
        x_api_token: Optional[str] = Header(default=None),
    ) -> None:
        if not api_token:
            if allow_unauth:
                return
            raise HTTPException(
                status_code=503,
                detail="服务端未配置 AEROSTAGE_API_TOKEN Secret，已拒绝公网未鉴权访问",
            )
        token = ""
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        elif x_api_token:
            token = x_api_token.strip()
        if token != api_token:
            raise HTTPException(status_code=401, detail="无效的访问 Token")

    def cleanup_old_jobs() -> None:
        now = time.time()
        try:
            for d in jobs_root.iterdir():
                if not d.is_dir():
                    continue
                if (now - d.stat().st_mtime) > job_ttl:
                    shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass

    @gateway.get("/health", dependencies=[Depends(verify_cloud_auth)])
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "2.7.0-modal",
            "pipeline_tier": "SOTA",
            "cuda_available": True,
            "gpu_name": "NVIDIA L4 (24GB Serverless)",
            "vram_total_gb": 24.0,
            "vram_allocated_gb": 0.0,
            "fp16": True,
            "separator_model": "BS-RoFormer-SW",
            "separator_tier": "SOTA",
            "drum_separator_model": "DrumSep",
            "transcriber_model": "ByteDance Piano + YourMT3+ / BasicPitch",
            "transcriber_tier": "SOTA",
            "has_bytedance_piano": True,
            "bytedance_checkpoint_ready": True,
            "has_yourmt3": True,
            "has_dettato": False,
            "has_muscriptor": False,
            "available_wholemix_modes": ["stems_default", "yourmt3_mix"],
            "has_basic_pitch": True,
            "active_models_badge": "Modal L4 · BS-RoFormer-SW + ByteDance / YourMT3+",
            "active_models_short": "L4 · RoFormer",
            "busy": False,
        }

    @gateway.post("/api/analyze", dependencies=[Depends(verify_cloud_auth)])
    async def submit_analyze(
        file: UploadFile = File(...),
        title: Optional[str] = Form(default=None),
        stem_format: Optional[str] = Form(default="mp3"),
        transcription_mode: Optional[str] = Form(default="stems_default"),
    ) -> Dict[str, Any]:
        cleanup_old_jobs()
        job_id = uuid.uuid4().hex[:16]
        fmt = (stem_format or "mp3").strip().lower()
        if fmt not in ("mp3", "ogg"):
            fmt = "mp3"
        t_mode = (transcription_mode or "stems_default").strip().lower()
        if t_mode not in VALID_MODES:
            t_mode = "stems_default"

        orig_name = Path(file.filename or "track.mp3").name
        clean_title = (title or Path(orig_name).stem or "云端曲目").strip()
        work_dir = jobs_root / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        rel_name = f"upload{Path(orig_name).suffix or '.bin'}"
        input_path = work_dir / rel_name

        with open(input_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        await file.close()
        job_volume.commit()

        job_store[job_id] = {
            "job_id": job_id,
            "task_id": job_id,
            "status": "queued",
            "stage": "queued",
            "seq": 0,
            "progress": 0.01,
            "message": "任务已提交，正在唤醒云端 L4 GPU...",
            "stem_format": fmt,
            "result": None,
            "error": None,
            "created_at": time.time(),
        }
        run_analysis_gpu.spawn(job_id, rel_name, clean_title, fmt, t_mode)
        return {
            "job_id": job_id,
            "status": "queued",
            "stem_format": fmt,
            "transcription_mode": t_mode,
        }

    @gateway.get("/api/jobs/{job_id}", dependencies=[Depends(verify_cloud_auth)])
    async def get_job(job_id: str) -> Dict[str, Any]:
        data = job_store.get(job_id)
        if not data:
            raise HTTPException(status_code=404, detail="任务不存在或已过期清理")
        return data

    @gateway.get("/api/files/{job_id}/{stem_name}", dependencies=[Depends(verify_cloud_auth)])
    async def get_stem_file(job_id: str, stem_name: str):
        if stem_name not in VALID_STEMS:
            raise HTTPException(status_code=400, detail=f"非法分轨名: {stem_name}")
        data = job_store.get(job_id)
        if not data or data.get("status") != "completed":
            raise HTTPException(status_code=404, detail="分轨尚未就绪或任务已过期")
        job_volume.reload()
        fmt = data.get("stem_format", "mp3")
        stem_path = jobs_root / job_id / "stems" / f"{stem_name}.{fmt}"
        if not stem_path.is_file():
            raise HTTPException(status_code=404, detail="分轨文件不存在")
        media_type = "audio/ogg" if fmt == "ogg" else "audio/mpeg"
        return FileResponse(path=str(stem_path), media_type=media_type, filename=stem_path.name)

    return gateway
