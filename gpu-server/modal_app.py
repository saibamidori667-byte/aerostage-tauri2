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

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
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
    .apt_install("ffmpeg", "git", "git-lfs", "libsndfile1")
    .run_commands("git lfs install")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "torchvision==0.20.1",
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
        "onnxruntime-gpu>=1.20.0,<1.22.0",
        "transformers>=4.46.0,<4.58.0",
        "mt3-infer>=0.2.0",
        "dettato>=2.0.0",
        "einops>=0.8.0",
        "pytorch-lightning>=2.2.0",
        "mido>=1.3.2",
        "huggingface_hub>=0.26.0",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .env(
        {
            "TORCH_HOME": "/models/torch",
            "HF_HOME": "/models/hf",
            "HUGGINGFACE_HUB_CACHE": "/models/hf",
            "AUDIO_SEPARATOR_MODEL_DIR": "/models/audio-separator",
            "AEROSTAGE_MODEL_DIR": "/models/audio-separator",
            "AEROSTAGE_PIANO_CKPT": "/models/piano/note_F1=0.9677_pedal_F1=0.9186.pth",
            "AEROSTAGE_ROFORMER_BATCH": "6",
            "AEROSTAGE_ROFORMER_OVERLAP": "4",
            "AEROSTAGE_DRUMSEP_BATCH": "6",
            "AEROSTAGE_DRUMSEP_OVERLAP": "4",
            "MT3_CHECKPOINT_DIR": "/models/mt3_checkpoints",
            "AEROSTAGE_YOURMT3_DIR": "/models/YourMT3",
            "AEROSTAGE_BASIC_PITCH_ONNX": "/app/gpu-server/basic_pitch_nmp.onnx",
            "AEROSTAGE_WORK_DIR": "/jobs",
        }
    )
    .add_local_dir(str(GPU_DIR), remote_path="/app/gpu-server", copy=True)
    .run_commands(
        "PYTHONPATH=/app/gpu-server python -c \"import torch, torchaudio, onnxruntime, audio_separator, demucs, "
        "piano_transcription_inference, mt3_infer, dettato, dsp_utils, musicology, separators, transcribers, server; "
        "assert torch.__version__.startswith('2.5.1'), torch.__version__; "
        "assert torchaudio.__version__.startswith('2.5.1'), torchaudio.__version__; "
        "print('Verified:', torch.__version__, torchaudio.__version__, onnxruntime.__version__)\""
    )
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


def _configure_cuda_library_path() -> None:
    """Prepends pip-installed nvidia/*/lib directories to LD_LIBRARY_PATH when present."""
    try:
        import site

        lib_dirs = []
        for sp in site.getsitepackages():
            nv_root = Path(sp) / "nvidia"
            if nv_root.is_dir():
                for lib_dir in nv_root.glob("*/lib"):
                    if lib_dir.is_dir():
                        lib_dirs.append(str(lib_dir))
        if lib_dirs:
            cur = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur] if cur else []))
    except Exception as exc:
        print(f"[Modal] LD_LIBRARY_PATH setup warning: {exc}")


def _ensure_bytedance_piano_on_volume() -> bool:
    """Caches ByteDance Piano checkpoint on /models/piano once so cold starts never re-download."""
    ckpt = Path("/models/piano/note_F1=0.9677_pedal_F1=0.9186.pth")
    if ckpt.is_file() and ckpt.stat().st_size > 100 * 1024 * 1024:
        return True
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".pth.tmp")
    url = "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
    try:
        print(f"[Modal] Downloading ByteDance Piano checkpoint to {ckpt}...")
        urllib.request.urlretrieve(url, str(tmp))
        if tmp.is_file() and tmp.stat().st_size > 100 * 1024 * 1024:
            os.replace(tmp, ckpt)
            return True
    except Exception as exc:
        print(f"[Modal] ByteDance Piano cache warning: {exc}")
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return ckpt.is_file() and ckpt.stat().st_size > 100 * 1024 * 1024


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


class _JobCancelled(Exception):
    pass


def _modal_rate_per_sec(gpu_name: str) -> float:
    """Modal published active rate ($/s) for GPU + 4 vCPU + 16 GiB RAM."""
    overhead = 0.00008792  # 4 * $0.0000131 + 16 * $0.00000222
    up = (gpu_name or "").upper()
    if "A100" in up:
        return 0.000583 + overhead
    if "A10" in up:
        return 0.000306 + overhead
    if "T4" in up:
        return 0.000164 + overhead
    if "L4" in up:
        return 0.000222 + overhead
    return 0.000222 + overhead


# -----------------------------------------------------------------------------
# GPU Worker Function (L4 preferred, automatic fallback to A10/A10G, scales to 0)
# -----------------------------------------------------------------------------
@app.function(
    image=gpu_image,
    gpu=["L4", "A10", "A10G"],
    max_containers=2,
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
    actual_gpu = "Cloud GPU"
    stage_now = "initializing"
    progress_now = 0.02
    seq_now = 1
    created_at_now = time.time()
    release_fn = None

    try:
        if "/app/gpu-server" not in sys.path:
            sys.path.insert(0, "/app/gpu-server")

        _configure_cuda_library_path()
        model_volume.reload()
        job_volume.reload()
        _ensure_bytedance_piano_on_volume()

        import torch
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        import server as srv
        from dsp_utils import detect_gpu_info, release_gpu_memory

        release_fn = release_gpu_memory
        gpu_info = detect_gpu_info()
        actual_gpu = gpu_info.get("gpu_name") or ("CUDA GPU" if gpu_info.get("cuda_available") else "CPU")
        gpu_started_at = time.time()
        rate_per_sec = _modal_rate_per_sec(actual_gpu)
        try:
            job_store["__runtime_gpu__"] = {
                "gpu_name": actual_gpu,
                "vram_total_gb": float(gpu_info.get("vram_total_gb") or 24.0),
                "gpu_rate_per_sec": round(rate_per_sec, 6),
                "updated_at": time.time(),
            }
        except Exception as exc:
            print(f"[Modal] Failed to update __runtime_gpu__: {exc}")

        if transcription_mode == "yourmt3_mix":
            Path("/models/mt3_checkpoints").mkdir(parents=True, exist_ok=True)
            _ensure_yourmt3_on_volume()

        existing = job_store.get(job_id) or {}
        created_at_now = float(existing.get("created_at") or created_at_now)
        if existing.get("status") == "cancelled":
            raise _JobCancelled("任务在启动前已取消")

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
            message=f"已分配 {actual_gpu}，正在启动四阶段高精度流水线...",
            transcription_mode=transcription_mode,
        )
        job.created_at = created_at_now

        last_push = 0.0
        last_cancel_check = 0.0

        def is_cancelled() -> bool:
            nonlocal last_cancel_check
            now = time.monotonic()
            if (now - last_cancel_check) < 1.2:
                return False
            last_cancel_check = now
            cur = job_store.get(job_id)
            return isinstance(cur, dict) and cur.get("status") == "cancelled"

        def sync_progress(j: srv.JobState, force: bool = False) -> None:
            nonlocal last_push, stage_now, progress_now, seq_now
            stage_now = j.stage
            progress_now = j.progress
            seq_now = j.seq
            if is_cancelled():
                raise _JobCancelled("任务已取消")
            now = time.monotonic()
            if not force and (now - last_push) < 0.35 and j.progress < 0.99:
                return
            last_push = now
            cur = job_store.get(job_id)
            if isinstance(cur, dict) and cur.get("status") == "cancelled":
                raise _JobCancelled("任务已取消")
            job_store[job_id] = {
                "job_id": j.job_id,
                "task_id": j.job_id,
                "call_id": (cur or {}).get("call_id") if isinstance(cur, dict) else None,
                "title": title,
                "transcription_mode": transcription_mode,
                "status": j.status,
                "stage": j.stage,
                "seq": j.seq,
                "progress": j.progress,
                "message": j.message,
                "stem_format": j.stem_format,
                "gpu_name": actual_gpu,
                "gpu_started_at": gpu_started_at,
                "gpu_rate_per_sec": round(rate_per_sec, 6),
                "estimated_cost_usd": round(max(0.0, time.time() - gpu_started_at) * rate_per_sec, 5),
                "result": None,
                "has_result_file": False,
                "error": j.error,
                "created_at": j.created_at,
                "updated_at": time.time(),
            }

        sync_progress(job, force=True)
        srv._process_job_sync(job, input_path, on_progress=lambda j: sync_progress(j, force=False))
        if isinstance(job_store.get(job_id), dict) and job_store[job_id].get("status") == "cancelled":
            raise _JobCancelled("任务已取消")

        elapsed_gpu_s = max(0.0, time.time() - gpu_started_at)
        est_cost = round(elapsed_gpu_s * rate_per_sec, 5)
        if isinstance(job.result, dict):
            job.result["billing_estimate"] = {
                "gpu_name": actual_gpu,
                "gpu_seconds": round(elapsed_gpu_s, 2),
                "rate_per_sec": round(rate_per_sec, 6),
                "estimated_cost_usd": est_cost,
            }

        job.status = "completed"
        result_file = work_dir / "result.json"
        result_file.write_text(json.dumps(job.result, ensure_ascii=False), encoding="utf-8")
        job_volume.commit()
        model_volume.commit()
        cur = job_store.get(job_id)
        job_store[job_id] = {
            "job_id": job.job_id,
            "task_id": job.job_id,
            "call_id": (cur or {}).get("call_id") if isinstance(cur, dict) else None,
            "title": title,
            "transcription_mode": transcription_mode,
            "status": "completed",
            "stage": job.stage,
            "seq": job.seq + 1,
            "progress": 1.0,
            "message": job.message,
            "stem_format": job.stem_format,
            "gpu_name": actual_gpu,
            "gpu_started_at": gpu_started_at,
            "gpu_rate_per_sec": round(rate_per_sec, 6),
            "estimated_cost_usd": est_cost,
            "result": None,
            "has_result_file": True,
            "error": None,
            "created_at": job.created_at,
            "updated_at": time.time(),
        }
    except _JobCancelled:
        if release_fn is not None:
            release_fn()
        job_volume.commit()
        print(f"[Modal] Job {job_id} cancelled cleanly.")
        return
    except Exception as exc:
        traceback.print_exc()
        if release_fn is not None:
            release_fn()
        try:
            job_volume.commit()
        except Exception:
            pass
        cur = job_store.get(job_id)
        if not (isinstance(cur, dict) and cur.get("status") == "cancelled"):
            job_store[job_id] = {
                "job_id": job_id,
                "task_id": job_id,
                "call_id": (cur or {}).get("call_id") if isinstance(cur, dict) else None,
                "title": title,
                "transcription_mode": transcription_mode,
                "status": "failed",
                "stage": stage_now,
                "seq": seq_now + 1,
                "progress": progress_now,
                "message": f"云端 {actual_gpu} 解析失败: {exc}",
                "stem_format": stem_format,
                "gpu_name": actual_gpu,
                "result": None,
                "has_result_file": False,
                "error": str(exc),
                "created_at": created_at_now,
                "updated_at": time.time(),
            }
        raise


@app.function(
    image=gpu_image,
    gpu=["L4", "A10", "A10G"],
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
    _configure_cuda_library_path()
    model_volume.reload()

    from audio_separator.separator import Separator
    import demucs.pretrained

    Path("/models/audio-separator").mkdir(parents=True, exist_ok=True)
    Path("/models/mt3_checkpoints").mkdir(parents=True, exist_ok=True)
    sep = Separator(model_file_dir="/models/audio-separator")
    sep.load_model("BS-Roformer-SW.ckpt")
    demucs.pretrained.get_model("htdemucs_6s")
    piano_ok = _ensure_bytedance_piano_on_volume()

    ym_ok = False
    dettato_ok = False
    if include_yourmt3:
        try:
            import torch
            from mt3_infer import load_model

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            os.environ.setdefault("MT3_CHECKPOINT_DIR", "/models/mt3_checkpoints")
            m = load_model("yourmt3", device=dev)
            del m
            ym_ok = True
        except Exception as exc:
            print(f"[Modal] mt3_infer pre-warm warning: {exc}")
            ym_ok = _ensure_yourmt3_on_volume()
        try:
            import torch
            from dettato import Dettato

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dm = Dettato.from_pretrained(dev)
            del dm
            dettato_ok = True
        except Exception as exc:
            print(f"[Modal] dettato pre-warm warning: {exc}")

    model_volume.commit()
    return {
        "bs_roformer_sw": True,
        "htdemucs_6s": True,
        "bytedance_piano": piano_ok,
        "yourmt3": ym_ok,
        "dettato": dettato_ok,
    }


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
    from fastapi import Depends, FastAPI, Header, HTTPException, Request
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
        runtime_gpu = await job_store.get.aio("__runtime_gpu__")
        gpu_name = "Modal Serverless GPU (L4 / A10 自动调度)"
        vram_gb = 24.0
        if isinstance(runtime_gpu, dict) and runtime_gpu.get("gpu_name"):
            gpu_name = str(runtime_gpu["gpu_name"])
            vram_gb = float(runtime_gpu.get("vram_total_gb") or 24.0)
        short_gpu = gpu_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()
        return {
            "status": "ok",
            "version": "2.7.0-modal",
            "pipeline_tier": "SOTA",
            "cuda_available": True,
            "gpu_name": gpu_name,
            "vram_total_gb": vram_gb,
            "vram_allocated_gb": 0.0,
            "fp16": True,
            "max_concurrency": 2,
            "is_cloud_billed": True,
            "gpu_rate_per_sec": round(_modal_rate_per_sec(gpu_name), 6),
            "monthly_credit_usd": 30.0,
            "separator_model": "BS-RoFormer-SW",
            "separator_tier": "SOTA",
            "drum_separator_model": "DrumSep",
            "transcriber_model": "ByteDance Piano + YourMT3+ / Dettato / BasicPitch",
            "transcriber_tier": "SOTA",
            "has_bytedance_piano": True,
            "bytedance_checkpoint_ready": True,
            "has_yourmt3": True,
            "has_dettato": True,
            "has_muscriptor": False,
            "available_wholemix_modes": ["stems_default", "yourmt3_mix", "dettato_mix"],
            "has_basic_pitch": True,
            "active_models_badge": f"{short_gpu} · BS-RoFormer-SW + ByteDance / YourMT3+ / Dettato",
            "active_models_short": f"{short_gpu[:14]} · RoFormer",
            "busy": False,
        }

    @gateway.post("/api/analyze", dependencies=[Depends(verify_cloud_auth)])
    async def submit_analyze(request: Request) -> Dict[str, Any]:
        try:
            cleanup_old_jobs()
            form = await request.form()
            file = form.get("file")
            if file is None or not hasattr(file, "read"):
                raise HTTPException(status_code=422, detail="缺少上传音频文件 file")
            title_val = form.get("title")
            title = str(title_val) if title_val is not None else None
            sf_val = form.get("stem_format")
            stem_format = str(sf_val) if sf_val is not None else "mp3"
            tm_val = form.get("transcription_mode")
            transcription_mode = str(tm_val) if tm_val is not None else "stems_default"

            job_id = uuid.uuid4().hex[:16]
            fmt = (stem_format or "mp3").strip().lower()
            if fmt not in ("mp3", "ogg"):
                fmt = "mp3"
            t_mode = (transcription_mode or "stems_default").strip().lower()
            if t_mode not in VALID_MODES:
                t_mode = "stems_default"

            orig_name = Path(getattr(file, "filename", None) or "track.mp3").name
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
            await job_volume.commit.aio()

            runtime_gpu = await job_store.get.aio("__runtime_gpu__")
            runtime_gpu_name = (
                str(runtime_gpu.get("gpu_name"))
                if isinstance(runtime_gpu, dict) and runtime_gpu.get("gpu_name")
                else "Modal Serverless GPU"
            )
            now_ts = time.time()
            job_entry: Dict[str, Any] = {
                "job_id": job_id,
                "task_id": job_id,
                "call_id": None,
                "title": clean_title,
                "transcription_mode": t_mode,
                "status": "queued",
                "stage": "queued",
                "seq": 0,
                "progress": 0.01,
                "message": "任务已提交，正在唤醒云端 GPU (L4 / A10)...",
                "stem_format": fmt,
                "gpu_name": runtime_gpu_name,
                "result": None,
                "has_result_file": False,
                "error": None,
                "created_at": now_ts,
                "updated_at": now_ts,
            }
            await job_store.put.aio(job_id, job_entry)
            fc = await run_analysis_gpu.spawn.aio(job_id, rel_name, clean_title, fmt, t_mode)
            job_entry["call_id"] = getattr(fc, "object_id", None)
            await job_store.put.aio(job_id, job_entry)

            idx_list = await job_store.get.aio("__job_index__")
            if not isinstance(idx_list, list):
                idx_list = []
            idx_list = [job_id] + [jid for jid in idx_list if jid != job_id]
            await job_store.put.aio("__job_index__", idx_list[:50])

            return {
                "job_id": job_id,
                "status": "queued",
                "stem_format": fmt,
                "transcription_mode": t_mode,
                "gpu_name": runtime_gpu_name,
            }
        except HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"提交任务失败: {exc}")

    @gateway.get("/api/jobs", dependencies=[Depends(verify_cloud_auth)])
    async def list_jobs() -> Dict[str, Any]:
        try:
            idx_list = await job_store.get.aio("__job_index__")
            if not isinstance(idx_list, list):
                return {"jobs": []}
            jobs = []
            for jid in idx_list[:50]:
                data = await job_store.get.aio(jid)
                if not isinstance(data, dict):
                    continue
                jobs.append({
                    "job_id": data.get("job_id", jid),
                    "title": data.get("title", ""),
                    "status": data.get("status", "unknown"),
                    "stage": data.get("stage", ""),
                    "progress": data.get("progress", 0.0),
                    "message": data.get("message", ""),
                    "gpu_name": data.get("gpu_name", ""),
                    "transcription_mode": data.get("transcription_mode", "stems_default"),
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "error": data.get("error"),
                })
            return {"jobs": jobs}
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"获取任务列表失败: {exc}")

    @gateway.get("/api/jobs/{job_id}", dependencies=[Depends(verify_cloud_auth)])
    async def get_job(job_id: str) -> Dict[str, Any]:
        try:
            data = await job_store.get.aio(job_id)
            if not data:
                raise HTTPException(status_code=404, detail="任务不存在或已过期清理")
            payload = dict(data)
            if payload.get("status") == "completed" and payload.get("result") is None:
                result_file = jobs_root / job_id / "result.json"
                if not result_file.is_file():
                    await job_volume.reload.aio()
                if result_file.is_file():
                    payload["result"] = json.loads(result_file.read_text(encoding="utf-8"))
            return payload
        except HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"查询任务失败: {exc}")

    @gateway.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(verify_cloud_auth)])
    async def cancel_job(job_id: str) -> Dict[str, Any]:
        try:
            data = await job_store.get.aio(job_id)
            if not data:
                raise HTTPException(status_code=404, detail="任务不存在或已过期清理")
            payload = dict(data)
            cur_status = payload.get("status")
            if cur_status in ("completed", "failed", "cancelled"):
                return {"job_id": job_id, "status": cur_status, "cancelled": cur_status == "cancelled"}
            payload["status"] = "cancelled"
            payload["stage"] = "cancelled"
            payload["seq"] = int(payload.get("seq") or 0) + 1
            payload["message"] = "任务已取消"
            payload["updated_at"] = time.time()
            await job_store.put.aio(job_id, payload)
            call_id = payload.get("call_id")
            if call_id:
                try:
                    await modal.FunctionCall.from_id(call_id).cancel.aio()
                except Exception as exc:
                    print(f"[Modal] FunctionCall cancel warning for {call_id}: {exc}")
            return {"job_id": job_id, "status": "cancelled", "cancelled": True}
        except HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"取消任务失败: {exc}")

    @gateway.delete("/api/jobs/{job_id}", dependencies=[Depends(verify_cloud_auth)])
    async def delete_job(job_id: str) -> Dict[str, Any]:
        try:
            data = await job_store.get.aio(job_id)
            if isinstance(data, dict):
                call_id = data.get("call_id")
                if call_id and data.get("status") in ("queued", "processing"):
                    try:
                        await modal.FunctionCall.from_id(call_id).cancel.aio()
                    except Exception:
                        pass
                await job_store.put.aio(job_id, {**data, "status": "cancelled", "message": "任务已删除"})
            job_dir = jobs_root / job_id
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
                await job_volume.commit.aio()
            idx_list = await job_store.get.aio("__job_index__")
            if isinstance(idx_list, list):
                await job_store.put.aio("__job_index__", [jid for jid in idx_list if jid != job_id])
            return {"job_id": job_id, "deleted": True}
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"删除任务失败: {exc}")

    @gateway.get("/api/files/{job_id}/{stem_name}", dependencies=[Depends(verify_cloud_auth)])
    async def get_stem_file(job_id: str, stem_name: str):
        try:
            if stem_name not in VALID_STEMS:
                raise HTTPException(status_code=400, detail=f"非法分轨名: {stem_name}")
            data = await job_store.get.aio(job_id)
            if not data or data.get("status") != "completed":
                raise HTTPException(status_code=404, detail="分轨尚未就绪或任务已过期")
            await job_volume.reload.aio()
            fmt = data.get("stem_format", "mp3")
            stem_path = jobs_root / job_id / "stems" / f"{stem_name}.{fmt}"
            if not stem_path.is_file():
                raise HTTPException(status_code=404, detail="分轨文件不存在")
            media_type = "audio/ogg" if fmt == "ogg" else "audio/mpeg"
            return FileResponse(path=str(stem_path), media_type=media_type, filename=stem_path.name)
        except HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"下载分轨失败: {exc}")

    return gateway
