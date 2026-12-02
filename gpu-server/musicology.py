"""
AeroStage 3D GPU Server — Stage 3 Commercial-Grade Musicological Post-Processing
================================================================================
Turns raw polyphonic transcription into DAW-ready professional MIDI scores:
1. True BPM & Beat Grid Tracking (`BeatNet` / `librosa.beat.beat_track` / SciPy fallback)
2. 1/16th-Note Soft Grid Quantization (75% attraction on note onsets & offsets — tight yet human)
3. Same-Pitch Legato Merge (<= 100ms piano/guitar/synth; <= 130ms bass/strings/vocals)
4. Faithful 6-Stem `other` Routing (`synth` < 450ms, `strings` >= 450ms; `brass`/`woodwind` empty)
5. 50ms Cross-Track Same-Pitch Deduplication (ranked by true unnormalized physical stem RMS * velocity)
6. Krumhansl-Schmuckler Key Detection + Surgical Out-of-Key Glitch Filtering
   (removes ONLY tiny weak out-of-key glitches: duration < 120ms AND velocity < 0.45;
    preserves all expressive blue notes, modal borrowings & chromatic passing tones!)
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import signal

from dsp_utils import compute_p95_window_rms, compute_rms, release_gpu_memory
from transcribers import suppress_bass_overtone_ghosts

logger = logging.getLogger("aerostage-gpu-server.musicology")

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Standard Krumhansl-Schmuckler tonal key profiles (C major / C minor root = 0)
KS_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
KS_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

MAJOR_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
MINOR_INTERVALS = (0, 2, 3, 5, 7, 8, 10)


def get_beat_tracker_capability() -> str:
    try:
        import BeatNet  # noqa: F401

        return "BeatNet"
    except Exception:
        pass
    try:
        import librosa  # noqa: F401

        return "librosa.beat_track"
    except Exception:
        return "SciPy Autocorrelation"


# =============================================================================
# 1. TRUE BPM & BEAT GRID TRACKING
# =============================================================================
def _estimate_bpm_from_drums_fallback(drums: List[Dict[str, Any]]) -> float:
    kicks = [d["time"] for d in drums if d["type"] == "kick"]
    snares = [d["time"] for d in drums if d["type"] == "snare"]
    combined = [d["time"] for d in drums if d["type"] in ("kick", "snare")]
    if len(combined) < 6:
        return 120.0

    scores = np.zeros(121, dtype=np.float64)

    def vote(series: List[float], scale: float, max_ahead: int) -> None:
        n = len(series)
        for i in range(n):
            for j in range(i + 1, min(n, i + max_ahead)):
                dt = series[j] - series[i]
                if dt < 0.24 or dt > 1.60:
                    continue
                bpm = 60.0 / dt
                while bpm < 70.0:
                    bpm *= 2.0
                while bpm > 180.0:
                    bpm *= 0.5
                center = int(round(bpm)) - 65
                for delta, w in ((0, 1.0), (-1, 0.55), (1, 0.55), (-2, 0.20), (2, 0.20)):
                    idx = center + delta
                    if 0 <= idx < 121:
                        scores[idx] += w * scale

    vote(kicks, 1.45, 5)
    vote(snares, 1.30, 4)
    vote(combined, 0.75, 6)

    for idx in range(121):
        if 92 <= idx + 65 <= 168:
            scores[idx] *= 1.14
    return float(int(np.argmax(scores)) + 65)


def refine_bpm_subframe(
    onset_env: np.ndarray,
    fps: float,
    coarse_bpm: float,
    search_pct: float = 0.055,
) -> float:
    """
    Sub-frame continuous BPM refinement using unbiased multi-beat autocorrelation comb
    (1x, 2x, 4x, 8x beat lags for 4/4 + 1x, 3x, 6x for 3/4) within +/- 5.5% of `coarse_bpm`.

    Fixes librosa's integer frame-lag quantization trap: at 22050 Hz / hop 512, lag 21 is
    123.05 BPM and lag 22 is 117.45 BPM, making exact 120.0 BPM mathematically impossible to
    hit without multi-bar sub-frame interpolation!
    """
    if onset_env is None or onset_env.size < max(16, int(fps * 4.0)) or fps <= 1.0:
        return round(float(np.clip(coarse_bpm, 60.0, 200.0)), 1)

    x = np.asarray(onset_env, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - float(np.mean(x))
    if float(np.std(x)) <= 1e-7:
        return round(float(np.clip(coarse_bpm, 60.0, 200.0)), 1)

    n = x.size
    n_fft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=n_fft)
    acf = np.fft.irfft(fx * np.conj(fx), n=n_fft)[:n]
    counts = np.arange(n, 0, -1, dtype=np.float64)
    acf = acf / np.maximum(1.0, counts)
    if acf[0] <= 1e-12:
        return round(float(np.clip(coarse_bpm, 60.0, 200.0)), 1)
    acf = acf / acf[0]

    max_lag = min(n // 2 - 2, int(fps * 12.0))
    if max_lag < int(fps * 0.6):
        return round(float(np.clip(coarse_bpm, 60.0, 200.0)), 1)

    lag_axis = np.arange(max_lag + 1, dtype=np.float64)
    acf_slice = acf[: max_lag + 1]

    lo_bpm = max(58.0, float(coarse_bpm) * (1.0 - search_pct))
    hi_bpm = min(204.0, float(coarse_bpm) * (1.0 + search_pct))
    grid = np.arange(lo_bpm, hi_bpm + 1e-6, 0.05, dtype=np.float64)
    if grid.size < 3:
        return round(float(np.clip(coarse_bpm, 60.0, 200.0)), 1)

    def _comb_scores(cand_bpms: np.ndarray, mult_weights: Tuple[Tuple[float, float], ...]) -> np.ndarray:
        total = np.zeros_like(cand_bpms)
        w_sum = np.zeros_like(cand_bpms)
        for mult, w in mult_weights:
            lags = (60.0 * fps * mult) / cand_bpms
            valid = (lags >= 2.0) & (lags <= float(max_lag))
            if np.any(valid):
                vals = np.interp(lags[valid], lag_axis, acf_slice)
                total[valid] += w * vals
                w_sum[valid] += w
        return np.where(w_sum > 1e-6, total / np.maximum(1e-6, w_sum), -1.0)

    # Evaluate both duple/4-4 groove (1, 2, 4, 8 beats) and triple/3-4 waltz (1, 3, 6 beats)
    s4 = _comb_scores(grid, ((1.0, 0.30), (2.0, 0.28), (4.0, 0.28), (8.0, 0.14)))
    s3 = _comb_scores(grid, ((1.0, 0.38), (3.0, 0.38), (6.0, 0.24)))
    scores = np.maximum(s4, s3)

    best_idx = int(np.argmax(scores))
    best_val = float(scores[best_idx])
    best_bpm = float(grid[best_idx])
    if best_val <= 0.03:
        return round(float(np.clip(coarse_bpm, 60.0, 200.0)), 1)

    # Studio/DAW tracks almost always use exact integer BPMs: if peak is within 0.22 BPM of an
    # integer AND that integer scores >= 96% of the peak, lock crisply to the integer tempo.
    nearest_int = round(best_bpm)
    if abs(best_bpm - nearest_int) <= 0.22 and lo_bpm <= nearest_int <= hi_bpm:
        int_arr = np.array([float(nearest_int)], dtype=np.float64)
        int_score = float(
            max(
                _comb_scores(int_arr, ((1.0, 0.30), (2.0, 0.28), (4.0, 0.28), (8.0, 0.14)))[0],
                _comb_scores(int_arr, ((1.0, 0.38), (3.0, 0.38), (6.0, 0.24)))[0],
            )
        )
        if int_score >= best_val * 0.96:
            best_bpm = float(nearest_int)

    return round(float(np.clip(best_bpm, 60.0, 200.0)), 1)


def _compute_scipy_onset_env(mono_44100: np.ndarray, sr: int = 44100, hop_len: int = 512) -> Tuple[np.ndarray, float]:
    """Fast pure-SciPy spectral-flux onset envelope for subframe BPM refinement when librosa is absent."""
    clean = np.nan_to_num(mono_44100, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if clean.size < 2048:
        return np.zeros(0, dtype=np.float64), float(sr) / float(hop_len)
    _, _, z = signal.stft(clean, fs=sr, window="hann", nperseg=2048, noverlap=2048 - hop_len, boundary=None)
    mags = np.log1p(10.0 * np.abs(z).astype(np.float64))
    flux = np.sum(np.maximum(0.0, np.diff(mags, axis=1, prepend=mags[:, :1])), axis=0)
    flux[0] = 0.0
    return flux, float(sr) / float(hop_len)


def track_beats_and_bpm(
    mix_mono_44100: np.ndarray,
    drums_mono_44100: np.ndarray,
    drums_events: List[Dict[str, Any]],
    duration: float,
    sr: int = 44100,
) -> Tuple[float, np.ndarray, str]:
    """
    Accurately estimates song BPM & beat timestamps:
      1. `BeatNet` (if installed)
      2. `librosa.beat.beat_track` (hop=256 blended drums + mix onset envelope + subframe ACF comb refinement)
      3. SciPy onset autocorrelation + phase-aligned beat grid fallback
    """
    # Priority 1: BeatNet (optional deep beat tracker)
    try:
        from BeatNet.BeatNet import BeatNet  # type: ignore

        bn = BeatNet(1, mode="offline", inference_model="DBN", plot=[], thread=False)
        try:
            audio_22k = signal.resample_poly(mix_mono_44100, 1, 2).astype(np.float32)
            out = bn.process(audio_22k)
            if out is not None and len(out) >= 4:
                beats = np.asarray(out[:, 0], dtype=np.float64)
                diffs = np.diff(beats)
                valid = diffs[(diffs > 0.25) & (diffs < 1.5)]
                if valid.size >= 3:
                    bpm = float(np.clip(60.0 / float(np.median(valid)), 60.0, 200.0))
                    return round(bpm, 1), beats, "BeatNet"
        finally:
            del bn
            release_gpu_memory()
    except Exception:
        pass

    # Priority 2: librosa.beat.beat_track on blended drums + full-mix onset strength (hop=256 for 2x precision)
    try:
        import librosa

        # Downsample 44.1k -> 22.05k for fast, high-resolution beat tracking (11.61 ms/frame)
        mix_clean = np.nan_to_num(mix_mono_44100, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        mix_22k = signal.resample_poly(mix_clean, 1, 2).astype(np.float32)
        sr_22k = sr // 2
        hop_len = 256
        fps = sr_22k / float(hop_len)

        onset_mix = librosa.onset.onset_strength(y=mix_22k, sr=sr_22k, hop_length=hop_len)
        onset_mix = np.nan_to_num(onset_mix, nan=0.0, posinf=0.0, neginf=0.0)
        if drums_mono_44100.size == mix_mono_44100.size and compute_rms(drums_mono_44100) > 5e-3:
            drums_clean = np.nan_to_num(drums_mono_44100, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            drums_22k = signal.resample_poly(drums_clean, 1, 2).astype(np.float32)
            onset_drums = librosa.onset.onset_strength(y=drums_22k, sr=sr_22k, hop_length=hop_len)
            onset_drums = np.nan_to_num(onset_drums, nan=0.0, posinf=0.0, neginf=0.0)
            m = min(onset_mix.size, onset_drums.size)
            # Blend 65% isolated drums + 35% full mix so drumless intros still track cleanly
            onset_env = 0.65 * onset_drums[:m] + 0.35 * onset_mix[:m]
        else:
            onset_env = onset_mix

        if onset_env.size < 8 or float(np.max(onset_env)) <= 1e-6:
            raise ValueError("onset_env 全零或过短，跳过 librosa 节拍追踪")

        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr_22k,
            hop_length=hop_len,
            start_bpm=120.0,
            tightness=100,
        )
        tempo_arr = np.asarray(tempo, dtype=np.float64).reshape(-1)
        bpm_val = float(tempo_arr[0]) if tempo_arr.size > 0 else float("nan")
        if not math.isfinite(bpm_val) or bpm_val <= 10.0:
            raise ValueError(f"librosa 返回非法 BPM: {bpm_val}")

        # Normalize octave if librosa returns half-time (< 68 BPM) or extreme double-time (> 195 BPM)
        if 35.0 <= bpm_val < 68.0:
            bpm_val *= 2.0
        elif bpm_val > 195.0:
            bpm_val *= 0.5
        coarse_bpm = float(np.clip(bpm_val, 60.0, 200.0))

        # Sub-frame multi-bar ACF comb refinement breaks librosa's integer frame-lag quantization!
        refined_bpm = refine_bpm_subframe(onset_env, fps, coarse_bpm)
        if abs(refined_bpm - coarse_bpm) >= 0.4:
            try:
                _, beat_frames = librosa.beat.beat_track(
                    onset_envelope=onset_env,
                    sr=sr_22k,
                    hop_length=hop_len,
                    bpm=refined_bpm,
                    tightness=140,
                )
            except TypeError:
                _, beat_frames = librosa.beat.beat_track(
                    onset_envelope=onset_env,
                    sr=sr_22k,
                    hop_length=hop_len,
                    start_bpm=refined_bpm,
                    tightness=140,
                )

        beat_times = librosa.frames_to_time(beat_frames, sr=sr_22k, hop_length=hop_len).astype(np.float64)
        beat_times = beat_times[np.isfinite(beat_times)]

        if beat_times.size >= 4:
            return round(refined_bpm, 1), beat_times, "librosa.beat_track"
    except Exception as exc:
        logger.info("librosa.beat_track 不可用或跳过，使用 SciPy 节拍追踪回退: %s", exc)

    # Priority 3: Pure-SciPy onset-envelope / drum-onset BPM + subframe ACF comb refinement + phase-aligned beat grid
    coarse_bpm = _estimate_bpm_from_drums_fallback(drums_events)
    if mix_mono_44100.size >= sr * 4:
        env_mix, fps_sp = _compute_scipy_onset_env(mix_mono_44100, sr=sr, hop_len=512)
        if drums_mono_44100.size == mix_mono_44100.size and compute_rms(drums_mono_44100) > 5e-3:
            env_dr, _ = _compute_scipy_onset_env(drums_mono_44100, sr=sr, hop_len=512)
            m = min(env_mix.size, env_dr.size)
            env_sp = 0.65 * env_dr[:m] + 0.35 * env_mix[:m]
        else:
            env_sp = env_mix
        bpm = refine_bpm_subframe(env_sp, fps_sp, coarse_bpm)
    else:
        bpm = coarse_bpm

    beat_sec = 60.0 / max(60.0, min(200.0, bpm))
    # Align grid phase to the strongest kick/snare cluster
    anchor_times = [d["time"] for d in drums_events if d["type"] in ("kick", "snare")]
    if anchor_times:
        phases = np.mod(np.asarray(anchor_times, dtype=np.float64), beat_sec)
        # Circular mean for beat phase
        ang = 2.0 * np.pi * phases / beat_sec
        mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
        if mean_ang < 0:
            mean_ang += 2.0 * np.pi
        phase = mean_ang * beat_sec / (2.0 * np.pi)
    else:
        phase = 0.0

    n_beats = max(2, int(math.ceil(duration / beat_sec)) + 2)
    beat_times = phase + np.arange(n_beats, dtype=np.float64) * beat_sec
    beat_times = beat_times[beat_times <= duration + beat_sec]
    return round(bpm, 1), beat_times, "SciPy BeatGrid"


# =============================================================================
# 2. BEAT-1 PHASE ALIGNMENT + 1/16TH-NOTE GRID 75% SOFT QUANTIZATION
# =============================================================================
def compute_beat_offset(beat_times: np.ndarray, bpm: float) -> float:
    """
    Computes Beat 1 phase offset in [0, beat_sec) from tracked beats using circular mean
    anchored to beat_times[0]. Aligning exported MIDI to this beat_offset eliminates the
    ~0.25-beat bar-line drift when importing into FL Studio / Ableton Live.
    """
    raw_bpm = float(bpm) if (bpm is not None and math.isfinite(float(bpm)) and float(bpm) > 0) else 120.0
    safe_bpm = max(50.0, min(220.0, raw_bpm))
    beat_sec = 60.0 / safe_bpm
    if beat_times is None:
        return 0.0
    beats = np.asarray(beat_times, dtype=np.float64)
    if beats.size == 0:
        return 0.0
    beats = np.sort(beats[np.isfinite(beats) & (beats >= 0.0)])
    if beats.size == 0:
        return 0.0
    if beats.size < 3:
        return round(float(beats[0] % beat_sec), 4)
    phases = np.mod(beats, beat_sec)
    ang = 2.0 * np.pi * phases / beat_sec
    s_mean = float(np.mean(np.sin(ang)))
    c_mean = float(np.mean(np.cos(ang)))
    if (s_mean * s_mean + c_mean * c_mean) < 0.04:
        # Tempo drifted strongly; anchor directly to Beat 1 timestamp modulo beat_sec
        return round(float(beats[0] % beat_sec), 4)
    mean_ang = math.atan2(s_mean, c_mean)
    if mean_ang < 0.0:
        mean_ang += 2.0 * np.pi
    offset = mean_ang * beat_sec / (2.0 * np.pi)
    if offset >= beat_sec - 1e-4:
        offset = 0.0
    return round(float(offset), 4)


def build_16th_grid(
    beat_times: np.ndarray,
    bpm: float,
    duration: float,
    beat_offset: float = 0.0,
) -> np.ndarray:
    """Builds a monotonically increasing 1/16th-note grid phase-aligned to Beat 1 (`beat_offset`)."""
    raw_bpm = float(bpm) if (bpm is not None and math.isfinite(float(bpm)) and float(bpm) > 0) else 120.0
    safe_bpm = max(50.0, min(220.0, raw_bpm))
    safe_dur = float(duration) if (duration is not None and math.isfinite(float(duration)) and float(duration) > 0) else 10.0
    beat_sec = 60.0 / safe_bpm
    step_16th = beat_sec / 4.0
    safe_off = float(beat_offset) % beat_sec if math.isfinite(float(beat_offset)) else 0.0

    if beat_times is None or beat_times.size < 2:
        n = max(4, int(math.ceil((safe_dur + 1.0) / step_16th)) + 2)
        grid = safe_off + np.arange(-4, n, dtype=np.float64) * step_16th
        return np.unique(grid[grid >= 0.0])

    beats = np.asarray(beat_times, dtype=np.float64)
    beats = np.sort(beats[np.isfinite(beats)])
    if beats.size < 2:
        n = max(4, int(math.ceil((safe_dur + 1.0) / step_16th)) + 2)
        grid = safe_off + np.arange(-4, n, dtype=np.float64) * step_16th
        return np.unique(grid[grid >= 0.0])

    # Gently pull each beat point's fractional residual toward the coherent beat_offset phase
    # when the track is steady-tempo (median IBI within +/- 4% of beat_sec), eliminating micro-jitter!
    diffs = np.diff(beats)
    if diffs.size >= 3 and abs(float(np.median(diffs)) - beat_sec) <= beat_sec * 0.04:
        k_idx = np.round((beats - safe_off) / beat_sec)
        ideal = safe_off + k_idx * beat_sec
        err = ideal - beats
        # Blend 65% toward steady-phase beat line when within 45ms so DAW bar lines stay razor-tight
        close = np.abs(err) <= 0.045
        beats = np.where(close, beats + 0.65 * err, beats)
        beats = np.sort(beats)

    grid_pts: List[float] = []

    # Extend backward while t >= 0.0 anchored strictly to beats[0] phase (never clamp negative ticks to 0.0!)
    t = float(beats[0]) - step_16th
    pre: List[float] = []
    while t >= 0.0:
        pre.append(t)
        t -= step_16th
    grid_pts.extend(reversed(pre))

    # Subdivide every consecutive beat pair into 4 equal 1/16th steps (handles human tempo drift)
    for k in range(beats.size - 1):
        b0, b1 = float(beats[k]), float(beats[k + 1])
        dt = b1 - b0
        if dt <= 1e-4:
            continue
        sub = dt / 4.0
        for s in range(4):
            grid_pts.append(b0 + s * sub)

    # Extend forward past end of track
    t = float(beats[-1])
    end_limit = max(safe_dur, t) + step_16th * 8.0
    while t <= end_limit:
        grid_pts.append(t)
        t += step_16th

    return np.unique(np.asarray(grid_pts, dtype=np.float64))


def _snap_time_soft(t: float, grid: np.ndarray, strength: float = 0.75) -> float:
    idx = int(np.searchsorted(grid, t))
    if idx <= 0:
        nearest = float(grid[0])
    elif idx >= grid.size:
        nearest = float(grid[-1])
    else:
        g_lo, g_hi = float(grid[idx - 1]), float(grid[idx])
        nearest = g_lo if abs(t - g_lo) <= abs(g_hi - t) else g_hi
    return max(0.0, t + strength * (nearest - t))


def deduplicate_same_track_collisions(
    notes: List[Dict[str, Any]],
    collision_window_sec: float = 0.018,
    min_gap_sec: float = 0.012,
    min_dur: float = 0.035,
) -> List[Dict[str, Any]]:
    """
    Post-quantize same-pitch collision guard:
    - Collapses exact or near-exact (<= 18ms) same-pitch collisions created when strict grid snapping
      pulls two adjacent same-pitch notes onto the same 16th-note grid slot, keeping max velocity
      and full sustained span (never leaving a 40ms stub colliding with a long sustained note!).
    - Trims earlier overlapping same-pitch note tails cleanly so MIDI NoteOff always precedes next NoteOn.
    """
    if len(notes) <= 1:
        return [dict(n) for n in notes]

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda n: (int(n["midi"]), float(n["time"]), -float(n["duration"]), -float(n["velocity"])),
    )
    cleaned: List[Dict[str, Any]] = []
    for cur in ordered:
        if cleaned and int(cleaned[-1]["midi"]) == int(cur["midi"]):
            prev = cleaned[-1]
            dt = float(cur["time"]) - float(prev["time"])
            if dt <= collision_window_sec:
                prev_end = float(prev["time"]) + float(prev["duration"])
                cur_end = float(cur["time"]) + float(cur["duration"])
                new_end = max(prev_end, cur_end)
                prev["duration"] = round(max(min_dur, new_end - float(prev["time"])), 4)
                prev["velocity"] = round(max(float(prev["velocity"]), float(cur["velocity"])), 4)
                continue
            max_prev_dur = dt - min_gap_sec
            if float(prev["duration"]) > max_prev_dur:
                trimmed = max(0.018, min(float(prev["duration"]), max_prev_dur))
                prev["duration"] = round(trimmed, 4)
        cleaned.append(cur)

    cleaned.sort(key=lambda x: (float(x["time"]), int(x["midi"])))
    return cleaned


def soft_quantize_notes_16th(
    notes: List[Dict[str, Any]],
    grid_16th: np.ndarray,
    strength: float = 0.75,
    min_dur: float = 0.085,
) -> List[Dict[str, Any]]:
    """
    Soft/strict quantization of note onset (`time`) and offset (`time + duration`)
    toward the nearest 1/16th-note beat grid point, followed by same-pitch collision deduplication.
    """
    if not notes or grid_16th.size < 2:
        return notes

    out: List[Dict[str, Any]] = []
    for n in notes:
        t_on = float(n["time"])
        old_dur = max(0.02, float(n["duration"]))
        t_off = t_on + old_dur
        q_on = _snap_time_soft(t_on, grid_16th, strength)
        q_off = _snap_time_soft(t_off, grid_16th, strength)
        dur = max(min_dur, min(8.0, q_off - q_on))
        item = dict(n)
        item["time"] = round(q_on, 4)
        item["duration"] = round(dur, 4)
        if item.get("pitch_curve"):
            scale = dur / old_dur
            item["pitch_curve"] = [
                [round(float(pt[0]) * scale, 3), pt[1], pt[2]] for pt in item["pitch_curve"]
            ]
        out.append(item)

    return deduplicate_same_track_collisions(out, collision_window_sec=0.018, min_gap_sec=0.012, min_dur=min_dur)


def soft_quantize_drums_16th(
    drums: List[Dict[str, Any]],
    grid_16th: np.ndarray,
    strength: float = 0.75,
) -> List[Dict[str, Any]]:
    """75% soft quantization of drum hit onsets to the 1/16th grid (preserves hit duration & prevents exact duplicate collisions)."""
    if not drums or grid_16th.size < 2:
        return drums

    quantized: List[Dict[str, Any]] = []
    for d in drums:
        item = dict(d)
        item["time"] = round(_snap_time_soft(float(d["time"]), grid_16th, strength), 4)
        quantized.append(item)

    # Deduplicate same drum piece colliding within 35ms after snapping (keep stronger velocity)
    quantized.sort(key=lambda x: (x["type"], x["time"], -x["velocity"]))
    deduped: List[Dict[str, Any]] = []
    for d in quantized:
        if deduped and deduped[-1]["type"] == d["type"] and (d["time"] - deduped[-1]["time"]) < 0.035:
            if d["velocity"] > deduped[-1]["velocity"]:
                deduped[-1] = d
            continue
        deduped.append(d)

    deduped.sort(key=lambda x: x["time"])
    return deduped


# =============================================================================
# 3. LEGATO MERGE + FAITHFUL 6-STEM ROUTING + CROSS-TRACK DEDUPLICATION
# =============================================================================
def enforce_piano_rearticulation_gap(
    notes: List[Dict[str, Any]],
    gap_sec: float = 0.014,
    min_dur: float = 0.035,
) -> List[Dict[str, Any]]:
    """
    Preserves crisp rapid repeated piano strikes (e.g. Rush E):
    - NEVER merges consecutive same-pitch piano notes.
    - If two adjacent same-pitch notes touch or overlap, trims the earlier note to leave a
      clean 14ms key-rebound gap so 3D piano keys visibly bounce on every strike.
    """
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (int(n["midi"]), float(n["time"]), -float(n["velocity"])))
    cleaned: List[Dict[str, Any]] = []
    for raw in ordered:
        n = dict(raw)
        if cleaned and int(cleaned[-1]["midi"]) == int(n["midi"]):
            prev = cleaned[-1]
            dt = float(n["time"]) - float(prev["time"])
            # Collapse exact/sub-18ms duplicate triggers of the same strike
            if dt <= gap_sec + 0.004:
                if float(n["velocity"]) > float(prev["velocity"]):
                    cleaned[-1] = n
                continue
            max_prev_dur = dt - gap_sec
            if float(prev["duration"]) > max_prev_dur:
                trimmed = max(min_dur, max_prev_dur)
                if trimmed >= dt - 0.004:
                    trimmed = max(0.018, dt - gap_sec)
                prev["duration"] = round(trimmed, 4)
                if prev.get("pitch_curve"):
                    prev["pitch_curve"] = [
                        pt for pt in prev["pitch_curve"] if float(pt[0]) <= trimmed + 0.005
                    ] or prev["pitch_curve"][:1]
        if float(n["duration"]) >= 0.032:
            cleaned.append(n)
    cleaned.sort(key=lambda x: float(x["time"]))
    return cleaned


def promote_sweep_partials_to_synth_notes(
    synth_notes: List[Dict[str, Any]],
    ripx_partials: Optional[List[Dict[str, Any]]],
    max_promoted: int = 80,
) -> List[Dict[str, Any]]:
    """
    Promotes strong continuous pitch-sweep / siren / glissando partials from `other` -> `synth`
    into real clickable/editable `synth` NoteEvents (with full continuous pitch_curve) when
    discrete pitch transcribers miss rapidly gliding non-diatonic sweeps.
    """
    if not ripx_partials:
        return synth_notes

    cands: List[Tuple[float, Dict[str, Any], float, float]] = []
    for p in ripx_partials:
        if p.get("inst") != "synth":
            continue
        pts = p.get("c") or []
        dur = float(p.get("d", 0.0))
        vel = float(p.get("v", 0.0))
        if len(pts) < 4 or dur < 0.30 or vel < 0.44:
            continue
        pitches = [float(pt[1]) for pt in pts if len(pt) >= 3 and math.isfinite(float(pt[1]))]
        if len(pitches) < 4:
            continue
        lo_m = min(pitches)
        hi_m = max(pitches)
        span = hi_m - lo_m
        # Reject sub-C3 boom/impact rumble (< MIDI 48) and implausible >14st noise sweeps
        if lo_m < 48.0 or span < 1.2 or span > 14.0:
            continue
        # Reject chaotic zig-zag SFX/drum-fill noise bursts: genuine synth sirens/glides move smoothly
        total_path = 0.0
        max_step = 0.0
        reversals = 0
        last_dir = 0
        for idx in range(1, len(pitches)):
            dp = pitches[idx] - pitches[idx - 1]
            adp = abs(dp)
            total_path += adp
            if adp > max_step:
                max_step = adp
            if adp >= 0.35:
                cur_dir = 1 if dp > 0 else -1
                if last_dir != 0 and cur_dir != last_dir:
                    reversals += 1
                last_dir = cur_dir
        max_reversals = max(2, int(dur * 2.2))
        if max_step > 2.8 or total_path > span * 2.15 + 0.8 or reversals > max_reversals:
            continue
        cands.append((vel * math.sqrt(dur) * min(3.0, span), p, pitches[0], span))

    if not cands:
        return synth_notes

    cands.sort(key=lambda x: -x[0])
    out = list(synth_notes)
    promoted = 0
    for _, p, start_m, _ in cands:
        if promoted >= max_promoted:
            break
        t0 = float(p["t"])
        dur = min(8.0, float(p["d"]))
        midi = max(24, min(108, int(round(start_m))))
        # Skip if synth already has a note overlapping this sweep region
        overlap = any(
            abs(float(n["midi"]) - midi) <= 3
            and float(n["time"]) <= t0 + dur + 0.12
            and float(n["time"]) + float(n["duration"]) >= t0 - 0.12
            for n in out
        )
        if overlap:
            continue
        curve = [
            [
                round(float(pt[0]), 3),
                round(float(pt[1]) - float(midi), 3),
                round(max(0.18, min(1.0, float(pt[2]))), 2),
            ]
            for pt in p["c"]
            if len(pt) >= 3
        ]
        out.append(
            {
                "midi": midi,
                "time": round(t0, 4),
                "duration": round(dur, 4),
                "velocity": round(max(0.42, min(0.94, float(p["v"]) * 0.88)), 4),
                "pitch_curve": curve,
            }
        )
        promoted += 1

    if promoted > 0:
        out.sort(key=lambda x: float(x["time"]))
    return out


_HARMONIC_SEMITONES = (12.0, 19.02, 24.0, 27.86, 31.02, 33.69, 36.0)


def rescue_uncovered_strong_partials(
    notes: List[Dict[str, Any]],
    ripx_partials: Optional[List[Dict[str, Any]]],
    inst_name: str,
    min_midi: int,
    max_midi: int,
    min_vel: float = 0.62,
    min_dur: float = 0.20,
    max_rescued: int = 80,
) -> List[Dict[str, Any]]:
    """
    Rescues strong uncovered fundamental notes (especially quarter-tone bends, sliding bass notes,
    and expressive guitar vibrato that straddle Basic Pitch's discrete 88-key semitone grid)
    directly from continuous RipX harmonic partials, while strictly rejecting:
      - empty/gated tracks (never resurrects a 0-note track),
      - partials already covered by an existing NoteEvent on the same track,
      - integer harmonic overtones (+12/+19/+24/+28/+31/+34/+36) of ANY active lower note OR lower partial.
    """
    if not notes or not ripx_partials:
        return notes

    inst_partials: List[Tuple[Dict[str, Any], float, float, float]] = []
    for p in ripx_partials:
        if p.get("inst") != inst_name:
            continue
        pts = p.get("c") or []
        if len(pts) < 3:
            continue
        pitches = [float(pt[1]) for pt in pts if len(pt) >= 3 and math.isfinite(float(pt[1]))]
        if len(pitches) < 3:
            continue
        pitches_s = sorted(pitches)
        med = pitches_s[len(pitches_s) // 2]
        inst_partials.append((p, med, pitches_s[0], pitches_s[-1]))

    if not inst_partials:
        return notes

    # Precompute existing note time + pitch span (including pitch_curve range)
    existing_spans: List[Tuple[float, float, float, float, float]] = []
    for n in notes:
        t0 = float(n["time"])
        t1 = t0 + float(n["duration"])
        m0 = float(n["midi"])
        c = n.get("pitch_curve") or []
        if c:
            offs = [float(pt[1]) for pt in c if len(pt) >= 2]
            lo, hi = (m0 + min(offs), m0 + max(offs)) if offs else (m0, m0)
        else:
            lo, hi = m0, m0
        existing_spans.append((t0, t1, m0, lo, hi))

    cands: List[Tuple[float, Dict[str, Any], float, float, float]] = []
    is_bass = inst_name == "bass"
    for p, med, p_lo, p_hi in inst_partials:
        dur = float(p.get("d", 0.0))
        vel = float(p.get("v", 0.0))
        if dur < min_dur or vel < min_vel:
            continue
        midi_int = int(round(med))
        if midi_int < min_midi or midi_int > max_midi:
            continue
        t0 = float(p["t"])
        t1 = t0 + dur

        # 1. Skip if already covered by an existing note on this track
        covered = any(
            min(t1, nt1) - max(t0, nt0) >= min(0.10, dur * 0.35)
            and (p_hi >= nlo - 1.35 and p_lo <= nhi + 1.35)
            for nt0, nt1, _, nlo, nhi in existing_spans
        )
        if covered:
            continue

        # 2. Skip if this is a physical harmonic overtone of any active lower note on this track
        is_note_overtone = any(
            min(t1, nt1) - max(t0, nt0) >= min(0.08, dur * 0.28)
            and any(abs((med - nm) - h) <= 0.85 for h in _HARMONIC_SEMITONES)
            for nt0, nt1, nm, _, _ in existing_spans
        )
        if is_note_overtone:
            continue

        # 3. Skip if this is an upper harmonic overtone of a lower active partial on the same stem
        is_partial_overtone = any(
            (op is not p)
            and float(op.get("v", 0.0)) >= vel * 0.48
            and (min(t1, float(op["t"]) + float(op.get("d", 0.0))) - max(t0, float(op["t"])))
            >= min(0.08, dur * 0.30)
            and any(abs((med - omed) - h) <= 0.85 for h in _HARMONIC_SEMITONES)
            for op, omed, _, _ in inst_partials
        )
        if is_partial_overtone:
            continue

        score = vel * math.sqrt(min(2.0, dur))
        if is_bass:
            score *= 1.0 + 0.40 * max(0.0, min(1.0, (56.0 - med) / 28.0))
        cands.append((score, p, med, p_lo, p_hi))

    if not cands:
        return notes

    cands.sort(key=lambda x: -x[0])
    out = list(notes)
    rescued_spans: List[Tuple[float, float, float]] = []
    rescued = 0
    for _, p, med, _, _ in cands:
        if rescued >= max_rescued:
            break
        t0 = float(p["t"])
        dur = min(8.0, float(p["d"]))
        t1 = t0 + dur
        midi = max(min_midi, min(max_midi, int(round(med))))

        # Avoid double-rescuing overlapping partials on the same pitch or overtone of a just-rescued fundamental
        dup = any(
            min(t1, rt1) - max(t0, rt0) >= min(0.08, dur * 0.30)
            and (
                abs(med - rm) <= 1.5
                or any(abs((med - rm) - h) <= 0.85 for h in _HARMONIC_SEMITONES)
            )
            for rt0, rt1, rm in rescued_spans
        )
        if dup:
            continue

        curve = [
            [
                round(float(pt[0]), 3),
                round(float(pt[1]) - float(midi), 3),
                round(max(0.18, min(1.0, float(pt[2]))), 2),
            ]
            for pt in p["c"]
            if len(pt) >= 3
        ]
        out.append(
            {
                "midi": midi,
                "time": round(t0, 4),
                "duration": round(dur, 4),
                "velocity": round(max(0.45, min(0.94, float(p["v"]) * 0.90)), 4),
                "pitch_curve": curve,
            }
        )
        rescued_spans.append((t0, t1, med))
        rescued += 1

    if rescued > 0:
        out.sort(key=lambda x: float(x["time"]))
    return out


def _has_physical_reattack(
    stem_raw: np.ndarray,
    prev_start: float,
    prev_end: float,
    next_time: float,
    sr: int = 44100,
) -> bool:
    """
    Detects whether `next_time` exhibits a genuine physical re-attack (pluck/strum/pick strike)
    rather than a continuous-sustain dropout. Checks valley-to-attack energy surge across the boundary.
    """
    n_len = stem_raw.size
    if n_len < 4410:
        return False
    t_idx = max(0, min(n_len - 1, int(next_time * sr)))
    win_post = max(256, int(0.035 * sr))
    post_end = min(n_len, t_idx + win_post)
    if post_end <= t_idx + 128:
        return False
    post_rms = compute_rms(stem_raw[t_idx:post_end])
    if post_rms < 1e-4:
        return False

    # Measure immediate pre-onset RMS [next_time - 35ms, next_time - 5ms]
    pre_s0 = max(0, t_idx - int(0.035 * sr))
    pre_s1 = max(pre_s0 + 128, t_idx - int(0.005 * sr))
    pre_rms = compute_rms(stem_raw[pre_s0:min(n_len, pre_s1)])

    # Scan minimum 12ms valley RMS in [max(prev_start + 20ms, prev_end - 35ms), next_time + 4ms]
    v_start = max(int((prev_start + 0.020) * sr), int((prev_end - 0.035) * sr))
    v_end = min(n_len, t_idx + int(0.004 * sr))
    v_win = max(128, int(0.012 * sr))
    valley_rms = pre_rms
    if v_end > v_start + v_win:
        pos = v_start
        while pos + v_win <= v_end:
            r = compute_rms(stem_raw[pos : pos + v_win])
            if r < valley_rms:
                valley_rms = r
            pos += v_win // 2

    # +3.0 dB energy jump from valley or +2.8 dB over pre-window -> genuine re-attack!
    return (post_rms >= valley_rms * 1.42) or (post_rms >= pre_rms * 1.38)


def merge_legato_notes(
    notes: List[Dict[str, Any]],
    max_gap_sec: float,
    min_dur: float = 0.085,
    stem_raw: Optional[np.ndarray] = None,
    preserve_reattacks: bool = False,
    sr: int = 44100,
) -> List[Dict[str, Any]]:
    if len(notes) <= 1:
        return [n for n in notes if n["duration"] >= min_dur]
    ordered = sorted(notes, key=lambda n: (n["midi"], n["time"]))
    has_audio = stem_raw is not None and stem_raw.size >= 4410
    merged: List[Dict[str, Any]] = []
    for n in ordered:
        if merged:
            last = merged[-1]
            prev_end = last["time"] + last["duration"]
            gap = n["time"] - prev_end
            if last["midi"] == n["midi"] and gap <= max_gap_sec:
                reattack = False
                if has_audio:
                    reattack = _has_physical_reattack(stem_raw, last["time"], prev_end, n["time"], sr=sr)
                elif preserve_reattacks:
                    if gap > 0.028 and last["duration"] >= 0.080 and n["duration"] >= 0.080 and n["velocity"] >= last["velocity"] * 0.94:
                        reattack = True
                if not reattack:
                    dt_shift = max(0.0, float(n["time"]) - float(last["time"]))
                    new_end = max(prev_end, n["time"] + n["duration"])
                    last["duration"] = round(min(30.0, new_end - last["time"]), 4)
                    last["velocity"] = round(max(last["velocity"], n["velocity"]), 4)
                    next_curve = n.get("pitch_curve")
                    if next_curve:
                        base = list(last.get("pitch_curve") or [])
                        for pt in next_curve:
                            st = round(float(pt[0]) + dt_shift, 3)
                            if st <= last["duration"] + 0.02 and (not base or st > base[-1][0] + 0.015):
                                base.append([st, pt[1], pt[2]])
                        if len(base) > 56:
                            step = (len(base) + 47) // 48
                            compact = base[::step]
                            if compact[-1][0] < base[-1][0]:
                                compact.append(base[-1])
                            base = compact
                        last["pitch_curve"] = base
                    continue
        merged.append(dict(n))
    merged = [n for n in merged if n["duration"] >= min_dur]
    merged.sort(key=lambda n: n["time"])
    return merged


def _harmonic_energy_at_midi(seg: np.ndarray, midi: int, sr: int = 44100) -> float:
    """Narrowband harmonic amplitude at f0, 2*f0, 3*f0 (isolates an individual note in a polyphonic stem)."""
    n = seg.size
    if n < 64:
        return 0.0
    f0 = 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))
    win = np.hanning(n).astype(np.float64)
    xw = seg.astype(np.float64) * win
    t = np.arange(n, dtype=np.float64) / float(sr)
    total_e = 0.0
    w_sum = 0.0
    for h, w in ((1.0, 1.0), (2.0, 0.55), (3.0, 0.30)):
        fh = f0 * h
        if fh >= sr * 0.45:
            break
        ang = 2.0 * math.pi * fh * t
        re = float(np.dot(xw, np.cos(ang)))
        im = float(np.dot(xw, np.sin(ang)))
        mag = math.hypot(re, im) / (n * 0.5 + 1e-9)
        total_e += w * mag
        w_sum += w
    return total_e / max(w_sum, 1e-6)


def calibrate_note_velocities_harmonic(
    notes: List[Dict[str, Any]],
    stem_raw: Optional[np.ndarray],
    sr: int = 44100,
) -> List[Dict[str, Any]]:
    """
    Separates detector confidence (`confidence`) from note-specific physical loudness (`velocity`)
    using narrowband harmonic energy at each note's exact (f0, 2*f0, 3*f0) rather than raw neural
    probability or shared broadband polyphonic stem RMS. Also extracts `amplitude_envelope` for long notes.
    """
    if not notes:
        return notes
    has_audio = stem_raw is not None and stem_raw.size >= 4410
    energies: List[float] = []
    for n in notes:
        if "confidence" not in n or n["confidence"] is None:
            n["confidence"] = round(max(0.05, min(1.0, float(n.get("velocity", 0.7)))), 4)
        if not has_audio:
            energies.append(0.0)
            continue
        t0 = float(n["time"])
        dur = float(n["duration"])
        s0 = max(0, min(stem_raw.size - 1, int(t0 * sr)))
        win_sec = max(0.045, min(0.18, dur))
        s1 = min(stem_raw.size, s0 + int(win_sec * sr))
        energies.append(_harmonic_energy_at_midi(stem_raw[s0:s1], int(n["midi"]), sr=sr))

    if not has_audio:
        return notes

    pos = [e for e in energies if e > 1e-6]
    if not pos:
        return notes
    ref = float(np.percentile(pos, 95))
    if ref <= 1e-6:
        return notes

    for n, e in zip(notes, energies):
        ratio = max(0.0, e / ref)
        # Compress physical dynamic ratio perceptually into [0.18, 0.98] without collapsing dynamics
        phys_vel = 0.18 + 0.80 * (min(1.35, ratio) / 1.35) ** 0.58
        n["velocity"] = round(max(0.16, min(0.98, phys_vel)), 4)

        dur = float(n["duration"])
        if dur >= 0.55:
            steps = max(4, min(10, int(dur / 0.16)))
            t0 = float(n["time"])
            env_pts: List[List[float]] = []
            peak_e = max(e, 1e-6)
            for k in range(steps):
                dt = (k / float(steps - 1)) * dur
                c0 = max(0, min(stem_raw.size - 1, int((t0 + dt) * sr)))
                c1 = min(stem_raw.size, c0 + int(0.05 * sr))
                ek = _harmonic_energy_at_midi(stem_raw[c0:c1], int(n["midi"]), sr=sr)
                if ek > peak_e:
                    peak_e = ek
                env_pts.append([round(dt, 3), ek])
            n["amplitude_envelope"] = [
                [pt[0], round(max(0.02, min(1.0, pt[1] / peak_e)), 3)] for pt in env_pts
            ]
    return notes


def route_other_stem_notes(
    other_notes: List[Dict[str, Any]],
    other_stem_raw: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Acoustic-cue routing for `other` stem -> `strings` vs `synth` (never forces brass/woodwind,
    and never classifies solely on duration without marking low-confidence ambiguity):
    - Uses onset swell ratio (`att_rms / body_rms`), HF brightness (ZCR), and pitch-glide span.
    - Sets `timbre_hint`: `"strings"`, `"synth"`, or `"uncertain"` when acoustic evidence is ambiguous.
    """
    has_audio = other_stem_raw is not None and other_stem_raw.size >= 4410
    pre = merge_legato_notes(other_notes, 0.110, stem_raw=other_stem_raw, preserve_reattacks=has_audio)
    strings: List[Dict[str, Any]] = []
    synth: List[Dict[str, Any]] = []

    for n in pre:
        dur = float(n["duration"])
        curve = n.get("pitch_curve") or []
        glide_span = 0.0
        if len(curve) >= 3:
            offs = [float(pt[1]) for pt in curve if len(pt) >= 2]
            if offs:
                glide_span = max(offs) - min(offs)

        bow_swell = False
        sharp_attack = False
        bright_zcr = False
        if has_audio:
            t0 = float(n["time"])
            s0 = max(0, min(other_stem_raw.size - 1, int(t0 * 44100)))
            s_att = min(other_stem_raw.size, s0 + int(0.040 * 44100))
            s_mid0 = min(other_stem_raw.size, s0 + int(0.090 * 44100))
            s_mid1 = min(other_stem_raw.size, int((t0 + min(dur, 0.50)) * 44100))
            if s_att > s0 + 64 and s_mid1 > s_mid0 + 256:
                att_rms = compute_rms(other_stem_raw[s0:s_att])
                body_seg = other_stem_raw[s_mid0:s_mid1]
                body_rms = compute_rms(body_seg)
                if body_rms > 1e-5:
                    ratio = att_rms / body_rms
                    if ratio < 0.85:
                        bow_swell = True
                    elif ratio > 1.28:
                        sharp_attack = True
                    # High-frequency brightness indicator (zero-crossing rate)
                    zc = float(np.mean(body_seg[:-1] * body_seg[1:] < 0))
                    if zc > 0.16:
                        bright_zcr = True

        if glide_span >= 1.10 or sharp_attack or dur < 0.45:
            n["timbre_hint"] = "synth"
            synth.append(n)
        elif has_audio and bow_swell and not bright_zcr:
            n["timbre_hint"] = "strings"
            strings.append(n)
        elif has_audio and bright_zcr:
            n["timbre_hint"] = "uncertain"
            synth.append(n)
        else:
            # Sustained without decisive bow-swell audio evidence: keep conservative placement & flag honestly
            n["timbre_hint"] = "strings" if not has_audio else "uncertain"
            strings.append(n)

    # Phrase coherence: if a dense synth track only leaked < 6 stray notes (< 5%) into strings, keep unified on synth
    total_n = len(strings) + len(synth)
    if total_n >= 25 and 0 < len(strings) < 6 and len(strings) < total_n * 0.05:
        synth.extend(strings)
        strings = []

    return (
        merge_legato_notes(strings, 0.090, stem_raw=other_stem_raw, preserve_reattacks=True),
        merge_legato_notes(synth, 0.075, stem_raw=other_stem_raw, preserve_reattacks=True),
    )


def _local_stem_rms(stem: np.ndarray, start_sec: float, dur_sec: float, sr: int = 44100) -> float:
    if stem.size == 0:
        return 0.0
    s0 = max(0, min(stem.size - 1, int(start_sec * sr)))
    win = max(0.04, min(0.25, dur_sec))
    s1 = max(s0 + 1, min(stem.size, int((start_sec + win) * sr)))
    return compute_rms(stem[s0:s1])


def deduplicate_cross_track_notes(
    piano: List[Dict[str, Any]],
    guitar: List[Dict[str, Any]],
    synth: List[Dict[str, Any]],
    strings: List[Dict[str, Any]],
    piano_stem_raw: np.ndarray,
    guitar_stem_raw: np.ndarray,
    other_stem_raw: np.ndarray,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    50ms cross-track same-MIDI deduplication ranked by unnormalized physical stem RMS * velocity.
    Crucially, `piano` and `guitar` are dedicated physical instrument stems whereas `other`
    (`synth`/`strings`) is a catch-all residual bucket (pads + reverb + synths summed together,
    naturally 2x–3x louder RMS!). When a dedicated stem has genuine local energy (rms >= 0.012),
    grant it a dedicated-stem priority multiplier (piano 2.6x, guitar 2.1x) so layered EDM pads
    in `other` never wipe out real piano chords (like Nevada's intro/verse piano!).
    """
    items: List[Tuple[float, int, Dict[str, Any]]] = []
    # (track_idx, notes, raw_stem, dedicated_priority_boost)
    specs = [
        (0, piano, piano_stem_raw, 2.60),
        (1, guitar, guitar_stem_raw, 2.10),
        (2, synth, other_stem_raw, 1.00),
        (3, strings, other_stem_raw, 1.00),
    ]
    for idx, lst, stem, prio in specs:
        for n in lst:
            rms = 1.0 if stem.size == 0 else max(1e-4, _local_stem_rms(stem, n["time"], n["duration"]))
            # Only apply dedicated-stem priority when the stem actually has real local energy (not silent bleed)
            eff_prio = prio if (prio == 1.0 or rms >= 0.012) else 0.75
            score = rms * eff_prio * (0.4 + 0.6 * float(n["velocity"]))
            items.append((score, idx, n))

    items.sort(key=lambda x: -x[0])
    kept_by_midi: Dict[int, List[Tuple[int, float]]] = {}
    out: List[List[Dict[str, Any]]] = [[], [], [], []]

    for _, track_idx, note in items:
        m = note["midi"]
        t = note["time"]
        existing = kept_by_midi.setdefault(m, [])
        if any(ot != track_idx and abs(otime - t) <= 0.050 for ot, otime in existing):
            continue
        existing.append((track_idx, t))
        out[track_idx].append(note)

    for lst in out:
        lst.sort(key=lambda n: n["time"])
    return out[0], out[1], out[2], out[3]


# =============================================================================
# 4. KRUMHANSL-SCHMUCKLER KEY DETECTION + SURGICAL OUT-OF-KEY GLITCH FILTER
# =============================================================================
def detect_key_krumhansl_schmuckler(
    melodic_tracks: Dict[str, List[Dict[str, Any]]],
) -> Tuple[str, Set[int], float]:
    """
    Detects musical key via duration * velocity weighted pitch-class distribution
    correlated against all 24 Krumhansl-Schmuckler major/minor profiles.
    Returns (key_name e.g. 'A minor', diatonic_pitch_classes, correlation_confidence).
    """
    hist = np.zeros(12, dtype=np.float64)
    # Give bass and core harmonic tracks slightly higher tonal weight
    track_weights = {
        "bass": 1.35,
        "piano": 1.15,
        "guitar": 1.10,
        "strings": 1.10,
        "synth": 1.00,
        "vocals": 0.90,
    }
    for name, notes in melodic_tracks.items():
        w_t = track_weights.get(name, 1.0)
        for n in notes:
            pc = int(n["midi"]) % 12
            hist[pc] += float(n["duration"]) * float(n["velocity"]) * w_t

    total_mass = float(np.sum(hist))
    if total_mass <= 1e-6:
        return "C major", set(MAJOR_INTERVALS), 0.0

    hist_norm = hist - np.mean(hist)
    hist_std = float(np.linalg.norm(hist_norm))
    if hist_std <= 1e-9:
        return "C major", set(MAJOR_INTERVALS), 0.0

    best_corr = -2.0
    best_root = 0
    best_mode = "major"

    for mode, base_prof in (("major", KS_MAJOR_PROFILE), ("minor", KS_MINOR_PROFILE)):
        prof_norm = base_prof - np.mean(base_prof)
        prof_std = float(np.linalg.norm(prof_norm))
        for root in range(12):
            rotated = np.roll(prof_norm, root)
            corr = float(np.dot(hist_norm, rotated) / (hist_std * prof_std + 1e-12))
            if corr > best_corr:
                best_corr = corr
                best_root = root
                best_mode = mode

    intervals = MAJOR_INTERVALS if best_mode == "major" else MINOR_INTERVALS
    scale_pcs = {(best_root + iv) % 12 for iv in intervals}
    key_name = f"{NOTE_NAMES[best_root]} {best_mode}"
    return key_name, scale_pcs, round(max(0.0, best_corr), 3)


def enforce_bass_monophonic_legato(
    notes: List[Dict[str, Any]],
    gap_sec: float = 0.010,
    min_dur: float = 0.060,
) -> List[Dict[str, Any]]:
    """
    Cleans bass-line articulation for DAW piano rolls while preserving genuine loud bass chords:
      1. Drops impossible near-simultaneous (< 40ms) semitone/whole-tone clashes (|diff| <= 2),
         keeping the higher-salience note.
      2. Drops brief weak attack/slide glitches (<= 200ms, vel <= prev.vel - 0.12) buried inside
         a loud sustained bass fundamental.
      3. Trims sequential overlapping bass tails cleanly (`gap_sec` before next note onset) and
         clips `pitch_curve` to the trimmed duration so RipX ribbons match.
    """
    if len(notes) <= 1:
        return [dict(n) for n in notes]

    def _sal(n: Dict[str, Any]) -> float:
        return float(n["velocity"]) * math.sqrt(max(0.05, float(n["duration"])))

    ordered = sorted((dict(n) for n in notes), key=lambda n: (float(n["time"]), -_sal(n)))
    cleaned: List[Dict[str, Any]] = []

    for cur in ordered:
        c_t = float(cur["time"])
        c_d = float(cur["duration"])
        c_v = float(cur["velocity"])
        c_m = int(cur["midi"])

        if cleaned:
            prev = cleaned[-1]
            p_t = float(prev["time"])
            p_d = float(prev["duration"])
            p_v = float(prev["velocity"])
            p_m = int(prev["midi"])
            p_end = p_t + p_d
            dt = c_t - p_t

            # 1. Impossible simultaneous semitone/whole-tone clash on bass (< 40ms, |diff| <= 2)
            if dt < 0.040 and abs(c_m - p_m) <= 2:
                if _sal(cur) > _sal(prev):
                    cleaned[-1] = cur
                continue

            # 2. Brief weak glitch strictly enclosed inside an active loud bass note
            if (
                dt >= 0.025
                and (c_t + c_d) <= p_end + 0.030
                and c_d <= 0.200
                and c_v <= p_v - 0.12
            ):
                continue

            # 3. Clean sequential tail trim (leave genuine loud simultaneous power-chords dt < 40ms intact)
            if dt >= 0.040 and p_end > c_t - gap_sec:
                new_d = max(min_dur, round(c_t - p_t - gap_sec, 4))
                prev["duration"] = new_d
                curve = prev.get("pitch_curve")
                if curve:
                    clipped = [pt for pt in curve if float(pt[0]) <= new_d + 0.015]
                    prev["pitch_curve"] = clipped if len(clipped) >= 2 else None

        cleaned.append(cur)

    cleaned.sort(key=lambda n: (float(n["time"]), int(n["midi"])))
    return cleaned


def filter_low_energy_stem_bleed(
    notes: List[Dict[str, Any]],
    raw_stem_mono: Optional[np.ndarray],
    sr: int = 44100,
    soft_db: float = -24.0,
    hard_db: float = -30.0,
    soft_max_vel: float = 0.56,
    soft_max_dur: float = 0.35,
) -> List[Dict[str, Any]]:
    """
    Physical-energy verification on the UNNORMALIZED gated stem (`gated_raw`):
    Removes separator bleed fragments triggered when a neural transcriber's log-CQT amplifies
    quiet -25..-35 dB residual leakage during silent intro/verse bars, while preserving ALL
    real quiet arpeggios, sustained notes (>= 0.35s), and confident attacks (vel >= 0.56).
    """
    if not notes or raw_stem_mono is None or raw_stem_mono.size < 4410:
        return notes
    ref_rms = compute_p95_window_rms(raw_stem_mono, sr=sr)
    if ref_rms < 1e-5:
        return notes

    n_samples = raw_stem_mono.size
    kept: List[Dict[str, Any]] = []
    for n in notes:
        t0 = max(0.0, float(n["time"]))
        dur = max(0.04, float(n["duration"]))
        s0 = min(n_samples - 1, int(t0 * sr))
        s1 = min(n_samples, max(s0 + 256, int((t0 + min(dur, 0.40)) * sr)))
        seg = raw_stem_mono[s0:s1]
        note_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if seg.size > 0 else 0.0
        rel_db = 20.0 * math.log10((note_rms + 1e-9) / (ref_rms + 1e-9))
        if rel_db < hard_db:
            continue
        if rel_db < soft_db and float(n["velocity"]) < soft_max_vel and dur < soft_max_dur:
            continue
        kept.append(n)
    return kept


def filter_out_of_key_glitches(
    notes: List[Dict[str, Any]],
    scale_pcs: Set[int],
    max_glitch_dur: float = 0.120,
    max_glitch_vel: float = 0.45,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Surgically removes ONLY short (< 120ms) AND weak (velocity < 0.45) out-of-key glitch artifacts.
    Preserves ALL strong blue notes, chromatic passing tones, sustained non-diatonic notes,
    and continuous pitch-sweep / glissando / siren contours!
    """
    if not notes or not scale_pcs:
        return notes, 0
    kept: List[Dict[str, Any]] = []
    removed = 0
    for n in notes:
        # Never strip continuous pitch sweeps / sirens / expressive bends
        curve = n.get("pitch_curve")
        is_sweep = False
        if curve and len(curve) >= 3:
            offs = [float(pt[1]) for pt in curve if len(pt) >= 2]
            if offs and (max(offs) - min(offs)) >= 1.0:
                is_sweep = True
        in_key = (int(n["midi"]) % 12) in scale_pcs
        is_short_weak_glitch = (
            (not is_sweep)
            and (not in_key)
            and (float(n["duration"]) < max_glitch_dur)
            and (float(n["velocity"]) < max_glitch_vel)
        )
        if is_short_weak_glitch:
            removed += 1
        else:
            kept.append(n)
    return kept, removed


# =============================================================================
# 5. STAGE 3 COMPLETE MUSICOLOGY PIPELINE
# =============================================================================
def run_stage3_musicology(
    mix_mono_44100: np.ndarray,
    drums_mono_44100: np.ndarray,
    raw_tracks: Dict[str, Any],
    gated_raw_monos: Dict[str, np.ndarray],
    duration: float,
    on_progress: Callable[[float, str], None],
    ripx_partials: Optional[List[Dict[str, Any]]] = None,
    quantize_strength: float = 0.0,
) -> Dict[str, Any]:
    """
    Full Stage 3 commercial musicology refinement:
      1. Beat tracking, real BPM & Beat-1 phase alignment (`beat_offset`)
      2. Optional 1/16th-note soft quantization (default `0.0` = Faithful Performance Timing;
         non-destructive score quantization is available anytime in the UI!)
      3. Onset-aware instrument articulation (preserves repeated guitar strums & bass attacks!)
      4. Narrowband harmonic per-note physical velocity calibration + confidence separation
      5. Smoothness-filtered sweep promotion + 50ms cross-track dedup + key glitch guard
    """
    on_progress(0.84, "阶段 3/4 · 节拍跟踪与第 1 拍相位对齐（BPM + Beat Offset）...")
    bpm, beat_times, beat_tracker_name = track_beats_and_bpm(
        mix_mono_44100,
        drums_mono_44100,
        raw_tracks["drums"],
        duration,
        sr=44100,
    )
    beat_offset = compute_beat_offset(beat_times, bpm)
    q_str = max(0.0, min(1.0, float(quantize_strength)))

    if q_str > 0.001:
        on_progress(0.87, f"阶段 3/4 · 1/16 音符网格 {int(round(q_str * 100))}% 量化 ({bpm:.1f} BPM) + 起音保护与跨轨去重...")
        grid_16th = build_16th_grid(beat_times, bpm, duration, beat_offset=beat_offset)
        piano_q = soft_quantize_notes_16th(raw_tracks["piano"], grid_16th, strength=q_str, min_dur=0.040)
        guitar_q = soft_quantize_notes_16th(raw_tracks["guitar"], grid_16th, strength=q_str, min_dur=0.068)
        bass_q = soft_quantize_notes_16th(raw_tracks["bass"], grid_16th, strength=q_str)
        vocals_q = soft_quantize_notes_16th(raw_tracks["vocals"], grid_16th, strength=q_str)
        other_q = soft_quantize_notes_16th(raw_tracks["other"], grid_16th, strength=q_str)
        drums_q = soft_quantize_drums_16th(raw_tracks["drums"], grid_16th, strength=q_str)
    else:
        on_progress(0.87, f"阶段 3/4 · 忠实还原原始演奏时间 ({bpm:.1f} BPM) + 重复起音保护与谐波力度校准...")
        piano_q = [dict(n) for n in raw_tracks["piano"]]
        guitar_q = [dict(n) for n in raw_tracks["guitar"]]
        bass_q = [dict(n) for n in raw_tracks["bass"]]
        vocals_q = [dict(n) for n in raw_tracks["vocals"]]
        other_q = [dict(n) for n in raw_tracks["other"]]
        drums_q = [dict(d) for d in raw_tracks["drums"]]

    # Onset-aware articulation rules (preserve genuine repeated strums / repeated bass plucks!):
    piano = enforce_piano_rearticulation_gap(piano_q, gap_sec=0.014, min_dur=0.035)
    guitar = merge_legato_notes(guitar_q, 0.045, min_dur=0.065, stem_raw=gated_raw_monos.get("guitar"), preserve_reattacks=True)
    bass = merge_legato_notes(bass_q, 0.110, min_dur=0.065, stem_raw=gated_raw_monos.get("bass"), preserve_reattacks=True)
    vocals = merge_legato_notes(vocals_q, 0.115, stem_raw=gated_raw_monos.get("vocals"), preserve_reattacks=False)
    strings, synth = route_other_stem_notes(other_q, gated_raw_monos.get("other"))

    # Separate detector confidence from note-specific physical harmonic loudness
    piano = calibrate_note_velocities_harmonic(piano, gated_raw_monos.get("piano"))
    guitar = calibrate_note_velocities_harmonic(guitar, gated_raw_monos.get("guitar"))
    bass = calibrate_note_velocities_harmonic(bass, gated_raw_monos.get("bass"))
    vocals = calibrate_note_velocities_harmonic(vocals, gated_raw_monos.get("vocals"))
    strings = calibrate_note_velocities_harmonic(strings, gated_raw_monos.get("other"))
    synth = calibrate_note_velocities_harmonic(synth, gated_raw_monos.get("other"))

    # Promote strong continuous pitch-sweeps / sirens (other -> synth) into clickable RipX notes
    synth = promote_sweep_partials_to_synth_notes(synth, ripx_partials)

    # Rescue strong uncovered bend/slide fundamentals (e.g. quarter-tone bass slides & guitar bends)
    # from continuous RipX partials while strictly rejecting harmonic overtones (+12/+19/+24/...)
    bass = rescue_uncovered_strong_partials(bass, ripx_partials, "bass", 28, 56, min_vel=0.62, min_dur=0.22, max_rescued=80)
    guitar = rescue_uncovered_strong_partials(guitar, ripx_partials, "guitar", 36, 84, min_vel=0.64, min_dur=0.20, max_rescued=80)
    vocals = rescue_uncovered_strong_partials(vocals, ripx_partials, "vocals", 48, 86, min_vel=0.64, min_dur=0.22, max_rescued=60)
    piano = rescue_uncovered_strong_partials(piano, ripx_partials, "piano", 24, 103, min_vel=0.66, min_dur=0.22, max_rescued=60)

    # Second-pass bass overtone guard + clean monophonic legato trim (eliminates 5th-harmonic ghosts & slide clashes)
    bass = enforce_bass_monophonic_legato(suppress_bass_overtone_ghosts(bass), gap_sec=0.010, min_dur=0.060)

    # Physical-energy verification on unnormalized guitar stem (removes quiet intro bleed fragments)
    guitar = filter_low_energy_stem_bleed(guitar, gated_raw_monos.get("guitar"))

    # 50ms Cross-Track Same-Pitch Deduplication
    piano, guitar, synth, strings = deduplicate_cross_track_notes(
        piano,
        guitar,
        synth,
        strings,
        gated_raw_monos["piano"],
        gated_raw_monos["guitar"],
        gated_raw_monos["other"],
    )

    # Krumhansl-Schmuckler Key Detection + Surgical Out-of-Key Glitch Filtering
    on_progress(0.90, "阶段 3/4 · Krumhansl-Schmuckler 调性检测与离调毛刺清洗...")
    melodic_map = {
        "piano": piano,
        "guitar": guitar,
        "bass": bass,
        "vocals": vocals,
        "strings": strings,
        "synth": synth,
    }
    key_name, scale_pcs, key_conf = detect_key_krumhansl_schmuckler(melodic_map)

    removed_total = 0
    if key_conf >= 0.35:
        piano, r1 = filter_out_of_key_glitches(piano, scale_pcs)
        guitar, r2 = filter_out_of_key_glitches(guitar, scale_pcs)
        bass, r3 = filter_out_of_key_glitches(bass, scale_pcs)
        vocals, r4 = filter_out_of_key_glitches(vocals, scale_pcs)
        strings, r5 = filter_out_of_key_glitches(strings, scale_pcs)
        synth, r6 = filter_out_of_key_glitches(synth, scale_pcs)
        removed_total = r1 + r2 + r3 + r4 + r5 + r6

    # Re-apply piano key-rebound gap after final filtering to guarantee crisp 14ms visual separation
    piano = enforce_piano_rearticulation_gap(piano, gap_sec=0.014, min_dur=0.035)

    logger.info(
        "Musicology done: BPM=%.1f (offset=%.3fs, %s) | Key=%s (conf=%.2f, glitches_removed=%d)",
        bpm,
        beat_offset,
        beat_tracker_name,
        key_name,
        key_conf,
        removed_total,
    )

    return {
        "bpm": bpm,
        "beat_offset": beat_offset,
        "key": key_name,
        "key_confidence": key_conf,
        "beat_tracker": beat_tracker_name,
        "piano": piano,
        "guitar": guitar,
        "bass": bass,
        "vocals": vocals,
        "strings": strings,
        "brass": [],
        "woodwind": [],
        "synth": synth,
        "drums": drums_q,
    }
