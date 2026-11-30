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

from dsp_utils import compute_rms, release_gpu_memory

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
      2. `librosa.beat.beat_track` (blended drums + mix onset envelope)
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

    # Priority 2: librosa.beat.beat_track on blended drums + full-mix onset strength
    try:
        import librosa

        # Downsample 44.1k -> 22.05k for fast, textbook librosa beat tracking
        mix_clean = np.nan_to_num(mix_mono_44100, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        mix_22k = signal.resample_poly(mix_clean, 1, 2).astype(np.float32)
        sr_22k = sr // 2
        hop_len = 512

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
        beat_times = librosa.frames_to_time(beat_frames, sr=sr_22k, hop_length=hop_len).astype(np.float64)
        beat_times = beat_times[np.isfinite(beat_times)]

        # Normalize octave if librosa returns half-time (< 68 BPM) or extreme double-time (> 195 BPM)
        if 35.0 <= bpm_val < 68.0:
            bpm_val *= 2.0
        elif bpm_val > 195.0:
            bpm_val *= 0.5
        bpm_val = float(np.clip(bpm_val, 60.0, 200.0))

        if beat_times.size >= 4:
            return round(bpm_val, 1), beat_times, "librosa.beat_track"
    except Exception as exc:
        logger.info("librosa.beat_track 不可用或跳过，使用 SciPy 节拍追踪回退: %s", exc)

    # Priority 3: Pure-SciPy onset-envelope / drum-onset BPM + phase-aligned beat grid
    bpm = _estimate_bpm_from_drums_fallback(drums_events)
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
# 2. 1/16TH-NOTE GRID 75% SOFT QUANTIZATION
# =============================================================================
def build_16th_grid(beat_times: np.ndarray, bpm: float, duration: float) -> np.ndarray:
    """Builds a monotonically increasing 1/16th-note grid interpolated across tracked beats."""
    raw_bpm = float(bpm) if (bpm is not None and math.isfinite(float(bpm)) and float(bpm) > 0) else 120.0
    safe_bpm = max(50.0, min(220.0, raw_bpm))
    safe_dur = float(duration) if (duration is not None and math.isfinite(float(duration)) and float(duration) > 0) else 10.0
    step_16th = 60.0 / safe_bpm / 4.0

    if beat_times is None or beat_times.size < 2:
        n = max(4, int(math.ceil((safe_dur + 1.0) / step_16th)) + 1)
        return np.arange(n, dtype=np.float64) * step_16th

    beats = np.asarray(beat_times, dtype=np.float64)
    beats = np.sort(beats[np.isfinite(beats)])
    if beats.size < 2:
        n = max(4, int(math.ceil((safe_dur + 1.0) / step_16th)) + 1)
        return np.arange(n, dtype=np.float64) * step_16th
    grid_pts: List[float] = []

    # Extend backward to t = 0
    t = float(beats[0]) - step_16th
    pre: List[float] = []
    while t >= -step_16th * 0.5:
        pre.append(max(0.0, t))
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
    end_limit = max(duration, t) + step_16th * 8.0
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


def soft_quantize_notes_16th(
    notes: List[Dict[str, Any]],
    grid_16th: np.ndarray,
    strength: float = 0.75,
    min_dur: float = 0.085,
) -> List[Dict[str, Any]]:
    """
    75% soft quantization of both note onset (`time`) and offset (`time + duration`)
    toward the nearest 1/16th-note beat grid point (tight rhythm while preserving 25% human feel).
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

    out.sort(key=lambda x: x["time"])
    return out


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
def merge_legato_notes(notes: List[Dict[str, Any]], max_gap_sec: float) -> List[Dict[str, Any]]:
    if len(notes) <= 1:
        return [n for n in notes if n["duration"] >= 0.085]
    ordered = sorted(notes, key=lambda n: (n["midi"], n["time"]))
    merged: List[Dict[str, Any]] = []
    for n in ordered:
        if merged:
            last = merged[-1]
            prev_end = last["time"] + last["duration"]
            if last["midi"] == n["midi"] and (n["time"] - prev_end) <= max_gap_sec:
                dt_shift = max(0.0, float(n["time"]) - float(last["time"]))
                new_end = max(prev_end, n["time"] + n["duration"])
                last["duration"] = round(min(8.0, new_end - last["time"]), 4)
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
    merged = [n for n in merged if n["duration"] >= 0.085]
    merged.sort(key=lambda n: n["time"])
    return merged


def route_other_stem_notes(
    other_notes: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Routes `other` stem to `synth` (< 450ms) and sustained `strings` (>= 450ms); never forces brass/woodwind."""
    pre = merge_legato_notes(other_notes, 0.110)
    strings = [n for n in pre if n["duration"] >= 0.45]
    synth = [n for n in pre if n["duration"] < 0.45]
    return merge_legato_notes(strings, 0.130), merge_legato_notes(synth, 0.100)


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


def filter_out_of_key_glitches(
    notes: List[Dict[str, Any]],
    scale_pcs: Set[int],
    max_glitch_dur: float = 0.120,
    max_glitch_vel: float = 0.45,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Surgically removes ONLY short (< 120ms) AND weak (velocity < 0.45) out-of-key glitch artifacts.
    Preserves ALL strong blue notes / chromatic passing tones / sustained non-diatonic notes!
    """
    if not notes or not scale_pcs:
        return notes, 0
    kept: List[Dict[str, Any]] = []
    removed = 0
    for n in notes:
        in_key = (int(n["midi"]) % 12) in scale_pcs
        is_short_weak_glitch = (not in_key) and (float(n["duration"]) < max_glitch_dur) and (
            float(n["velocity"]) < max_glitch_vel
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
) -> Dict[str, Any]:
    """
    Full Stage 3 commercial musicology refinement:
      1. Beat tracking & real BPM (`BeatNet` / `librosa.beat_track` / SciPy)
      2. 1/16th-note grid 75% soft quantization
      3. Same-pitch legato merge (100ms / 130ms) + faithful `other` -> synth/strings routing
      4. 50ms cross-track same-MIDI deduplication
      5. Krumhansl-Schmuckler key detection + surgical out-of-key weak-glitch removal
    """
    on_progress(0.84, "阶段 3/4 · 节拍跟踪（BPM 与拍点网格）...")
    bpm, beat_times, beat_tracker_name = track_beats_and_bpm(
        mix_mono_44100,
        drums_mono_44100,
        raw_tracks["drums"],
        duration,
        sr=44100,
    )
    grid_16th = build_16th_grid(beat_times, bpm, duration)

    on_progress(0.87, f"阶段 3/4 · 1/16 音符网格 75% 柔性量化 ({bpm:.1f} BPM) + 连音合并与跨轨去重...")
    piano_q = soft_quantize_notes_16th(raw_tracks["piano"], grid_16th, strength=0.75)
    guitar_q = soft_quantize_notes_16th(raw_tracks["guitar"], grid_16th, strength=0.75)
    bass_q = soft_quantize_notes_16th(raw_tracks["bass"], grid_16th, strength=0.75)
    vocals_q = soft_quantize_notes_16th(raw_tracks["vocals"], grid_16th, strength=0.75)
    other_q = soft_quantize_notes_16th(raw_tracks["other"], grid_16th, strength=0.75)
    drums_q = soft_quantize_drums_16th(raw_tracks["drums"], grid_16th, strength=0.75)

    # Legato merge (100ms piano/synth, 115ms guitar riffs, 130ms bass/strings/vocals) + faithful 6-stem other routing
    piano = merge_legato_notes(piano_q, 0.100)
    guitar = merge_legato_notes(guitar_q, 0.115)
    bass = merge_legato_notes(bass_q, 0.130)
    vocals = merge_legato_notes(vocals_q, 0.130)
    strings, synth = route_other_stem_notes(other_q)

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

    logger.info(
        "Musicology done: BPM=%.1f (%s) | Key=%s (conf=%.2f, glitches_removed=%d)",
        bpm,
        beat_tracker_name,
        key_name,
        key_conf,
        removed_total,
    )

    return {
        "bpm": bpm,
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
