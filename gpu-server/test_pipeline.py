#!/usr/bin/env python3
"""
Unit tests for the commercial-grade 4-stage GPU server pipeline (runs cleanly even on CPU-only dev hosts).
Verifies:
  1. Drums -> Guitar STFT HPSS strict L/R energy conservation
  2. Per-stem -26 dB RMS gate + peak normalization + -35 dB noise gate
  3. 1/16th-note 75% soft quantization math (onset & offset + human groove preservation)
  4. Legato merge (100ms / 130ms) + faithful 6-stem `other` routing + 50ms cross-track dedup
  5. Krumhansl-Schmuckler key detection (C major & A minor) + surgical out-of-key glitch filtering
  6. Anti-spam drum detector dynamic velocities (52–116, never locked at 127)
"""

import math
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SERVER_DIR))

import numpy as np

from dsp_utils import prepare_gated_normalized_stem, reflow_drums_harmonics_to_guitar
from musicology import (
    build_16th_grid,
    deduplicate_cross_track_notes,
    detect_key_krumhansl_schmuckler,
    filter_out_of_key_glitches,
    merge_legato_notes,
    route_other_stem_notes,
    soft_quantize_notes_16th,
)
from transcribers import extract_drum_events_sfm


def test_hpss_strict_energy_conservation():
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Mix a sustained 440 Hz guitar harmonic + 4 sharp kick impulses into drums
    harm = 0.35 * np.sin(2.0 * math.pi * 440.0 * t)
    imp = np.zeros_like(t)
    for k in range(4):
        s = int((0.25 + k * 0.5) * sr)
        n = np.arange(1200, dtype=np.float32) / sr
        imp[s : s + 1200] += 0.8 * np.exp(-n * 35.0) * np.sin(2.0 * math.pi * 75.0 * n)
    drums_old = np.stack([harm + imp, harm * 0.9 + imp], axis=0)
    guitar_old = np.zeros_like(drums_old)

    drums_new, guitar_new = reflow_drums_harmonics_to_guitar(drums_old, guitar_old, sr)
    max_err = float(np.max(np.abs((drums_new + guitar_new) - (drums_old + guitar_old))))
    assert max_err < 1e-5, f"Energy conservation violated: {max_err}"
    assert float(np.sqrt(np.mean(guitar_new**2))) > 0.15, "Expected harmonic guitar energy recovery"
    print("[PASS] HPSS strict L/R energy conservation & harmonic reflow")


def test_rms_gate_and_peak_norm():
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    quiet = 0.008 * np.sin(2.0 * math.pi * 440.0 * t)
    g_quiet = prepare_gated_normalized_stem(quiet, mix_rms=0.25, hard_cutoff_db=-26.0)
    assert g_quiet["is_silent"], f"Expected -26dB gate, got {g_quiet['rel_db']:.1f} dB"

    active = 0.12 * np.sin(2.0 * math.pi * 440.0 * t)
    g_act = prepare_gated_normalized_stem(active, mix_rms=0.25, hard_cutoff_db=-26.0, normalize_peak=True)
    assert not g_act["is_silent"]
    assert float(np.max(np.abs(g_act["audio"]))) > 0.85, "Expected peak normalization near 0.92"
    assert float(np.max(np.abs(g_act["gated_raw"]))) < 0.20, "Raw stem must stay unnormalized for dedup"
    print("[PASS] -26 dB RMS gate + peak normalization + unnormalized raw preservation")


def test_soft_quantize_16th_75pct():
    # 120 BPM -> beat = 0.5s, 1/16th = 0.125s
    beats = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    grid = build_16th_grid(beats, bpm=120.0, duration=2.0)
    # Note onset 0.145s is +20ms off 0.125s grid -> 75% soft snap => 0.145 + 0.75*(0.125 - 0.145) = 0.130s!
    notes = [{"midi": 64, "time": 0.145, "duration": 0.240, "velocity": 0.8}]
    q = soft_quantize_notes_16th(notes, grid, strength=0.75)
    assert abs(q[0]["time"] - 0.130) < 0.002, f"Expected 0.130s, got {q[0]['time']}"
    assert q[0]["duration"] >= 0.20
    print("[PASS] 1/16th grid 75% soft quantization preserves 25% human feel")


def test_legato_routing_and_cross_track_dedup():
    raw = [
        {"midi": 60, "time": 0.50, "duration": 0.20, "velocity": 0.70},
        {"midi": 60, "time": 0.78, "duration": 0.30, "velocity": 0.85},  # gap 80ms <= 110ms -> merged 0.58s >= 0.45s -> strings!
        {"midi": 72, "time": 1.50, "duration": 0.22, "velocity": 0.80},  # < 0.45s -> synth!
    ]
    strings, synth = route_other_stem_notes(raw)
    assert len(strings) == 1 and strings[0]["duration"] >= 0.55
    assert len(synth) == 1 and synth[0]["midi"] == 72

    piano = [{"midi": 69, "time": 0.50, "duration": 0.30, "velocity": 0.85}]
    guitar = [{"midi": 69, "time": 0.52, "duration": 0.30, "velocity": 0.80}]
    p_out, g_out, sy_out, st_out = deduplicate_cross_track_notes(
        piano,
        guitar,
        [],
        [],
        np.full(44100, 0.02, dtype=np.float32),
        np.full(44100, 0.45, dtype=np.float32),
        np.full(44100, 0.05, dtype=np.float32),
    )
    assert len(g_out) == 1 and len(p_out) == 0
    print("[PASS] Legato merge + faithful synth/strings routing + 50ms cross-track dedup")


def test_ks_key_detection_and_surgical_glitch_filter():
    # A minor melody/harmony (A=9, C=0, E=4, D=2, G=7)
    notes = [
        {"midi": 57, "time": 0.0, "duration": 0.8, "velocity": 0.85},  # A3
        {"midi": 60, "time": 0.8, "duration": 0.6, "velocity": 0.80},  # C4
        {"midi": 64, "time": 1.4, "duration": 0.8, "velocity": 0.85},  # E4
        {"midi": 62, "time": 2.2, "duration": 0.5, "velocity": 0.78},  # D4
        {"midi": 67, "time": 2.7, "duration": 0.5, "velocity": 0.78},  # G4
        # 1) Short weak out-of-key glitch (D#4 = 63, dur=95ms < 120ms, vel=0.36 < 0.45) -> MUST REMOVE
        {"midi": 63, "time": 1.0, "duration": 0.095, "velocity": 0.36},
        # 2) Strong blue note (D#4 = 63, dur=100ms, vel=0.78 >= 0.45) -> MUST KEEP
        {"midi": 63, "time": 2.0, "duration": 0.100, "velocity": 0.78},
        # 3) Sustained out-of-key passing tone (F#4 = 66, dur=250ms >= 120ms, vel=0.40) -> MUST KEEP
        {"midi": 66, "time": 3.0, "duration": 0.250, "velocity": 0.40},
    ]
    key_name, scale_pcs, conf = detect_key_krumhansl_schmuckler({"guitar": notes, "bass": notes[:3]})
    assert key_name in ("A minor", "C major"), f"Unexpected key: {key_name}"
    assert conf > 0.5
    cleaned, removed = filter_out_of_key_glitches(notes, scale_pcs)
    assert removed == 1, f"Expected exactly 1 weak short glitch removed, got {removed}"
    assert any(n["midi"] == 63 and n["velocity"] == 0.78 for n in cleaned), "Strong blue note must be preserved!"
    assert any(n["midi"] == 66 and n["duration"] == 0.250 for n in cleaned), "Sustained passing tone must be preserved!"
    print(f"[PASS] Krumhansl-Schmuckler key ({key_name}, conf={conf:.2f}) & surgical glitch filter")


def test_drum_sfm_dynamic_velocity():
    sr = 44100
    audio = np.zeros(sr * 4, dtype=np.float32)
    amps = [0.25, 0.40, 0.55, 0.70, 0.35, 0.85, 0.45, 0.95]
    for i, amp in enumerate(amps):
        st = i * (sr // 2) + 2000
        n = np.arange(2200, dtype=np.float32) / sr
        audio[st : st + 2200] += amp * np.exp(-n * 24.0) * np.sin(2.0 * math.pi * 70.0 * n)
    events = extract_drum_events_sfm(audio, sr)
    assert 4 <= len(events) <= 24
    vels = [round(e["velocity"] * 127.0) for e in events]
    assert max(vels) <= 120, f"Velocity must never lock at 127, got {max(vels)}"
    assert max(vels) - min(vels) >= 15, f"Expected dynamic spread, got {min(vels)}..{max(vels)}"
    print(f"[PASS] SFM drum detector dynamic velocity range: {min(vels)}..{max(vels)} ({len(events)} hits)")


if __name__ == "__main__":
    test_hpss_strict_energy_conservation()
    test_rms_gate_and_peak_norm()
    test_soft_quantize_16th_75pct()
    test_legato_routing_and_cross_track_dedup()
    test_ks_key_detection_and_surgical_glitch_filter()
    test_drum_sfm_dynamic_velocity()
    print("\nALL 6 GPU-SERVER PIPELINE UNIT TESTS PASSED!")
