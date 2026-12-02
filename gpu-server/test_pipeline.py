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
    calibrate_note_velocities_harmonic,
    deduplicate_cross_track_notes,
    detect_key_krumhansl_schmuckler,
    enforce_bass_monophonic_legato,
    filter_low_energy_stem_bleed,
    filter_out_of_key_glitches,
    merge_legato_notes,
    promote_sweep_partials_to_synth_notes,
    refine_bpm_subframe,
    route_other_stem_notes,
    soft_quantize_notes_16th,
)
from transcribers import extract_drum_events_sfm, suppress_bass_overtone_ghosts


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


def test_subframe_bpm_refinement_locks_exact_120_and_decimal():
    # Simulate librosa hop=256 @ 22050 Hz (fps=86.1328 Hz) where coarse_bpm was mis-quantized to 118.0
    # on a true 120.0 BPM 4/4 groove (period = 0.500s, strong accents every bar = 2.000s)
    fps = 22050.0 / 256.0
    n_frames = int(fps * 32.0)
    env = np.zeros(n_frames, dtype=np.float64)
    for beat_i in range(64):
        t = 0.30 + beat_i * 0.500
        fi = int(round(t * fps))
        amp = 2.0 if (beat_i % 4 == 0) else 1.0
        for d in (-1, 0, 1):
            if 0 <= fi + d < n_frames:
                env[fi + d] += amp * (1.0 if d == 0 else 0.35)
    bpm_120 = refine_bpm_subframe(env, fps, coarse_bpm=118.0)
    assert bpm_120 == 120.0, f"Expected exact 120.0 BPM from coarse 118.0, got {bpm_120}"

    # Also verify non-integer live tempo (124.5 BPM) stays accurate within 0.2 BPM
    env2 = np.zeros(n_frames, dtype=np.float64)
    step = 60.0 / 124.5
    for beat_i in range(60):
        t = 0.25 + beat_i * step
        fi = int(round(t * fps))
        amp = 1.8 if (beat_i % 4 == 0) else 1.0
        if 0 <= fi < n_frames:
            env2[fi] += amp
    bpm_live = refine_bpm_subframe(env2, fps, coarse_bpm=123.0)
    assert abs(bpm_live - 124.5) <= 0.2, f"Expected ~124.5 BPM, got {bpm_live}"
    print(f"[PASS] Sub-frame BPM refinement: 118->120.0 ({bpm_120}), live 124.5 ({bpm_live})")


def test_bass_5th_harmonic_and_monophonic_legato():
    raw = [
        {"midi": 38, "time": 1.00, "duration": 1.38, "velocity": 0.85},  # D2 fundamental
        {"midi": 54, "time": 1.00, "duration": 0.24, "velocity": 0.64},  # F#3 (+16 folded 5th harmonic)
        {"midi": 45, "time": 1.01, "duration": 0.14, "velocity": 0.52},  # A2 (+7 weak bleed)
        {"midi": 39, "time": 2.26, "duration": 0.50, "velocity": 0.88},  # D#2 overlapping D2 tail
        {"midi": 37, "time": 2.40, "duration": 0.10, "velocity": 0.55},  # enclosed weak C#2 glitch
        {"midi": 37, "time": 3.00, "duration": 0.12, "velocity": 0.65},  # simultaneous clash <40ms
        {"midi": 38, "time": 3.02, "duration": 1.50, "velocity": 0.88},  # dominant D2
    ]
    cleaned = enforce_bass_monophonic_legato(suppress_bass_overtone_ghosts(raw), gap_sec=0.010, min_dur=0.060)
    assert len(cleaned) == 3, f"Expected 3 clean bass notes, got {cleaned}"
    assert [n["midi"] for n in cleaned] == [38, 39, 38]
    assert cleaned[0]["time"] + cleaned[0]["duration"] <= cleaned[1]["time"] - 0.005
    print("[PASS] Bass 5th-harmonic (+16/+28) suppression & monophonic legato trim")


def test_guitar_low_energy_stem_bleed_filter():
    sr = 44100
    t_intro = np.arange(sr * 3, dtype=np.float32) / sr
    t_chorus = np.arange(sr * 3, dtype=np.float32) / sr
    stem = np.concatenate([
        0.02 * np.sin(2.0 * math.pi * 220.0 * t_intro),   # -28 dB intro bleed
        0.50 * np.sin(2.0 * math.pi * 330.0 * t_chorus),  # 0 dB active guitar
    ]).astype(np.float32)
    notes = [
        {"midi": 57, "time": 1.0, "duration": 0.14, "velocity": 0.48},  # intro bleed -> DROP
        {"midi": 60, "time": 1.8, "duration": 0.55, "velocity": 0.65},  # sustained intro arpeggio -> KEEP
        {"midi": 64, "time": 4.0, "duration": 0.08, "velocity": 0.50},  # active chorus 16th -> KEEP
    ]
    out = filter_low_energy_stem_bleed(notes, stem, sr=sr)
    assert [n["midi"] for n in out] == [60, 64], f"Unexpected guitar bleed filter result: {out}"
    print("[PASS] Guitar physical-energy stem bleed verification filter")


def test_onset_aware_merge_and_harmonic_velocity_and_sweep_filter():
    sr = 44100
    # 1. 4 repeated plucked bass attacks at 0.25, 0.50, 0.75, 1.00s -> MUST ALL SURVIVE!
    plucked = np.zeros(sr * 2, dtype=np.float32)
    for k in range(4):
        s0 = int((0.25 + k * 0.25) * sr)
        nlen = int(0.20 * sr)
        t = np.arange(nlen, dtype=np.float32) / sr
        env = np.minimum(1.0, t / 0.005) * np.exp(-t * 14.0)
        plucked[s0 : s0 + nlen] += 0.7 * env * np.sin(2.0 * math.pi * 73.42 * t)
    rep = [{"midi": 38, "time": 0.25 + k * 0.25, "duration": 0.18, "velocity": 0.85} for k in range(4)]
    kept = merge_legato_notes(rep, 0.110, min_dur=0.065, stem_raw=plucked, preserve_reattacks=True)
    assert len(kept) == 4, f"Expected 4 repeated bass attacks preserved, got {len(kept)}"

    # 2. Continuous steady sustain split by 25ms dropout -> MUST MERGE!
    t2 = np.arange(sr * 2, dtype=np.float32) / sr
    steady = (0.6 * np.sin(2.0 * math.pi * 73.42 * t2)).astype(np.float32)
    split_s = [
        {"midi": 38, "time": 0.25, "duration": 0.45, "velocity": 0.80},
        {"midi": 38, "time": 0.725, "duration": 0.50, "velocity": 0.78},
    ]
    merged = merge_legato_notes(split_s, 0.110, min_dur=0.065, stem_raw=steady, preserve_reattacks=True)
    assert len(merged) == 1 and merged[0]["duration"] >= 0.95

    # 3. Simultaneous polyphonic C4 (loud 0.70) + G4 (quiet 0.12) -> physical velocity separates them!
    poly = (0.70 * np.sin(2.0 * math.pi * 261.63 * t2) + 0.12 * np.sin(2.0 * math.pi * 392.0 * t2)).astype(np.float32)
    pnotes = [
        {"midi": 60, "time": 0.2, "duration": 0.8, "velocity": 0.50},
        {"midi": 67, "time": 0.2, "duration": 0.8, "velocity": 0.90},
    ]
    cal = calibrate_note_velocities_harmonic(pnotes, poly, sr=sr)
    assert abs(cal[0]["confidence"] - 0.50) < 0.01 and abs(cal[1]["confidence"] - 0.90) < 0.01
    assert cal[0]["velocity"] > cal[1]["velocity"] + 0.25
    assert len(cal[0].get("amplitude_envelope") or []) >= 4

    # 4. Chaotic low-register zig-zag SFX partial rejected while smooth high siren passes
    partials = [
        {"inst": "synth", "t": 35.0, "d": 0.65, "v": 0.75, "c": [[0.0, 40.0, 0.7], [0.1, 45.0, 0.7], [0.2, 39.0, 0.7], [0.3, 46.0, 0.7]]},
        {"inst": "synth", "t": 10.0, "d": 1.0, "v": 0.80, "c": [[0.0, 64.0, 0.8], [0.3, 66.0, 0.8], [0.6, 68.0, 0.8], [0.9, 70.0, 0.8]]},
    ]
    promoted = promote_sweep_partials_to_synth_notes([], partials)
    assert len(promoted) == 1 and promoted[0]["midi"] == 64
    print("[PASS] Onset-aware merge + harmonic velocity calibration + sweep smoothness filter")


def test_roformer_infer_fallback_and_quantize_collision_dedup():
    import tempfile
    import types
    from separators import separate_with_bs_roformer_infer

    # 1. Verify separate_with_bs_roformer_infer runs cleanly without NameError on `used_fp16`
    dummy_mod = types.ModuleType("bs_roformer_infer")

    class _FakeSep:
        def __init__(self, checkpoint, config, device, use_fp16):
            self.use_fp16 = use_fp16

        def separate(self, wav_path, output_dir):
            arr = np.zeros((2, 4410), dtype=np.float32)
            return {
                "drums": arr.copy(),
                "bass": arr.copy(),
                "guitar": arr.copy(),
                "piano": arr.copy(),
                "vocals": arr.copy(),
                "other": arr.copy(),
            }

    dummy_mod.BSRoformerSeparator = _FakeSep
    sys.modules["bs_roformer_infer"] = dummy_mod
    try:
        with tempfile.TemporaryDirectory() as td:
            stems, mode, label = separate_with_bs_roformer_infer(
                Path(td) / "in.wav", Path(td), 4410, lambda p, m: None
            )
            assert mode == "remote_gpu_bs_roformer"
            assert "BS-RoFormer-SW" in label
            assert set(stems.keys()) >= {"drums", "bass", "guitar", "piano", "vocals", "other"}
    finally:
        sys.modules.pop("bs_roformer_infer", None)

    # 2. Verify 100% 1/16th quantization collapses exact Nevada-style same-pitch collisions
    beats = np.arange(0.0, 4.0, 60.0 / 124.0)
    grid = build_16th_grid(beats, bpm=124.0, duration=4.0, beat_offset=0.0411)
    # Two nearby Eb5 (75) strikes separated by 38ms across the same 16th-note boundary -> collide at 100% quantize
    colliding = [
        {"midi": 75, "time": 0.495, "duration": 0.036, "velocity": 0.28},
        {"midi": 75, "time": 0.533, "duration": 0.242, "velocity": 0.89},
    ]
    q100 = soft_quantize_notes_16th(colliding, grid, strength=1.0, min_dur=0.040)
    assert len(q100) == 1, f"Expected collision collapsed to 1 note, got {q100}"
    assert q100[0]["velocity"] >= 0.88 and q100[0]["duration"] >= 0.20
    print("[PASS] bs-roformer-infer defined used_fp16 & 100% quantize same-pitch collision dedup")


def test_wholemix_gm_mapping_preserves_raw_times_and_overlapping_f4():
    """Verify whole-mix GM converter preserves raw unquantized times, GM programs, drums, and overlapping F4 voices."""
    import types
    from transcribers import pretty_midi_to_aerostage_tracks

    class _Note:
        def __init__(self, pitch, start, end, velocity):
            self.pitch = pitch
            self.start = start
            self.end = end
            self.velocity = velocity

    class _Inst:
        def __init__(self, program, is_drum, name, notes):
            self.program = program
            self.is_drum = is_drum
            self.name = name
            self.notes = notes

    pm = types.SimpleNamespace(
        instruments=[
            _Inst(0, False, "Acoustic Grand Piano", [_Note(65, 111.123, 114.456, 92)]),
            _Inst(29, False, "Overdriven Guitar", [_Note(65, 112.017, 115.209, 108)]),
            _Inst(65, False, "Singing Voice", [_Note(67, 18.82, 19.35, 95)]),
            _Inst(0, True, "Drums", [_Note(36, 111.005, 111.105, 110), _Note(38, 111.505, 111.605, 100)]),
        ]
    )
    tracks, gm_summary = pretty_midi_to_aerostage_tracks(pm)
    assert len(tracks["piano"]) == 1 and abs(tracks["piano"][0]["time"] - 111.123) < 1e-4
    assert tracks["piano"][0]["gm_program"] == 0
    assert len(tracks["guitar"]) == 1 and abs(tracks["guitar"][0]["time"] - 112.017) < 1e-4
    assert tracks["guitar"][0]["gm_program"] == 29
    assert len(tracks["vocals"]) == 1 and tracks["vocals"][0]["gm_program"] == 65
    assert len(tracks["drums"]) == 2
    assert {d["type"] for d in tracks["drums"]} == {"kick", "snare"}
    assert len(gm_summary) == 4
    print("[PASS] whole-mix GM mapping preserves raw unquantized times, GM programs, drums & overlapping F4")


if __name__ == "__main__":
    test_hpss_strict_energy_conservation()
    test_rms_gate_and_peak_norm()
    test_soft_quantize_16th_75pct()
    test_legato_routing_and_cross_track_dedup()
    test_ks_key_detection_and_surgical_glitch_filter()
    test_drum_sfm_dynamic_velocity()
    test_subframe_bpm_refinement_locks_exact_120_and_decimal()
    test_bass_5th_harmonic_and_monophonic_legato()
    test_guitar_low_energy_stem_bleed_filter()
    test_onset_aware_merge_and_harmonic_velocity_and_sweep_filter()
    test_roformer_infer_fallback_and_quantize_collision_dedup()
    test_wholemix_gm_mapping_preserves_raw_times_and_overlapping_f4()
    print("\nALL 12 GPU-SERVER PIPELINE UNIT TESTS PASSED!")
