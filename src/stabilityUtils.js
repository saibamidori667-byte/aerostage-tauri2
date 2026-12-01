/**
 * AeroStage 3D — Deterministic Stability, Progress Monotonicity, Real Frame-Time,
 * and Post-Quantize Collision Deduplication Utilities.
 */

export const STAGE_RANKS = {
  prepare_decode: 0,
  prepare_upload: 0,
  stage0_decode: 0,
  separation: 1,
  stage1_separation: 1,
  transcription: 2,
  stage2_transcription: 2,
  musicology: 3,
  stage3_musicology: 3,
  download_stems: 3,
  commit_cache: 4,
  stage4_export: 4,
  load_audio: 5
};

/**
 * Strictly monotonic progress tracker keyed by `taskId`, `stage`, and `seq`.
 * - Rejects events from mismatched/stale tasks (`taskId !== activeTaskId`)
 * - Rejects out-of-order sequence numbers (`seq <= lastSeq` when `seq > 0`)
 * - Never regresses percentage or stage within an active task (eliminates 100% -> 73% jumps)
 * - Never fabricates/inflates percentages during blocking waits
 */
export class ProgressTracker {
  constructor() {
    this.taskSeq = 0;
    this.activeTaskId = null;
    this.lastSeq = 0;
    this.lastPct = 0;
    this.lastStageRank = 0;
    this.lastStage = 'prepare_decode';
    this.rejectedStaleCount = 0;
  }

  beginTask(initialPct = 0, stage = 'prepare_decode') {
    this.taskSeq += 1;
    this.activeTaskId = `task_${this.taskSeq}_${Date.now().toString(36)}`;
    this.lastSeq = 0;
    this.lastPct = Math.max(0, Math.min(100, Math.round(Number(initialPct) || 0)));
    this.lastStage = stage;
    this.lastStageRank = STAGE_RANKS[stage] ?? 0;
    return this.activeTaskId;
  }

  endTask() {
    this.activeTaskId = null;
    this.lastSeq = 0;
  }

  /**
   * Validates & applies a progress update. Returns `{ accepted, pct, stage, taskId, seq }`.
   */
  apply({ taskId = null, stage = null, seq = null, pct = 0 } = {}) {
    if (taskId && this.activeTaskId && taskId !== this.activeTaskId) {
      this.rejectedStaleCount += 1;
      return { accepted: false, reason: 'stale_task_id', pct: this.lastPct, stage: this.lastStage };
    }
    const numSeq = Number(seq);
    const hasSeq = Number.isFinite(numSeq) && numSeq > 0;
    if (hasSeq && numSeq <= this.lastSeq) {
      this.rejectedStaleCount += 1;
      return { accepted: false, reason: 'stale_seq', pct: this.lastPct, stage: this.lastStage };
    }

    const incomingRank = stage && STAGE_RANKS[stage] !== undefined ? STAGE_RANKS[stage] : this.lastStageRank;
    if (incomingRank < this.lastStageRank) {
      this.rejectedStaleCount += 1;
      return { accepted: false, reason: 'regressed_stage', pct: this.lastPct, stage: this.lastStage };
    }

    const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    if (clamped < this.lastPct) {
      this.rejectedStaleCount += 1;
      return { accepted: false, reason: 'regressed_pct', pct: this.lastPct, stage: this.lastStage };
    }

    if (hasSeq) this.lastSeq = numSeq;
    this.lastPct = clamped;
    if (stage && incomingRank >= this.lastStageRank) {
      this.lastStage = stage;
      this.lastStageRank = incomingRank;
    }
    return {
      accepted: true,
      pct: this.lastPct,
      stage: this.lastStage,
      taskId: this.activeTaskId,
      seq: this.lastSeq
    };
  }
}

/**
 * Unclamped wall-clock FPS & frame-time tracker (p50 / p95 / max ms, dropped frames).
 * Never uses clamped `Math.min(0.05, dt)`, so true stalls (e.g. 2 FPS = 500ms) are reported honestly.
 */
export class FrameStatsTracker {
  constructor(maxSamples = 120) {
    this.maxSamples = maxSamples;
    this.reset();
  }

  reset() {
    this.lastWallMs = 0;
    this.windowStartMs = 0;
    this.windowFrames = 0;
    this.currentFps = 0;
    this.frameTimesMs = [];
    this.droppedFrames = 0;
    this.totalFrames = 0;
  }

  /**
   * Call once per rendered frame with `performance.now()` (or synthetic timestamp in tests).
   * Returns `{ realDeltaMs, fpsUpdated, fps }`.
   */
  recordFrame(nowMs, ecoMode = false) {
    if (this.lastWallMs <= 0) {
      this.lastWallMs = nowMs;
      this.windowStartMs = nowMs;
      this.windowFrames = 0;
      return { realDeltaMs: 16.67, fpsUpdated: false, fps: this.currentFps };
    }
    const realDeltaMs = Math.max(0.1, nowMs - this.lastWallMs);
    this.lastWallMs = nowMs;
    this.totalFrames += 1;
    this.windowFrames += 1;

    const dropThreshMs = ecoMode ? 52.0 : 34.0;
    if (realDeltaMs > dropThreshMs) {
      this.droppedFrames += 1;
    }

    this.frameTimesMs.push(realDeltaMs);
    if (this.frameTimesMs.length > this.maxSamples) {
      this.frameTimesMs.shift();
    }

    const windowElapsedMs = nowMs - this.windowStartMs;
    let fpsUpdated = false;
    if (windowElapsedMs >= 500) {
      this.currentFps = (this.windowFrames * 1000) / windowElapsedMs;
      this.windowStartMs = nowMs;
      this.windowFrames = 0;
      fpsUpdated = true;
    }
    return { realDeltaMs, fpsUpdated, fps: this.currentFps };
  }

  getSummary() {
    const n = this.frameTimesMs.length;
    if (n === 0) {
      return {
        fps: 0,
        frameP50Ms: 0,
        frameP95Ms: 0,
        frameMaxMs: 0,
        droppedFrames: this.droppedFrames,
        totalFrames: this.totalFrames
      };
    }
    const sorted = this.frameTimesMs.slice().sort((a, b) => a - b);
    const p50 = sorted[Math.floor(n * 0.50)];
    const p95 = sorted[Math.min(n - 1, Math.floor(n * 0.95))];
    const max = sorted[n - 1];
    return {
      fps: Number(this.currentFps.toFixed(1)),
      frameP50Ms: Number(p50.toFixed(2)),
      frameP95Ms: Number(p95.toFixed(2)),
      frameMaxMs: Number(max.toFixed(2)),
      droppedFrames: this.droppedFrames,
      totalFrames: this.totalFrames
    };
  }
}

/**
 * Post-quantize same-track collision deduplicator.
 * Fixes strict 1/16th grid snapping creating duplicate same-tick same-pitch notes
 * (e.g. a 40ms stub colliding with a sustained chord note at identical timestamp).
 */
export function deduplicateQuantizedTrack(notes, isDrum = false, minDur = 0.04, collisionSec = 0.018, gapSec = 0.012) {
  if (!Array.isArray(notes) || notes.length <= 1) return notes ? notes.slice() : [];

  if (isDrum) {
    const ordered = notes.slice().sort((a, b) => {
      const ka = String(a.type || a.midi || '');
      const kb = String(b.type || b.midi || '');
      if (ka !== kb) return ka < kb ? -1 : 1;
      return (a.time - b.time) || ((b.velocity || 0) - (a.velocity || 0));
    });
    const out = [];
    for (const cur of ordered) {
      const prev = out[out.length - 1];
      if (prev && String(prev.type || prev.midi || '') === String(cur.type || cur.midi || '') && (cur.time - prev.time) < 0.030) {
        if ((cur.velocity || 0) > (prev.velocity || 0)) out[out.length - 1] = cur;
        continue;
      }
      out.push(cur);
    }
    out.sort((a, b) => a.time - b.time);
    return out;
  }

  const ordered = notes.slice().sort((a, b) =>
    ((a.midi || 0) - (b.midi || 0)) ||
    ((a.time || 0) - (b.time || 0)) ||
    ((b.duration || 0) - (a.duration || 0)) ||
    ((b.velocity || 0) - (a.velocity || 0))
  );
  const out = [];
  for (const cur of ordered) {
    const prev = out[out.length - 1];
    if (prev && (prev.midi || 0) === (cur.midi || 0)) {
      const dt = (cur.time || 0) - (prev.time || 0);
      if (dt <= collisionSec) {
        const prevEnd = (prev.time || 0) + (prev.duration || minDur);
        const curEnd = (cur.time || 0) + (cur.duration || minDur);
        const newEnd = Math.max(prevEnd, curEnd);
        prev.duration = Number(Math.max(minDur, newEnd - (prev.time || 0)).toFixed(4));
        prev.velocity = Number(Math.max(prev.velocity || 0, cur.velocity || 0).toFixed(4));
        continue;
      }
      const maxPrevDur = dt - gapSec;
      if ((prev.duration || 0) > maxPrevDur) {
        prev.duration = Number(Math.max(0.018, Math.min(prev.duration || minDur, maxPrevDur)).toFixed(4));
      }
    }
    out.push(cur);
  }
  out.sort((a, b) => (a.time - b.time) || ((a.midi || 0) - (b.midi || 0)));
  return out;
}
