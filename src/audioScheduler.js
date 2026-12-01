/**
 * AeroStage 3D — Audio-Clock Decoupled Lookahead Note Scheduler
 *
 * Uses `AudioContext.currentTime` as the single authoritative playback clock so:
 * - Low frame rates, tab throttling, or 3D stalls NEVER slow down or drift audio tempo.
 * - Notes are scheduled sample-accurately ahead of time (`lookaheadSec = 0.14s`).
 * - Pause, resume, seek, playback rate change, and A-B loop wrap invalidate old
 *   generations and cancel active voices cleanly (zero duplicates, zero stuck notes).
 * - Visual renderers (3D / 2D / RipX) only READ `getCurrentSongTime()`.
 */

export class AudioClockScheduler {
  constructor({
    getNowSec,
    getState,
    isTrackNoteScheduled,
    scheduleNoteAt,
    stopAllVoices,
    onLoopWrap = null,
    onSongEnded = null,
    tickIntervalMs = 25,
    lookaheadSec = 0.14
  }) {
    this.getNowSec = getNowSec;
    this.getState = getState;
    this.isTrackNoteScheduled = isTrackNoteScheduled;
    this.scheduleNoteAt = scheduleNoteAt;
    this.stopAllVoices = stopAllVoices;
    this.onLoopWrap = onLoopWrap;
    this.onSongEnded = onSongEnded;
    this.tickIntervalMs = tickIntervalMs;
    this.lookaheadSec = lookaheadSec;

    this.running = false;
    this.generation = 0;
    this.startOffset = 0;
    this.startClockSec = 0;
    this.playbackRate = 1.0;
    this.cursors = {};
    this.timerId = null;

    // Real-time scheduling telemetry (tick jitter, late notes, max lookahead latency)
    this._lastTickWallMs = 0;
    this._lastClockSec = null;
    this._lastClockWallMs = 0;
    this.telemetry = {
      ticks: 0,
      jitterSamplesMs: [],
      maxTickJitterMs: 0,
      lateNotes: 0,
      maxNoteDelayMs: 0,
      audioClockStalls: 0
    };
  }

  resetTelemetry() {
    this._lastTickWallMs = 0;
    this._lastClockSec = null;
    this._lastClockWallMs = 0;
    this.telemetry = {
      ticks: 0,
      jitterSamplesMs: [],
      maxTickJitterMs: 0,
      lateNotes: 0,
      maxNoteDelayMs: 0,
      audioClockStalls: 0
    };
  }

  getTelemetry() {
    const arr = this.telemetry.jitterSamplesMs;
    let p95 = 0;
    if (arr.length > 0) {
      const s = arr.slice().sort((a, b) => a - b);
      p95 = s[Math.min(s.length - 1, Math.floor(s.length * 0.95))];
    }
    return {
      ticks: this.telemetry.ticks,
      schedJitterP95Ms: Number(p95.toFixed(2)),
      schedJitterMaxMs: Number(this.telemetry.maxTickJitterMs.toFixed(2)),
      lateNotes: this.telemetry.lateNotes,
      maxNoteDelayMs: Number(this.telemetry.maxNoteDelayMs.toFixed(2)),
      audioClockStalls: this.telemetry.audioClockStalls
    };
  }

  _lowerBound(notes, timeSec) {
    let lo = 0;
    let hi = notes.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (notes[mid].time < timeSec) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  resetCursors(songTime) {
    const state = this.getState();
    const notes = (state && state.notes) || {};
    this.cursors = {};
    for (const instId of Object.keys(notes)) {
      const arr = notes[instId] || [];
      this.cursors[instId] = this._lowerBound(arr, Math.max(0, songTime - 0.0005));
    }
  }

  getCurrentSongTime() {
    if (!this.running) return this.startOffset;
    const now = this.getNowSec();
    const elapsed = Math.max(0, now - this.startClockSec);
    const state = this.getState();
    const dur = (state && state.duration) || 0;
    const t = this.startOffset + elapsed * this.playbackRate;
    return dur > 0 ? Math.min(dur, t) : t;
  }

  start(offsetSec, playbackRate = 1.0, anchorClockSec = null) {
    this.stop(false);
    this.generation += 1;
    this.playbackRate = Math.max(0.25, Math.min(2.5, Number(playbackRate) || 1.0));
    this.startOffset = Math.max(0, Number(offsetSec) || 0);
    this.startClockSec = anchorClockSec !== null ? anchorClockSec : this.getNowSec();
    this.running = true;
    this._lastTickWallMs = 0;
    this._lastClockSec = null;
    this._lastClockWallMs = 0;
    this.resetCursors(this.startOffset);

    // Restore sustained notes already spanning across `startOffset` (e.g., after seek or resume)
    this._restoreSustainingNotes(this.startOffset, this.startClockSec);

    const myGen = this.generation;
    this._tick(myGen);
    this.timerId = setInterval(() => this._tick(myGen), this.tickIntervalMs);
  }

  _restoreSustainingNotes(songTime, startClockSec) {
    if (songTime <= 0.01) return;
    const state = this.getState();
    if (!state || !state.notes) return;
    const nowClock = Math.max(this.getNowSec() + 0.002, startClockSec);
    for (const instId of Object.keys(state.notes)) {
      if (instId === 'drums') continue;
      if (!this.isTrackNoteScheduled(instId, state)) continue;
      const arr = state.notes[instId];
      if (!arr || arr.length === 0) continue;
      const idx = this.cursors[instId] ?? 0;
      // Scan backward up to 64 notes for any sustained note still active at `songTime`
      const scanStart = Math.max(0, idx - 64);
      for (let i = scanStart; i < idx; i++) {
        const n = arr[i];
        const t0 = Number(n.time) || 0;
        const dur = Number(n.duration) || 0;
        const remaining = (t0 + dur) - songTime;
        if (t0 < songTime && remaining >= 0.08) {
          const offsetInNote = songTime - t0;
          let shiftedCurve = null;
          if (Array.isArray(n.pitch_curve) && n.pitch_curve.length >= 2) {
            shiftedCurve = n.pitch_curve
              .filter((pt) => pt && pt.length >= 2 && Number(pt[0]) >= offsetInNote - 0.02)
              .map((pt) => [Math.max(0, Number(pt[0]) - offsetInNote), pt[1], pt[2] ?? 0.8]);
            if (shiftedCurve.length < 2) shiftedCurve = null;
          }
          const restored = Object.assign({}, n, {
            time: songTime,
            duration: remaining,
            velocity: (Number(n.velocity) || 0.7) * 0.88,
            pitch_curve: shiftedCurve,
            _restoredSustained: true
          });
          this.scheduleNoteAt(instId, restored, nowClock, this.playbackRate);
        }
      }
    }
  }

  stop(clearAudio = true) {
    if (this.running) {
      this.startOffset = this.getCurrentSongTime();
    }
    this.running = false;
    this.generation += 1;
    if (this.timerId !== null) {
      clearInterval(this.timerId);
      this.timerId = null;
    }
    if (clearAudio && this.stopAllVoices) {
      this.stopAllVoices();
    }
  }

  seek(songTime, keepRunning = null, anchorClockSec = null) {
    const wasRunning = keepRunning !== null ? keepRunning : this.running;
    const rate = this.playbackRate;
    this.stop(true);
    this.startOffset = Math.max(0, Number(songTime) || 0);
    this.resetCursors(this.startOffset);
    if (wasRunning) {
      this.start(this.startOffset, rate, anchorClockSec);
    }
  }

  setRate(newRate, anchorClockSec = null) {
    const safeRate = Math.max(0.25, Math.min(2.5, Number(newRate) || 1.0));
    if (!this.running) {
      this.playbackRate = safeRate;
      return;
    }
    const cur = this.getCurrentSongTime();
    this.stop(true);
    this.start(cur, safeRate, anchorClockSec);
  }

  /**
   * Advances scheduling up to `now + lookaheadSec`. Exposed publicly so deterministic
   * unit tests can step a synthetic clock without waiting for real wall-clock timers.
   */
  step(expectedGen = this.generation) {
    return this._tick(expectedGen);
  }

  _tick(expectedGen) {
    if (!this.running || expectedGen !== this.generation) return 0;
    const state = this.getState();
    if (!state || !state.notes) return 0;

    const nowWall = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const nowClock = this.getNowSec();
    this.telemetry.ticks++;
    if (this._lastTickWallMs > 0) {
      const actualMs = nowWall - this._lastTickWallMs;
      const jitter = Math.max(0, actualMs - this.tickIntervalMs);
      if (jitter > this.telemetry.maxTickJitterMs) this.telemetry.maxTickJitterMs = jitter;
      this.telemetry.jitterSamplesMs.push(jitter);
      if (this.telemetry.jitterSamplesMs.length > 240) this.telemetry.jitterSamplesMs.shift();
    }
    if (this._lastClockSec !== null && this._lastClockWallMs > 0) {
      const wallDeltaSec = (nowWall - this._lastClockWallMs) / 1000;
      const clockDeltaSec = nowClock - this._lastClockSec;
      // Detect audio context clock stall (audio thread starved > 45ms behind wall clock)
      if (wallDeltaSec >= 0.06 && (wallDeltaSec - clockDeltaSec) > 0.045) {
        this.telemetry.audioClockStalls++;
      }
    }
    this._lastTickWallMs = nowWall;
    this._lastClockSec = nowClock;
    this._lastClockWallMs = nowWall;

    const curSongTime = this.startOffset + Math.max(0, nowClock - this.startClockSec) * this.playbackRate;
    const duration = Math.max(0, Number(state.duration) || 0);
    const hasLoop = state.loopA !== null && state.loopB !== null && state.loopB > state.loopA + 0.05;

    // A-B Loop boundary check strictly on the audio clock
    if (hasLoop && curSongTime >= state.loopB) {
      const targetA = state.loopA;
      if (this.onLoopWrap) {
        this.onLoopWrap(targetA);
      } else {
        this.stop(true);
        this.start(targetA, this.playbackRate, nowClock);
      }
      return 0;
    }

    // End of song boundary check strictly on the audio clock
    if (duration > 0 && curSongTime >= duration) {
      this.stop(false);
      this.startOffset = duration;
      if (this.onSongEnded) this.onSongEnded();
      return 0;
    }

    const rawHorizonSong = curSongTime + this.lookaheadSec * this.playbackRate;
    const horizonSong = hasLoop
      ? Math.min(rawHorizonSong, state.loopB)
      : (duration > 0 ? Math.min(rawHorizonSong, duration + 0.01) : rawHorizonSong);

    let scheduledCount = 0;
    for (const instId of Object.keys(state.notes)) {
      const arr = state.notes[instId];
      if (!arr || arr.length === 0) continue;
      let idx = this.cursors[instId] ?? 0;

      // Skip any stale notes older than 40ms behind playhead (prevents burst after sleep)
      const staleCutoff = curSongTime - 0.04;
      while (idx < arr.length && arr[idx].time < staleCutoff) {
        idx++;
      }

      const shouldSchedule = this.isTrackNoteScheduled(instId, state);
      while (idx < arr.length && arr[idx].time < horizonSong) {
        const note = arr[idx];
        idx++;
        if (!shouldSchedule) continue;
        const whenClock = this.startClockSec + (note.time - this.startOffset) / this.playbackRate;
        if (whenClock < nowClock) {
          const lateMs = (nowClock - whenClock) * 1000;
          this.telemetry.lateNotes++;
          if (lateMs > this.telemetry.maxNoteDelayMs) this.telemetry.maxNoteDelayMs = lateMs;
        }
        const safeWhen = Math.max(nowClock + 0.002, whenClock);
        this.scheduleNoteAt(instId, note, safeWhen, this.playbackRate);
        scheduledCount++;
      }
      this.cursors[instId] = idx;
    }
    return scheduledCount;
  }
}
