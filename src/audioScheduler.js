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
    this.resetCursors(this.startOffset);

    const myGen = this.generation;
    this._tick(myGen);
    this.timerId = setInterval(() => this._tick(myGen), this.tickIntervalMs);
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

    const nowClock = this.getNowSec();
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
        const safeWhen = Math.max(nowClock + 0.002, whenClock);
        this.scheduleNoteAt(instId, note, safeWhen, this.playbackRate);
        scheduledCount++;
      }
      this.cursors[instId] = idx;
    }
    return scheduledCount;
  }
}
