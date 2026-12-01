import { INSTRUMENTS, BLACK_NOTE_SET, formatTime, midiToName, lowerBoundByMaxEnd } from './instruments.js';

function lowerBoundBy(arr, target, key) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid][key] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Draw order: background pads/harmony first, lead guitar/piano/vocals on top
const RIPX_DRAW_ORDER = ['strings', 'brass', 'woodwind', 'bass', 'synth', 'piano', 'guitar', 'vocals'];

const INST_BY_ID = Object.fromEntries(INSTRUMENTS.map((i) => [i.id, i]));

const DRUM_SUB_LAYERS = [
  { id: 'kick', name: '底鼓 Kick', color: '#e2e8f0', types: ['kick'] },
  { id: 'snare', name: '军鼓 Snare', color: '#fcd34d', types: ['snare'] },
  { id: 'hihat', name: '踩镲 Hi-Hat', color: '#7dd3fc', types: ['hihat', 'ride', 'crash'] }
];

/**
 * RipX DAW PRO-inspired Unified 88-Key Pitch-Contour Ribbon View.
 * - Shared 88-key vertical piano keyboard + real BPM bar/beat grid
 * - Dual-layer visuals: dense loudness-shaded full-harmonic partial tapestry + crisp selectable foreground notes
 * - Independent Kick / Snare / Hi-Hat physical sub-stem M/S Layers (when DrumSep active)
 * - Direct vertical pitch-drag on selected ribbons -> real-time Rust Phase Vocoder harmonic resynthesis
 * - Full Desktop mouse/wheel + Android portrait/landscape touch support
 */
export class RipxRibbonView {
  constructor(els, state, callbacks) {
    this.canvas = els.canvas;
    this.wrap = els.wrap;
    this.layersList = els.layersList;
    this.zoomXSlider = els.zoomXSlider;
    this.zoomXLabel = els.zoomXLabel;
    this.zoomYSlider = els.zoomYSlider;
    this.followToggle = els.followToggle;
    this.ctx = this.canvas.getContext('2d');
    this.state = state;
    this.callbacks = callbacks;

    this.RULER_H = 30;
    this.MIDI_LO = 21;  // A0
    this.MIDI_HI = 108; // C8

    this.selected = null; // { instId, note, index }
    this.hoverHit = null; // hovered clickable fundamental ribbon
    this.hoverPitch = null;
    this.dragPitchDelta = 0; // live preview semitone shift while dragging selected ribbon vertically
    this._hitBoxes = [];     // rebuilt each frame for accurate tap/click/drag hit-testing

    this.buildLayersPanel();
    this._bindInteractions();
  }

  _keyWidth() {
    return window.innerWidth < 640 ? 30 : 46;
  }

  _midiToY(midiFloat, H) {
    const rowH = this.state.ripx.pxPerSemi;
    const centerMidi = this.state.ripx.centerMidi;
    const plotH = H - this.RULER_H;
    const midY = this.RULER_H + plotH * 0.5;
    return midY - (midiFloat - centerMidi) * rowH;
  }

  _yToMidi(y, H) {
    const rowH = this.state.ripx.pxPerSemi;
    const centerMidi = this.state.ripx.centerMidi;
    const plotH = H - this.RULER_H;
    const midY = this.RULER_H + plotH * 0.5;
    return centerMidi + (midY - y) / rowH;
  }

  _isDrumPieceAudible(pieceId) {
    const isDrumSolo = typeof this.state.solo === 'string' && this.state.solo.startsWith('drum:');
    const subMute = (this.state.drumSubMute && this.state.drumSubMute[pieceId]) || false;
    if (this.state.solo) {
      if (this.state.solo === 'drums') return !subMute;
      if (isDrumSolo) return this.state.solo === `drum:${pieceId}`;
      return false;
    }
    return !this.state.mute.drums && !subMute;
  }

  buildLayersPanel() {
    if (!this.layersList) return;
    this.layersList.innerHTML = '';

    // Master row
    const masterRow = document.createElement('div');
    masterRow.className = 'px-2 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/70 flex items-center justify-between text-[11px] font-semibold text-slate-100 mb-1';
    masterRow.innerHTML = `
      <span class="flex items-center gap-1.5"><span class="w-2 h-2 rounded-full bg-cyan-400"></span>Master 全轨</span>
      <button id="ripx-clear-solo-btn" type="button" class="text-[10px] px-1.5 py-0.5 rounded bg-slate-700/90 hover:bg-slate-600 text-slate-200 cursor-pointer">全开</button>
    `;
    this.layersList.appendChild(masterRow);
    const clearSoloBtn = masterRow.querySelector('#ripx-clear-solo-btn');
    if (clearSoloBtn) {
      clearSoloBtn.addEventListener('click', () => {
        if (this.callbacks.onResetMuteSolo) this.callbacks.onResetMuteSolo();
      });
    }

    for (const inst of INSTRUMENTS) {
      const row = document.createElement('div');
      row.setAttribute('data-ripx-layer', inst.id);
      row.className = 'px-2 py-1 rounded-lg border border-transparent hover:bg-slate-800/70 flex items-center justify-between gap-1 text-[11px] transition';
      row.innerHTML = `
        <div class="flex items-center gap-1.5 min-w-0">
          <span class="w-2 h-2 rounded-full shrink-0" style="background:${inst.color};box-shadow:0 0 7px ${inst.color}"></span>
          <span class="text-slate-200 truncate">${inst.name}</span>
          <span data-ripx-cnt="${inst.id}" class="text-[9px] font-mono text-slate-500">0</span>
        </div>
        <div class="flex items-center gap-1 shrink-0">
          <button data-ripx-m="${inst.id}" type="button" class="w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">M</button>
          <button data-ripx-s="${inst.id}" type="button" class="w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">S</button>
        </div>
      `;
      this.layersList.appendChild(row);
    }

    // Physical DrumSep sub-layers (Kick / Snare / Hi-Hat) right below Drums, just like RipX PRO!
    const drumDivider = document.createElement('div');
    drumDivider.className = 'pt-1.5 mt-1 border-t border-slate-800/90 px-1.5 flex items-center justify-between text-[9.5px] text-slate-400';
    drumDivider.innerHTML = '<span>鼓件子轨</span><span id="ripx-drumsep-badge" class="text-[9px] px-1 rounded bg-slate-800 text-slate-400">SFM</span>';
    this.layersList.appendChild(drumDivider);

    for (const piece of DRUM_SUB_LAYERS) {
      const row = document.createElement('div');
      row.setAttribute('data-ripx-drum-layer', piece.id);
      row.className = 'px-2 py-1 rounded-lg border border-transparent hover:bg-slate-800/70 flex items-center justify-between gap-1 text-[10.5px] transition';
      row.innerHTML = `
        <div class="flex items-center gap-1.5 min-w-0">
          <span class="w-1.5 h-1.5 rounded-sm shrink-0" style="background:${piece.color}"></span>
          <span class="text-slate-300 truncate">${piece.name}</span>
          <span data-ripx-dcnt="${piece.id}" class="text-[9px] font-mono text-slate-500">0</span>
        </div>
        <div class="flex items-center gap-1 shrink-0">
          <button data-ripx-dm="${piece.id}" type="button" class="w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">M</button>
          <button data-ripx-ds="${piece.id}" type="button" class="w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">S</button>
        </div>
      `;
      this.layersList.appendChild(row);
    }

    this.layersList.querySelectorAll('[data-ripx-m]').forEach((btn) => {
      btn.addEventListener('click', () => this.callbacks.onToggleMute(btn.getAttribute('data-ripx-m')));
    });
    this.layersList.querySelectorAll('[data-ripx-s]').forEach((btn) => {
      btn.addEventListener('click', () => this.callbacks.onToggleSolo(btn.getAttribute('data-ripx-s')));
    });
    this.layersList.querySelectorAll('[data-ripx-dm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.callbacks.onToggleDrumSubMute) this.callbacks.onToggleDrumSubMute(btn.getAttribute('data-ripx-dm'));
      });
    });
    this.layersList.querySelectorAll('[data-ripx-ds]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.callbacks.onToggleDrumSubSolo) this.callbacks.onToggleDrumSubSolo(btn.getAttribute('data-ripx-ds'));
      });
    });
  }

  syncLayersPanel() {
    if (!this.layersList) return;
    const isAiStemMode = this.state.sourceMode === 'tauriStems' && this.state.mixMode !== 'synth';
    for (const inst of INSTRUMENTS) {
      const cntEl = this.layersList.querySelector(`[data-ripx-cnt="${inst.id}"]`);
      const list = this.state.notes[inst.id] || [];
      if (cntEl) cntEl.textContent = `${list.length}`;
      const isEmptyTrack = isAiStemMode && list.length === 0;

      const mBtn = this.layersList.querySelector(`[data-ripx-m="${inst.id}"]`);
      if (mBtn) {
        mBtn.disabled = isEmptyTrack;
        mBtn.title = isEmptyTrack ? '空轨（0 音符）' : '静音';
        if (isEmptyTrack) {
          mBtn.className = 'w-5 h-5 rounded text-[10px] font-bold bg-slate-900/60 text-slate-600 opacity-35 cursor-not-allowed';
        } else {
          mBtn.className = this.state.mute[inst.id]
            ? 'w-5 h-5 rounded text-[10px] font-bold bg-rose-500 text-white cursor-pointer'
            : 'w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
        }
      }
      const sBtn = this.layersList.querySelector(`[data-ripx-s="${inst.id}"]`);
      if (sBtn) {
        sBtn.disabled = isEmptyTrack;
        sBtn.title = isEmptyTrack ? '空轨（0 音符）' : '独奏';
        if (isEmptyTrack) {
          sBtn.className = 'w-5 h-5 rounded text-[10px] font-bold bg-slate-900/60 text-slate-600 opacity-35 cursor-not-allowed';
        } else {
          sBtn.className = this.state.solo === inst.id
            ? 'w-5 h-5 rounded text-[10px] font-bold bg-amber-400 text-slate-950 cursor-pointer'
            : 'w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
        }
      }
      const row = this.layersList.querySelector(`[data-ripx-layer="${inst.id}"]`);
      if (row) {
        row.style.opacity = list.length === 0 ? '0.42' : '1';
      }
    }

    const drums = this.state.notes.drums || [];
    const badge = this.layersList.querySelector('#ripx-drumsep-badge');
    if (badge) {
      if (this.state.hasDrumSubStems) {
        badge.textContent = 'DrumSep 原声';
        badge.className = 'text-[9px] px-1 rounded bg-fuchsia-500/25 text-fuchsia-200 border border-fuchsia-400/30';
      } else {
        badge.textContent = '视觉/合成';
        badge.className = 'text-[9px] px-1 rounded bg-slate-800 text-slate-400';
      }
    }

    for (const piece of DRUM_SUB_LAYERS) {
      const cnt = drums.filter((d) => piece.types.includes(d.type)).length;
      const cntEl = this.layersList.querySelector(`[data-ripx-dcnt="${piece.id}"]`);
      if (cntEl) cntEl.textContent = `${cnt}`;

      const isMuted = !!(this.state.drumSubMute && this.state.drumSubMute[piece.id]);
      const isSolo = this.state.solo === `drum:${piece.id}`;
      const mBtn = this.layersList.querySelector(`[data-ripx-dm="${piece.id}"]`);
      if (mBtn) {
        mBtn.className = isMuted
          ? 'w-5 h-5 rounded text-[10px] font-bold bg-rose-500 text-white cursor-pointer'
          : 'w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
      }
      const sBtn = this.layersList.querySelector(`[data-ripx-ds="${piece.id}"]`);
      if (sBtn) {
        sBtn.className = isSolo
          ? 'w-5 h-5 rounded text-[10px] font-bold bg-amber-400 text-slate-950 cursor-pointer'
          : 'w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
      }
    }
  }

  clearSelection() {
    this.selected = null;
    this.dragPitchDelta = 0;
    if (this.callbacks.onSelectNote) this.callbacks.onSelectNote(null);
  }

  autoCenterPitch() {
    let sum = 0;
    let cnt = 0;
    for (const id of ['vocals', 'piano', 'guitar', 'synth', 'strings']) {
      const list = this.state.notes[id] || [];
      for (let i = 0; i < list.length; i += Math.max(1, Math.floor(list.length / 80))) {
        sum += list[i].midi;
        cnt++;
      }
    }
    this.state.ripx.centerMidi = cnt > 0 ? Math.max(36, Math.min(84, sum / cnt)) : 60;
  }

  resize() {
    if (!this.wrap) return;
    const rect = this.wrap.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, this.state.ecoMode ? 1.0 : 1.5);
    const nextW = Math.max(1, Math.floor(rect.width * dpr));
    const nextH = Math.max(1, Math.floor(rect.height * dpr));
    if (this.canvas.width === nextW && this.canvas.height === nextH) return;
    this.canvas.width = nextW;
    this.canvas.height = nextH;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  _clientXToTime(clientX) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left - this._keyWidth();
    return Math.max(0, Math.min(this.state.duration, (x + this.state.ripx.scrollX) / this.state.ripx.pxPerSec));
  }

  _setZoomX(nextPxPerSec) {
    const clamped = Math.round(Math.max(45, Math.min(320, nextPxPerSec)));
    this.state.ripx.pxPerSec = clamped;
    if (this.zoomXSlider) this.zoomXSlider.value = clamped;
    if (this.zoomXLabel) this.zoomXLabel.textContent = `${clamped}px/s`;
  }

  _disableFollowUI() {
    this.state.ripx.followPlayhead = false;
    if (this.followToggle) {
      this.followToggle.textContent = '跟随: 关';
      this.followToggle.className = 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
    }
  }

  _hitTestNote(localX, localY) {
    const isTouch = window.innerWidth < 640 || ('ontouchstart' in window && navigator.maxTouchPoints > 0);
    const padX = isTouch ? 12 : 7;
    const padY = isTouch ? 15 : 10;

    // 1. Prefer exact bounding-box hit (closest vertical center when chords overlap)
    let exactBest = null;
    let exactDist = Infinity;
    // 2. Fallback to generous halo hit so thin ribbons are effortless to click without missing
    let haloBest = null;
    let haloDist = Infinity;

    for (let i = this._hitBoxes.length - 1; i >= 0; i--) {
      const b = this._hitBoxes[i];
      if (localX < b.x0 - padX || localX > b.x1 + padX || localY < b.y0 - padY || localY > b.y1 + padY) {
        continue;
      }
      const cy = (b.y0 + b.y1) * 0.5;
      const dy = Math.abs(localY - cy);
      const dx = localX < b.x0 ? (b.x0 - localX) : (localX > b.x1 ? (localX - b.x1) : 0);

      if (localX >= b.x0 - 2 && localX <= b.x1 + 2 && localY >= b.y0 - 2 && localY <= b.y1 + 2) {
        if (dy < exactDist) {
          exactDist = dy;
          exactBest = b;
        }
      } else {
        const score = dy + dx * 0.35;
        if (score < haloDist) {
          haloDist = score;
          haloBest = b;
        }
      }
    }
    return exactBest || haloBest;
  }

  _bindInteractions() {
    const pointers = new Map();
    let mode = null; // 'scrub' | 'pan' | 'pinch' | 'key' | 'dragPitch'
    let downHit = null;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragStartScrollX = 0;
    let dragStartCenterMidi = 60;
    let moved = false;
    let pinchStartDist = 0;
    let pinchStartZoomX = 115;
    let lastEmptyClickAt = 0;
    let lastEmptyClickX = 0;

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (pointers.size === 1) {
        const rect = this.canvas.getBoundingClientRect();
        const localX = e.clientX - rect.left;
        const localY = e.clientY - rect.top;
        dragStartX = e.clientX;
        dragStartY = e.clientY;
        dragStartScrollX = this.state.ripx.scrollX;
        dragStartCenterMidi = this.state.ripx.centerMidi;
        moved = false;
        this.dragPitchDelta = 0;
        downHit = null;

        if (localX <= this._keyWidth() && localY > this.RULER_H) {
          mode = 'key';
          const midi = Math.max(this.MIDI_LO, Math.min(this.MIDI_HI, Math.round(this._yToMidi(localY, rect.height))));
          this.hoverPitch = midi;
          if (this.callbacks.onPlayPianoKey) this.callbacks.onPlayPianoKey(midi);
        } else if (localY <= this.RULER_H + 8) {
          mode = 'scrub';
          this.state.ripx.scrubbing = true;
          this.callbacks.onSeek(this._clientXToTime(e.clientX));
        } else {
          // Capture hit AT pointerdown BEFORE follow-playhead scrolls the ribbon away during the click!
          downHit = this._hitTestNote(localX, localY);
          if (downHit && this.selected && this.selected.note === downHit.note && this.selected.instId === downHit.instId) {
            mode = 'dragPitch';
            this.canvas.style.cursor = 'ns-resize';
          } else {
            mode = 'pan';
          }
        }
      } else if (pointers.size === 2) {
        mode = 'pinch';
        downHit = null;
        this.dragPitchDelta = 0;
        this.state.ripx.scrubbing = false;
        const pts = Array.from(pointers.values());
        pinchStartDist = Math.max(10, Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y));
        pinchStartZoomX = this.state.ripx.pxPerSec;
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const localX = e.clientX - rect.left;
      const localY = e.clientY - rect.top;
      if (localY > this.RULER_H) {
        this.hoverPitch = Math.max(this.MIDI_LO, Math.min(this.MIDI_HI, Math.round(this._yToMidi(localY, rect.height))));
      }
      if (!pointers.has(e.pointerId)) {
        // Desktop live hover cursor & ribbon highlight feedback
        if (localY <= this.RULER_H + 8) {
          this.hoverHit = null;
          this.canvas.style.cursor = 'ew-resize';
        } else if (localX <= this._keyWidth()) {
          this.hoverHit = null;
          this.canvas.style.cursor = 'pointer';
        } else {
          const h = this._hitTestNote(localX, localY);
          this.hoverHit = h;
          this.canvas.style.cursor = h ? 'pointer' : 'grab';
        }
        return;
      }
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (mode === 'scrub') {
        this.callbacks.onSeek(this._clientXToTime(e.clientX));
      } else if (mode === 'dragPitch' && this.selected && pointers.size === 1) {
        const dy = dragStartY - e.clientY; // dragging UP = positive semitones
        if (Math.abs(dy) > 6) moved = true;
        const rawDelta = Math.round(dy / Math.max(6, this.state.ripx.pxPerSemi));
        this.dragPitchDelta = Math.max(-12, Math.min(12, rawDelta));
      } else if (mode === 'pan' && pointers.size === 1) {
        const dx = e.clientX - dragStartX;
        const dy = e.clientY - dragStartY;
        // Require a slightly firmer drag threshold (8px) when starting on a ribbon so clicks never turn into pans
        const panThreshold = downHit ? 9 : 6;
        if (Math.hypot(dx, dy) > panThreshold) {
          moved = true;
          if (this.canvas.style.cursor !== 'grabbing') this.canvas.style.cursor = 'grabbing';
          if (Math.abs(dx) > 4) this._disableFollowUI();
          const maxScroll = Math.max(0, this.state.duration * this.state.ripx.pxPerSec - (rect.width - this._keyWidth()) + 120);
          this.state.ripx.scrollX = Math.max(0, Math.min(maxScroll, dragStartScrollX - dx));
          const deltaSemi = dy / Math.max(6, this.state.ripx.pxPerSemi);
          this.state.ripx.centerMidi = Math.max(30, Math.min(96, dragStartCenterMidi + deltaSemi));
        }
      } else if (mode === 'pinch' && pointers.size === 2) {
        const pts = Array.from(pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        this._setZoomX(pinchStartZoomX * (dist / pinchStartDist));
      }
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.hoverHit = null;
    });

    const onEnd = (e) => {
      if (mode === 'dragPitch' && this.selected) {
        const delta = this.dragPitchDelta;
        this.dragPitchDelta = 0;
        if (moved && delta !== 0 && this.callbacks.onDragPitchShift) {
          this.callbacks.onDragPitchShift(delta);
        } else if (!moved && this.callbacks.onAuditionNote) {
          this.callbacks.onAuditionNote(this.selected.instId, this.selected.note);
        }
      } else if (mode === 'pan' && !moved && pointers.size === 1) {
        const rect = this.canvas.getBoundingClientRect();
        const localX = e.clientX - rect.left;
        const localY = e.clientY - rect.top;
        // Prefer the hit captured at pointerdown so scrolling playhead never causes a click to miss!
        const hit = downHit || this._hitTestNote(localX, localY);
        if (hit) {
          lastEmptyClickAt = 0;
          this.selected = { instId: hit.instId, note: hit.note, index: hit.index };
          if (this.callbacks.onSelectNote) this.callbacks.onSelectNote(this.selected);
          if (this.callbacks.onAuditionNote) this.callbacks.onAuditionNote(hit.instId, hit.note);
        } else {
          // Single-clicking empty note space only clears selection (NEVER jumps playhead by accident!).
          // Use the top time ruler (or double-click empty space) to seek playback time.
          this.clearSelection();
          const nowMs = Date.now();
          if (nowMs - lastEmptyClickAt < 340 && Math.abs(e.clientX - lastEmptyClickX) < 18) {
            lastEmptyClickAt = 0;
            this.callbacks.onSeek(this._clientXToTime(e.clientX));
          } else {
            lastEmptyClickAt = nowMs;
            lastEmptyClickX = e.clientX;
          }
        }
      }
      pointers.delete(e.pointerId);
      if (pointers.size === 0) {
        mode = null;
        downHit = null;
        this.dragPitchDelta = 0;
        this.state.ripx.scrubbing = false;
        this.canvas.style.cursor = this.hoverHit ? 'pointer' : 'grab';
      }
    };
    this.canvas.addEventListener('pointerup', onEnd);
    this.canvas.addEventListener('pointercancel', onEnd);

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        this._setZoomX(this.state.ripx.pxPerSec - e.deltaY * 0.28);
      } else if (e.shiftKey) {
        this.state.ripx.centerMidi = Math.max(30, Math.min(96, this.state.ripx.centerMidi - e.deltaY * 0.03));
      } else {
        this._disableFollowUI();
        const maxScroll = Math.max(0, this.state.duration * this.state.ripx.pxPerSec - (this.canvas.clientWidth - this._keyWidth()) + 120);
        this.state.ripx.scrollX = Math.max(0, Math.min(maxScroll, this.state.ripx.scrollX + e.deltaY + e.deltaX));
      }
    }, { passive: false });
  }

  render(isTrackAudible) {
    const W = this.canvas.clientWidth;
    const H = this.canvas.clientHeight;
    if (W <= 0 || H <= 0) return;

    const ctx = this.ctx;
    const keyW = this._keyWidth();
    const plotW = Math.max(1, W - keyW);
    const pxPerSec = this.state.ripx.pxPerSec;
    const rowH = this.state.ripx.pxPerSemi;
    const t = this.state.currentTime;

    if (this.state.ripx.followPlayhead && !this.state.ripx.scrubbing) {
      const targetScroll = Math.max(0, t * pxPerSec - plotW * 0.30);
      this.state.ripx.scrollX += (targetScroll - this.state.ripx.scrollX) * 0.18;
    }
    const scrollX = this.state.ripx.scrollX;

    // 1. Deep dark RipX studio background
    ctx.fillStyle = '#050810';
    ctx.fillRect(0, 0, W, H);

    const visMidiHi = Math.min(this.MIDI_HI, Math.ceil(this._yToMidi(this.RULER_H, H)) + 1);
    const visMidiLo = Math.max(this.MIDI_LO, Math.floor(this._yToMidi(H, H)) - 1);

    ctx.save();
    ctx.beginPath();
    ctx.rect(keyW, this.RULER_H, plotW, H - this.RULER_H);
    ctx.clip();

    // 2. Horizontal 88-key semitone grid (batched into 2 paths!)
    for (let m = visMidiLo; m <= visMidiHi; m++) {
      const yTop = this._midiToY(m, H) - rowH * 0.5;
      const isBlack = BLACK_NOTE_SET.has(m % 12);
      ctx.fillStyle = isBlack ? 'rgba(8, 12, 22, 0.94)' : 'rgba(16, 24, 40, 0.42)';
      ctx.fillRect(keyW, yTop, plotW, rowH);
    }
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.42)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let m = visMidiLo; m <= visMidiHi; m++) {
      if (m % 12 !== 0) continue;
      const yLine = this._midiToY(m, H) + rowH * 0.5;
      ctx.moveTo(keyW, yLine);
      ctx.lineTo(W, yLine);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(30, 41, 59, 0.38)';
    ctx.lineWidth = 0.65;
    ctx.beginPath();
    for (let m = visMidiLo; m <= visMidiHi; m++) {
      if (m % 12 === 0) continue;
      const yLine = this._midiToY(m, H) + rowH * 0.5;
      ctx.moveTo(keyW, yLine);
      ctx.lineTo(W, yLine);
    }
    ctx.stroke();

    // 3. Musical Bar / Beat vertical grid (batched into 2 paths!)
    const bpm = Math.max(40, Math.min(240, this.state.bpm || 120));
    const beatSec = 60 / bpm;
    const startSec = Math.max(0, scrollX / pxPerSec);
    const endSec = (scrollX + plotW) / pxPerSec;
    const firstBeat = Math.max(0, Math.floor(startSec / beatSec));
    const lastBeat = Math.ceil(endSec / beatSec) + 1;

    ctx.strokeStyle = 'rgba(100, 116, 139, 0.36)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let b = firstBeat; b <= lastBeat; b++) {
      if (b % 4 !== 0) continue;
      const x = Math.round(keyW + b * beatSec * pxPerSec - scrollX) + 0.5;
      if (x < keyW - 2 || x > W + 2) continue;
      ctx.moveTo(x, this.RULER_H);
      ctx.lineTo(x, H);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(51, 65, 85, 0.20)';
    ctx.lineWidth = 0.65;
    ctx.beginPath();
    for (let b = firstBeat; b <= lastBeat; b++) {
      if (b % 4 === 0) continue;
      const x = Math.round(keyW + b * beatSec * pxPerSec - scrollX) + 0.5;
      if (x < keyW - 2 || x > W + 2) continue;
      ctx.moveTo(x, this.RULER_H);
      ctx.lineTo(x, H);
    }
    ctx.stroke();

    const visStartT = startSec - 1.5;
    const visEndT = endSec + 1.0;

    // 4. Percussion Impulse Strips (O(log N) binary-search visible window)
    const drums = this.state.notes.drums || [];
    if (drums.length > 0) {
      const kickOn = this._isDrumPieceAudible('kick');
      const snareOn = this._isDrumPieceAudible('snare');
      const hatOn = this._isDrumPieceAudible('hihat');
      const dStart = lowerBoundBy(drums, visStartT, 'time');
      for (let i = dStart; i < drums.length; i++) {
        const d = drums[i];
        if (d.time > visEndT) break;
        const x = keyW + d.time * pxPerSec - scrollX;
        const w = Math.max(4, Math.min(18, (d.duration || 0.1) * pxPerSec * 0.45));
        let y;
        let col;
        let on;
        if (d.type === 'kick' || d.type === 'tom_low') {
          y = H - 14;
          on = kickOn;
          col = (on && t >= d.time && t <= d.time + 0.14) ? '#ffffff' : 'rgba(226, 232, 240, 0.80)';
        } else if (d.type === 'snare' || d.type === 'tom_high') {
          y = H - 25;
          on = snareOn;
          col = (on && t >= d.time && t <= d.time + 0.14) ? '#fde68a' : 'rgba(203, 213, 225, 0.62)';
        } else {
          y = this.RULER_H + 8;
          on = hatOn;
          col = (on && t >= d.time && t <= d.time + 0.14) ? '#bae6fd' : 'rgba(148, 163, 184, 0.56)';
        }
        ctx.globalAlpha = on ? (0.42 + 0.58 * (d.velocity || 0.7)) : 0.10;
        ctx.fillStyle = col;
        ctx.fillRect(x, y, w, 5);
      }
      ctx.globalAlpha = 1.0;
    }

    // 5A. Read-Only Visual Harmonic Overtones (`state.ripxPartials`) — subtle translucent lines
    // so clickable/draggable fundamental ribbons in 5B stand out cleanly with zero confusion!
    const partials = this.state.ripxPartials || [];
    if (this.state.ripx.showPartials && partials.length > 0) {
      const pStart = lowerBoundBy(partials, visStartT - 12.0, 't');
      for (let i = pStart; i < partials.length; i++) {
        const p = partials[i];
        if (p.t > visEndT) break;
        const pEnd = p.t + p.d;
        if (pEnd < visStartT) continue;
        if (p.m < visMidiLo - 2 || p.m > visMidiHi + 2) continue;
        // Strict empty-track guard: never render unclickable ghost partials for a 0-note track!
        const instNotes = this.state.notes[p.inst];
        if (!instNotes || instNotes.length === 0) continue;
        const inst = INST_BY_ID[p.inst];
        if (!inst) continue;
        const audible = isTrackAudible(p.inst);
        const pts = p.c;
        if (!pts || pts.length < 2) continue;

        const loud = Math.max(0.08, Math.min(1.0, p.v || 0.5));
        const isHit = audible && t >= p.t && t <= pEnd;
        // Lower translucent opacity & thinner stroke visually separates read-only overtones from clickable notes
        const fillAlpha = !audible ? 0.02 : Math.min(0.32, (0.04 + 0.22 * loud * loud) * (isHit ? 1.25 : 1.0));
        const maxHalfH = Math.max(1.0, Math.min(rowH * 0.24, (0.08 + 0.14 * loud) * rowH));

        ctx.globalAlpha = fillAlpha;
        ctx.fillStyle = isHit ? inst.glow : inst.color;
        ctx.beginPath();
        for (let k = 0; k < pts.length; k++) {
          const pt = pts[k];
          const px = keyW + (p.t + pt[0]) * pxPerSec - scrollX;
          const py = this._midiToY(pt[1], H);
          const hh = Math.max(0.8, maxHalfH * (0.30 + 0.70 * pt[2]));
          if (k === 0) ctx.moveTo(px, py - hh);
          else ctx.lineTo(px, py - hh);
        }
        for (let k = pts.length - 1; k >= 0; k--) {
          const pt = pts[k];
          const px = keyW + (p.t + pt[0]) * pxPerSec - scrollX;
          const py = this._midiToY(pt[1], H);
          const hh = Math.max(0.8, maxHalfH * (0.30 + 0.70 * pt[2]));
          ctx.lineTo(px, py + hh);
        }
        ctx.closePath();
        ctx.fill();

        if (audible && loud >= 0.35) {
          ctx.globalAlpha = Math.min(0.36, 0.10 + 0.24 * loud);
          ctx.strokeStyle = isHit ? '#ffffff' : inst.glow;
          ctx.lineWidth = 0.75;
          ctx.beginPath();
          for (let k = 0; k < pts.length; k++) {
            const pt = pts[k];
            const px = keyW + (p.t + pt[0]) * pxPerSec - scrollX;
            const py = this._midiToY(pt[1], H);
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1.0;
    }

    // 5B. Interactive Selectable Foreground Fundamental Ribbons (O(log N) max-end lookup + batched straight bars!)
    this._hitBoxes.length = 0;
    const activePianoKeys = new Map();
    const straightNotes = [];
    const specialNotes = [];

    for (let li = 0; li < RIPX_DRAW_ORDER.length; li++) {
      const instId = RIPX_DRAW_ORDER[li];
      const inst = INST_BY_ID[instId];
      if (!inst) continue;
      const notes = this.state.notes[instId] || [];
      if (notes.length === 0) continue;
      const audible = isTrackAudible(instId);
      const nStart = lowerBoundByMaxEnd(notes, visStartT);
      straightNotes.length = 0;
      specialNotes.length = 0;

      for (let i = nStart; i < notes.length; i++) {
        const n = notes[i];
        if (n.time > visEndT) break;
        const dur = n.duration || 0.18;
        const nEnd = n.time + dur;
        if (nEnd < visStartT) continue;
        if (n.midi < visMidiLo - 2 || n.midi > visMidiHi + 2) continue;

        const x0 = keyW + n.time * pxPerSec - scrollX;
        const x1 = x0 + Math.max(5, dur * pxPerSec);
        const yBase = this._midiToY(n.midi, H);
        const isHit = audible && t >= n.time && t <= nEnd;
        const isSel = this.selected && this.selected.note === n && this.selected.instId === instId;
        const vel = Math.max(0.25, Math.min(1.0, n.velocity || 0.75));
        const maxHalfH = Math.max(2.6, Math.min(rowH * 0.48, (0.28 + 0.22 * vel) * rowH));
        const isHover = !isSel && audible && this.hoverHit && this.hoverHit.note === n && this.hoverHit.instId === instId;

        if (isHit) activePianoKeys.set(n.midi, inst.color);

        const curve = n.pitch_curve;
        if ((!curve || curve.length < 2) && !isHit && !isSel && !isHover) {
          const w = Math.max(5, x1 - x0);
          straightNotes.push({ x0, yBase, w, maxHalfH });
          if (audible) {
            this._hitBoxes.push({ instId, note: n, index: i, x0, x1, y0: yBase - maxHalfH, y1: yBase + maxHalfH });
          }
        } else {
          specialNotes.push({ n, i, x0, x1, yBase, isHit, isSel, isHover, vel, maxHalfH, curve });
        }
      }

      if (straightNotes.length > 0) {
        ctx.globalAlpha = audible ? 0.84 : 0.08;
        ctx.fillStyle = inst.color;
        ctx.beginPath();
        for (let k = 0; k < straightNotes.length; k++) {
          const b = straightNotes[k];
          if (b.w < 8 || b.maxHalfH < 3.5) {
            ctx.rect(b.x0, b.yBase - b.maxHalfH, b.w, b.maxHalfH * 2);
          } else {
            ctx.roundRect(b.x0, b.yBase - b.maxHalfH, b.w, b.maxHalfH * 2, Math.min(b.maxHalfH, 4));
          }
        }
        ctx.fill();

        if (audible) {
          ctx.strokeStyle = inst.glow;
          ctx.lineWidth = 0.9;
          ctx.globalAlpha = 0.78;
          ctx.beginPath();
          for (let k = 0; k < straightNotes.length; k++) {
            const b = straightNotes[k];
            ctx.moveTo(b.x0 + 2, b.yBase);
            ctx.lineTo(b.x0 + b.w - 2, b.yBase);
          }
          ctx.stroke();
        }
      }

      for (let s = 0; s < specialNotes.length; s++) {
        const { n, i, x0, x1, yBase, isHit, isSel, isHover, vel, maxHalfH, curve } = specialNotes[s];
        let minY = yBase - maxHalfH;
        let maxY = yBase + maxHalfH;

        const baseAlpha = 0.64 + 0.30 * vel;
        ctx.globalAlpha = !audible ? 0.08 : (isHit || isSel ? 0.98 : baseAlpha);
        ctx.fillStyle = isHit ? inst.glow : inst.color;

        if (curve && curve.length >= 2) {
          const m = curve.length;
          ctx.beginPath();
          for (let k = 0; k < m; k++) {
            const pt = curve[k];
            const px = keyW + (n.time + pt[0]) * pxPerSec - scrollX;
            const py = this._midiToY(n.midi + pt[1], H);
            const halfH = Math.max(1.8, maxHalfH * (0.30 + 0.72 * pt[2]));
            if (py - halfH < minY) minY = py - halfH;
            if (py + halfH > maxY) maxY = py + halfH;
            if (k === 0) ctx.moveTo(px, py - halfH);
            else ctx.lineTo(px, py - halfH);
          }
          for (let k = m - 1; k >= 0; k--) {
            const pt = curve[k];
            const px = keyW + (n.time + pt[0]) * pxPerSec - scrollX;
            const py = this._midiToY(n.midi + pt[1], H);
            const halfH = Math.max(1.8, maxHalfH * (0.30 + 0.72 * pt[2]));
            ctx.lineTo(px, py + halfH);
          }
          ctx.closePath();
          ctx.fill();

          ctx.strokeStyle = isHit || isSel ? '#ffffff' : inst.glow;
          ctx.lineWidth = isHit || isSel ? 1.8 : 1.05;
          ctx.globalAlpha = !audible ? 0.10 : (isHit || isSel ? 1.0 : 0.80);
          ctx.beginPath();
          for (let k = 0; k < m; k++) {
            const pt = curve[k];
            const px = keyW + (n.time + pt[0]) * pxPerSec - scrollX;
            const py = this._midiToY(n.midi + pt[1], H);
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        } else {
          const w = Math.max(5, x1 - x0);
          ctx.beginPath();
          ctx.roundRect(x0, yBase - maxHalfH, w, maxHalfH * 2, Math.min(maxHalfH, 4));
          ctx.fill();
          ctx.strokeStyle = isHit || isSel ? '#ffffff' : inst.glow;
          ctx.lineWidth = isHit || isSel ? 1.6 : 0.9;
          ctx.globalAlpha = !audible ? 0.10 : 0.82;
          ctx.beginPath();
          ctx.moveTo(x0 + 2, yBase);
          ctx.lineTo(x0 + w - 2, yBase);
          ctx.stroke();
        }

        if (isHover) {
          ctx.globalAlpha = 0.85;
          ctx.strokeStyle = 'rgba(224, 242, 254, 0.85)';
          ctx.lineWidth = 1.25;
          ctx.strokeRect(x0 - 1.5, minY - 1.5, Math.max(7, x1 - x0) + 3, Math.max(7, maxY - minY) + 3);
        }
        if (isSel) {
          ctx.globalAlpha = 1.0;
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.6;
          ctx.strokeRect(x0 - 2, minY - 2, Math.max(8, x1 - x0) + 4, Math.max(8, maxY - minY) + 4);

          if (this.dragPitchDelta !== 0) {
            const nextMidi = Math.max(21, Math.min(108, n.midi + this.dragPitchDelta));
            const dyPx = -(nextMidi - n.midi) * rowH;
            ctx.fillStyle = 'rgba(56, 189, 248, 0.32)';
            ctx.strokeStyle = '#7dd3fc';
            ctx.setLineDash([4, 3]);
            ctx.fillRect(x0, minY + dyPx, Math.max(8, x1 - x0), Math.max(8, maxY - minY));
            ctx.strokeRect(x0, minY + dyPx, Math.max(8, x1 - x0), Math.max(8, maxY - minY));
            ctx.setLineDash([]);
            ctx.fillStyle = '#e0f2fe';
            ctx.font = 'bold 10.5px ui-monospace, monospace';
            const sign = this.dragPitchDelta > 0 ? '+' : '';
            ctx.fillText(
              `${midiToName(n.midi)} → ${midiToName(nextMidi)} (${sign}${this.dragPitchDelta}半音)`,
              Math.max(keyW + 4, x0),
              Math.max(this.RULER_H + 13, minY + dyPx - 5)
            );
          } else {
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 10px ui-monospace, monospace';
            ctx.fillText(
              `${inst.name} ${midiToName(n.midi)} (上下拖动移调)`,
              Math.max(keyW + 4, x0),
              Math.max(this.RULER_H + 12, minY - 5)
            );
          }
        }

        if (audible) {
          this._hitBoxes.push({ instId, note: n, index: i, x0, x1, y0: minY, y1: maxY });
        }
      }
    }
    ctx.globalAlpha = 1.0;

    // 6. Glowing Vertical Playhead Line
    const playX = keyW + t * pxPerSec - scrollX;
    if (playX >= keyW - 2 && playX <= W + 2) {
      ctx.strokeStyle = '#e0f2fe';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(playX, this.RULER_H);
      ctx.lineTo(playX, H);
      ctx.stroke();
    }

    ctx.restore();

    // 7. Top Musical Measure & Time Ruler
    ctx.fillStyle = '#0b1121';
    ctx.fillRect(0, 0, W, this.RULER_H);
    ctx.strokeStyle = 'rgba(71, 85, 105, 0.7)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, this.RULER_H);
    ctx.lineTo(W, this.RULER_H);
    ctx.stroke();

    ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
    ctx.textAlign = 'left';
    for (let b = firstBeat; b <= lastBeat; b++) {
      const s = b * beatSec;
      const x = Math.round(keyW + s * pxPerSec - scrollX) + 0.5;
      if (x < keyW || x > W) continue;
      const isBar = (b % 4 === 0);
      ctx.strokeStyle = isBar ? 'rgba(148, 163, 184, 0.7)' : 'rgba(71, 85, 105, 0.45)';
      ctx.beginPath();
      ctx.moveTo(x, isBar ? this.RULER_H - 12 : this.RULER_H - 6);
      ctx.lineTo(x, this.RULER_H);
      ctx.stroke();
      if (isBar) {
        ctx.fillStyle = '#e2e8f0';
        ctx.fillText(`${Math.floor(b / 4) + 1}`, x + 4, 13);
        ctx.fillStyle = '#64748b';
        ctx.fillText(formatTime(s), x + 4, 24);
      } else if (pxPerSec * beatSec > 38) {
        ctx.fillStyle = '#64748b';
        ctx.fillText(`${(b % 4) + 1}`, x + 3, 13);
      }
    }

    if (playX >= keyW && playX <= W) {
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.moveTo(playX - 5, 0);
      ctx.lineTo(playX + 5, 0);
      ctx.lineTo(playX, 9);
      ctx.closePath();
      ctx.fill();
    }

    // 8. Left Vertical 88-Key Piano Keyboard
    ctx.fillStyle = '#0a0f1d';
    ctx.fillRect(0, this.RULER_H, keyW, H - this.RULER_H);

    for (let m = visMidiLo; m <= visMidiHi; m++) {
      const yCenter = this._midiToY(m, H);
      const yTop = yCenter - rowH * 0.5;
      if (yTop + rowH < this.RULER_H || yTop > H) continue;
      const isBlack = BLACK_NOTE_SET.has(m % 12);
      const activeCol = activePianoKeys.get(m);

      if (isBlack) {
        ctx.fillStyle = activeCol || '#111827';
        ctx.fillRect(0, yTop + 0.5, keyW * 0.66, Math.max(1, rowH - 1));
        ctx.fillStyle = '#1e293b';
        ctx.fillRect(keyW * 0.66, yTop, keyW * 0.34, rowH);
      } else {
        ctx.fillStyle = activeCol || '#cbd5e1';
        ctx.fillRect(0, yTop + 0.4, keyW - 1, Math.max(1, rowH - 0.8));
      }

      if (m % 12 === 0 && rowH >= 9) {
        ctx.fillStyle = activeCol ? '#ffffff' : '#0f172a';
        ctx.font = 'bold 8.5px ui-monospace, monospace';
        ctx.fillText(`C${Math.floor(m / 12) - 1}`, 3, yCenter + 3);
      }
    }

    const badgeMidi = this.selected
      ? Math.max(21, Math.min(108, this.selected.note.midi + this.dragPitchDelta))
      : this.hoverPitch;
    if (badgeMidi !== null && badgeMidi >= visMidiLo && badgeMidi <= visMidiHi) {
      const by = this._midiToY(badgeMidi, H);
      if (by > this.RULER_H + 8 && by < H - 8) {
        ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
        ctx.fillRect(2, by - 7, keyW - 4, 14);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1;
        ctx.strokeRect(2, by - 7, keyW - 4, 14);
        ctx.fillStyle = '#e0f2fe';
        ctx.font = 'bold 9px ui-monospace, monospace';
        ctx.fillText(midiToName(badgeMidi), 5, by + 3);
      }
    }

    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, keyW, this.RULER_H);
    ctx.fillStyle = '#38bdf8';
    ctx.font = 'bold 9px ui-monospace, monospace';
    ctx.fillText('88K', 6, 18);

    ctx.strokeStyle = 'rgba(71, 85, 105, 0.85)';
    ctx.beginPath();
    ctx.moveTo(keyW, 0);
    ctx.lineTo(keyW, H);
    ctx.stroke();
  }
}
