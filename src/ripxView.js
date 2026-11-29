import { INSTRUMENTS, BLACK_NOTE_SET, formatTime, midiToName } from './instruments.js';

// Draw order: background pads/harmony first, lead guitar/piano/vocals on top
const RIPX_DRAW_ORDER = ['strings', 'brass', 'woodwind', 'bass', 'synth', 'piano', 'guitar', 'vocals'];

const INST_BY_ID = Object.fromEntries(INSTRUMENTS.map((i) => [i.id, i]));

/**
 * RipX DAW PRO-inspired Unified 88-Key Pitch-Contour Ribbon View.
 * - Shared 88-key vertical piano keyboard + beat/measure grid
 * - Continuous pitch-bend / vibrato ribbons with dynamic amplitude thickness
 * - Kick / Snare / Hi-Hat percussion impulse strips
 * - Full Desktop mouse/wheel + Android portrait/landscape touch (drag pan, pinch zoom, tap note audition & edit)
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
    this.hoverPitch = null;
    this._hitBoxes = [];  // rebuilt each frame for accurate tap/click hit-testing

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

  buildLayersPanel() {
    if (!this.layersList) return;
    this.layersList.innerHTML = '';

    // Master row
    const masterRow = document.createElement('div');
    masterRow.className = 'px-2.5 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/70 flex items-center justify-between text-[11px] font-semibold text-slate-100 mb-1';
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

    this.layersList.querySelectorAll('[data-ripx-m]').forEach((btn) => {
      btn.addEventListener('click', () => this.callbacks.onToggleMute(btn.getAttribute('data-ripx-m')));
    });
    this.layersList.querySelectorAll('[data-ripx-s]').forEach((btn) => {
      btn.addEventListener('click', () => this.callbacks.onToggleSolo(btn.getAttribute('data-ripx-s')));
    });
  }

  syncLayersPanel() {
    if (!this.layersList) return;
    for (const inst of INSTRUMENTS) {
      const cntEl = this.layersList.querySelector(`[data-ripx-cnt="${inst.id}"]`);
      const list = this.state.notes[inst.id] || [];
      if (cntEl) cntEl.textContent = `${list.length}`;

      const mBtn = this.layersList.querySelector(`[data-ripx-m="${inst.id}"]`);
      if (mBtn) {
        mBtn.className = this.state.mute[inst.id]
          ? 'w-5 h-5 rounded text-[10px] font-bold bg-rose-500 text-white cursor-pointer'
          : 'w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
      }
      const sBtn = this.layersList.querySelector(`[data-ripx-s="${inst.id}"]`);
      if (sBtn) {
        sBtn.className = this.state.solo === inst.id
          ? 'w-5 h-5 rounded text-[10px] font-bold bg-amber-400 text-slate-950 cursor-pointer'
          : 'w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
      }
      const row = this.layersList.querySelector(`[data-ripx-layer="${inst.id}"]`);
      if (row) {
        row.style.opacity = list.length === 0 ? '0.42' : '1';
      }
    }
  }

  clearSelection() {
    this.selected = null;
    if (this.callbacks.onSelectNote) this.callbacks.onSelectNote(null);
  }

  /** Automatically centers the vertical pitch viewport around the song's melodic median pitch. */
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

  _setZoomY(nextPxPerSemi) {
    const clamped = Math.max(8, Math.min(28, Math.round(nextPxPerSemi)));
    this.state.ripx.pxPerSemi = clamped;
    if (this.zoomYSlider) this.zoomYSlider.value = clamped;
  }

  _disableFollowUI() {
    this.state.ripx.followPlayhead = false;
    if (this.followToggle) {
      this.followToggle.textContent = '跟随: 关';
      this.followToggle.className = 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
    }
  }

  _hitTestNote(localX, localY) {
    // Search top-most rendered notes first (reverse order)
    const pad = window.innerWidth < 640 ? 9 : 5;
    for (let i = this._hitBoxes.length - 1; i >= 0; i--) {
      const b = this._hitBoxes[i];
      if (localX >= b.x0 - pad && localX <= b.x1 + pad && localY >= b.y0 - pad && localY <= b.y1 + pad) {
        return b;
      }
    }
    return null;
  }

  _bindInteractions() {
    const pointers = new Map();
    let mode = null; // 'scrub' | 'pan' | 'pinch' | 'key'
    let dragStartX = 0;
    let dragStartY = 0;
    let dragStartScrollX = 0;
    let dragStartCenterMidi = 60;
    let moved = false;
    let pinchStartDist = 0;
    let pinchStartZoomX = 115;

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

        if (localX <= this._keyWidth() && localY > this.RULER_H) {
          mode = 'key';
          const midi = Math.max(this.MIDI_LO, Math.min(this.MIDI_HI, Math.round(this._yToMidi(localY, rect.height))));
          this.hoverPitch = midi;
          if (this.callbacks.onPlayPianoKey) this.callbacks.onPlayPianoKey(midi);
        } else if (localY <= this.RULER_H + 6) {
          mode = 'scrub';
          this.state.ripx.scrubbing = true;
          this.callbacks.onSeek(this._clientXToTime(e.clientX));
        } else {
          mode = 'pan';
        }
      } else if (pointers.size === 2) {
        mode = 'pinch';
        this.state.ripx.scrubbing = false;
        const pts = Array.from(pointers.values());
        pinchStartDist = Math.max(10, Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y));
        pinchStartZoomX = this.state.ripx.pxPerSec;
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const localY = e.clientY - rect.top;
      if (localY > this.RULER_H) {
        this.hoverPitch = Math.max(this.MIDI_LO, Math.min(this.MIDI_HI, Math.round(this._yToMidi(localY, rect.height))));
      }
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (mode === 'scrub') {
        this.callbacks.onSeek(this._clientXToTime(e.clientX));
      } else if (mode === 'pan' && pointers.size === 1) {
        const dx = e.clientX - dragStartX;
        const dy = e.clientY - dragStartY;
        if (Math.hypot(dx, dy) > 6) {
          moved = true;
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

    const onEnd = (e) => {
      if (mode === 'pan' && !moved && pointers.size === 1) {
        const rect = this.canvas.getBoundingClientRect();
        const localX = e.clientX - rect.left;
        const localY = e.clientY - rect.top;
        const hit = this._hitTestNote(localX, localY);
        if (hit) {
          this.selected = { instId: hit.instId, note: hit.note, index: hit.index };
          if (this.callbacks.onSelectNote) this.callbacks.onSelectNote(this.selected);
          if (this.callbacks.onAuditionNote) this.callbacks.onAuditionNote(hit.instId, hit.note);
        } else {
          this.clearSelection();
          this.callbacks.onSeek(this._clientXToTime(e.clientX));
        }
      }
      pointers.delete(e.pointerId);
      if (pointers.size === 0) {
        mode = null;
        this.state.ripx.scrubbing = false;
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
    ctx.fillStyle = '#060911';
    ctx.fillRect(0, 0, W, H);

    // 2. Horizontal 88-key semitone grid
    const visMidiHi = Math.min(this.MIDI_HI, Math.ceil(this._yToMidi(this.RULER_H, H)) + 1);
    const visMidiLo = Math.max(this.MIDI_LO, Math.floor(this._yToMidi(H, H)) - 1);

    ctx.save();
    ctx.beginPath();
    ctx.rect(keyW, this.RULER_H, plotW, H - this.RULER_H);
    ctx.clip();

    for (let m = visMidiLo; m <= visMidiHi; m++) {
      const yCenter = this._midiToY(m, H);
      const yTop = yCenter - rowH * 0.5;
      const isBlack = BLACK_NOTE_SET.has(m % 12);
      ctx.fillStyle = isBlack ? 'rgba(9, 13, 24, 0.92)' : 'rgba(17, 25, 42, 0.45)';
      ctx.fillRect(keyW, yTop, plotW, rowH);

      ctx.strokeStyle = (m % 12 === 0) ? 'rgba(100, 116, 139, 0.42)' : 'rgba(30, 41, 59, 0.42)';
      ctx.lineWidth = (m % 12 === 0) ? 1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(keyW, yTop + rowH);
      ctx.lineTo(W, yTop + rowH);
      ctx.stroke();
    }

    // 3. Musical Bar / Beat vertical grid (from real detected BPM!)
    const bpm = Math.max(40, Math.min(240, this.state.bpm || 120));
    const beatSec = 60 / bpm;
    const barSec = beatSec * 4;
    const startSec = Math.max(0, scrollX / pxPerSec);
    const endSec = (scrollX + plotW) / pxPerSec;

    const firstBeat = Math.max(0, Math.floor(startSec / beatSec));
    const lastBeat = Math.ceil(endSec / beatSec) + 1;
    for (let b = firstBeat; b <= lastBeat; b++) {
      const s = b * beatSec;
      const x = Math.round(keyW + s * pxPerSec - scrollX) + 0.5;
      if (x < keyW - 2 || x > W + 2) continue;
      const isBar = (b % 4 === 0);
      ctx.strokeStyle = isBar ? 'rgba(100, 116, 139, 0.38)' : 'rgba(51, 65, 85, 0.22)';
      ctx.lineWidth = isBar ? 1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(x, this.RULER_H);
      ctx.lineTo(x, H);
      ctx.stroke();
    }

    // 4. Percussion Impulse Strips (Kick bottom / Snare mid-low / Hi-Hat & Cymbals top — RipX style)
    const visStartT = startSec - 1.5;
    const visEndT = endSec + 1.0;
    const drumsAudible = isTrackAudible('drums');
    const drums = this.state.notes.drums || [];
    if (drums.length > 0) {
      for (let i = 0; i < drums.length; i++) {
        const d = drums[i];
        if (d.time < visStartT || d.time > visEndT) continue;
        const x = keyW + d.time * pxPerSec - scrollX;
        const w = Math.max(4, Math.min(18, (d.duration || 0.1) * pxPerSec * 0.45));
        const isHit = drumsAudible && t >= d.time && t <= d.time + 0.14;
        let y;
        let col;
        if (d.type === 'kick' || d.type === 'tom_low') {
          y = H - 14;
          col = isHit ? '#ffffff' : 'rgba(226, 232, 240, 0.78)';
        } else if (d.type === 'snare' || d.type === 'tom_high') {
          y = H - 25;
          col = isHit ? '#fde68a' : 'rgba(203, 213, 225, 0.62)';
        } else {
          y = this.RULER_H + 8;
          col = isHit ? '#bae6fd' : 'rgba(148, 163, 184, 0.55)';
        }
        ctx.globalAlpha = drumsAudible ? (0.45 + 0.55 * (d.velocity || 0.7)) : 0.12;
        ctx.fillStyle = col;
        ctx.fillRect(x, y, w, 5);
      }
      ctx.globalAlpha = 1.0;
    }

    // 5. Continuous Pitch-Contour Ribbons across all melodic layers
    this._hitBoxes.length = 0;
    const activePianoKeys = new Map(); // midi -> color

    for (let li = 0; li < RIPX_DRAW_ORDER.length; li++) {
      const instId = RIPX_DRAW_ORDER[li];
      const inst = INST_BY_ID[instId];
      if (!inst) continue;
      const notes = this.state.notes[instId] || [];
      if (notes.length === 0) continue;
      const audible = isTrackAudible(instId);

      for (let i = 0; i < notes.length; i++) {
        const n = notes[i];
        const dur = n.duration || 0.18;
        const nEnd = n.time + dur;
        if (nEnd < visStartT || n.time > visEndT) continue;
        if (n.midi < visMidiLo - 2 || n.midi > visMidiHi + 2) continue;

        const x0 = keyW + n.time * pxPerSec - scrollX;
        const x1 = x0 + Math.max(5, dur * pxPerSec);
        const yBase = this._midiToY(n.midi, H);
        const isHit = audible && t >= n.time && t <= nEnd;
        const isSel = this.selected && this.selected.note === n && this.selected.instId === instId;
        const vel = Math.max(0.25, Math.min(1.0, n.velocity || 0.75));
        const maxHalfH = Math.max(2.6, Math.min(rowH * 0.48, (0.28 + 0.24 * vel) * rowH));

        if (isHit) activePianoKeys.set(n.midi, inst.color);

        const curve = n.pitch_curve;
        let minY = yBase - maxHalfH;
        let maxY = yBase + maxHalfH;

        ctx.globalAlpha = !audible ? 0.10 : (isHit || isSel ? 0.96 : 0.62);
        ctx.fillStyle = isHit ? inst.glow : inst.color;

        if (curve && curve.length >= 2) {
          // Draw organic RipX continuous pitch-bend & dynamic-amplitude ribbon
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

          // Luminous inner pitch-contour core spline (RipX signature!)
          ctx.strokeStyle = isHit || isSel ? '#ffffff' : inst.glow;
          ctx.lineWidth = isHit || isSel ? 1.8 : 1.1;
          ctx.globalAlpha = !audible ? 0.12 : (isHit || isSel ? 1.0 : 0.78);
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
          // Graceful tapered organic capsule for songs without pitch_curve (legacy cache / MIDI / demos)
          const w = Math.max(5, x1 - x0);
          ctx.beginPath();
          ctx.roundRect(x0, yBase - maxHalfH, w, maxHalfH * 2, Math.min(maxHalfH, 4));
          ctx.fill();

          ctx.strokeStyle = isHit || isSel ? '#ffffff' : inst.glow;
          ctx.lineWidth = isHit || isSel ? 1.6 : 0.9;
          ctx.globalAlpha = !audible ? 0.12 : 0.82;
          ctx.beginPath();
          ctx.moveTo(x0 + 2, yBase);
          ctx.lineTo(x0 + w - 2, yBase);
          ctx.stroke();
        }

        // Selection frame + pitch label
        if (isSel) {
          ctx.globalAlpha = 1.0;
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.6;
          ctx.strokeRect(x0 - 2, minY - 2, Math.max(8, x1 - x0) + 4, Math.max(8, maxY - minY) + 4);
          ctx.fillStyle = '#ffffff';
          ctx.font = 'bold 10px ui-monospace, monospace';
          ctx.fillText(`${inst.name} ${midiToName(n.midi)}`, Math.max(keyW + 4, x0), Math.max(this.RULER_H + 12, minY - 5));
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

    ctx.restore(); // end main plot clip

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

    // Playhead cap on ruler
    if (playX >= keyW && playX <= W) {
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.moveTo(playX - 5, 0);
      ctx.lineTo(playX + 5, 0);
      ctx.lineTo(playX, 9);
      ctx.closePath();
      ctx.fill();
    }

    // 8. Left Vertical 88-Key Piano Keyboard (RipX signature!)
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

    // Hover / Selected pitch callout badge on piano strip (like RipX "Bb5")
    const badgeMidi = this.selected ? this.selected.note.midi : this.hoverPitch;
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

    // Top-left corner label
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, keyW, this.RULER_H);
    ctx.fillStyle = '#38bdf8';
    ctx.font = 'bold 9px ui-monospace, monospace';
    ctx.fillText('88K', 6, 18);

    // Right border of piano keys
    ctx.strokeStyle = 'rgba(71, 85, 105, 0.85)';
    ctx.beginPath();
    ctx.moveTo(keyW, 0);
    ctx.lineTo(keyW, H);
    ctx.stroke();
  }
}
