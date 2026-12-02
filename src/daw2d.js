import { INSTRUMENTS, formatTime, midiToName, lowerBoundByMaxEnd } from './instruments.js';

function lowerBoundTime(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid].time < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export class Daw2DView {
  constructor(els, state, callbacks) {
    this.canvas = els.canvas;
    this.wrap = els.wrap;
    this.headerRows = els.headerRows;
    this.zoomSlider = els.zoomSlider;
    this.zoomLabel = els.zoomLabel;
    this.followToggle = els.followToggle;
    this.ctx = this.canvas.getContext('2d');
    this.state = state;
    this.callbacks = callbacks;
    this.RULER_H = 34;

    this.buildHeaderRows();
    this._bindInteractions();
  }

  buildHeaderRows() {
    this.headerRows.innerHTML = '';
    INSTRUMENTS.forEach((inst) => {
      const row = document.createElement('div');
      row.className = 'flex-1 border-b border-slate-800/80 px-2 flex items-center justify-between gap-1 min-h-0';
      row.innerHTML = `
        <div class="flex items-center gap-1.5 min-w-0">
          <span class="w-2 h-2 rounded-full shrink-0" style="background:${inst.color};box-shadow:0 0 8px ${inst.color}"></span>
          <span class="text-[11px] sm:text-xs font-medium text-slate-200 truncate">${inst.name}</span>
        </div>
        <div class="flex items-center gap-1 shrink-0">
          <button data-daw-mute="${inst.id}" class="daw-m-btn w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">M</button>
          <button data-daw-solo="${inst.id}" class="daw-s-btn w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">S</button>
        </div>
      `;
      this.headerRows.appendChild(row);
    });

    this.headerRows.querySelectorAll('.daw-m-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.getAttribute('data-daw-mute');
        this.callbacks.onToggleMute(id);
      });
    });
    this.headerRows.querySelectorAll('.daw-s-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.getAttribute('data-daw-solo');
        this.callbacks.onToggleSolo(id);
      });
    });
  }

  syncHeaderButtons() {
    const isAiStemMode = this.state.sourceMode === 'tauriStems' && this.state.mixMode !== 'synth';
    this.headerRows.querySelectorAll('.daw-m-btn').forEach((btn) => {
      const id = btn.getAttribute('data-daw-mute');
      const isEmpty = isAiStemMode && (!this.state.notes[id] || this.state.notes[id].length === 0);
      btn.disabled = isEmpty;
      btn.title = isEmpty ? '空轨（0 音符）' : '静音';
      if (isEmpty) {
        btn.className = 'daw-m-btn w-5 h-5 rounded text-[10px] font-bold bg-slate-900/60 text-slate-600 opacity-40 cursor-not-allowed';
      } else {
        btn.className = this.state.mute[id]
          ? 'daw-m-btn w-5 h-5 rounded text-[10px] font-bold bg-rose-500 text-white cursor-pointer'
          : 'daw-m-btn w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
      }
    });
    this.headerRows.querySelectorAll('.daw-s-btn').forEach((btn) => {
      const id = btn.getAttribute('data-daw-solo');
      const isEmpty = isAiStemMode && (!this.state.notes[id] || this.state.notes[id].length === 0);
      btn.disabled = isEmpty;
      btn.title = isEmpty ? '空轨（0 音符）' : '独奏';
      if (isEmpty) {
        btn.className = 'daw-s-btn w-5 h-5 rounded text-[10px] font-bold bg-slate-900/60 text-slate-600 opacity-40 cursor-not-allowed';
      } else {
        btn.className = this.state.solo === id
          ? 'daw-s-btn w-5 h-5 rounded text-[10px] font-bold bg-amber-400 text-slate-950 cursor-pointer'
          : 'daw-s-btn w-5 h-5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
      }
    });
  }

  resize() {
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
    const x = clientX - rect.left;
    return Math.max(0, Math.min(this.state.duration, (x + this.state.daw.scrollX) / this.state.daw.pxPerSec));
  }

  _setZoom(nextPxPerSec) {
    const clamped = Math.round(Math.max(45, Math.min(280, nextPxPerSec)));
    this.state.daw.pxPerSec = clamped;
    this.zoomSlider.value = clamped;
    this.zoomLabel.textContent = `${clamped}px/s`;
  }

  _disableFollowUI() {
    this.state.daw.followPlayhead = false;
    this.followToggle.textContent = '跟随: 关';
    this.followToggle.className = 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
  }

  _bindInteractions() {
    const pointers = new Map();
    let mode = null; // 'scrub' | 'pan' | 'pinch'
    let dragStartX = 0;
    let dragStartScroll = 0;
    let moved = false;
    let pinchStartDist = 0;
    let pinchStartZoom = 115;

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (pointers.size === 1) {
        const rect = this.canvas.getBoundingClientRect();
        const localY = e.clientY - rect.top;
        dragStartX = e.clientX;
        dragStartScroll = this.state.daw.scrollX;
        moved = false;

        if (localY <= this.RULER_H + 6) {
          mode = 'scrub';
          this.state.daw.scrubbing = true;
          this.callbacks.onSeek(this._clientXToTime(e.clientX));
        } else {
          mode = 'pan';
        }
      } else if (pointers.size === 2) {
        mode = 'pinch';
        this.state.daw.scrubbing = false;
        const pts = Array.from(pointers.values());
        pinchStartDist = Math.max(10, Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y));
        pinchStartZoom = this.state.daw.pxPerSec;
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (mode === 'scrub') {
        this.callbacks.onSeek(this._clientXToTime(e.clientX));
      } else if (mode === 'pan' && pointers.size === 1) {
        const dx = e.clientX - dragStartX;
        if (Math.abs(dx) > 6) {
          moved = true;
          this._disableFollowUI();
          const maxScroll = Math.max(0, this.state.duration * this.state.daw.pxPerSec - this.canvas.clientWidth + 120);
          this.state.daw.scrollX = Math.max(0, Math.min(maxScroll, dragStartScroll - dx));
        }
      } else if (mode === 'pinch' && pointers.size === 2) {
        const pts = Array.from(pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        const ratio = dist / pinchStartDist;
        this._setZoom(pinchStartZoom * ratio);
      }
    });

    const onEnd = (e) => {
      if (mode === 'pan' && !moved && pointers.size === 1) {
        this.callbacks.onSeek(this._clientXToTime(e.clientX));
      }
      pointers.delete(e.pointerId);
      if (pointers.size === 0) {
        mode = null;
        this.state.daw.scrubbing = false;
      }
    };
    this.canvas.addEventListener('pointerup', onEnd);
    this.canvas.addEventListener('pointercancel', onEnd);

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        this._setZoom(this.state.daw.pxPerSec - e.deltaY * 0.25);
      } else {
        this._disableFollowUI();
        const maxScroll = Math.max(0, this.state.duration * this.state.daw.pxPerSec - this.canvas.clientWidth + 120);
        this.state.daw.scrollX = Math.max(0, Math.min(maxScroll, this.state.daw.scrollX + e.deltaY + e.deltaX));
      }
    }, { passive: false });
  }

  render(isTrackAudible) {
    const W = this.canvas.clientWidth;
    const H = this.canvas.clientHeight;
    if (W <= 0 || H <= 0) return;

    const ctx = this.ctx;
    const pxPerSec = this.state.daw.pxPerSec;
    const t = this.state.currentTime;

    if (this.state.daw.followPlayhead && !this.state.daw.scrubbing) {
      const targetScroll = Math.max(0, t * pxPerSec - W * 0.28);
      this.state.daw.scrollX += (targetScroll - this.state.daw.scrollX) * 0.18;
    }
    const scrollX = this.state.daw.scrollX;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#070b15';
    ctx.fillRect(0, 0, W, H);

    const laneCount = INSTRUMENTS.length;
    const laneH = (H - this.RULER_H) / laneCount;

    // 1. Lane stripes (batched strokes)
    for (let i = 0; i < laneCount; i++) {
      const y0 = this.RULER_H + i * laneH;
      ctx.fillStyle = i % 2 === 0 ? 'rgba(15, 23, 42, 0.55)' : 'rgba(11, 17, 32, 0.72)';
      ctx.fillRect(0, y0, W, laneH);
    }
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.52)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < laneCount; i++) {
      const yLine = this.RULER_H + (i + 1) * laneH;
      ctx.moveTo(0, yLine);
      ctx.lineTo(W, yLine);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(51, 65, 85, 0.18)';
    ctx.beginPath();
    for (let i = 0; i < laneCount; i++) {
      const yMid = this.RULER_H + (i + 0.5) * laneH;
      ctx.moveTo(0, yMid);
      ctx.lineTo(W, yMid);
    }
    ctx.stroke();

    // 2. A-B Loop Region Overlay
    const { loopA, loopB } = this.state;
    if (loopA !== null && loopB !== null && loopB > loopA) {
      const ax = loopA * pxPerSec - scrollX;
      const bx = loopB * pxPerSec - scrollX;
      ctx.fillStyle = 'rgba(56, 189, 248, 0.10)';
      ctx.fillRect(ax, this.RULER_H, bx - ax, H - this.RULER_H);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ax, 0); ctx.lineTo(ax, H);
      ctx.moveTo(bx, 0); ctx.lineTo(bx, H);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 3. Top Time Ruler + Grid Lines
    ctx.fillStyle = '#0b1121';
    ctx.fillRect(0, 0, W, this.RULER_H);
    ctx.strokeStyle = 'rgba(71, 85, 105, 0.65)';
    ctx.beginPath();
    ctx.moveTo(0, this.RULER_H);
    ctx.lineTo(W, this.RULER_H);
    ctx.stroke();

    let majorSec = 1;
    if (pxPerSec < 65) majorSec = 4;
    else if (pxPerSec < 110) majorSec = 2;
    else if (pxPerSec > 190) majorSec = 0.5;

    const startSec = Math.max(0, Math.floor((scrollX / pxPerSec) / majorSec) * majorSec);
    const endSec = (scrollX + W) / pxPerSec + majorSec;

    ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
    ctx.textAlign = 'left';
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.34)';
    ctx.beginPath();
    for (let s = startSec; s <= endSec; s += majorSec) {
      const x = Math.round(s * pxPerSec - scrollX) + 0.5;
      if (x < -30 || x > W + 10) continue;
      ctx.moveTo(x, this.RULER_H);
      ctx.lineTo(x, H);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.6)';
    ctx.beginPath();
    for (let s = startSec; s <= endSec; s += majorSec) {
      const x = Math.round(s * pxPerSec - scrollX) + 0.5;
      if (x < -30 || x > W + 10) continue;
      ctx.moveTo(x, this.RULER_H - 9);
      ctx.lineTo(x, this.RULER_H);
    }
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    for (let s = startSec; s <= endSec; s += majorSec) {
      const x = Math.round(s * pxPerSec - scrollX) + 0.5;
      if (x < -30 || x > W + 10) continue;
      const label = majorSec < 1 ? `${s.toFixed(1)}s` : formatTime(s);
      ctx.fillText(label, x + 4, this.RULER_H - 13);
    }

    // 4. Draw Notes across all 9 lanes using O(log N) binary-search visible window + ZERO shadowBlur!
    const visStartT = scrollX / pxPerSec - 0.5;
    const visEndT = (scrollX + W) / pxPerSec + 0.5;
    const hitNotes = [];
    const visBodies = [];

    for (let idx = 0; idx < laneCount; idx++) {
      const inst = INSTRUMENTS[idx];
      const audible = isTrackAudible(inst.id);
      const y0 = this.RULER_H + idx * laneH;
      const padY = Math.min(6, laneH * 0.14);
      const usableH = Math.max(10, laneH - padY * 2);
      const notes = this.state.notes[inst.id] || [];
      if (notes.length === 0) continue;

      const barH = Math.max(4.5, Math.min(11, usableH * 0.22));
      const minW = inst.id === 'drums' ? 8 : 5;
      const midiSpan = Math.max(1, inst.maxMidi - inst.minMidi);
      const yRange = usableH - barH;
      hitNotes.length = 0;
      visBodies.length = 0;

      // Binary search jump straight to first note whose end >= visStartT (zero expired-note scan!)
      const startIdx = lowerBoundByMaxEnd(notes, visStartT);

      // Batch 1: main note bodies for this lane in a single path + fill
      ctx.globalAlpha = audible ? 0.85 : 0.16;
      ctx.fillStyle = inst.color;
      ctx.beginPath();

      for (let i = startIdx; i < notes.length; i++) {
        const n = notes[i];
        if (n.time > visEndT) break;
        const dur = n.duration || 0.16;
        const nEnd = n.time + dur;
        if (nEnd < visStartT) continue;

        const x = n.time * pxPerSec - scrollX;
        const w = Math.max(minW, dur * pxPerSec);
        const normPitch = Math.max(0, Math.min(1, (n.midi - inst.minMidi) / midiSpan));
        const y = y0 + padY + (1 - normPitch) * yRange;

        if (audible && t >= n.time && t <= nEnd) {
          hitNotes.push({ n, x, y, w });
          continue;
        }
        if (w < 7) {
          ctx.rect(x, y, w, barH);
        } else {
          ctx.roundRect(x, y, w, barH, 2.5);
        }
        if (audible) visBodies.push(x, y, w);
      }
      if (visBodies.length > 0 || (!audible && startIdx < notes.length)) ctx.fill();

      // Subtle top highlight strip for visible non-hit notes (zero extra note scan!)
      if (audible && visBodies.length > 0) {
        ctx.globalAlpha = 0.42;
        ctx.fillStyle = inst.glow;
        ctx.beginPath();
        for (let k = 0; k < visBodies.length; k += 3) {
          const x = visBodies[k];
          const y = visBodies[k + 1];
          const w = visBodies[k + 2];
          ctx.rect(x + 1, y, Math.max(2, w - 2), 1.6);
        }
        ctx.fill();
      }

      // Active hit notes rendered on top with layered translucent pseudo-glow (ZERO shadowBlur!)
      if (hitNotes.length > 0) {
        ctx.font = 'bold 9.5px ui-monospace, monospace';
        // Outer soft halo layer
        ctx.globalAlpha = 0.30;
        ctx.fillStyle = inst.color;
        ctx.beginPath();
        for (let h = 0; h < hitNotes.length; h++) {
          const { x, y, w } = hitNotes[h];
          ctx.roundRect(x - 3, y - 3, w + 6, barH + 6, 4.5);
        }
        ctx.fill();

        // Crisp white rim + bright core + pitch label
        ctx.globalAlpha = 1.0;
        for (let h = 0; h < hitNotes.length; h++) {
          const { n, x, y, w } = hitNotes[h];
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(x - 1, y - 1, w + 2, barH + 2);
          ctx.fillStyle = inst.glow;
          ctx.fillRect(x, y, w, barH);
          ctx.fillStyle = '#ffffff';
          const tag = inst.id === 'drums' ? (n.type || 'HIT').toUpperCase().replace('_', ' ') : midiToName(n.midi);
          ctx.fillText(tag, Math.max(4, x + w + 4), y + barH);
        }
      }
    }
    ctx.globalAlpha = 1.0;

    // 5. Layered Translucent Playhead Line (ZERO shadowBlur!)
    const playX = t * pxPerSec - scrollX;
    if (playX >= -4 && playX <= W + 4) {
      ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
      ctx.fillRect(playX - 4, 0, 8, H);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.45)';
      ctx.fillRect(playX - 2, 0, 4, H);
      ctx.fillStyle = '#e0f2fe';
      ctx.fillRect(playX - 1, 0, 2, H);

      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.moveTo(playX - 6, 0);
      ctx.lineTo(playX + 6, 0);
      ctx.lineTo(playX, 10);
      ctx.closePath();
      ctx.fill();
    }
  }
}
