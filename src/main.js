import './styles.css';
import {
  INSTRUMENTS,
  GUITAR_OPEN_STRINGS,
  BASS_OPEN_STRINGS,
  assignFret,
  buildDemoSong,
  createEmptyNotes,
  detectChordAtTime,
  formatTime
} from './instruments.js';
import { parseMidiFile, exportSongToMidiBytes } from './midi.js';
import { AudioEngine, analyzeAudioBufferLocal } from './audioEngine.js';
import { Stage3D } from './stage3d.js';
import { Daw2DView } from './daw2d.js';

// =============================================================================
// 1. APPLICATION STATE
// =============================================================================
const state = {
  viewMode: '3d', // '3d' | '2d'
  playing: false,
  currentTime: 0,
  duration: 28,
  bpm: 124,
  title: '霓虹赛博摇滚',
  fallSpeed: 6.5,
  playbackRate: 1.0,
  loopA: null,
  loopB: null,
  ecoMode: false,
  sourceMode: 'synth', // 'synth' | 'tauriStems' | 'audioBuffer' | 'videoStream'
  mixMode: 'stems',    // 'stems' | 'synth' | 'hybrid' (when tauriStems active)
  engineMode: 'auto',  // 'auto' | 'ai' | 'fast_dsp'
  thermalMode: 'balanced',
  mute: Object.fromEntries(INSTRUMENTS.map((i) => [i.id, false])),
  volumes: Object.fromEntries(INSTRUMENTS.map((i) => [i.id, 1.0])),
  solo: null,
  notes: createEmptyNotes(),
  daw: {
    pxPerSec: 115,
    scrollX: 0,
    followPlayhead: true,
    scrubbing: false
  },
  fpsAccumulator: 0,
  fpsFrames: 0,
  lastChordUpdate: 0
};

function isTrackAudible(id) {
  if (state.solo) return state.solo === id;
  return !state.mute[id];
}

// =============================================================================
// 2. DOM REFERENCES & TOAST
// =============================================================================
const $ = (id) => document.getElementById(id);

const els = {
  stageContainer: $('stage-container'),
  header: $('app-header'),
  footer: $('app-footer'),
  daw2dView: $('daw-2d-view'),
  dawCanvas: $('daw-canvas'),
  dawCanvasWrap: $('daw-canvas-wrap'),
  dawHeaderRows: $('daw-header-rows'),
  dawZoomSlider: $('daw-zoom-slider'),
  zoomLabel: $('zoom-label'),
  zoomInBtn: $('zoom-in-btn'),
  zoomOutBtn: $('zoom-out-btn'),
  followToggle: $('follow-toggle'),
  mode3dBtn: $('mode-3d-btn'),
  mode2dBtn: $('mode-2d-btn'),
  camControls: $('cam-controls'),
  hintChip: $('hint-chip'),
  speedWrap: $('speed-wrap'),
  playBtn: $('play-btn'),
  iconPlay: $('icon-play'),
  iconPause: $('icon-pause'),
  restartBtn: $('restart-btn'),
  seekSlider: $('seek-slider'),
  speedSlider: $('speed-slider'),
  timeCurrent: $('time-current'),
  timeTotal: $('time-total'),
  songSelect: $('song-select'),
  importBtn: $('import-btn'),
  fileInput: $('file-input'),
  dropOverlay: $('drop-overlay'),
  ecoToggle: $('eco-toggle'),
  perfBadge: $('perf-badge'),
  modeBadge: $('mode-badge'),
  chordBadge: $('chord-badge'),
  bpmBadge: $('bpm-badge'),
  rateBtn: $('rate-btn'),
  abBtn: $('ab-btn'),
  mixModeBtn: $('mix-mode-btn'),
  exportMidiBtn: $('export-midi-btn'),
  instPillsWrap: $('inst-pills-wrap'),
  mixerRow: $('mixer-row'),
  mixerCollapseBtn: $('mixer-collapse-btn'),
  hudHideBtn: $('hud-hide-btn'),
  hudRestoreBtn: $('hud-restore-btn'),
  settingsBtn: $('settings-btn'),
  settingsModal: $('settings-modal'),
  settingsCloseBtn: $('settings-close-btn'),
  runtimeSummary: $('runtime-summary'),
  engineSelect: $('engine-select'),
  thermalSelect: $('thermal-select'),
  importOnnxBtn: $('import-onnx-btn'),
  importSf2Btn: $('import-sf2-btn'),
  volumeSlidersGrid: $('volume-sliders-grid'),
  resetMixBtn: $('reset-mix-btn'),
  cachedSongsList: $('cached-songs-list'),
  clearCacheBtn: $('clear-cache-btn'),
  analyzeOverlay: $('analyze-overlay'),
  analyzeTitle: $('analyze-title'),
  analyzeDesc: $('analyze-desc'),
  analyzeBar: $('analyze-bar'),
  toastBox: $('toast-box'),
  hiddenVideo: $('hidden-video')
};

let toastTimer = null;
function showToast(msg, ms = 3200) {
  els.toastBox.textContent = msg;
  els.toastBox.style.opacity = '1';
  els.toastBox.style.transform = 'translate(-50%, 0)';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toastBox.style.opacity = '0';
    els.toastBox.style.transform = 'translate(-50%, -8px)';
  }, ms);
}

function showAnalyzeOverlay(title, desc, pct = 8) {
  els.analyzeOverlay.classList.remove('hidden');
  els.analyzeOverlay.classList.add('flex');
  els.analyzeTitle.textContent = title;
  els.analyzeDesc.textContent = desc;
  els.analyzeBar.style.width = `${pct}%`;
}

function hideAnalyzeOverlay() {
  els.analyzeOverlay.classList.add('hidden');
  els.analyzeOverlay.classList.remove('flex');
}

// =============================================================================
// 3. CORE ENGINES (AUDIO + 3D STAGE + 2D DAW)
// =============================================================================
const audio = new AudioEngine();
const liveFreqBins = new Uint8Array(512);

const stage3d = new Stage3D(els.stageContainer, (midi) => {
  if (isTrackAudible('piano')) {
    audio.playPiano(midi, 0.55, 0.85 * (state.volumes.piano ?? 1.0));
  }
  stage3d.triggerManualKeyVisual(midi, state.ecoMode);
});

const daw2d = new Daw2DView(
  {
    canvas: els.dawCanvas,
    wrap: els.dawCanvasWrap,
    headerRows: els.dawHeaderRows,
    zoomSlider: els.dawZoomSlider,
    zoomLabel: els.zoomLabel,
    followToggle: els.followToggle
  },
  state,
  {
    onSeek: (sec) => seekTo(sec),
    onToggleMute: (id) => {
      state.mute[id] = !state.mute[id];
      if (state.solo === id && state.mute[id]) state.solo = null;
      syncTrackButtonsUI();
    },
    onToggleSolo: (id) => {
      state.solo = state.solo === id ? null : id;
      syncTrackButtonsUI();
    }
  }
);

// =============================================================================
// 4. DYNAMIC 9-INSTRUMENT MIXER PILLS & VOLUME SLIDERS
// =============================================================================
const leds = {};

function buildInstrumentMixerUI() {
  els.instPillsWrap.innerHTML = '';
  els.volumeSlidersGrid.innerHTML = '';

  for (const inst of INSTRUMENTS) {
    // Bottom pill toggle (Click = Mute/Unmute, Shift+Click or Double-Click = Solo)
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.setAttribute('data-inst', inst.id);
    btn.className = 'inst-toggle pill-btn flex items-center gap-1.5 px-2.5 py-1 rounded-xl text-xs border whitespace-nowrap cursor-pointer';
    btn.style.backgroundColor = `${inst.color}26`;
    btn.style.borderColor = `${inst.color}66`;
    btn.style.color = inst.glow;
    btn.title = `${inst.name}（单击静音 / 双击或 Shift+点击 独奏）`;

    const dot = document.createElement('span');
    dot.className = 'led-dot';
    dot.style.backgroundColor = inst.color;
    dot.style.boxShadow = `0 0 8px ${inst.color}`;
    leds[inst.id] = dot;

    const label = document.createElement('span');
    label.textContent = inst.name;

    btn.appendChild(dot);
    btn.appendChild(label);
    els.instPillsWrap.appendChild(btn);

    btn.addEventListener('click', (e) => {
      if (e.shiftKey) {
        state.solo = state.solo === inst.id ? null : inst.id;
      } else {
        state.mute[inst.id] = !state.mute[inst.id];
        if (state.solo === inst.id && state.mute[inst.id]) state.solo = null;
      }
      syncTrackButtonsUI();
    });
    btn.addEventListener('dblclick', () => {
      state.solo = state.solo === inst.id ? null : inst.id;
      if (state.solo === inst.id) state.mute[inst.id] = false;
      syncTrackButtonsUI();
      showToast(state.solo ? `独奏模式：${inst.name}` : '已退出独奏模式');
    });

    // Settings drawer volume slider
    const row = document.createElement('div');
    row.className = 'flex items-center gap-2 bg-slate-900/70 rounded-xl px-2.5 py-1.5 border border-slate-800';
    row.innerHTML = `
      <span class="w-2.5 h-2.5 rounded-full shrink-0" style="background:${inst.color}"></span>
      <span class="text-slate-200 w-12 shrink-0">${inst.name}</span>
      <input type="range" min="0" max="150" step="5" value="100" data-vol-inst="${inst.id}" class="vol-slider flex-1 cursor-pointer" />
      <span data-vol-label="${inst.id}" class="font-mono text-[10px] text-slate-400 w-9 text-right">100%</span>
    `;
    els.volumeSlidersGrid.appendChild(row);
  }

  els.volumeSlidersGrid.querySelectorAll('.vol-slider').forEach((slider) => {
    slider.addEventListener('input', (e) => {
      const id = slider.getAttribute('data-vol-inst');
      const pct = parseInt(e.target.value, 10);
      state.volumes[id] = pct / 100;
      const lbl = els.volumeSlidersGrid.querySelector(`[data-vol-label="${id}"]`);
      if (lbl) lbl.textContent = `${pct}%`;
      audio.updateLiveStemGains(state);
    });
  });
}

function syncTrackButtonsUI() {
  els.instPillsWrap.querySelectorAll('.inst-toggle').forEach((btn) => {
    const id = btn.getAttribute('data-inst');
    const audible = isTrackAudible(id);
    btn.style.opacity = audible ? '1' : '0.32';
    btn.style.outline = state.solo === id ? '2px solid #fbbf24' : 'none';
  });
  daw2d.syncHeaderButtons();
  audio.updateLiveStemGains(state);
}

// =============================================================================
// 5. PLAYBACK, SEEKING, SPEED & A-B LOOP ENGINE
// =============================================================================
function resetPlayedFlags(fromTime) {
  for (const inst of INSTRUMENTS) {
    const list = state.notes[inst.id] || [];
    for (let i = 0; i < list.length; i++) list[i].played = list[i].time < fromTime;
  }
}

function updatePlayButtonUI() {
  els.iconPlay.classList.toggle('hidden', state.playing);
  els.iconPause.classList.toggle('hidden', !state.playing);
}

function updateLoopUI() {
  if (state.loopA !== null && state.loopB === null) {
    els.abBtn.textContent = `A:${formatTime(state.loopA)}`;
    els.abBtn.className = 'pill-btn text-[11px] font-mono px-2 py-1 rounded-lg bg-amber-500/25 text-amber-200 border border-amber-400/50 shrink-0 cursor-pointer';
  } else if (state.loopA !== null && state.loopB !== null) {
    els.abBtn.textContent = 'A↔B';
    els.abBtn.className = 'pill-btn text-[11px] font-mono px-2 py-1 rounded-lg bg-cyan-500/30 text-cyan-200 border border-cyan-400/50 shrink-0 cursor-pointer';
  } else {
    els.abBtn.textContent = 'A-B';
    els.abBtn.className = 'pill-btn text-[11px] font-mono px-2 py-1 rounded-lg bg-slate-800/90 hover:bg-slate-700 text-slate-300 border border-slate-700 shrink-0 cursor-pointer';
  }
}

function updateMixModeUI() {
  const show = state.sourceMode === 'tauriStems';
  els.mixModeBtn.classList.toggle('hidden', !show);
  if (!show) return;
  const labels = { stems: 'AI原声分轨', synth: '9乐器合成', hybrid: '原声+合成' };
  els.mixModeBtn.textContent = labels[state.mixMode] || 'AI原声分轨';
}

function togglePlay() {
  audio.ensureCtx();
  if (state.playing) {
    state.playing = false;
    audio.stopAllExternal(els.hiddenVideo);
    updatePlayButtonUI();
  } else {
    if (state.currentTime >= state.duration - 0.1) {
      state.currentTime = 0;
      resetPlayedFlags(0);
    }
    state.playing = true;
    if (state.sourceMode !== 'synth') {
      audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
    }
    updatePlayButtonUI();
  }
}

function seekTo(sec) {
  state.currentTime = Math.max(0, Math.min(state.duration, sec));
  resetPlayedFlags(state.currentTime);
  if (state.playing && state.sourceMode !== 'synth') {
    audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
  }
  els.seekSlider.value = state.currentTime;
  els.timeCurrent.textContent = formatTime(state.currentTime);
}

function applyLoadedSong({ notes, duration, bpm, title, sourceMode, badgeText }) {
  state.playing = false;
  audio.stopAllExternal(els.hiddenVideo);
  state.sourceMode = sourceMode;
  state.loopA = null;
  state.loopB = null;
  updateLoopUI();

  for (const inst of INSTRUMENTS) {
    state.notes[inst.id] = notes[inst.id] || [];
  }
  state.duration = Math.max(1, duration || 20);
  state.bpm = Math.round(bpm || 120);
  state.title = title || '本地曲目';
  state.currentTime = 0;
  state.daw.scrollX = 0;
  resetPlayedFlags(0);

  els.seekSlider.max = state.duration;
  els.seekSlider.value = 0;
  els.timeCurrent.textContent = '0:00';
  els.timeTotal.textContent = formatTime(state.duration);
  els.bpmBadge.textContent = `${state.bpm} BPM`;
  els.chordBadge.textContent = '--';
  els.modeBadge.textContent = badgeText;
  updateMixModeUI();
  updatePlayButtonUI();
}

function loadDemo(id) {
  audio.audioBuffer = null;
  audio.stemBuffers = null;
  const song = buildDemoSong(id);
  const titleMap = {
    cyber_rock: '霓虹赛博摇滚',
    moonlight_fusion: '月光交响电音',
    brass_jazz_symphony: '爵士铜管大乐队'
  };
  applyLoadedSong({
    notes: song,
    duration: song.duration,
    bpm: song.bpm,
    title: titleMap[id] || id,
    sourceMode: 'synth',
    badgeText: '内置 9 轨合成'
  });
}

// =============================================================================
// 6. TAURI 2 NATIVE BRIDGE & BROWSER FALLBACK IMPORT
// =============================================================================
const isTauriApp = typeof window !== 'undefined' && !!window.__TAURI__;

if (isTauriApp && window.__TAURI__.event) {
  window.__TAURI__.event.listen('analysis-progress', (ev) => {
    const { progress, message } = ev.payload || {};
    els.analyzeBar.style.width = `${Math.round((progress || 0) * 100)}%`;
    if (message) els.analyzeDesc.textContent = message;
  });
}

// Native Tauri Drag & Drop (receives real filesystem paths on Windows/macOS/Linux!)
if (isTauriApp && window.__TAURI__.webview && window.__TAURI__.webview.getCurrentWebview) {
  try {
    window.__TAURI__.webview.getCurrentWebview().onDragDropEvent((event) => {
      const type = event.payload && event.payload.type;
      if (type === 'enter' || type === 'over') {
        els.dropOverlay.classList.remove('hidden');
        els.dropOverlay.classList.add('flex');
      } else if (type === 'leave') {
        els.dropOverlay.classList.add('hidden');
        els.dropOverlay.classList.remove('flex');
      } else if (type === 'drop') {
        els.dropOverlay.classList.add('hidden');
        els.dropOverlay.classList.remove('flex');
        const paths = event.payload.paths || [];
        if (paths.length > 0) {
          audio.ensureCtx();
          processTauriSelectedPath(paths[0]);
        }
      }
    });
  } catch (_) {}
}

async function applyTauriAnalysisResult(res) {
  const notes = {
    piano: (res.piano || []).map((n) => ({ ...n, played: false })),
    guitar: (res.guitar || []).map((n) => ({ ...n, ...assignFret(n.midi, GUITAR_OPEN_STRINGS), played: false })),
    bass: (res.bass || []).map((n) => ({ ...n, ...assignFret(n.midi, BASS_OPEN_STRINGS), played: false })),
    vocals: (res.vocals || []).map((n) => ({ ...n, played: false })),
    strings: (res.strings || []).map((n) => ({ ...n, played: false })),
    brass: (res.brass || []).map((n) => ({ ...n, played: false })),
    woodwind: (res.woodwind || []).map((n) => ({ ...n, played: false })),
    synth: (res.synth || []).map((n) => ({ ...n, played: false })),
    drums: (res.drums || []).map((d) => ({ ...d, played: false }))
  };

  // Decode all 6 real WAV stems via Tauri asset protocol for true zero-bleed Mute / Solo / Volume!
  const ctx = audio.ensureCtx();
  const stemEntries = await Promise.all(
    Object.entries(res.stems || {}).map(async ([k, p]) => {
      const url = window.__TAURI__.core.convertFileSrc(p);
      const r = await fetch(url);
      if (!r.ok) throw new Error(`分轨音频读取失败 (${k}: HTTP ${r.status})`);
      const buf = await ctx.decodeAudioData(await r.arrayBuffer());
      return [k, buf];
    })
  );
  audio.stemBuffers = Object.fromEntries(stemEntries);
  audio.audioBuffer = null;
  state.mixMode = 'stems';

  const modeLabel = res.mode === 'htdemucs_6s'
    ? `AI 6轨·${res.accelerator || 'ONNX'}`
    : 'Rust 极速DSP 6轨';

  applyLoadedSong({
    notes,
    duration: res.duration,
    bpm: res.bpm,
    title: res.title,
    sourceMode: 'tauriStems',
    badgeText: modeLabel
  });

  refreshRuntimeAndCacheUI();
  togglePlay();
}

async function maybeExtractBundledMobileModel() {
  try {
    const status = await window.__TAURI__.core.invoke('get_runtime_status');
    const BaseDir = (window.__TAURI__.fs && window.__TAURI__.fs.BaseDirectory)
      || (window.__TAURI__.path && window.__TAURI__.path.BaseDirectory);
    if (!BaseDir || BaseDir.AppCache === undefined) return !!(status && status.has_model);

    // 1. Extract tiny 225KB Spotify Basic Pitch neural transcription model if bundled
    if (status && !status.has_basic_pitch) {
      try {
        const bpResp = await fetch('/models/basic_pitch_nmp.onnx');
        if (bpResp.ok) {
          const bpBytes = new Uint8Array(await bpResp.arrayBuffer());
          await window.__TAURI__.fs.writeFile('basic_pitch_nmp.onnx', bpBytes, { baseDir: BaseDir.AppCache });
        }
      } catch (_) {}
    }

    if (status && status.has_model) return true;

    // 2. Check if an APK/bundle embedded htdemucs_6s.onnx exists at /models/htdemucs_6s.onnx
    const headResp = await fetch('/models/htdemucs_6s.onnx', { method: 'HEAD' });
    if (!headResp.ok) return false;

    els.analyzeDesc.textContent = '首次运行：正在流式释放内置 6 轨 AI 模型...';
    const resp = await fetch('/models/htdemucs_6s.onnx');
    if (!resp.ok || !resp.body) return false;
    const totalBytes = Number(resp.headers.get('content-length') || 0);
    const reader = resp.body.getReader();
    const CHUNK_LIMIT = 2 * 1024 * 1024;
    let pending = [];
    let pendingLen = 0;
    let written = 0;
    let firstChunk = true;

    const flushPending = async () => {
      if (pendingLen === 0) return;
      const merged = new Uint8Array(pendingLen);
      let off = 0;
      for (const arr of pending) { merged.set(arr, off); off += arr.length; }
      await window.__TAURI__.fs.writeFile('htdemucs_6s.onnx', merged, {
        baseDir: BaseDir.AppCache,
        append: !firstChunk
      });
      firstChunk = false;
      written += pendingLen;
      pending = [];
      pendingLen = 0;
      els.analyzeDesc.textContent = `首次运行：正在释放 AI 模型 (${(written / 1048576).toFixed(1)} MB)...`;
      if (totalBytes > 0) {
        els.analyzeBar.style.width = `${Math.min(95, Math.round((written / totalBytes) * 100))}%`;
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      pending.push(value);
      pendingLen += value.byteLength;
      if (pendingLen >= CHUNK_LIMIT) await flushPending();
    }
    await flushPending();
    return true;
  } catch (_) {
    return false;
  }
}

async function processTauriSelectedPath(selected) {
  if (!selected || typeof selected !== 'string') return;
  const lower = selected.toLowerCase();
  const baseName = selected.split(/[\\/]/).pop() || '本地曲目';

  try {
    // 1. Direct MIDI (.mid / .midi / .kar) handling inside Tauri (never send MIDI to Symphonia audio decoder!)
    if (lower.endsWith('.mid') || lower.endsWith('.midi') || lower.endsWith('.kar')) {
      const bytes = await window.__TAURI__.fs.readFile(selected);
      const parsed = parseMidiFile(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
      audio.audioBuffer = null;
      audio.stemBuffers = null;
      applyLoadedSong({
        notes: parsed,
        duration: parsed.duration,
        bpm: parsed.bpm,
        title: baseName.replace(/\.[^.]+$/, ''),
        sourceMode: 'synth',
        badgeText: '本地 MIDI 9轨'
      });
      showToast(`已载入多轨 MIDI：${baseName}`);
      togglePlay();
      return;
    }

    showAnalyzeOverlay(`正在解析：${baseName}`, '准备本地解封装与 9 乐器分轨引擎...', 6);

    let targetPath = selected;
    if (selected.startsWith('content://')) {
      els.analyzeDesc.textContent = '正在读取安卓媒体文件到本地缓存...';
      const bytes = await window.__TAURI__.fs.readFile(selected);
      const BaseDir = (window.__TAURI__.fs && window.__TAURI__.fs.BaseDirectory)
        || (window.__TAURI__.path && window.__TAURI__.path.BaseDirectory);
      await window.__TAURI__.fs.writeFile('import_tmp.media', bytes, {
        baseDir: BaseDir.AppCache
      });
      targetPath = '__APPCACHE__/import_tmp.media';
    }

    if (state.engineMode !== 'fast_dsp') {
      await maybeExtractBundledMobileModel();
    }

    const res = await window.__TAURI__.core.invoke('analyze_media_file', {
      filePath: targetPath,
      engineMode: state.engineMode,
      thermalMode: state.thermalMode,
      displayTitle: baseName.replace(/\.[^.]+$/, '')
    });

    await applyTauriAnalysisResult(res);
    hideAnalyzeOverlay();
    showToast(`解析完成：${res.title}（${res.mode === 'htdemucs_6s' ? 'AI 6轨精分' : '极速 DSP 6轨'} · 9乐器）`);
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`原生解析失败：${err}`, 4800);
  }
}

async function openTauriNativeImport() {
  try {
    const selected = await window.__TAURI__.dialog.open({
      multiple: false,
      filters: [{
        name: '音视频 / MIDI',
        extensions: [
          'mp3', 'wav', 'flac', 'ogg', 'oga', 'opus', 'm4a', 'm4b', 'aac', 'alac', 'aiff', 'aif', 'caf',
          'mp4', 'm4v', 'mov', 'mkv', 'mka', 'webm', '3gp', 'avi', 'wmv', 'flv', 'ts', 'wma', 'amr', 'ac3',
          'mid', 'midi', 'kar'
        ]
      }]
    });
    if (selected) await processTauriSelectedPath(selected);
  } catch (err) {
    showToast(`打开文件失败：${err}`);
  }
}

async function handleBrowserImportedFile(file) {
  if (!file) return;
  state.playing = false;
  audio.stopAllExternal(els.hiddenVideo);
  updatePlayButtonUI();

  const name = file.name.toLowerCase();
  const title = file.name.replace(/\.[^.]+$/, '');
  try {
    if (name.endsWith('.mid') || name.endsWith('.midi') || name.endsWith('.kar')) {
      const buf = await file.arrayBuffer();
      const parsed = parseMidiFile(buf);
      audio.audioBuffer = null;
      audio.stemBuffers = null;
      applyLoadedSong({
        notes: parsed,
        duration: parsed.duration,
        bpm: parsed.bpm,
        title,
        sourceMode: 'synth',
        badgeText: '本地 MIDI 9轨'
      });
      showToast(`已载入 MIDI：${file.name}`);
      togglePlay();
      return;
    }

    showAnalyzeOverlay(`正在本地解析：${file.name}`, '正在提取音频并执行 9 乐器端侧频谱分离与扒谱...', 12);
    const ctx = audio.ensureCtx();
    const arrayBuf = await file.arrayBuffer();
    let decoded = null;
    try {
      decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
    } catch (_) {
      decoded = null;
    }

    if (decoded) {
      const analyzed = await analyzeAudioBufferLocal(decoded, (p) => {
        els.analyzeBar.style.width = `${Math.round(p * 100)}%`;
      });
      audio.audioBuffer = decoded;
      audio.stemBuffers = null;
      applyLoadedSong({
        notes: analyzed,
        duration: analyzed.duration,
        bpm: analyzed.bpm,
        title,
        sourceMode: 'audioBuffer',
        badgeText: '本地音频+9轨扒谱'
      });
      hideAnalyzeOverlay();
      showToast(`解析完成：${file.name}（已拆分为 9 乐器轨道）`);
      togglePlay();
    } else {
      const url = URL.createObjectURL(file);
      els.hiddenVideo.src = url;
      await new Promise((res, rej) => {
        els.hiddenVideo.onloadedmetadata = res;
        els.hiddenVideo.onerror = () => rej(new Error('当前 WebView 无法解码该编码，建议桌面端安装 FFmpeg 或转为 MP3/MP4'));
      });
      audio.attachVideoElement(els.hiddenVideo);
      audio.audioBuffer = null;
      audio.stemBuffers = null;
      applyLoadedSong({
        notes: createEmptyNotes(),
        duration: els.hiddenVideo.duration || 60,
        bpm: 120,
        title,
        sourceMode: 'videoStream',
        badgeText: '视频流实时频谱'
      });
      hideAnalyzeOverlay();
      showToast(`已载入视频流：${file.name}`);
      togglePlay();
    }
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`导入失败：${err.message || err}`, 4200);
  }
}

// =============================================================================
// 7. EXPORT MULTI-TRACK MIDI + SETTINGS / CACHE / SOUNDFONT HANDLERS
// =============================================================================
async function exportCurrentSongToMidi() {
  try {
    const bytes = exportSongToMidiBytes(state.notes, state.bpm, state.title);
    const safeName = `${(state.title || 'aerostage_export').replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}_9tracks.mid`;

    if (isTauriApp && window.__TAURI__.dialog && window.__TAURI__.dialog.save) {
      const savePath = await window.__TAURI__.dialog.save({
        defaultPath: safeName,
        filters: [{ name: 'Standard MIDI', extensions: ['mid'] }]
      });
      if (!savePath) return;
      await window.__TAURI__.fs.writeFile(savePath, bytes);
      showToast(`已导出 9 轨 MIDI 至：${savePath}`);
    } else {
      const blob = new Blob([bytes], { type: 'audio/midi' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = safeName;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast(`已导出 9 轨 MIDI：${safeName}`);
    }
  } catch (err) {
    showToast(`导出 MIDI 失败：${err}`);
  }
}

async function refreshRuntimeAndCacheUI() {
  if (!isTauriApp) {
    els.runtimeSummary.textContent = 'Web 浏览器离线模式（WebAudio 9乐器频谱分析 + 合成器）';
    els.importOnnxBtn.classList.add('opacity-50');
    els.importSf2Btn.classList.add('opacity-50');
    els.cachedSongsList.innerHTML = '<div class="text-slate-500 text-[11px]">缓存曲库仅在 Tauri 原生客户端（桌面 / 手机）可用</div>';
    return;
  }

  try {
    const st = await window.__TAURI__.core.invoke('get_runtime_status');
    const modelTag = st.has_model ? 'HTDemucs 6轨就绪' : '免模型极速DSP';
    const bpTag = st.has_basic_pitch ? 'BasicPitch神经扒谱' : 'FFT扒谱';
    const ortTag = st.has_ort_lib ? st.preferred_accelerator : 'ORT动态库未配置';
    const ffTag = st.has_ffmpeg ? 'FFmpeg扩展' : 'Symphonia+Opus';
    els.runtimeSummary.textContent = `${st.platform} · ${modelTag} · ${bpTag} · ${ortTag} · ${ffTag}`;

    const songs = await window.__TAURI__.core.invoke('get_cached_songs');
    if (!songs || songs.length === 0) {
      els.cachedSongsList.innerHTML = '<div class="text-slate-500 text-[11px]">暂无本地缓存曲目，导入任意音视频后将自动缓存</div>';
      return;
    }

    els.cachedSongsList.innerHTML = '';
    for (const s of songs) {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = 'w-full text-left px-3 py-2 rounded-xl bg-slate-900/80 hover:bg-slate-800 border border-slate-800 flex items-center justify-between gap-2 cursor-pointer transition';
      item.innerHTML = `
        <div class="min-w-0">
          <div class="text-xs font-medium text-slate-100 truncate">${s.title}</div>
          <div class="text-[10px] text-slate-400">${formatTime(s.duration)} · ${Math.round(s.bpm)} BPM · ${s.mode === 'htdemucs_6s' ? 'AI 6轨' : 'DSP 6轨'} · ${s.note_count} 音符</div>
        </div>
        <span class="text-[10px] px-2 py-0.5 rounded-lg bg-cyan-500/20 text-cyan-300 shrink-0">0秒秒开</span>
      `;
      item.addEventListener('click', async () => {
        try {
          els.settingsModal.classList.add('hidden');
          els.settingsModal.classList.remove('flex');
          showAnalyzeOverlay(`正在加载缓存：${s.title}`, '直接读取本地 6 轨音频与 9 乐器乐谱...', 65);
          const full = await window.__TAURI__.core.invoke('load_cached_song', { songHash: s.song_hash });
          await applyTauriAnalysisResult(full);
          hideAnalyzeOverlay();
          showToast(`缓存秒开：${s.title}`);
        } catch (err) {
          hideAnalyzeOverlay();
          showToast(`缓存加载失败：${err}`);
        }
      });
      els.cachedSongsList.appendChild(item);
    }
  } catch (err) {
    els.runtimeSummary.textContent = `状态读取失败：${err}`;
  }
}

// =============================================================================
// 8. MOBILE PORTRAIT & LANDSCAPE DYNAMIC LAYOUT ENGINE
// =============================================================================
function syncDynamicLayoutMetrics() {
  const headerRect = els.header.getBoundingClientRect();
  const footerRect = els.footer.getBoundingClientRect();
  const safeTop = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--safe-top')) || 0;
  const safeBot = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--safe-bottom')) || 0;

  const headerH = Math.ceil(headerRect.bottom + 6);
  const footerH = Math.ceil(window.innerHeight - footerRect.top + 6);
  document.documentElement.style.setProperty('--header-h', `${Math.max(48, headerH || safeTop + 58)}px`);
  document.documentElement.style.setProperty('--footer-h', `${Math.max(60, footerH || safeBot + 96)}px`);

  const isShortLandscape = window.innerHeight <= 540 && window.innerWidth > window.innerHeight;
  const isCompact = window.innerWidth < 640 || isShortLandscape;
  document.body.classList.toggle('mobile-compact', isCompact);

  // On short mobile landscape, show collapse toggle and default mixer row collapsed unless user opened it
  if (isShortLandscape) {
    els.mixerCollapseBtn.classList.remove('sm:hidden');
    if (els.mixerRow.dataset.userToggled !== 'true') {
      els.mixerRow.classList.add('mobile-collapsed');
    }
  } else {
    els.mixerCollapseBtn.classList.add('sm:hidden');
    if (window.innerWidth >= 640) {
      els.mixerRow.classList.remove('mobile-collapsed');
    }
  }

  stage3d.resize();
  if (state.viewMode === '2d') daw2d.resize();
}

const layoutObserver = new ResizeObserver(() => {
  const headerRect = els.header.getBoundingClientRect();
  const footerRect = els.footer.getBoundingClientRect();
  if (headerRect.height > 0) {
    document.documentElement.style.setProperty('--header-h', `${Math.ceil(headerRect.bottom + 6)}px`);
  }
  if (footerRect.height > 0) {
    document.documentElement.style.setProperty('--footer-h', `${Math.ceil(window.innerHeight - footerRect.top + 6)}px`);
  }
  if (state.viewMode === '2d') daw2d.resize();
});
layoutObserver.observe(els.header);
layoutObserver.observe(els.footer);

window.addEventListener('resize', syncDynamicLayoutMetrics);
window.addEventListener('orientationchange', () => {
  setTimeout(syncDynamicLayoutMetrics, 100);
  setTimeout(syncDynamicLayoutMetrics, 320);
});
if (screen.orientation && screen.orientation.addEventListener) {
  screen.orientation.addEventListener('change', () => {
    setTimeout(syncDynamicLayoutMetrics, 120);
    setTimeout(syncDynamicLayoutMetrics, 320);
  });
}

// =============================================================================
// 9. UI EVENT BINDINGS
// =============================================================================
function setViewMode(mode) {
  state.viewMode = mode;
  const is2d = mode === '2d';
  els.daw2dView.classList.toggle('hidden', !is2d);
  els.daw2dView.classList.toggle('flex', is2d);
  els.camControls.classList.toggle('hidden', is2d);
  els.hintChip.classList.toggle('hidden', is2d);
  els.speedWrap.classList.toggle('hidden', is2d);

  els.mode3dBtn.className = !is2d
    ? 'pill-btn text-xs px-2 py-1 rounded-lg bg-cyan-500 text-slate-950 font-semibold whitespace-nowrap cursor-pointer'
    : 'pill-btn text-xs px-2 py-1 rounded-lg text-slate-300 hover:text-white whitespace-nowrap cursor-pointer';
  els.mode2dBtn.className = is2d
    ? 'pill-btn text-xs px-2 py-1 rounded-lg bg-cyan-500 text-slate-950 font-semibold whitespace-nowrap cursor-pointer'
    : 'pill-btn text-xs px-2 py-1 rounded-lg text-slate-300 hover:text-white whitespace-nowrap cursor-pointer';

  if (is2d) {
    syncDynamicLayoutMetrics();
    daw2d.resize();
    daw2d.render(isTrackAudible);
  }
}

els.mode3dBtn.addEventListener('click', () => setViewMode('3d'));
els.mode2dBtn.addEventListener('click', () => setViewMode('2d'));

els.importBtn.addEventListener('click', () => {
  audio.ensureCtx();
  if (isTauriApp) openTauriNativeImport();
  else els.fileInput.click();
});

els.fileInput.addEventListener('change', (e) => {
  const f = e.target.files && e.target.files[0];
  els.fileInput.value = '';
  if (f) handleBrowserImportedFile(f);
});

// Browser Drag & Drop fallback
let dragCounter = 0;
window.addEventListener('dragenter', (e) => {
  e.preventDefault();
  dragCounter++;
  els.dropOverlay.classList.remove('hidden');
  els.dropOverlay.classList.add('flex');
});
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('dragleave', () => {
  dragCounter = Math.max(0, dragCounter - 1);
  if (dragCounter === 0) {
    els.dropOverlay.classList.add('hidden');
    els.dropOverlay.classList.remove('flex');
  }
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dragCounter = 0;
  els.dropOverlay.classList.add('hidden');
  els.dropOverlay.classList.remove('flex');
  if (isTauriApp) return; // handled by native onDragDropEvent
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) handleBrowserImportedFile(f);
});

els.playBtn.addEventListener('click', togglePlay);
els.restartBtn.addEventListener('click', () => { seekTo(0); if (!state.playing) togglePlay(); });
els.seekSlider.addEventListener('input', (e) => seekTo(parseFloat(e.target.value)));
els.speedSlider.addEventListener('input', (e) => { state.fallSpeed = parseFloat(e.target.value); });

els.songSelect.addEventListener('change', (e) => {
  loadDemo(e.target.value);
  showToast(`已切换：${els.songSelect.options[els.songSelect.selectedIndex].text}`);
});

// Playback speed cycle (0.5x – 1.5x)
const RATES = [1.0, 0.75, 0.5, 1.25, 1.5];
els.rateBtn.addEventListener('click', () => {
  const idx = RATES.indexOf(state.playbackRate);
  state.playbackRate = RATES[(idx + 1) % RATES.length];
  els.rateBtn.textContent = `${state.playbackRate.toFixed(state.playbackRate % 1 === 0 ? 1 : 2)}x`;
  if (state.playing && state.sourceMode !== 'synth') {
    audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
  }
  showToast(`播放速度：${els.rateBtn.textContent}`);
});

// A-B Loop
els.abBtn.addEventListener('click', () => {
  if (state.loopA === null) {
    state.loopA = state.currentTime;
    showToast(`已设定循环起点 A = ${formatTime(state.loopA)}，再次点击设定终点 B`);
  } else if (state.loopB === null) {
    if (state.currentTime <= state.loopA + 0.5) {
      showToast('终点 B 需大于起点 A 至少 0.5 秒');
      return;
    }
    state.loopB = state.currentTime;
    showToast(`已开启 A-B 循环：${formatTime(state.loopA)} ↔ ${formatTime(state.loopB)}`);
  } else {
    state.loopA = null;
    state.loopB = null;
    showToast('已清除 A-B 循环');
  }
  updateLoopUI();
});

// Mix mode switcher (AI Stems / 9-Inst Synth / Hybrid)
const MIX_MODES = ['stems', 'synth', 'hybrid'];
els.mixModeBtn.addEventListener('click', () => {
  const idx = MIX_MODES.indexOf(state.mixMode);
  state.mixMode = MIX_MODES[(idx + 1) % MIX_MODES.length];
  updateMixModeUI();
  if (state.playing && state.sourceMode === 'tauriStems') {
    audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
  } else {
    audio.updateLiveStemGains(state);
  }
  const desc = { stems: '仅播放 AI 6轨原声', synth: '仅播放 9 乐器扒谱合成器', hybrid: 'AI 6轨原声 + 9乐器合成增强' };
  showToast(`混音模式：${desc[state.mixMode]}`);
});

els.exportMidiBtn.addEventListener('click', exportCurrentSongToMidi);

// Mobile Mixer Collapse Toggle & HUD Hide/Restore
els.mixerCollapseBtn.addEventListener('click', () => {
  els.mixerRow.dataset.userToggled = 'true';
  els.mixerRow.classList.toggle('mobile-collapsed');
  setTimeout(syncDynamicLayoutMetrics, 30);
});
els.hudHideBtn.addEventListener('click', () => document.body.classList.add('hud-hidden'));
els.hudRestoreBtn.addEventListener('click', () => document.body.classList.remove('hud-hidden'));

// Camera preset buttons
document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const cam = btn.getAttribute('data-cam');
    stage3d.setCameraPreset(cam);
    document.querySelectorAll('.cam-btn').forEach((b) => {
      b.className = b === btn
        ? 'cam-btn pill-btn text-xs px-2 py-1 rounded-xl bg-cyan-500/25 text-cyan-300 border border-cyan-400/40 whitespace-nowrap cursor-pointer'
        : 'cam-btn pill-btn text-xs px-2 py-1 rounded-xl text-slate-300 hover:bg-slate-800/80 border border-transparent whitespace-nowrap cursor-pointer';
    });
  });
});

// 2D DAW Zoom & Follow
els.dawZoomSlider.addEventListener('input', (e) => {
  state.daw.pxPerSec = parseInt(e.target.value, 10);
  els.zoomLabel.textContent = `${state.daw.pxPerSec}px/s`;
});
els.zoomInBtn.addEventListener('click', () => {
  state.daw.pxPerSec = Math.min(280, state.daw.pxPerSec + 20);
  els.dawZoomSlider.value = state.daw.pxPerSec;
  els.zoomLabel.textContent = `${state.daw.pxPerSec}px/s`;
});
els.zoomOutBtn.addEventListener('click', () => {
  state.daw.pxPerSec = Math.max(45, state.daw.pxPerSec - 20);
  els.dawZoomSlider.value = state.daw.pxPerSec;
  els.zoomLabel.textContent = `${state.daw.pxPerSec}px/s`;
});
els.followToggle.addEventListener('click', () => {
  state.daw.followPlayhead = !state.daw.followPlayhead;
  els.followToggle.textContent = state.daw.followPlayhead ? '跟随: 开' : '跟随: 关';
  els.followToggle.className = state.daw.followPlayhead
    ? 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-cyan-500/20 text-cyan-300 border border-cyan-400/40 whitespace-nowrap cursor-pointer'
    : 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
});

// Eco mode
els.ecoToggle.addEventListener('click', () => {
  state.ecoMode = !state.ecoMode;
  stage3d.setEcoMode(state.ecoMode);
  if (state.viewMode === '2d') daw2d.resize();
  els.ecoToggle.textContent = state.ecoMode ? '省电: 开' : '省电: 关';
  els.ecoToggle.className = state.ecoMode
    ? 'pill-btn text-xs px-2 py-1 rounded-xl text-slate-950 bg-emerald-400 font-semibold border border-emerald-300 whitespace-nowrap cursor-pointer'
    : 'pill-btn text-xs px-2 py-1 rounded-xl text-emerald-300 bg-emerald-500/15 border border-emerald-400/30 whitespace-nowrap cursor-pointer';
  showToast(state.ecoMode ? '省电控温模式已开启（30 FPS / 1.0 DPR）' : '已切换流畅高画质模式（60 FPS）');
});

// Settings Modal
els.settingsBtn.addEventListener('click', () => {
  els.settingsModal.classList.remove('hidden');
  els.settingsModal.classList.add('flex');
  refreshRuntimeAndCacheUI();
});
els.settingsCloseBtn.addEventListener('click', () => {
  els.settingsModal.classList.add('hidden');
  els.settingsModal.classList.remove('flex');
});
els.settingsModal.addEventListener('click', (e) => {
  if (e.target === els.settingsModal) {
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
  }
});

els.engineSelect.addEventListener('change', (e) => {
  state.engineMode = e.target.value;
  showToast(`已切换解析引擎：${els.engineSelect.options[els.engineSelect.selectedIndex].text}`);
});
els.thermalSelect.addEventListener('change', (e) => {
  state.thermalMode = e.target.value;
  showToast(`已切换温控策略：${els.thermalSelect.options[els.thermalSelect.selectedIndex].text}`);
});

els.resetMixBtn.addEventListener('click', () => {
  state.solo = null;
  for (const inst of INSTRUMENTS) {
    state.mute[inst.id] = false;
    state.volumes[inst.id] = 1.0;
  }
  els.volumeSlidersGrid.querySelectorAll('.vol-slider').forEach((s) => { s.value = 100; });
  els.volumeSlidersGrid.querySelectorAll('[data-vol-label]').forEach((l) => { l.textContent = '100%'; });
  syncTrackButtonsUI();
  showToast('已重置 9 乐器混音音量与静音状态');
});

els.importOnnxBtn.addEventListener('click', async () => {
  if (!isTauriApp) { showToast('请在 Tauri 桌面或手机客户端导入 .onnx 模型'); return; }
  try {
    const selected = await window.__TAURI__.dialog.open({
      multiple: false,
      filters: [{ name: 'ONNX Model', extensions: ['onnx'] }]
    });
    if (!selected) return;
    showAnalyzeOverlay('正在导入 AI 分轨模型', '正在复制 htdemucs_6s.onnx 至本地缓存...', 40);
    await window.__TAURI__.core.invoke('import_model_file', { sourcePath: selected });
    hideAnalyzeOverlay();
    refreshRuntimeAndCacheUI();
    showToast('AI 分轨模型已导入！下次解析将自动启用 htdemucs_6s');
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`模型导入失败：${err}`);
  }
});

els.importSf2Btn.addEventListener('click', async () => {
  if (!isTauriApp) { showToast('SF2 SoundFont 高拟真渲染仅在 Tauri 客户端可用'); return; }
  try {
    const sf2Path = await window.__TAURI__.dialog.open({
      multiple: false,
      filters: [{ name: 'SoundFont2', extensions: ['sf2'] }]
    });
    if (!sf2Path) return;
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    showAnalyzeOverlay('正在用 SoundFont2 渲染 9 乐器音频', 'Rustysynth 离线高拟真合成中...', 55);
    const wavPath = await window.__TAURI__.core.invoke('render_midi_with_sf2', {
      sf2Path,
      song: {
        duration: state.duration,
        piano: state.notes.piano,
        guitar: state.notes.guitar,
        bass: state.notes.bass,
        vocals: state.notes.vocals,
        strings: state.notes.strings,
        brass: state.notes.brass,
        woodwind: state.notes.woodwind,
        synth: state.notes.synth,
        drums: state.notes.drums
      }
    });
    const ctx = audio.ensureCtx();
    const url = window.__TAURI__.core.convertFileSrc(wavPath);
    const resp = await fetch(url);
    audio.audioBuffer = await ctx.decodeAudioData(await resp.arrayBuffer());
    audio.stemBuffers = null;
    state.sourceMode = 'audioBuffer';
    els.modeBadge.textContent = 'SF2 高拟真渲染';
    updateMixModeUI();
    hideAnalyzeOverlay();
    seekTo(0);
    togglePlay();
    showToast('SoundFont2 9乐器高拟真音频渲染完成！');
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`SF2 渲染失败：${err}`);
  }
});

els.clearCacheBtn.addEventListener('click', async () => {
  if (!isTauriApp) return;
  try {
    const freed = await window.__TAURI__.core.invoke('clear_cache');
    refreshRuntimeAndCacheUI();
    showToast(`已清理本地缓存，释放 ${(freed / 1048576).toFixed(1)} MB`);
  } catch (err) {
    showToast(`清理缓存失败：${err}`);
  }
});

// Keyboard shortcuts (Space = Play/Pause, A-K = Live Piano, H = Toggle HUD)
const kbMap = { a: 60, w: 61, s: 62, e: 63, d: 64, f: 65, t: 66, g: 67, y: 68, h: 69, u: 70, j: 71, k: 72 };
window.addEventListener('keydown', (e) => {
  if (e.repeat) return;
  const tag = document.activeElement && document.activeElement.tagName;
  if (tag === 'SELECT' || tag === 'INPUT') return;
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); return; }
  if (e.key === 'Escape') {
    document.body.classList.remove('hud-hidden');
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    return;
  }
  const m = kbMap[e.key.toLowerCase()];
  if (m) {
    if (isTrackAudible('piano')) audio.playPiano(m, 0.55, 0.85 * (state.volumes.piano ?? 1.0));
    stage3d.triggerManualKeyVisual(m, state.ecoMode);
  }
});

// =============================================================================
// 10. MAIN ANIMATION LOOP
// =============================================================================
let lastDrawTime = 0;

function onTriggerNote(instId, note) {
  const shouldPlaySynth = state.sourceMode === 'synth'
    || (state.sourceMode === 'tauriStems' && (state.mixMode === 'synth' || state.mixMode === 'hybrid'));
  if (!shouldPlaySynth) return;
  const gainScale = state.sourceMode === 'tauriStems' && state.mixMode === 'hybrid' ? 0.45 : 1.0;
  audio.playNote(instId, note, (state.volumes[instId] ?? 1.0) * gainScale);
}

function animate(now) {
  requestAnimationFrame(animate);
  if (state.ecoMode && now - lastDrawTime < 32) return;
  const dt = Math.min(0.05, (now - (lastDrawTime || now)) / 1000);
  lastDrawTime = now;

  state.fpsAccumulator += dt;
  state.fpsFrames++;
  if (state.fpsAccumulator >= 0.5) {
    els.perfBadge.textContent = `${Math.round(state.fpsFrames / state.fpsAccumulator)} FPS`;
    state.fpsAccumulator = 0;
    state.fpsFrames = 0;
  }

  // Advance master clock
  if (state.playing) {
    if (state.sourceMode === 'synth' || (state.sourceMode === 'tauriStems' && state.mixMode === 'synth')) {
      state.currentTime += dt * state.playbackRate;
    } else {
      state.currentTime = audio.getExternalPlaybackTime(state.sourceMode, els.hiddenVideo, state.currentTime + dt * state.playbackRate);
    }

    // A-B Loop enforcement
    if (state.loopA !== null && state.loopB !== null && state.currentTime >= state.loopB) {
      seekTo(state.loopA);
    } else if (state.currentTime >= state.duration) {
      state.currentTime = state.duration;
      state.playing = false;
      audio.stopAllExternal(els.hiddenVideo);
      updatePlayButtonUI();
    }

    els.seekSlider.value = state.currentTime;
    els.timeCurrent.textContent = formatTime(state.currentTime);
  }

  // Update live chord readout (~8 Hz to stay super lightweight)
  if (now - state.lastChordUpdate > 125) {
    state.lastChordUpdate = now;
    els.chordBadge.textContent = detectChordAtTime(state.notes, state.currentTime);
  }

  const hitFlags = stage3d.updateAndRender(
    state,
    now,
    dt,
    isTrackAudible,
    onTriggerNote,
    liveFreqBins,
    audio.streamAnalyser
  );

  for (const inst of INSTRUMENTS) {
    if (leds[inst.id]) leds[inst.id].classList.toggle('led-active', !!hitFlags[inst.id]);
  }

  if (state.viewMode === '2d') {
    daw2d.render(isTrackAudible);
  }
}

// =============================================================================
// 11. BOOT
// =============================================================================
buildInstrumentMixerUI();
loadDemo('cyber_rock');
syncTrackButtonsUI();
syncDynamicLayoutMetrics();
stage3d.applyCamera(1);
requestAnimationFrame(animate);
