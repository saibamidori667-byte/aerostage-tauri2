import './styles.css';
import {
  INSTRUMENTS,
  GUITAR_OPEN_STRINGS,
  BASS_OPEN_STRINGS,
  GUITAR_TONE_PRESETS,
  BASS_TONE_PRESETS,
  selectOpenStringsForNotes,
  assignFret,
  buildDemoSong,
  createEmptyNotes,
  detectChordAtTime,
  formatTime,
  midiToName
} from './instruments.js';
import { parseMidiFile, exportSongToMidiBytes } from './midi.js';
import { AudioEngine, analyzeAudioBufferLocal } from './audioEngine.js';
import { AudioClockScheduler } from './audioScheduler.js';
import { Stage3D } from './stage3d.js';
import { Daw2DView } from './daw2d.js';
import { RipxRibbonView } from './ripxView.js';

// =============================================================================
// 1. APPLICATION STATE
// =============================================================================
const ENGINE_STORAGE_KEY = 'aerostage_engine_config_v1';

function loadSavedEngineConfig() {
  try {
    const raw = localStorage.getItem(ENGINE_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch (_) {
    return {};
  }
}

const savedEngineCfg = loadSavedEngineConfig();

const DEMO_SONGS = [
  { id: 'cyber_rock', label: '演示1：霓虹赛博摇滚 (9乐器)' },
  { id: 'moonlight_fusion', label: '演示2：月光交响电音 (9乐器)' },
  { id: 'brass_jazz_symphony', label: '演示3：爵士铜管大乐队 (9乐器)' }
];

const state = {
  viewMode: '3d', // '3d' | '2d' | 'ripx'
  playing: false,
  currentTime: 0,
  duration: 28,
  bpm: 124,
  beatOffset: 0,
  title: '霓虹赛博摇滚',
  fullModeBadge: '内置 9 轨合成',
  shortModeBadge: '9轨合成',
  activeSongKey: 'demo:cyber_rock',
  activeSongHash: null,
  cachedSongs: [],  // persisted Tauri AppCache songs
  sessionSongs: [], // in-memory MIDI / browser-imported songs for dropdown switching
  fallSpeed: 6.5,
  playbackRate: 1.0,
  loopA: null,
  loopB: null,
  ecoMode: false,
  autoRotate: savedEngineCfg.autoRotate !== false,
  autoPauseOnBackground: savedEngineCfg.autoPauseOnBackground !== false,
  isAnalyzing: false,
  sourceMode: 'synth', // 'synth' | 'tauriStems' | 'audioBuffer' | 'videoStream'
  mixMode: 'stems',    // 'stems' | 'synth' | 'hybrid' (when tauriStems active)
  computeMode: savedEngineCfg.computeMode === 'remote_gpu' ? 'remote_gpu' : 'local',
  engineMode: savedEngineCfg.engineMode || 'auto',  // 'auto' | 'ai' | 'fast_dsp'
  thermalMode: savedEngineCfg.thermalMode || 'balanced',
  remoteUrl: savedEngineCfg.remoteUrl || 'http://192.168.1.100:8765',
  remoteToken: savedEngineCfg.remoteToken || '',
  remoteStemFormat: savedEngineCfg.remoteStemFormat === 'ogg' ? 'ogg' : 'mp3',
  localGpuProxy: savedEngineCfg.localGpuProxy || '',
  localGpuAutoStop: savedEngineCfg.localGpuAutoStop !== false,
  guitarTone: GUITAR_TONE_PRESETS[savedEngineCfg.guitarTone] ? savedEngineCfg.guitarTone : 'crunch',
  bassTone: BASS_TONE_PRESETS[savedEngineCfg.bassTone] ? savedEngineCfg.bassTone : 'finger',
  masterVolume: Number.isFinite(Number(savedEngineCfg.masterVolume))
    ? Math.max(0, Math.min(1.25, Number(savedEngineCfg.masterVolume)))
    : 0.82,
  masterMuted: !!savedEngineCfg.masterMuted,
  sf2Selection: savedEngineCfg.sf2Selection || 'auto', // 'auto' | 'builtin_synth' | entry.id
  sf2Catalog: [],
  activeSf2Id: null,
  sf2TrackCacheKeys: {},
  quantizeStrength: Number.isFinite(Number(savedEngineCfg.quantizeStrength))
    ? Math.max(0, Math.min(1, Number(savedEngineCfg.quantizeStrength)))
    : 0,
  trackSources: Object.fromEntries(INSTRUMENTS.map((i) => [i.id, 'stem'])),
  trackPrograms: Object.assign(
    { piano: 0, guitar: 29, bass: 33, vocals: 52, strings: 48, brass: 61, woodwind: 73, synth: 81, drums: 0 },
    savedEngineCfg.trackPrograms || {}
  ),
  rawNotes: createEmptyNotes(),
  mute: Object.fromEntries(INSTRUMENTS.map((i) => [i.id, false])),
  drumSubMute: { kick: false, snare: false, hihat: false, drums_other: false },
  hasDrumSubStems: false,
  pendingDrumStemPaths: null,
  drumSubStemsLoaded: false,
  ripxPartials: [],
  volumes: Object.fromEntries(INSTRUMENTS.map((i) => [i.id, 1.0])),
  solo: null,
  notes: createEmptyNotes(),
  daw: {
    pxPerSec: 115,
    scrollX: 0,
    followPlayhead: true,
    scrubbing: false
  },
  ripx: {
    pxPerSec: 115,
    pxPerSemi: 14,
    centerMidi: 60,
    scrollX: 0,
    followPlayhead: true,
    showPartials: true,
    scrubbing: false
  },
  fpsAccumulator: 0,
  fpsFrames: 0,
  lastChordUpdate: 0
};

function saveEngineConfig() {
  try {
    localStorage.setItem(ENGINE_STORAGE_KEY, JSON.stringify({
      computeMode: state.computeMode,
      engineMode: state.engineMode,
      thermalMode: state.thermalMode,
      remoteUrl: state.remoteUrl,
      remoteToken: state.remoteToken,
      remoteStemFormat: state.remoteStemFormat,
      localGpuProxy: state.localGpuProxy,
      localGpuAutoStop: state.localGpuAutoStop,
      guitarTone: state.guitarTone,
      bassTone: state.bassTone,
      masterVolume: state.masterVolume,
      masterMuted: state.masterMuted,
      sf2Selection: state.sf2Selection,
      quantizeStrength: state.quantizeStrength,
      trackPrograms: state.trackPrograms,
      autoRotate: state.autoRotate,
      autoPauseOnBackground: state.autoPauseOnBackground
    }));
  } catch (_) {}
}

function decodeDisplayTitle(raw) {
  const s = String(raw || '').trim();
  if (!s) return '本地曲目';
  try {
    return decodeURIComponent(s);
  } catch (_) {
    try {
      return decodeURIComponent(s.replace(/%(?![0-9A-Fa-f]{2})/g, '%25'));
    } catch (_) {
      return s;
    }
  }
}

function hasMidiMagicBytes(u8) {
  if (!u8 || u8.length < 4) return false;
  // Standard MIDI: `MThd` (0x4D 0x54 0x68 0x64)
  if (u8[0] === 0x4d && u8[1] === 0x54 && u8[2] === 0x68 && u8[3] === 0x64) return true;
  // RIFF-wrapped MIDI: `RIFF....RMID`
  if (
    u8.length >= 12
    && u8[0] === 0x52 && u8[1] === 0x49 && u8[2] === 0x46 && u8[3] === 0x46
    && u8[8] === 0x52 && u8[9] === 0x4d && u8[10] === 0x49 && u8[11] === 0x44
  ) {
    return true;
  }
  return false;
}

const DRM_EXT_RE = /\.(mflac\d*|mgg\d*|qmc\w*|ncm|kgma?|kwm|tm[0236]|vpr)$/i;

function detectDrmEncryptedNameOrBytes(fileName, headU8 = null) {
  const decodedName = decodeDisplayTitle(fileName || '');
  if (DRM_EXT_RE.test(decodedName)) {
    return '该文件为平台加密格式，请导入未加密的标准音视频（如 MP3 / FLAC / WAV / M4A / MP4）';
  }
  if (headU8 && headU8.length >= 8) {
    // NetEase Cloud Music NCM (`CTENFDAM`)
    if (
      headU8[0] === 0x43 && headU8[1] === 0x54 && headU8[2] === 0x45 && headU8[3] === 0x4e
      && headU8[4] === 0x46 && headU8[5] === 0x44 && headU8[6] === 0x41 && headU8[7] === 0x4d
    ) {
      return '该文件为网易云音乐 NCM 平台加密格式，请导入未加密的标准音视频';
    }
    // Kugou KGM / VPR
    if (
      (headU8[0] === 0x7c && headU8[1] === 0xd5 && headU8[2] === 0x32 && headU8[3] === 0xeb)
      || (headU8[0] === 0x05 && headU8[1] === 0x28 && headU8[2] === 0xbc && headU8[3] === 0x96)
    ) {
      return '该文件为酷狗音乐平台加密格式，请导入未加密的标准音视频';
    }
    // Kuwo KWM (`yeelion-kuwo`)
    if (headU8.length >= 12) {
      const tag = String.fromCharCode(...headU8.subarray(0, 12));
      if (tag === 'yeelion-kuwo') {
        return '该文件为酷我音乐平台加密格式，请导入未加密的标准音视频';
      }
    }
  }
  return null;
}

function makeShortModeBadge(fullText) {
  const s = String(fullText || '');
  if (s.includes('RoFormer')) return '4060 · RoFormer';
  if (s.includes('4060') && /demucs/i.test(s)) return '4060 · Demucs';
  if (s.includes('4060')) return '4060 · GPU';
  if (s.includes('AI 6轨')) return 'AI 6轨';
  if (s.includes('DSP')) return 'DSP 6轨';
  if (s.includes('MIDI')) return 'MIDI 9轨';
  if (s.includes('SF2')) return 'SF2 渲染';
  if (s.includes('内置')) return '9轨合成';
  return s.slice(0, 16);
}

function renderModeBadge() {
  if (!els.modeBadge) return;
  const isNarrow = window.innerWidth < 640;
  els.modeBadge.textContent = isNarrow ? state.shortModeBadge : state.fullModeBadge;
  els.modeBadge.title = state.fullModeBadge;
}

function isTrackAudible(id) {
  if (state.solo) {
    if (typeof state.solo === 'string' && state.solo.startsWith('drum:')) {
      return id === 'drums';
    }
    return state.solo === id;
  }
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
  ripxView: $('ripx-view'),
  ripxCanvas: $('ripx-canvas'),
  ripxCanvasWrap: $('ripx-canvas-wrap'),
  ripxSidebar: $('ripx-sidebar'),
  ripxLayersList: $('ripx-layers-list'),
  ripxLayersToggle: $('ripx-layers-toggle'),
  ripxHintText: $('ripx-hint-text'),
  ripxNoteActions: $('ripx-note-actions'),
  ripxSelLabel: $('ripx-sel-label'),
  ripxAuditionBtn: $('ripx-audition-btn'),
  ripxShiftDownBtn: $('ripx-shift-down-btn'),
  ripxShiftUpBtn: $('ripx-shift-up-btn'),
  ripxMuteNoteBtn: $('ripx-mute-note-btn'),
  ripxResetStemBtn: $('ripx-reset-stem-btn'),
  ripxZoomXSlider: $('ripx-zoom-x-slider'),
  ripxZoomXLabel: $('ripx-zoom-x-label'),
  ripxZoomYSlider: $('ripx-zoom-y-slider'),
  ripxPartialsToggle: $('ripx-partials-toggle'),
  ripxFollowToggle: $('ripx-follow-toggle'),
  mode3dBtn: $('mode-3d-btn'),
  mode2dBtn: $('mode-2d-btn'),
  modeRipxBtn: $('mode-ripx-btn'),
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
  exportWavBtn: $('export-wav-btn'),
  guitarToneSelect: $('guitar-tone-select'),
  bassToneSelect: $('bass-tone-select'),
  instPillsWrap: $('inst-pills-wrap'),
  mixerRow: $('mixer-row'),
  mixerCollapseBtn: $('mixer-collapse-btn'),
  hudHideBtn: $('hud-hide-btn'),
  hudRestoreBtn: $('hud-restore-btn'),
  settingsBtn: $('settings-btn'),
  engineStatusDot: $('engine-status-dot'),
  engineBtnLabel: $('engine-btn-label'),
  settingsModal: $('settings-modal'),
  settingsCloseBtn: $('settings-close-btn'),
  runtimeSummary: $('runtime-summary'),
  computeModeLocalBtn: $('compute-mode-local'),
  computeModeRemoteBtn: $('compute-mode-remote'),
  remoteGpuPanel: $('remote-gpu-panel'),
  localEnginePanel: $('local-engine-panel'),
  remoteUrlInput: $('remote-url-input'),
  remoteTokenInput: $('remote-token-input'),
  remoteFormatSelect: $('remote-format-select'),
  testRemoteBtn: $('test-remote-btn'),
  remoteHealthBox: $('remote-health-box'),
  local4060HostBox: $('local-4060-host-box'),
  local4060Badge: $('local-4060-badge'),
  localGpuProxyInput: $('local-gpu-proxy-input'),
  install4060Btn: $('install-4060-btn'),
  start4060Btn: $('start-4060-btn'),
  stop4060Btn: $('stop-4060-btn'),
  local4060AutoStopToggle: $('local-4060-autostop-toggle'),
  local4060Info: $('local-4060-info'),
  remoteErrorModal: $('remote-error-modal'),
  remoteErrorReason: $('remote-error-reason'),
  remoteFallbackLocalBtn: $('remote-fallback-local-btn'),
  remoteOpenSettingsBtn: $('remote-open-settings-btn'),
  remoteErrorCancelBtn: $('remote-error-cancel-btn'),
  engineSelect: $('engine-select'),
  thermalSelect: $('thermal-select'),
  importOnnxBtn: $('import-onnx-btn'),
  sf2Select: $('sf2-select'),
  sf2StatusBadge: $('sf2-status-badge'),
  importSf2PackBtn: $('import-sf2-pack-btn'),
  importSf2Btn: $('import-sf2-btn'),
  quantizeSelect: $('quantize-select'),
  masterMuteBtn: $('master-mute-btn'),
  iconVolOn: $('icon-vol-on'),
  iconVolOff: $('icon-vol-off'),
  masterVolSlider: $('master-vol-slider'),
  masterVolLabel: $('master-vol-label'),
  settingsMasterVolSlider: $('settings-master-vol-slider'),
  settingsMasterVolLabel: $('settings-master-vol-label'),
  volumeSlidersGrid: $('volume-sliders-grid'),
  resetMixBtn: $('reset-mix-btn'),
  autoRotateToggle: $('auto-rotate-toggle'),
  bgAutoPauseToggle: $('bg-auto-pause-toggle'),
  batteryOptRow: $('battery-opt-row'),
  batteryOptDesc: $('battery-opt-desc'),
  batteryOptBtn: $('battery-opt-btn'),
  cachedSongsList: $('cached-songs-list'),
  clearCacheBtn: $('clear-cache-btn'),
  analyzeOverlay: $('analyze-overlay'),
  analyzeTitle: $('analyze-title'),
  analyzeDesc: $('analyze-desc'),
  analyzeBar: $('analyze-bar'),
  analyzePct: $('analyze-pct'),
  analyzeOverallSub: $('analyze-overall-sub'),
  analyzeElapsed: $('analyze-elapsed'),
  analyzeHeartbeat: $('analyze-heartbeat'),
  analyzeStages: $('analyze-stages'),
  analyzeStepLabel: $('analyze-step-label'),
  analyzeStepPct: $('analyze-step-pct'),
  analyzeStepBar: $('analyze-step-bar'),
  settingsExportWavBtn: $('settings-export-wav-btn'),
  settingsExportMidiBtn: $('settings-export-midi-btn'),
  toastBox: $('toast-box'),
  hiddenVideo: $('hidden-video')
};

let toastTimer = null;
function showToast(msg, ms = 3200) {
  els.toastBox.textContent = msg;
  els.toastBox.style.opacity = '1';
  els.toastBox.style.transform = 'translateY(0)';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toastBox.style.opacity = '0';
    els.toastBox.style.transform = 'translateY(-8px)';
  }, ms);
}

// =============================================================================
// 2B. ANDROID NATIVE SYSTEM BRIDGE (KEEP-ALIVE / ORIENTATION / MEDIASESSION)
// =============================================================================
const getAndroidBridge = () => (typeof window !== 'undefined' && window.AeroStageAndroid) ? window.AeroStageAndroid : null;
let webWakeLock = null;
let lastKeepAliveNotifyMs = 0;

async function startAnalysisKeepAlive(title, desc) {
  state.isAnalyzing = true;
  lastKeepAliveNotifyMs = Date.now();
  const ab = getAndroidBridge();
  if (ab && typeof ab.startKeepAlive === 'function') {
    try { ab.startKeepAlive(title || 'AeroStage 3D · AI 解析中', desc || '后台保活运行中...', 5); } catch (_) {}
  }
  if (navigator.wakeLock && typeof navigator.wakeLock.request === 'function') {
    try { webWakeLock = await navigator.wakeLock.request('screen'); } catch (_) {}
  }
}

function updateAnalysisKeepAlive(desc, progress01) {
  if (!state.isAnalyzing) return;
  const now = Date.now();
  if (now - lastKeepAliveNotifyMs < 1100 && progress01 < 0.99) return;
  lastKeepAliveNotifyMs = now;
  const ab = getAndroidBridge();
  if (ab && typeof ab.updateKeepAlive === 'function') {
    try { ab.updateKeepAlive(desc || '正在解析...', Math.round(Math.max(0, Math.min(1, progress01 || 0)) * 100)); } catch (_) {}
  }
}

function stopAnalysisKeepAlive() {
  state.isAnalyzing = false;
  const ab = getAndroidBridge();
  if (ab && typeof ab.stopKeepAlive === 'function') {
    try { ab.stopKeepAlive(); } catch (_) {}
  }
  if (webWakeLock) {
    try { webWakeLock.release(); } catch (_) {}
    webWakeLock = null;
  }
}

function applyAutoRotateSetting(lockCurrent = false) {
  const ab = getAndroidBridge();
  if (ab && typeof ab.setAutoRotate === 'function') {
    try { ab.setAutoRotate(!!state.autoRotate, !!lockCurrent); } catch (_) {}
  } else if (screen.orientation) {
    try {
      if (state.autoRotate && typeof screen.orientation.unlock === 'function') {
        screen.orientation.unlock();
      } else if (!state.autoRotate && typeof screen.orientation.lock === 'function') {
        screen.orientation.lock(lockCurrent ? screen.orientation.type : 'portrait-primary').catch(() => {});
      }
    } catch (_) {}
  }
}

function syncMobileSystemSettingsUI() {
  if (els.autoRotateToggle) {
    els.autoRotateToggle.textContent = state.autoRotate ? '开' : '关';
    els.autoRotateToggle.className = state.autoRotate
      ? 'pill-btn text-[11px] px-2.5 py-1 rounded-lg bg-cyan-500/20 text-cyan-200 border border-cyan-400/40 whitespace-nowrap cursor-pointer'
      : 'pill-btn text-[11px] px-2.5 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
  }
  if (els.bgAutoPauseToggle) {
    els.bgAutoPauseToggle.textContent = state.autoPauseOnBackground ? '开' : '关';
    els.bgAutoPauseToggle.className = state.autoPauseOnBackground
      ? 'pill-btn text-[11px] px-2.5 py-1 rounded-lg bg-cyan-500/20 text-cyan-200 border border-cyan-400/40 whitespace-nowrap cursor-pointer'
      : 'pill-btn text-[11px] px-2.5 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
  }
  const ab = getAndroidBridge();
  if (els.batteryOptRow) {
    const show = !!ab;
    els.batteryOptRow.classList.toggle('hidden', !show);
    els.batteryOptRow.classList.toggle('flex', show);
    if (show && typeof ab.isIgnoringBatteryOptimizations === 'function') {
      try {
        const ignored = !!ab.isIgnoringBatteryOptimizations();
        if (els.batteryOptDesc) {
          els.batteryOptDesc.textContent = ignored
            ? '已开启系统电池优化白名单，锁屏/后台解析更稳固'
            : '建议开启，防止锁屏或切去其他 App 时 4060 传输被系统休眠';
        }
        if (els.batteryOptBtn) {
          els.batteryOptBtn.textContent = ignored ? '已开启' : '去设置';
        }
      } catch (_) {}
    }
  }
}

function syncMediaSession() {
  const title = decodeDisplayTitle(state.title || 'AeroStage 3D');
  const artist = `${state.bpm} BPM · ${state.shortModeBadge || '9乐器演奏台'}`;
  if ('mediaSession' in navigator) {
    try {
      if (typeof MediaMetadata !== 'undefined') {
        navigator.mediaSession.metadata = new MediaMetadata({
          title,
          artist,
          album: state.fullModeBadge || 'AeroStage 3D'
        });
      }
      navigator.mediaSession.playbackState = state.playing ? 'playing' : 'paused';
      if (typeof navigator.mediaSession.setPositionState === 'function' && state.duration > 0) {
        navigator.mediaSession.setPositionState({
          duration: state.duration,
          playbackRate: state.playbackRate || 1.0,
          position: Math.max(0, Math.min(state.duration, state.currentTime))
        });
      }
    } catch (_) {}
  }
  const ab = getAndroidBridge();
  if (ab && typeof ab.updateMediaNotification === 'function') {
    try { ab.updateMediaNotification(title, artist, !!state.playing); } catch (_) {}
  }
}

const ANALYZE_STAGE_META = [
  { label: '步骤 1/5 · 准备与上传', min: 0, max: 14 },
  { label: '步骤 2/5 · AI 6轨分离', min: 14, max: 46 },
  { label: '步骤 3/5 · 多乐器高精扒谱', min: 46, max: 79 },
  { label: '步骤 4/5 · 乐理网格精修', min: 79, max: 91 },
  { label: '步骤 5/5 · 回传与解码加载', min: 91, max: 100 }
];

let analyzeTimerId = null;
let analyzeStartMs = 0;
let analyzeLastTickMs = 0;
let analyzeCurPct = 0;
let analyzeStepPctVal = 0;
let analyzeCurStage = 0;

function inferAnalyzeStageAndStep(pct, desc) {
  const s = String(desc || '');
  let stage = 0;
  if (/阶段\s*1|RoFormer|htdemucs|分离|HPSS|频谱分轨/.test(s)) stage = 1;
  else if (/阶段\s*2|扒谱|转录|钢琴|吉他|贝斯|人声|DrumSep|鼓件|RipX/.test(s)) stage = 2;
  else if (/阶段\s*3|节拍|BPM|量化|调性|去重|乐理/.test(s)) stage = 3;
  else if (/阶段\s*4|回传|解码|缓存|封装|提交|完成|母带|SoundFont/.test(s)) stage = 4;
  else if (pct >= 90) stage = 4;
  else if (pct >= 79) stage = 3;
  else if (pct >= 46) stage = 2;
  else if (pct >= 14) stage = 1;
  else stage = 0;

  // Prefer explicit sub-progress from backend text like "(39%)" or "14/36" or "(3/6)"
  let stepPct = null;
  const pctMatch = s.match(/\((\d{1,3})%\)/);
  if (pctMatch) {
    stepPct = Math.max(0, Math.min(100, parseInt(pctMatch[1], 10)));
  } else {
    const fracMatch = s.match(/(?:分块|第|\()\s*(\d+)\s*\/\s*(\d+)/);
    if (fracMatch) {
      const a = parseInt(fracMatch[1], 10);
      const b = parseInt(fracMatch[2], 10);
      if (b > 1 && a <= b && !/阶段\s*\d+\s*\/\s*4/.test(fracMatch[0])) {
        stepPct = Math.round((a / b) * 100);
      }
    }
  }
  if (stepPct === null) {
    const meta = ANALYZE_STAGE_META[stage];
    const span = Math.max(1, meta.max - meta.min);
    stepPct = Math.max(5, Math.min(99, Math.round(((pct - meta.min) / span) * 100)));
  }
  if (pct >= 100) stepPct = 100;
  return { stage, stepPct };
}

function renderAnalyzeStagePills(activeStage) {
  if (!els.analyzeStages) return;
  const pills = els.analyzeStages.querySelectorAll('[data-stage]');
  pills.forEach((el) => {
    const idx = parseInt(el.getAttribute('data-stage'), 10);
    if (idx < activeStage) {
      el.className = 'rounded-lg py-1 px-1 bg-emerald-500/20 border border-emerald-400/45 text-emerald-200 truncate';
    } else if (idx === activeStage) {
      el.className = 'rounded-lg py-1 px-1 bg-cyan-500/25 border border-cyan-400/70 text-cyan-100 font-semibold truncate animate-pulse';
    } else {
      el.className = 'rounded-lg py-1 px-1 bg-slate-900/90 border border-slate-800 text-slate-500 truncate';
    }
  });
}

function updateAnalyzeProgress(pct, desc = null) {
  const safePct = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
  analyzeCurPct = safePct;
  analyzeLastTickMs = performance.now();
  if (desc !== null && desc !== undefined && els.analyzeDesc) {
    els.analyzeDesc.textContent = String(desc);
  }
  const curDesc = els.analyzeDesc ? els.analyzeDesc.textContent : '';
  const { stage, stepPct } = inferAnalyzeStageAndStep(safePct, curDesc);
  analyzeCurStage = stage;
  analyzeStepPctVal = stepPct;

  if (els.analyzeBar) els.analyzeBar.style.width = `${safePct}%`;
  if (els.analyzePct) els.analyzePct.textContent = `${safePct}%`;
  if (els.analyzeOverallSub) els.analyzeOverallSub.textContent = `${safePct}%`;
  if (els.analyzeStepLabel) els.analyzeStepLabel.textContent = ANALYZE_STAGE_META[stage].label;
  if (els.analyzeStepPct) els.analyzeStepPct.textContent = `${stepPct}%`;
  if (els.analyzeStepBar) els.analyzeStepBar.style.width = `${stepPct}%`;
  renderAnalyzeStagePills(stage);
}

function showAnalyzeOverlay(title, desc, pct = 8) {
  els.analyzeOverlay.classList.remove('hidden');
  els.analyzeOverlay.classList.add('flex');
  els.analyzeTitle.textContent = title;
  analyzeStartMs = performance.now();
  analyzeLastTickMs = analyzeStartMs;
  if (els.analyzeElapsed) els.analyzeElapsed.textContent = '已用 0:00';
  if (els.analyzeHeartbeat) els.analyzeHeartbeat.textContent = '实时运行中';
  updateAnalyzeProgress(pct, desc);

  if (analyzeTimerId) clearInterval(analyzeTimerId);
  let dotPhase = 0;
  analyzeTimerId = setInterval(() => {
    const now = performance.now();
    const sec = Math.max(0, Math.floor((now - analyzeStartMs) / 1000));
    const m = Math.floor(sec / 60);
    const r = sec % 60;
    if (els.analyzeElapsed) {
      els.analyzeElapsed.textContent = `已用 ${m}:${r < 10 ? '0' : ''}${r}`;
    }
    dotPhase = (dotPhase + 1) % 4;
    if (els.analyzeHeartbeat) {
      els.analyzeHeartbeat.textContent = `实时运行中${'.'.repeat(dotPhase)}`;
    }
    // Smooth asymptotic sub-step crawl during long blocking GPU/render ops so it never looks frozen
    if (now - analyzeLastTickMs > 1400 && analyzeStepPctVal < 93 && analyzeCurPct < 99) {
      analyzeStepPctVal = Math.min(93, analyzeStepPctVal + Math.max(0.4, (94 - analyzeStepPctVal) * 0.045));
      const shown = Math.round(analyzeStepPctVal);
      if (els.analyzeStepPct) els.analyzeStepPct.textContent = `${shown}%`;
      if (els.analyzeStepBar) els.analyzeStepBar.style.width = `${shown}%`;
    }
  }, 450);
}

function hideAnalyzeOverlay() {
  if (analyzeTimerId) {
    clearInterval(analyzeTimerId);
    analyzeTimerId = null;
  }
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

function syncRipxSelectionUI(sel) {
  if (!els.ripxNoteActions) return;
  if (!sel || !sel.note) {
    els.ripxNoteActions.classList.add('hidden');
    els.ripxNoteActions.classList.remove('flex');
    if (els.ripxHintText) els.ripxHintText.classList.remove('hidden');
    return;
  }
  const inst = INSTRUMENTS.find((i) => i.id === sel.instId);
  const name = inst ? inst.name : sel.instId;
  els.ripxSelLabel.textContent = `${name} · ${midiToName(sel.note.midi)} (${formatTime(sel.note.time)})`;
  els.ripxNoteActions.classList.remove('hidden');
  els.ripxNoteActions.classList.add('flex');
  if (els.ripxHintText) els.ripxHintText.classList.add('hidden');
}

const ripxView = new RipxRibbonView(
  {
    canvas: els.ripxCanvas,
    wrap: els.ripxCanvasWrap,
    layersList: els.ripxLayersList,
    zoomXSlider: els.ripxZoomXSlider,
    zoomXLabel: els.ripxZoomXLabel,
    zoomYSlider: els.ripxZoomYSlider,
    followToggle: els.ripxFollowToggle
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
    },
    onResetMuteSolo: () => {
      state.solo = null;
      for (const inst of INSTRUMENTS) state.mute[inst.id] = false;
      state.drumSubMute = { kick: false, snare: false, hihat: false, drums_other: false };
      syncTrackButtonsUI();
    },
    onToggleDrumSubMute: async (piece) => {
      await ensureDrumSubStemsLoaded();
      state.drumSubMute[piece] = !state.drumSubMute[piece];
      if (state.solo === `drum:${piece}` && state.drumSubMute[piece]) state.solo = null;
      syncTrackButtonsUI();
    },
    onToggleDrumSubSolo: async (piece) => {
      await ensureDrumSubStemsLoaded();
      const tag = `drum:${piece}`;
      state.solo = state.solo === tag ? null : tag;
      if (state.solo === tag) {
        state.mute.drums = false;
        state.drumSubMute[piece] = false;
      }
      syncTrackButtonsUI();
    },
    onDragPitchShift: (deltaSemitones) => {
      applyRipxHarmonicEdit('shift', deltaSemitones);
    },
    onPlayPianoKey: (midi) => {
      audio.playPiano(midi, 0.55, 0.85 * (state.volumes.piano ?? 1.0));
    },
    onAuditionNote: (instId, note) => {
      audio.auditionNoteFromStem(instId, note);
    },
    onSelectNote: (sel) => syncRipxSelectionUI(sel)
  }
);

// =============================================================================
// 4. DYNAMIC 9-INSTRUMENT MIXER PILLS & VOLUME SLIDERS
// =============================================================================
const leds = {};

const SHARED_OTHER_TRACKS = new Set(['strings', 'brass', 'woodwind', 'synth']);

const TRACK_GM_CHOICES = {
  piano: [
    [0, '大钢琴 (GM0)'], [1, '亮钢琴 (GM1)'], [4, '电钢琴 (GM4)'], [6, '羽管键琴 (GM6)']
  ],
  guitar: [
    [29, '过载电吉他 (GM29)'], [30, '失真电吉他 (GM30)'], [27, '清音电吉他 (GM27)'],
    [25, '钢弦木吉他 (GM25)'], [24, '尼龙木吉他 (GM24)']
  ],
  bass: [
    [33, '指弹电贝斯 (GM33)'], [34, '拨片贝斯 (GM34)'], [38, '合成/失真贝斯 (GM38)'], [32, '原声贝斯 (GM32)']
  ],
  vocals: [
    [52, '人声合唱 Aahs (GM52)'], [53, '人声 Oohs (GM53)'], [54, '合成人声 (GM54)'], [73, '长笛代唱 (GM73)']
  ],
  strings: [
    [48, '弦乐群奏 (GM48)'], [49, '柔缓弦乐 (GM49)'], [89, '温暖合成垫 (GM89)'],
    [18, '摇滚风琴 (GM18)'], [81, '锯齿主音 (GM81)']
  ],
  brass: [
    [61, '铜管群奏 (GM61)'], [56, '小号 (GM56)'], [62, '合成铜管 (GM62)']
  ],
  woodwind: [
    [73, '长笛 (GM73)'], [71, '单簧管 (GM71)'], [68, '双簧管 (GM68)']
  ],
  synth: [
    [81, '锯齿主音 (GM81)'], [80, '方波主音 (GM80)'], [89, '温暖合成垫 (GM89)'],
    [18, '摇滚风琴 (GM18)'], [48, '弦乐群奏 (GM48)'], [30, '失真电吉他 (GM30)']
  ],
  drums: [[0, 'GM 标准鼓组']]
};

function syncTrackSourceSelectsUI() {
  if (!els.volumeSlidersGrid) return;
  const hasStems = state.sourceMode === 'tauriStems';
  els.volumeSlidersGrid.querySelectorAll('[data-track-source]').forEach((sel) => {
    const id = sel.getAttribute('data-track-source');
    const stemOpt = sel.querySelector('option[value="stem"]');
    if (stemOpt) stemOpt.disabled = !hasStems;
    const eff = audio.getEffectiveTrackSource(id, state);
    sel.value = hasStems ? (state.trackSources[id] || eff) : (eff === 'stem' ? 'synth' : eff);
  });
  els.volumeSlidersGrid.querySelectorAll('[data-track-prog]').forEach((sel) => {
    const id = sel.getAttribute('data-track-prog');
    if (state.trackPrograms[id] !== undefined) sel.value = String(state.trackPrograms[id]);
  });
}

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
      if (btn.disabled) return;
      if (e.shiftKey) {
        state.solo = state.solo === inst.id ? null : inst.id;
      } else {
        state.mute[inst.id] = !state.mute[inst.id];
        if (state.solo === inst.id && state.mute[inst.id]) state.solo = null;
      }
      syncTrackButtonsUI();
    });
    btn.addEventListener('dblclick', () => {
      if (btn.disabled) return;
      state.solo = state.solo === inst.id ? null : inst.id;
      if (state.solo === inst.id) state.mute[inst.id] = false;
      syncTrackButtonsUI();
      showToast(state.solo ? `独奏模式：${inst.name}` : '已退出独奏模式');
    });

    // Settings drawer per-track source + GM timbre + volume control row
    const gmOpts = (TRACK_GM_CHOICES[inst.id] || [[0, '默认']])
      .map(([p, name]) => `<option value="${p}"${state.trackPrograms[inst.id] === p ? ' selected' : ''}>${name}</option>`)
      .join('');
    const sharedBadge = SHARED_OTHER_TRACKS.has(inst.id)
      ? '<span class="text-[9px] px-1 py-0.5 rounded bg-slate-800 text-slate-400 shrink-0" title="AI 6轨分离下弦乐/铜管/木管/合成器共用同一条 other 物理原声，不会重复叠加">共享other</span>'
      : '';
    const row = document.createElement('div');
    row.className = 'flex flex-wrap items-center gap-1.5 bg-slate-900/70 rounded-xl px-2.5 py-1.5 border border-slate-800';
    row.innerHTML = `
      <div class="flex items-center gap-1.5 min-w-[76px]">
        <span class="w-2.5 h-2.5 rounded-full shrink-0" style="background:${inst.color}"></span>
        <span class="text-slate-200 font-medium">${inst.name}</span>
        ${sharedBadge}
      </div>
      <select data-track-source="${inst.id}" class="bg-slate-950/90 text-slate-200 rounded-lg px-1.5 py-0.5 border border-slate-700 text-[10px] cursor-pointer" title="选择该轨音源（仅播所选来源，不叠加）">
        <option value="stem">原声分轨</option>
        <option value="sf2">SF2 采样</option>
        <option value="synth">轻量合成</option>
      </select>
      <select data-track-prog="${inst.id}" class="bg-slate-950/90 text-slate-300 rounded-lg px-1.5 py-0.5 border border-slate-700 text-[10px] cursor-pointer max-w-[125px]${inst.id === 'drums' ? ' opacity-60' : ''}" ${inst.id === 'drums' ? 'disabled' : ''} title="选择该轨 SF2 / MIDI 乐器音色">
        ${gmOpts}
      </select>
      <div class="flex items-center gap-1.5 flex-1 min-w-[90px]">
        <input type="range" min="0" max="150" step="5" value="100" data-vol-inst="${inst.id}" class="vol-slider flex-1 cursor-pointer" />
        <span data-vol-label="${inst.id}" class="font-mono text-[10px] text-slate-400 w-8 text-right">100%</span>
      </div>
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

  els.volumeSlidersGrid.querySelectorAll('[data-track-source]').forEach((sel) => {
    sel.addEventListener('change', async (e) => {
      const id = sel.getAttribute('data-track-source');
      const val = e.target.value;
      if (val === 'stem' && state.sourceMode !== 'tauriStems') {
        sel.value = state.trackSources[id] || 'synth';
        showToast('当前曲目没有 AI 原声分轨，仅支持 SF2 或轻量合成');
        return;
      }
      state.trackSources[id] = val;
      if (val === 'sf2') {
        await ensureRustySynthSf2Tracks([id], false);
      }
      audio.updateLiveStemGains(state);
      updateMixModeUI();
      if (state.playing) {
        const cur = getAuthoritativeSongTime();
        const anchor = audio.startExternal(state.sourceMode, cur, state.playbackRate, state, els.hiddenVideo);
        audioScheduler.start(cur, state.playbackRate, anchor);
      }
    });
  });

  els.volumeSlidersGrid.querySelectorAll('[data-track-prog]').forEach((sel) => {
    sel.addEventListener('change', async (e) => {
      const id = sel.getAttribute('data-track-prog');
      const prog = parseInt(e.target.value, 10);
      if (!Number.isFinite(prog)) return;
      state.trackPrograms[id] = prog;
      if (id === 'guitar') {
        state.guitarTone = prog === 27 ? 'clean' : (prog === 30 ? 'high_gain' : 'crunch');
        audio.setGuitarTone(state.guitarTone);
        if (els.guitarToneSelect) els.guitarToneSelect.value = state.guitarTone;
      } else if (id === 'bass') {
        state.bassTone = prog === 34 ? 'picked' : (prog === 38 ? 'drive' : 'finger');
        audio.setBassTone(state.bassTone);
        if (els.bassToneSelect) els.bassToneSelect.value = state.bassTone;
      }
      saveEngineConfig();
      await invalidateAndRefreshSf2Tracks([id], false);
    });
  });

  syncTrackSourceSelectsUI();
}

function syncTrackButtonsUI() {
  const isAiStemMode = state.sourceMode === 'tauriStems' && state.mixMode !== 'synth';
  els.instPillsWrap.querySelectorAll('.inst-toggle').forEach((btn) => {
    const id = btn.getAttribute('data-inst');
    const isEmpty = isAiStemMode && (!state.notes[id] || state.notes[id].length === 0);
    btn.disabled = isEmpty;
    if (isEmpty) {
      btn.style.opacity = '0.22';
      btn.style.outline = 'none';
      btn.style.cursor = 'not-allowed';
      btn.title = '空轨（0 音符）';
    } else {
      const audible = isTrackAudible(id);
      btn.style.opacity = audible ? '1' : '0.32';
      btn.style.outline = state.solo === id ? '2px solid #fbbf24' : 'none';
      btn.style.cursor = 'pointer';
    }
  });
  daw2d.syncHeaderButtons();
  ripxView.syncLayersPanel();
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

function syncMasterVolumeUI() {
  const pct = Math.round((state.masterVolume ?? 0.82) * 100);
  const effectivePct = state.masterMuted ? 0 : pct;
  if (els.masterVolSlider) els.masterVolSlider.value = String(effectivePct);
  if (els.masterVolLabel) els.masterVolLabel.textContent = `${effectivePct}%`;
  if (els.settingsMasterVolSlider) els.settingsMasterVolSlider.value = String(effectivePct);
  if (els.settingsMasterVolLabel) els.settingsMasterVolLabel.textContent = `${effectivePct}%`;
  const muted = state.masterMuted || pct <= 0;
  if (els.iconVolOn) els.iconVolOn.classList.toggle('hidden', muted);
  if (els.iconVolOff) els.iconVolOff.classList.toggle('hidden', !muted);
}

function updateMixModeUI() {
  const show = state.sourceMode === 'tauriStems';
  els.mixModeBtn.classList.toggle('hidden', !show);
  if (!show) return;
  const srcs = new Set(INSTRUMENTS.map((i) => audio.getEffectiveTrackSource(i.id, state)));
  if (srcs.size > 1) {
    els.mixModeBtn.textContent = '逐轨混搭';
    return;
  }
  const only = srcs.values().next().value;
  if (only === 'stem') els.mixModeBtn.textContent = 'AI原声分轨';
  else if (only === 'sf2') els.mixModeBtn.textContent = (audio.sf2StemBuffers || audio.hasActiveSf2()) ? 'SF2采样音源' : '轻量合成(回退)';
  else els.mixModeBtn.textContent = '内置轻量合成';
}

function getAuthoritativeSongTime() {
  if (!state.playing) return state.currentTime;
  if (state.sourceMode === 'videoStream' && els.hiddenVideo) {
    return els.hiddenVideo.currentTime || 0;
  }
  if (state.sourceMode === 'audioBuffer') {
    return audio.getExternalPlaybackTime(state.sourceMode, els.hiddenVideo, state.currentTime);
  }
  return audioScheduler.getCurrentSongTime();
}

const audioScheduler = new AudioClockScheduler({
  getNowSec: () => audio.ensureCtx().currentTime,
  getState: () => state,
  isTrackNoteScheduled: (instId, st) => audio.shouldScheduleNoteForTrack(instId, st),
  scheduleNoteAt: (instId, note, whenSec, rate) => {
    if (instId === 'drums') {
      const piece = note.type === 'kick' ? 'kick' : (note.type === 'snare' ? 'snare' : 'hihat');
      if (state.drumSubMute && state.drumSubMute[piece]) return;
      if (typeof state.solo === 'string' && state.solo.startsWith('drum:') && state.solo !== `drum:${piece}`) return;
    }
    const effSrc = audio.getEffectiveTrackSource(instId, state);
    const gainScale = (effSrc === 'stem' && state.mixMode === 'hybrid') ? 0.38 : 1.0;
    const vol = (state.volumes[instId] ?? 1.0) * gainScale;
    audio.playNoteAt(instId, note, vol, whenSec, rate, {
      forceBuiltinSynth: effSrc === 'synth',
      program: state.trackPrograms[instId]
    });
  },
  stopAllVoices: () => audio.stopAllSynthVoices(),
  onLoopWrap: (targetA) => seekTo(targetA),
  onSongEnded: () => {
    state.currentTime = state.duration;
    pausePlayback();
  }
});

function cloneTrackNotes(notesMap) {
  const out = createEmptyNotes();
  for (const inst of INSTRUMENTS) {
    out[inst.id] = (notesMap[inst.id] || []).map((n) => {
      const copy = Object.assign({}, n);
      if (Array.isArray(n.pitch_curve)) copy.pitch_curve = n.pitch_curve.map((pt) => pt.slice());
      if (Array.isArray(n.amplitude_envelope)) copy.amplitude_envelope = n.amplitude_envelope.map((pt) => pt.slice());
      return copy;
    });
  }
  return out;
}

function quantizeTrackNotesFromRaw(rawMap, bpm, beatOffset, strength) {
  const q = Math.max(0, Math.min(1, Number(strength) || 0));
  if (q <= 0.001) return cloneTrackNotes(rawMap);
  const stepSec = 60.0 / Math.max(40, Math.min(240, Number(bpm) || 120)) / 4.0; // 1/16th grid
  const offset = Number(beatOffset) || 0;
  const snap = (t) => {
    const k = Math.round((t - offset) / stepSec);
    const gridT = Math.max(0, offset + k * stepSec);
    return t + (gridT - t) * q;
  };
  const out = createEmptyNotes();
  for (const inst of INSTRUMENTS) {
    const isDrum = inst.id === 'drums';
    const minDur = inst.id === 'piano' ? 0.04 : 0.065;
    out[inst.id] = (rawMap[inst.id] || []).map((n) => {
      const copy = Object.assign({}, n);
      const t0 = Math.max(0, snap(Number(n.time) || 0));
      copy.time = Number(t0.toFixed(4));
      if (!isDrum) {
        const end0 = (Number(n.time) || 0) + Math.max(minDur, Number(n.duration) || 0.2);
        const end1 = Math.max(t0 + minDur, snap(end0));
        copy.duration = Number((end1 - t0).toFixed(4));
      }
      if (Array.isArray(n.pitch_curve)) copy.pitch_curve = n.pitch_curve.map((pt) => pt.slice());
      if (Array.isArray(n.amplitude_envelope)) copy.amplitude_envelope = n.amplitude_envelope.map((pt) => pt.slice());
      return copy;
    }).sort((a, b) => a.time - b.time);
  }
  return out;
}

async function applyQuantizeToActiveSong(silent = false) {
  state.notes = quantizeTrackNotesFromRaw(state.rawNotes, state.bpm, state.beatOffset, state.quantizeStrength);
  resetPlayedFlags(state.currentTime);
  audioScheduler.resetCursors(state.currentTime);
  ripxView.clearSelection();
  ripxView.syncLayersPanel();
  const sf2Ids = INSTRUMENTS.map((i) => i.id).filter((id) => audio.getEffectiveTrackSource(id, state) === 'sf2');
  if (sf2Ids.length > 0) {
    await invalidateAndRefreshSf2Tracks(sf2Ids, true);
  }
  if (!silent) {
    const pct = Math.round(state.quantizeStrength * 100);
    showToast(pct <= 0 ? '已切换至「忠实还原」（0% 量化，原始演奏时间）' : `已切换至「整理乐谱」（${pct}% 1/16 量化，可随时无损还原）`);
  }
}

function pausePlayback() {
  if (!state.playing) return;
  state.currentTime = getAuthoritativeSongTime();
  state.playing = false;
  audioScheduler.stop(true);
  audio.stopAllExternal(els.hiddenVideo);
  updatePlayButtonUI();
  syncMediaSession();
}

function startPlayback() {
  audio.ensureCtx();
  if (state.playing) return;
  if (state.currentTime >= state.duration - 0.1) {
    state.currentTime = 0;
    resetPlayedFlags(0);
  }
  state.playing = true;
  const anchor = audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
  audioScheduler.start(state.currentTime, state.playbackRate, anchor);
  updatePlayButtonUI();
  syncMediaSession();
}

function togglePlay() {
  if (state.playing) pausePlayback();
  else startPlayback();
}

function seekTo(sec) {
  state.currentTime = Math.max(0, Math.min(state.duration, sec));
  resetPlayedFlags(state.currentTime);
  if (state.playing) {
    audioScheduler.stop(true);
    const anchor = audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
    audioScheduler.start(state.currentTime, state.playbackRate, anchor);
  } else {
    audioScheduler.seek(state.currentTime, false);
  }
  els.seekSlider.value = state.currentTime;
  els.timeCurrent.textContent = formatTime(state.currentTime);
  syncMediaSession();
}

function applyLoadedSong({ notes, duration, bpm, beatOffset = 0, title, sourceMode, badgeText }) {
  state.playing = false;
  audioScheduler.stop(true);
  audio.stopAllExternal(els.hiddenVideo);
  audio.releaseSf2StemBuffers();
  state.sf2TrackCacheKeys = {};
  state.sourceMode = sourceMode;
  state.loopA = null;
  state.loopB = null;
  updateLoopUI();

  for (const inst of INSTRUMENTS) {
    const arr = (notes[inst.id] || []).slice();
    arr.sort((a, b) => a.time - b.time);
    state.rawNotes[inst.id] = arr;
  }
  state.duration = Math.max(1, duration || 20);
  state.bpm = Math.round(bpm || 120);
  state.beatOffset = Number(beatOffset) || 0;
  state.notes = quantizeTrackNotesFromRaw(state.rawNotes, state.bpm, state.beatOffset, state.quantizeStrength);

  // Default single source per track (never double-stacks stem + synth!)
  const defaultSrc = sourceMode === 'tauriStems'
    ? (state.mixMode === 'synth' ? 'sf2' : 'stem')
    : (state.sf2Selection === 'builtin_synth' ? 'synth' : 'sf2');
  for (const inst of INSTRUMENTS) {
    state.trackSources[inst.id] = defaultSrc;
  }

  state.title = decodeDisplayTitle(title || '本地曲目');
  state.fullModeBadge = badgeText || '内置轻量合成';
  state.shortModeBadge = makeShortModeBadge(state.fullModeBadge);
  state.currentTime = 0;
  state.daw.scrollX = 0;
  state.ripx.scrollX = 0;
  resetPlayedFlags(0);
  audioScheduler.resetCursors(0);
  ripxView.autoCenterPitch();
  ripxView.clearSelection();
  syncTrackButtonsUI();
  syncTrackSourceSelectsUI();

  els.seekSlider.max = state.duration;
  els.seekSlider.value = 0;
  els.timeCurrent.textContent = '0:00';
  els.timeTotal.textContent = formatTime(state.duration);
  els.bpmBadge.textContent = `${state.bpm} BPM`;
  els.chordBadge.textContent = '--';
  renderModeBadge();
  updateMixModeUI();
  updatePlayButtonUI();
  syncMediaSession();
  if (typeof syncSoundFontForCurrentSong === 'function') {
    void syncSoundFontForCurrentSong(true);
  }
}

function rebuildSongSelectDropdown() {
  const sel = els.songSelect;
  if (!sel) return;
  sel.innerHTML = '';

  const cachedHashes = new Set((state.cachedSongs || []).map((s) => s.song_hash));
  const hasUserSongs = (state.cachedSongs && state.cachedSongs.length > 0)
    || (state.sessionSongs && state.sessionSongs.length > 0);

  if (hasUserSongs) {
    const grpUser = document.createElement('optgroup');
    grpUser.label = '已导入 / 离线缓存曲目';

    for (const s of state.cachedSongs || []) {
      const opt = document.createElement('option');
      opt.value = `cache:${s.song_hash}`;
      const isGpu = (s.mode || '').startsWith('remote');
      const tag = isGpu ? '4060 GPU' : (s.mode === 'htdemucs_6s' ? 'AI 6轨' : 'DSP 6轨');
      opt.textContent = `${isGpu ? '⚡' : '♪'} ${decodeDisplayTitle(s.title)} (${tag})`;
      grpUser.appendChild(opt);
    }

    for (const item of state.sessionSongs || []) {
      if (item.songHash && cachedHashes.has(item.songHash)) continue;
      const opt = document.createElement('option');
      opt.value = `session:${item.id}`;
      opt.textContent = `♫ ${decodeDisplayTitle(item.title)} (${item.shortTag || '已导入'})`;
      grpUser.appendChild(opt);
    }

    if (grpUser.children.length > 0) {
      sel.appendChild(grpUser);
    }
  }

  const grpDemo = document.createElement('optgroup');
  grpDemo.label = '内置演示曲目 (9乐器)';
  for (const d of DEMO_SONGS) {
    const opt = document.createElement('option');
    opt.value = `demo:${d.id}`;
    opt.textContent = d.label;
    grpDemo.appendChild(opt);
  }
  sel.appendChild(grpDemo);

  if (state.activeSongKey && Array.from(sel.options).some((o) => o.value === state.activeSongKey)) {
    sel.value = state.activeSongKey;
  }
}

function registerSessionSong({ title, shortTag, notes, duration, bpm, sourceMode, badgeText, audioBuffer = null, stemBuffers = null }) {
  const id = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  // Clone note arrays so re-selecting later resets cleanly
  const clonedNotes = {};
  for (const inst of INSTRUMENTS) {
    clonedNotes[inst.id] = (notes[inst.id] || []).map((n) => ({ ...n, played: false }));
  }
  // Deduplicate by title + shortTag to keep dropdown clean
  state.sessionSongs = state.sessionSongs.filter((s) => !(s.title === title && s.shortTag === shortTag));
  state.sessionSongs.unshift({
    id,
    title,
    shortTag,
    notes: clonedNotes,
    duration,
    bpm,
    sourceMode,
    badgeText,
    audioBuffer,
    stemBuffers
  });
  if (state.sessionSongs.length > 20) state.sessionSongs.length = 20;
  state.activeSongKey = `session:${id}`;
  rebuildSongSelectDropdown();
}

let activeSongLoadToken = 0;
let pendingSongLoads = 0;

function loadDemo(id) {
  activeSongLoadToken++;
  state.activeSongHash = null;
  state.ripxPartials = [];
  state.hasDrumSubStems = false;
  state.pendingDrumStemPaths = null;
  state.drumSubStemsLoaded = false;
  state.drumSubMute = { kick: false, snare: false, hihat: false, drums_other: false };
  audio.releaseAudioBuffers(els.hiddenVideo);
  const song = buildDemoSong(id);
  const titleMap = {
    cyber_rock: '霓虹赛博摇滚',
    moonlight_fusion: '月光交响电音',
    brass_jazz_symphony: '爵士铜管大乐队'
  };
  state.activeSongKey = `demo:${id}`;
  applyLoadedSong({
    notes: song,
    duration: song.duration,
    bpm: song.bpm,
    beatOffset: 0,
    title: titleMap[id] || id,
    sourceMode: 'synth',
    badgeText: '内置 9 轨合成'
  });
  rebuildSongSelectDropdown();
}

// =============================================================================
// 6. TAURI 2 NATIVE BRIDGE & BROWSER FALLBACK IMPORT
// =============================================================================
const isTauriApp = typeof window !== 'undefined' && !!window.__TAURI__;

if (isTauriApp && window.__TAURI__.event) {
  window.__TAURI__.event.listen('analysis-progress', (ev) => {
    const { progress, message } = ev.payload || {};
    updateAnalyzeProgress(Math.round((progress || 0) * 100), message || null);
    updateAnalysisKeepAlive(message || '正在后台解析...', progress || 0);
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

let drumSubLoadingPromise = null;

/**
 * On-demand DrumSep sub-stem decoder (Android OOM guard):
 * Only decodes kick/snare/hihat/drums_other sequentially when the user actually mutes/solos
 * an individual drum piece, and immediately releases the redundant summed `drums` buffer!
 */
async function ensureDrumSubStemsLoaded() {
  if (!isTauriApp || state.drumSubStemsLoaded || !state.pendingDrumStemPaths || !audio.stemBuffers) {
    return;
  }
  if (drumSubLoadingPromise) return drumSubLoadingPromise;
  const loadToken = activeSongLoadToken;
  const paths = state.pendingDrumStemPaths;
  const kitEntries = ['kick', 'snare', 'hihat', 'drums_other']
    .filter((k) => paths[k])
    .map((k) => [k, paths[k]]);
  if (kitEntries.length < 3) return;

  drumSubLoadingPromise = (async () => {
    try {
      showToast('正在按需解码 DrumSep 物理鼓件子轨...', 2200);
      const ctx = audio.ensureCtx();
      const decoded = {};
      for (let i = 0; i < kitEntries.length; i++) {
        if (loadToken !== activeSongLoadToken) return;
        const [k, p] = kitEntries[i];
        const url = window.__TAURI__.core.convertFileSrc(p);
        const r = await fetchWithTimeout(url, {}, 25000);
        if (!r.ok) throw new Error(`读取鼓子轨 ${k} 失败`);
        const raw = await r.arrayBuffer();
        if (loadToken !== activeSongLoadToken) return;
        decoded[k] = await ctx.decodeAudioData(raw);
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
      if (loadToken !== activeSongLoadToken || !audio.stemBuffers) return;
      // Drop redundant summed `drums` PCM buffer to keep Android peak RAM low!
      delete audio.stemBuffers.drums;
      Object.assign(audio.stemBuffers, decoded);
      state.drumSubStemsLoaded = true;
      if (state.playing && state.sourceMode === 'tauriStems') {
        audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
      }
    } catch (err) {
      showToast(`鼓件子轨加载失败，继续使用整体鼓轨：${err.message || err}`);
    } finally {
      drumSubLoadingPromise = null;
    }
  })();
  return drumSubLoadingPromise;
}

async function applyTauriAnalysisResult(res, { skipCacheRefresh = false } = {}) {
  const loadToken = ++activeSongLoadToken;

  // Explicitly stop & disconnect old audio and release old stereo PCM stems BEFORE decoding next song!
  state.playing = false;
  state.pendingDrumStemPaths = null;
  state.drumSubStemsLoaded = false;
  audio.releaseAudioBuffers(els.hiddenVideo);
  updatePlayButtonUI();

  const gStrings = selectOpenStringsForNotes(res.guitar || [], 'guitar');
  const bStrings = selectOpenStringsForNotes(res.bass || [], 'bass');
  const notes = {
    piano: (res.piano || []).map((n) => ({ ...n, played: false })),
    guitar: (res.guitar || []).map((n) => ({ ...n, ...assignFret(n.midi, gStrings), played: false })),
    bass: (res.bass || []).map((n) => ({ ...n, ...assignFret(n.midi, bStrings), played: false })),
    vocals: (res.vocals || []).map((n) => ({ ...n, played: false })),
    strings: (res.strings || []).map((n) => ({ ...n, played: false })),
    brass: (res.brass || []).map((n) => ({ ...n, played: false })),
    woodwind: (res.woodwind || []).map((n) => ({ ...n, played: false })),
    synth: (res.synth || []).map((n) => ({ ...n, played: false })),
    drums: (res.drums || []).map((d) => ({ ...d, played: false }))
  };

  // Decode ONLY the 6 base stems SEQUENTIALLY (never Promise.all) to keep Android WebView peak RAM low!
  // DrumSep physical sub-stems (`kick/snare/hihat/drums_other`) are decoded lazily on-demand when clicked.
  const ctx = audio.ensureCtx();
  const drumSubObj = res.drum_stems && typeof res.drum_stems === 'object' ? res.drum_stems : null;
  const drumSubKeys = drumSubObj
    ? ['kick', 'snare', 'hihat', 'drums_other'].filter((k) => drumSubObj[k])
    : [];
  const hasDrumSubs = drumSubKeys.length >= 3;

  const entries = Object.entries(res.stems || {});
  const decodedStems = {};
  for (let i = 0; i < entries.length; i++) {
    if (loadToken !== activeSongLoadToken) return false;
    const [k, p] = entries[i];
    if (!els.analyzeOverlay.classList.contains('hidden')) {
      updateAnalyzeProgress(
        Math.round(68 + ((i + 1) / Math.max(1, entries.length)) * 30),
        `正在顺序解码分轨 (${i + 1}/${entries.length}：${k})...`
      );
    }
    const url = window.__TAURI__.core.convertFileSrc(p);
    const r = await fetchWithTimeout(url, {}, 25000);
    if (loadToken !== activeSongLoadToken) return false;
    if (!r.ok) throw new Error(`分轨音频读取失败 (${k}: HTTP ${r.status})`);
    const rawArr = await r.arrayBuffer();
    if (loadToken !== activeSongLoadToken) return false;
    decodedStems[k] = await ctx.decodeAudioData(rawArr);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  if (loadToken !== activeSongLoadToken) return false;

  audio.stemBuffers = decodedStems;
  audio.audioBuffer = null;
  state.mixMode = 'stems';
  state.hasDrumSubStems = hasDrumSubs;
  state.pendingDrumStemPaths = hasDrumSubs ? drumSubObj : null;
  state.drumSubStemsLoaded = false;
  state.drumSubMute = { kick: false, snare: false, hihat: false, drums_other: false };
  // Strict empty-track partials guard on client side too (covers legacy cached songs)
  const rawPartials = Array.isArray(res.ripx_partials) ? res.ripx_partials : [];
  state.ripxPartials = rawPartials.filter((p) => p && notes[p.inst] && notes[p.inst].length > 0);
  state.ripxPartials.sort((a, b) => a.t - b.t);

  const cleanTitle = decodeDisplayTitle(res.title || '本地曲目');
  const modeLabel = (res.mode || '').startsWith('remote')
    ? `${(res.accelerator || '').startsWith('4060 GPU') ? res.accelerator : `4060 GPU · ${res.accelerator || '云端高精'}`}`
    : (res.mode === 'htdemucs_6s'
      ? `AI 6轨·${res.accelerator || 'ONNX'}`
      : 'Rust 极速DSP 6轨');

  state.activeSongKey = `cache:${res.song_hash}`;
  state.activeSongHash = res.song_hash || null;
  if (res.song_hash) {
    const noteCount = INSTRUMENTS.reduce((acc, inst) => acc + (notes[inst.id] ? notes[inst.id].length : 0), 0);
    state.cachedSongs = [
      {
        song_hash: res.song_hash,
        title: cleanTitle,
        duration: res.duration,
        bpm: res.bpm,
        mode: res.mode,
        accelerator: res.accelerator,
        note_count: noteCount
      },
      ...(state.cachedSongs || []).filter((s) => s.song_hash !== res.song_hash)
    ];
  }

  applyLoadedSong({
    notes,
    duration: res.duration,
    bpm: res.bpm,
    beatOffset: res.beat_offset || 0,
    title: cleanTitle,
    sourceMode: 'tauriStems',
    badgeText: modeLabel
  });
  rebuildSongSelectDropdown();

  if (!skipCacheRefresh) {
    refreshRuntimeAndCacheUI();
  }
  if (ctx.state === 'suspended') {
    await Promise.race([
      ctx.resume().catch(() => {}),
      new Promise((resolve) => setTimeout(resolve, 1200))
    ]);
  }
  if (loadToken !== activeSongLoadToken) return false;
  startPlayback();
  return true;
}

async function loadCachedSongByHash(songHash, fallbackTitle = '缓存曲目') {
  pendingSongLoads++;
  if (els.songSelect) els.songSelect.disabled = true;
  try {
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    showAnalyzeOverlay(`正在加载缓存：${fallbackTitle}`, '正在读取本地 6 轨音频与 9 乐器乐谱...', 35);
    const full = await window.__TAURI__.core.invoke('load_cached_song', { songHash });
    const applied = await applyTauriAnalysisResult(full, { skipCacheRefresh: true });
    if (applied) {
      hideAnalyzeOverlay();
      showToast(`缓存秒开：${full.title || fallbackTitle}`);
    }
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`缓存加载失败：${err}`);
    rebuildSongSelectDropdown();
  } finally {
    pendingSongLoads = Math.max(0, pendingSongLoads - 1);
    if (els.songSelect) els.songSelect.disabled = pendingSongLoads > 0;
  }
}

async function importModelPackFromPath(selectedPath) {
  if (!isTauriApp) {
    showToast('请在桌面或手机客户端导入 .zip 模型压缩包 / .onnx 模型');
    return;
  }
  const baseName = selectedPath.split(/[\\/]/).pop() || selectedPath;
  const isZip = selectedPath.toLowerCase().endsWith('.zip');
  try {
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    showAnalyzeOverlay(
      isZip ? `正在解压导入模型包：${baseName}` : `正在导入 AI 模型：${baseName}`,
      isZip ? '自动提取 htdemucs_6s.onnx / basic_pitch_nmp.onnx 至本地缓存...' : '正在写入本地模型缓存...',
      45
    );
    const report = await window.__TAURI__.core.invoke('import_model_file', { sourcePath: selectedPath });
    els.analyzeBar.style.width = '100%';
    hideAnalyzeOverlay();
    await refreshRuntimeAndCacheUI();
    const listStr = (report && report.imported_files && report.imported_files.length)
      ? report.imported_files.join('、')
      : baseName;
    const mbStr = report && report.total_mb ? `（共 ${Number(report.total_mb).toFixed(1)} MB）` : '';
    showToast(`模型一键导入成功：${listStr}${mbStr}！下次解析自动启用 AI 6轨`, 5200);
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`模型导入失败：${err}`, 5200);
  }
}

// =============================================================================
// 5B. REAL-TIME SOUNDFONT2 (.SF2) DISCOVERY, PLATFORM AUTO-SELECT & IMPORT
// =============================================================================
let sf2LoadSeq = 0;

function pickAutoSoundFont(catalog, notes) {
  if (!catalog || catalog.length === 0) return null;
  const mobile = audio.isMobile;
  if (mobile) {
    // Mobile: prefer built-in/compact SF2 (<= 12 MB) for instant startup & low RAM
    const compact = catalog.find((c) => c.tier === 'compact' || (Number(c.size_mb) > 0 && Number(c.size_mb) <= 12));
    if (compact) return compact;
    return catalog.slice().sort((a, b) => (a.size_mb || 0) - (b.size_mb || 0))[0];
  }

  // Desktop: inspect active song profile to choose the most expressive studio bank!
  const gCount = (notes && notes.guitar ? notes.guitar.length : 0);
  const dCount = (notes && notes.drums ? notes.drums.length : 0);
  const pCount = (notes && notes.piano ? notes.piano.length : 0);
  const isRockHeavy = gCount >= 20 && dCount >= 20 && (state.guitarTone !== 'clean' || gCount >= pCount);

  if (isRockHeavy) {
    const rockBank = catalog.find((c) => c.style === 'rock');
    if (rockBank) return rockBank;
  }
  const studioAllround = catalog.find((c) => c.style === 'allround' || c.file_name.toLowerCase().includes('generaluser'));
  if (studioAllround) return studioAllround;
  const hdOrStudio = catalog.find((c) => c.tier === 'hd' || c.tier === 'studio');
  if (hdOrStudio) return hdOrStudio;
  return catalog[0];
}

function rebuildSf2SelectUI() {
  if (!els.sf2Select) return;
  const prev = state.sf2Selection || 'auto';
  els.sf2Select.innerHTML = '';

  const optAuto = document.createElement('option');
  optAuto.value = 'auto';
  optAuto.textContent = audio.isMobile
    ? '自动选择（优先内置轻量 SF2 · 省内存）'
    : '自动选择（按曲风优选录音室 SF2 音色库）';
  els.sf2Select.appendChild(optAuto);

  for (const entry of state.sf2Catalog) {
    const opt = document.createElement('option');
    opt.value = entry.id;
    const tag = entry.source === 'user' ? '已导入' : (entry.source === 'builtin' ? '手机内置' : '软件内置');
    const mb = entry.size_mb ? ` · ${Number(entry.size_mb).toFixed(1)} MB` : '';
    opt.textContent = `${entry.name} [${tag}${mb}]`;
    els.sf2Select.appendChild(opt);
  }

  const optSynth = document.createElement('option');
  optSynth.value = 'builtin_synth';
  optSynth.textContent = '仅使用内置 WebAudio 物理合成器（零内存）';
  els.sf2Select.appendChild(optSynth);

  const validVals = new Set(Array.from(els.sf2Select.options).map((o) => o.value));
  els.sf2Select.value = validVals.has(prev) ? prev : 'auto';
}

function updateSf2StatusBadge(text, active = false) {
  if (!els.sf2StatusBadge) return;
  els.sf2StatusBadge.textContent = text;
  els.sf2StatusBadge.className = active
    ? 'text-[10px] px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-200 border border-amber-400/35 truncate max-w-[200px]'
    : 'text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 truncate max-w-[200px]';
}

async function discoverAvailableSoundFonts() {
  const merged = [];
  const seenFiles = new Set();

  if (isTauriApp) {
    try {
      const list = await window.__TAURI__.core.invoke('list_soundfonts');
      if (Array.isArray(list)) {
        for (const item of list) {
          const key = String(item.file_name || '').toLowerCase();
          if (key && !seenFiles.has(key)) {
            seenFiles.add(key);
            merged.push(item);
          }
        }
      }
    } catch (_) {}
  }

  // Also check APK / web built-in /soundfonts/manifest.json (Android mobile built-in TimGM6mb!)
  try {
    const resp = await fetch('/soundfonts/manifest.json');
    if (resp.ok) {
      const arr = await resp.json();
      if (Array.isArray(arr)) {
        for (const item of arr) {
          const key = String(item.file_name || '').toLowerCase();
          if (key && !seenFiles.has(key)) {
            seenFiles.add(key);
            merged.push(item);
          }
        }
      }
    }
  } catch (_) {}

  state.sf2Catalog = merged;
  rebuildSf2SelectUI();
  return merged;
}

async function maybeExtractMobileBuiltinSf2() {
  if (!isTauriApp) return;
  try {
    const resp = await fetch('/soundfonts/manifest.json');
    if (!resp.ok) return;
    const arr = await resp.json();
    if (!Array.isArray(arr) || arr.length === 0) return;
    const existing = await window.__TAURI__.core.invoke('list_soundfonts').catch(() => []);
    const existingSet = new Set((existing || []).map((e) => String(e.file_name || '').toLowerCase()));
    const BaseDir = (window.__TAURI__.fs && window.__TAURI__.fs.BaseDirectory)
      || (window.__TAURI__.path && window.__TAURI__.path.BaseDirectory);
    if (!BaseDir || BaseDir.AppData === undefined) return;
    for (const item of arr) {
      const fn = String(item.file_name || '');
      if (!fn || existingSet.has(fn.toLowerCase()) || !item.url) continue;
      const r = await fetch(item.url);
      if (!r.ok) continue;
      const bytes = new Uint8Array(await r.arrayBuffer());
      try {
        await window.__TAURI__.fs.mkdir('soundfonts', { baseDir: BaseDir.AppData, recursive: true });
      } catch (_) {}
      await window.__TAURI__.fs.writeFile(`soundfonts/${fn}`, bytes, { baseDir: BaseDir.AppData });
    }
  } catch (_) {}
}

let sf2RenderSeq = 0;

/**
 * Renders requested tracks via Rust RustySynth with deterministic content-hashed caching,
 * decoding ONLY newly changed tracks into `audio.sf2StemBuffers` while keeping all other
 * tracks untouched. Mute / solo / volume sliders never trigger re-rendering!
 */
async function ensureRustySynthSf2Tracks(instIds, silent = true) {
  if (!isTauriApp || state.sf2Selection === 'builtin_synth') return false;
  const activeMeta = audio.getActiveSf2Meta();
  const sf2Path = activeMeta && activeMeta.path ? activeMeta.path : '';
  if (!sf2Path) return false;

  const wanted = (instIds && instIds.length ? instIds : INSTRUMENTS.map((i) => i.id)).filter((id) => {
    const list = state.notes && state.notes[id];
    return Array.isArray(list) && list.length > 0 && audio.getEffectiveTrackSource(id, state) === 'sf2';
  });
  if (wanted.length === 0) return true;

  const seq = ++sf2RenderSeq;
  const tracksPayload = wanted.map((id) => ({
    inst_id: id,
    program: state.trackPrograms[id] ?? 0,
    duration: state.duration,
    notes: id === 'drums' ? [] : (state.notes[id] || []),
    drums: id === 'drums' ? (state.notes.drums || []) : []
  }));

  try {
    if (!silent) updateSf2StatusBadge(`RustySynth 渲染 ${wanted.length} 轨...`, false);
    const rendered = await window.__TAURI__.core.invoke('render_sf2_tracks', {
      sf2Path,
      tracks: tracksPayload
    });
    if (seq !== sf2RenderSeq) return false;

    const ctx = audio.ensureCtx();
    let decodedCount = 0;
    for (const item of rendered || []) {
      if (state.sf2TrackCacheKeys[item.inst_id] === item.cache_key && audio.hasSf2StemBuffer(item.inst_id)) {
        continue;
      }
      const url = window.__TAURI__.core.convertFileSrc(item.wav_path);
      const resp = await fetch(url);
      if (!resp.ok) continue;
      const buf = await ctx.decodeAudioData(await resp.arrayBuffer());
      if (seq !== sf2RenderSeq) return false;
      audio.setSf2StemBuffer(item.inst_id, buf);
      state.sf2TrackCacheKeys[item.inst_id] = item.cache_key;
      decodedCount++;
    }

    const shortName = (activeMeta.file_name || 'SF2').replace(/\.sf2$/i, '');
    const mb = activeMeta.size_mb ? ` (${Number(activeMeta.size_mb).toFixed(1)}MB)` : '';
    updateSf2StatusBadge(`RustySynth: ${shortName}${mb}`, true);
    updateMixModeUI();
    if (decodedCount > 0 && state.playing) {
      const cur = getAuthoritativeSongTime();
      const anchor = audio.startExternal(state.sourceMode, cur, state.playbackRate, state, els.hiddenVideo);
      audioScheduler.start(cur, state.playbackRate, anchor);
    }
    return true;
  } catch (err) {
    console.warn('[SF2 RustySynth] per-track render failed, keeping lightweight fallback:', err);
    if (!silent) showToast(`SF2 逐轨渲染失败（已自动回退轻量合成）：${err}`, 4000);
    return false;
  }
}

async function invalidateAndRefreshSf2Tracks(instIds, silent = true) {
  for (const id of instIds) {
    delete state.sf2TrackCacheKeys[id];
    audio.releaseSf2StemBuffers(id);
  }
  const activeSf2Ids = instIds.filter((id) => audio.getEffectiveTrackSource(id, state) === 'sf2');
  if (activeSf2Ids.length > 0) {
    await ensureRustySynthSf2Tracks(activeSf2Ids, silent);
  }
}

async function syncSoundFontForCurrentSong(silent = true) {
  const seq = ++sf2LoadSeq;
  if (state.sf2Selection === 'builtin_synth') {
    audio.setUseSf2(false);
    audio.releaseSf2StemBuffers();
    state.sf2TrackCacheKeys = {};
    state.activeSf2Id = null;
    updateSf2StatusBadge('内置轻量合成器（免采样）', false);
    updateMixModeUI();
    return;
  }

  const catalog = state.sf2Catalog || [];
  let chosen = null;
  if (state.sf2Selection === 'auto') {
    chosen = pickAutoSoundFont(catalog, state.notes);
  } else {
    chosen = catalog.find((c) => c.id === state.sf2Selection) || pickAutoSoundFont(catalog, state.notes);
  }

  if (!chosen) {
    audio.setUseSf2(false);
    audio.releaseSf2StemBuffers();
    state.sf2TrackCacheKeys = {};
    state.activeSf2Id = null;
    updateSf2StatusBadge('未装 SF2（内置轻量合成）', false);
    updateMixModeUI();
    return;
  }

  audio.setUseSf2(true);
  const bankChanged = state.activeSf2Id !== chosen.id || !audio.hasActiveSf2();
  if (bankChanged) {
    updateSf2StatusBadge(`正在加载 ${chosen.file_name}...`, false);
    try {
      const fetchUrl = chosen.url
        ? chosen.url
        : (isTauriApp && chosen.path ? window.__TAURI__.core.convertFileSrc(chosen.path) : null);
      if (!fetchUrl) throw new Error('无效的音色库路径');
      const resp = await fetch(fetchUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      if (seq !== sf2LoadSeq) return;
      const info = audio.loadSf2FromArrayBuffer(buf, chosen);
      state.activeSf2Id = chosen.id;
      audio.releaseSf2StemBuffers();
      state.sf2TrackCacheKeys = {};
      const mb = (info.byteLength / 1048576).toFixed(1);
      const shortName = chosen.file_name.replace(/\.sf2$/i, '');
      updateSf2StatusBadge(`SF2: ${shortName} (${mb}MB)`, true);
      updateMixModeUI();
      if (!silent) {
        showToast(`已切换 SF2 音色库：${chosen.name}（${mb} MB · ${info.presetCount} 音色）`, 3800);
      }
    } catch (err) {
      if (seq !== sf2LoadSeq) return;
      console.warn('[SF2] load failed, falling back to built-in lightweight synth:', err);
      audio.setUseSf2(false);
      state.activeSf2Id = null;
      updateSf2StatusBadge('加载失败（已回退轻量合成）', false);
      updateMixModeUI();
      if (!silent) showToast(`SF2 音色库加载失败：${err.message || err}`, 4200);
      return;
    }
  }

  // Trigger RustySynth per-track rendering for any track currently routed to `'sf2'`
  const sf2Ids = INSTRUMENTS.map((i) => i.id).filter((id) => audio.getEffectiveTrackSource(id, state) === 'sf2');
  if (sf2Ids.length > 0 && isTauriApp && chosen.path) {
    await ensureRustySynthSf2Tracks(sf2Ids, silent);
  }
}

async function refreshSoundFontsAndAutoLoad(silent = true) {
  await maybeExtractMobileBuiltinSf2();
  await discoverAvailableSoundFonts();
  await syncSoundFontForCurrentSong(silent);
}

async function importSoundFontPackFromPath(selectedPath) {
  if (!isTauriApp) {
    showToast('请在桌面或手机客户端导入 .sf2 或 .zip 音色库压缩包');
    return;
  }
  const baseName = selectedPath.split(/[\\/]/).pop() || selectedPath;
  const isZip = baseName.toLowerCase().endsWith('.zip');
  try {
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    showAnalyzeOverlay(
      isZip ? `正在解压导入 SF2 音色包：${baseName}` : `正在导入 SF2 音色库：${baseName}`,
      '校验 SoundFont2 文件头并写入本地音色库目录...',
      45
    );
    const report = await window.__TAURI__.core.invoke('import_soundfont_pack', { filePath: selectedPath });
    els.analyzeBar.style.width = '100%';
    hideAnalyzeOverlay();
    state.sf2Selection = 'auto';
    saveEngineConfig();
    await refreshSoundFontsAndAutoLoad(false);
    const listStr = (report && report.imported_files && report.imported_files.length)
      ? report.imported_files.join('、')
      : baseName;
    const mbStr = report && report.total_mb ? `（${Number(report.total_mb).toFixed(1)} MB）` : '';
    showToast(`SF2 音色库导入成功：${listStr}${mbStr}，已自动启用！`, 4800);
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`SF2 导入失败：${err}`, 4800);
  }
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

// =============================================================================
// 6B. REMOTE RTX 4060 GPU HIGH-PRECISION ENGINE + ATOMIC OFFLINE CACHE SYNC
// =============================================================================
let pendingRemoteFallbackAction = null;

function normalizeRemoteUrl(raw) {
  let u = (raw || '').trim().replace(/\/+$/, '');
  if (!u) return '';
  if (!/^https?:\/\//i.test(u)) u = `http://${u}`;
  return u;
}

function buildRemoteHeaders(extra = {}) {
  const headers = { ...extra };
  const token = (state.remoteToken || '').trim();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
    headers['X-API-Token'] = token;
  }
  return headers;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 10000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: ctrl.signal });
  } catch (err) {
    if (err && err.name === 'AbortError') {
      throw new Error(`请求超时（超过 ${Math.round(timeoutMs / 1000)} 秒无响应）`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

function syncEngineModeUI() {
  const isRemote = state.computeMode === 'remote_gpu';
  els.engineStatusDot.className = isRemote
    ? 'w-2 h-2 rounded-full bg-fuchsia-400 shadow-[0_0_8px_#e879f9] shrink-0'
    : 'w-2 h-2 rounded-full bg-cyan-400 shrink-0';
  els.engineBtnLabel.textContent = isRemote ? '4060 GPU' : '引擎设置';

  els.computeModeLocalBtn.className = !isRemote
    ? 'text-left p-2.5 rounded-xl border border-cyan-400/70 bg-cyan-500/15 transition cursor-pointer'
    : 'text-left p-2.5 rounded-xl border border-slate-700 bg-slate-900/75 hover:border-cyan-400/50 transition cursor-pointer';
  els.computeModeRemoteBtn.className = isRemote
    ? 'text-left p-2.5 rounded-xl border border-fuchsia-400/70 bg-fuchsia-500/15 transition cursor-pointer'
    : 'text-left p-2.5 rounded-xl border border-slate-700 bg-slate-900/75 hover:border-fuchsia-400/50 transition cursor-pointer';

  els.remoteGpuPanel.classList.toggle('hidden', !isRemote);
  els.localEnginePanel.classList.toggle('hidden', isRemote);

  els.remoteUrlInput.value = state.remoteUrl;
  els.remoteTokenInput.value = state.remoteToken;
  els.remoteFormatSelect.value = state.remoteStemFormat;
  if (els.localGpuProxyInput) els.localGpuProxyInput.value = state.localGpuProxy;
  syncLocal4060AutoStopUI();
  els.engineSelect.value = state.engineMode;
  els.thermalSelect.value = state.thermalMode;
  if (els.guitarToneSelect) els.guitarToneSelect.value = state.guitarTone;
  if (els.bassToneSelect) els.bassToneSelect.value = state.bassTone;
}

function syncLocal4060AutoStopUI() {
  if (!els.local4060AutoStopToggle) return;
  els.local4060AutoStopToggle.textContent = state.localGpuAutoStop ? '开' : '关';
  els.local4060AutoStopToggle.className = state.localGpuAutoStop
    ? 'pill-btn text-[11px] px-2.5 py-1 rounded-lg bg-cyan-500/20 text-cyan-200 border border-cyan-400/40 whitespace-nowrap cursor-pointer shrink-0'
    : 'pill-btn text-[11px] px-2.5 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer shrink-0';
}

async function refreshLocal4060HostUI() {
  if (!isTauriApp || !els.local4060HostBox) return;
  try {
    const st = await window.__TAURI__.core.invoke('get_local_gpu_server_status', { port: 8765 });
    if (!st || !st.supported) {
      els.local4060HostBox.classList.add('hidden');
      return;
    }
    els.local4060HostBox.classList.remove('hidden');
    syncLocal4060AutoStopUI();
    if (st.running) {
      els.local4060Badge.textContent = st.managed_by_app ? '本机运行中' : '端口 8765 运行中';
      els.local4060Badge.className = 'text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/25 text-emerald-200 font-semibold';
      els.start4060Btn.textContent = '已运行 (点击连接/检测升级)';
      els.stop4060Btn.classList.remove('hidden');
    } else if (st.installed) {
      els.local4060Badge.textContent = '环境已就绪 · 未启动';
      els.local4060Badge.className = 'text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200';
      els.start4060Btn.textContent = '一键启动本机 4060 服务';
      els.stop4060Btn.classList.add('hidden');
    } else {
      els.local4060Badge.textContent = '尚未部署 CUDA 环境';
      els.local4060Badge.className = 'text-[10px] px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-200';
      els.start4060Btn.textContent = '一键启动本机 4060 服务';
      els.stop4060Btn.classList.add('hidden');
    }

    const lanText = (st.lan_urls && st.lan_urls.length > 0)
      ? `手机局域网地址：<span class="text-fuchsia-300 font-mono select-all">${st.lan_urls.join(' / ')}</span>`
      : '手机连接地址：请查看电脑局域网 IP + :8765';
    const dirText = st.work_dir ? `部署目录：<span class="font-mono text-slate-300">${st.work_dir}</span>` : '';
    els.local4060Info.innerHTML = `${lanText}${dirText ? `<br/>${dirText}` : ''}`;
  } catch (_) {
    els.local4060HostBox.classList.add('hidden');
  }
}

async function testRemoteGpuConnection() {
  const baseUrl = normalizeRemoteUrl(els.remoteUrlInput.value);
  if (!baseUrl) {
    els.remoteHealthBox.className = 'rounded-lg bg-rose-950/50 border border-rose-500/40 px-2.5 py-2 text-[11px] text-rose-200';
    els.remoteHealthBox.textContent = '请先填写远程 GPU 服务地址，例如 http://192.168.1.100:8765';
    return;
  }
  state.remoteUrl = baseUrl;
  state.remoteToken = els.remoteTokenInput.value.trim();
  saveEngineConfig();

  els.testRemoteBtn.disabled = true;
  els.testRemoteBtn.textContent = '检测中...';
  els.remoteHealthBox.className = 'rounded-lg bg-slate-950/75 border border-slate-700 px-2.5 py-2 text-[11px] text-slate-300';
  els.remoteHealthBox.textContent = `正在连接 ${baseUrl}/health ...`;

  const t0 = performance.now();
  try {
    const resp = await fetchWithTimeout(`${baseUrl}/health`, {
      method: 'GET',
      headers: buildRemoteHeaders()
    }, 6000);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} ${resp.statusText || ''}`.trim());
    }
    const info = await resp.json();
    const rtt = Math.round(performance.now() - t0);
    const gpuName = info.gpu_name || (info.cuda_available ? 'CUDA GPU' : 'CPU 模式');
    const vramStr = info.vram_total_gb ? `${Number(info.vram_total_gb).toFixed(1)} GB 显存` : '';
    const sepModel = info.separator_model || 'BS-RoFormer-SW';
    const tierRaw = (info.pipeline_tier || info.separator_tier || '').toUpperCase();
    const tierBadge = tierRaw === 'SOTA'
      ? '<span class="px-1.5 py-0.5 rounded bg-fuchsia-500/30 text-fuchsia-200 font-semibold">SOTA 商业级</span>'
      : (tierRaw === 'HYBRID'
        ? '<span class="px-1.5 py-0.5 rounded bg-cyan-500/25 text-cyan-200 font-semibold">混合高精档</span>'
        : '<span class="px-1.5 py-0.5 rounded bg-amber-500/25 text-amber-200 font-semibold">降级兼容档</span>');
    const tm = info.transcriber_models || null;
    const trDetail = tm
      ? `钢琴: ${tm.piano || '-'} · 旋律: ${tm.melodic || '-'} · 鼓: ${tm.drums || '-'} · 节拍: ${tm.beat_tracker || info.beat_tracker || '-'}`
      : (info.transcriber_model || 'Basic Pitch');
    const verTag = info.version ? `v${info.version} · ` : '';
    const busyStr = info.busy ? '处理任务中（单任务锁）' : '空闲就绪';
    els.remoteHealthBox.className = 'rounded-lg bg-emerald-950/45 border border-emerald-500/45 px-2.5 py-2 text-[11px] text-emerald-200 leading-relaxed';
    els.remoteHealthBox.innerHTML = `
      <div class="flex flex-wrap items-center gap-1.5 font-semibold">
        <span>连接成功（${rtt}ms）· ${verTag}${busyStr}</span>
        ${tierBadge}
      </div>
      <div class="text-emerald-300/90 mt-0.5">显卡：${gpuName}${vramStr ? ` (${vramStr})` : ''} · FP16 ${info.fp16 ? '已开启' : '关闭'}</div>
      <div class="text-slate-200 mt-0.5">分离：${sepModel}</div>
      <div class="text-slate-300 mt-0.5">${trDetail}</div>
    `;
    showToast(`远程 GPU 就绪：${gpuName}`);
  } catch (err) {
    els.remoteHealthBox.className = 'rounded-lg bg-rose-950/50 border border-rose-500/45 px-2.5 py-2 text-[11px] text-rose-200 leading-relaxed';
    els.remoteHealthBox.textContent = `连接失败：${err.message || err}。请确认 4060 电脑已运行 gpu-server、手机与电脑在同一局域网且防火墙已放行端口。`;
  } finally {
    els.testRemoteBtn.disabled = false;
    els.testRemoteBtn.textContent = '测试连接';
  }
}

function showRemoteErrorModal(reason, fallbackFn) {
  pendingRemoteFallbackAction = fallbackFn;
  els.remoteErrorReason.textContent = reason;
  els.remoteErrorModal.classList.remove('hidden');
  els.remoteErrorModal.classList.add('flex');
}

function hideRemoteErrorModal() {
  els.remoteErrorModal.classList.add('hidden');
  els.remoteErrorModal.classList.remove('flex');
}

async function runRemoteGpuAnalysis({ targetPath, browserFile, baseName, title }) {
  const baseUrl = normalizeRemoteUrl(state.remoteUrl);
  if (!baseUrl) {
    throw new Error('未配置远程 GPU 服务地址，请先在「引擎设置」填写 4060 电脑的局域网 IP');
  }

  const cleanTitle = decodeDisplayTitle(title || baseName);
  await startAnalysisKeepAlive(`4060 后台解析：${cleanTitle}`, `正在连接 ${baseUrl} ...`);
  try {
    // 1. NATIVE RUST TOKIO PIPELINE (for all http:// LAN 4060 endpoints in Tauri App!)
    // Runs completely outside Android WebView JS — locking screen or switching apps NEVER interrupts!
    if (isTauriApp && targetPath && !browserFile && baseUrl.toLowerCase().startsWith('http://')) {
      els.analyzeTitle.textContent = `远程 RTX 4060 高精解析：${cleanTitle}`;
      updateAnalyzeProgress(6, '正在通过 Rust 后台保活线程上传并轮询 4060 GPU...');

      const committed = await window.__TAURI__.core.invoke('analyze_remote_gpu_native', {
        filePath: targetPath,
        baseUrl,
        token: (state.remoteToken || '').trim() || null,
        stemFormat: state.remoteStemFormat || 'mp3',
        displayTitle: cleanTitle
      });
      await applyTauriAnalysisResult(committed);
      hideAnalyzeOverlay();
      showToast(`RTX 4060 高精解析完成并已离线缓存：${decodeDisplayTitle(committed.title)}（${Math.round(committed.bpm)} BPM）`, 4600);
      return;
    }

    // 2. Fallback JS Fetch Pipeline (for https:// cloud endpoints or pure Web Browser mode)
    let songHash = null;
    if (isTauriApp && targetPath) {
      try {
        const check = await window.__TAURI__.core.invoke('prepare_remote_cache_check', { filePath: targetPath });
        songHash = check.song_hash;
        if (check.cached) {
          updateAnalyzeProgress(100, '命中本地 4060 高精离线缓存，0 秒直接开播！');
          await applyTauriAnalysisResult(check.cached, { skipCacheRefresh: true });
          hideAnalyzeOverlay();
          showToast(`离线缓存秒播（RTX 4060 高精版）：${decodeDisplayTitle(check.cached.title)}`);
          return;
        }
      } catch (_) {}
    }

    els.analyzeTitle.textContent = `远程 RTX 4060 高精解析：${cleanTitle}`;
    updateAnalyzeProgress(8, `正在上传音视频至 ${baseUrl} ...`);

    let uploadBlob;
    if (browserFile) {
      uploadBlob = browserFile;
    } else {
      const rawBuf = await window.__TAURI__.core.invoke('read_media_binary', { filePath: targetPath });
      uploadBlob = new Blob([rawBuf], { type: 'application/octet-stream' });
    }

    const form = new FormData();
    form.append('file', uploadBlob, baseName);
    form.append('title', cleanTitle);
    form.append('stem_format', state.remoteStemFormat || 'mp3');

    const submitResp = await fetchWithTimeout(`${baseUrl}/api/analyze`, {
      method: 'POST',
      headers: buildRemoteHeaders(),
      body: form
    }, 60000);

    if (!submitResp.ok) {
      let detail = `HTTP ${submitResp.status}`;
      try {
        const j = await submitResp.json();
        if (j && j.detail) detail = `${detail}: ${j.detail}`;
      } catch (_) {}
      throw new Error(`提交远程解析任务失败（${detail}）`);
    }

    const { job_id: jobId } = await submitResp.json();
    if (!jobId) throw new Error('远程服务未返回有效的 job_id');

    let jobResult = null;
    let stemExt = state.remoteStemFormat || 'mp3';
    const pollStart = Date.now();
    let lastProgressTs = Date.now();
    let lastPct = -1;

    while (true) {
      await new Promise((r) => setTimeout(r, 850));
      const pollResp = await fetchWithTimeout(`${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`, {
        method: 'GET',
        headers: buildRemoteHeaders()
      }, 15000);
      if (!pollResp.ok) {
        throw new Error(`查询远程任务进度失败（HTTP ${pollResp.status}）`);
      }
      const job = await pollResp.json();
      const pct = Math.max(0, Math.min(1, Number(job.progress || 0)));
      if (pct !== lastPct) {
        lastPct = pct;
        lastProgressTs = Date.now();
      }
      const mappedP = 0.12 + pct * 0.68;
      updateAnalyzeProgress(Math.round(mappedP * 100), job.message || null);
      updateAnalysisKeepAlive(job.message || '4060 解析中...', mappedP);

      if (job.status === 'completed' && job.result) {
        jobResult = job.result;
        if (job.stem_format) stemExt = job.stem_format;
        break;
      }
      if (job.status === 'failed') {
        throw new Error(job.error || job.message || '远程 GPU 解析失败');
      }
      if (Date.now() - lastProgressTs > 150000 || Date.now() - pollStart > 480000) {
        throw new Error('远程 GPU 解析超时（服务器长时间无进度更新）');
      }
    }

    const stemNames = ['drums', 'bass', 'guitar', 'piano', 'vocals', 'other'];
    const finalHash = songHash || jobResult.song_hash || `gpu_${jobId}`;

    const arrayBufferToBase64 = (arrayBuf) => {
      const bytes = new Uint8Array(arrayBuf);
      const CHUNK = 0x8000;
      const parts = [];
      for (let off = 0; off < bytes.length; off += CHUNK) {
        parts.push(String.fromCharCode.apply(null, bytes.subarray(off, off + CHUNK)));
      }
      return btoa(parts.join(''));
    };

    const saveStemAtomicUniversal = async (sName, actualExt, arrayBuf) => {
      if (!arrayBuf || arrayBuf.byteLength === 0) {
        throw new Error(`远程分轨 ${sName} 下载内容为空`);
      }
      return await window.__TAURI__.core.invoke('save_remote_stem_atomic', {
        songHash: finalHash,
        stemName: sName,
        stemExt: actualExt,
        dataBase64: arrayBufferToBase64(arrayBuf)
      });
    };

    if (isTauriApp) {
      const savedPaths = {};
      for (let i = 0; i < stemNames.length; i++) {
        const sName = stemNames[i];
        updateAnalyzeProgress(
          Math.round(80 + ((i + 1) / stemNames.length) * 16),
          `正在回传并原子缓存第 ${i + 1}/6 条高精分轨（${sName}.${stemExt}）...`
        );

        const stemResp = await fetchWithTimeout(
          `${baseUrl}/api/files/${encodeURIComponent(jobId)}/${encodeURIComponent(sName)}`,
          { method: 'GET', headers: buildRemoteHeaders() },
          45000
        );
        if (!stemResp.ok) {
          throw new Error(`下载分轨 ${sName} 失败（HTTP ${stemResp.status}）`);
        }
        const ct = (stemResp.headers.get('content-type') || '').toLowerCase();
        const actualExt = ct.includes('ogg') ? 'ogg' : ct.includes('wav') ? 'wav' : stemExt;
        const buf = await stemResp.arrayBuffer();
        savedPaths[sName] = await saveStemAtomicUniversal(sName, actualExt, buf);
      }

      let savedDrumPaths = null;
      if (jobResult.drum_stems && typeof jobResult.drum_stems === 'object') {
        const kitNames = ['kick', 'snare', 'hihat', 'drums_other'].filter((k) => jobResult.drum_stems[k]);
        if (kitNames.length >= 3) {
          savedDrumPaths = {};
          for (let i = 0; i < kitNames.length; i++) {
            const kName = kitNames[i];
            els.analyzeDesc.textContent = `正在回传 DrumSep 物理鼓子轨 (${i + 1}/${kitNames.length}：${kName})...`;
            try {
              const dResp = await fetchWithTimeout(
                `${baseUrl}/api/files/${encodeURIComponent(jobId)}/${encodeURIComponent(kName)}`,
                { method: 'GET', headers: buildRemoteHeaders() },
                45000
              );
              if (!dResp.ok) throw new Error(`HTTP ${dResp.status}`);
              const ct = (dResp.headers.get('content-type') || '').toLowerCase();
              const actualExt = ct.includes('ogg') ? 'ogg' : ct.includes('wav') ? 'wav' : stemExt;
              const buf = await dResp.arrayBuffer();
              savedDrumPaths[kName] = await saveStemAtomicUniversal(kName, actualExt, buf);
            } catch (_) {
              savedDrumPaths = null;
              break;
            }
          }
        }
      }

      updateAnalyzeProgress(98, '正在原子写入多轨乐谱至手机离线缓存...');

      const payload = {
        schema_version: 3,
        song_hash: finalHash,
        title: decodeDisplayTitle(jobResult.title || cleanTitle),
        duration: Number(jobResult.duration || 30),
        bpm: Number(jobResult.bpm || 120),
        beat_offset: Number(jobResult.beat_offset || 0),
        mode: jobResult.mode || 'remote_gpu_bs_roformer',
        accelerator: jobResult.accelerator || 'RTX 4060 GPU (FP16)',
        stems: savedPaths,
        drum_stems: savedDrumPaths,
        ripx_partials: jobResult.ripx_partials || [],
        piano: jobResult.piano || [],
        guitar: jobResult.guitar || [],
        bass: jobResult.bass || [],
        vocals: jobResult.vocals || [],
        strings: jobResult.strings || [],
        brass: jobResult.brass || [],
        woodwind: jobResult.woodwind || [],
        synth: jobResult.synth || [],
        drums: jobResult.drums || []
      };

      const committed = await window.__TAURI__.core.invoke('commit_remote_analysis_atomic', { result: payload });
      await applyTauriAnalysisResult(committed);
      hideAnalyzeOverlay();
      const keyTag = jobResult.key ? ` · 调性 ${jobResult.key}` : '';
      showToast(`RTX 4060 高精解析完成并已离线缓存：${decodeDisplayTitle(committed.title)}（${Math.round(committed.bpm)} BPM${keyTag}）`, 4600);
    } else {
      audio.releaseAudioBuffers(els.hiddenVideo);
      const ctx = audio.ensureCtx();
      const stemBuffers = {};
      for (let i = 0; i < stemNames.length; i++) {
        const sName = stemNames[i];
        updateAnalyzeProgress(
          Math.round(80 + ((i + 1) / stemNames.length) * 18),
          `正在下载并顺序解码第 ${i + 1}/6 条远程分轨（${sName}）...`
        );
        const stemResp = await fetchWithTimeout(
          `${baseUrl}/api/files/${encodeURIComponent(jobId)}/${encodeURIComponent(sName)}`,
          { method: 'GET', headers: buildRemoteHeaders() },
          45000
        );
        if (!stemResp.ok) throw new Error(`下载分轨 ${sName} 失败（HTTP ${stemResp.status}）`);
        stemBuffers[sName] = await ctx.decodeAudioData(await stemResp.arrayBuffer());
      }

      audio.stemBuffers = stemBuffers;
      audio.audioBuffer = null;
      state.mixMode = 'stems';

      const gStrings = selectOpenStringsForNotes(jobResult.guitar || [], 'guitar');
      const bStrings = selectOpenStringsForNotes(jobResult.bass || [], 'bass');
      const notes = {
        piano: (jobResult.piano || []).map((n) => ({ ...n, played: false })),
        guitar: (jobResult.guitar || []).map((n) => ({ ...n, ...assignFret(n.midi, gStrings), played: false })),
        bass: (jobResult.bass || []).map((n) => ({ ...n, ...assignFret(n.midi, bStrings), played: false })),
        vocals: (jobResult.vocals || []).map((n) => ({ ...n, played: false })),
        strings: (jobResult.strings || []).map((n) => ({ ...n, played: false })),
        brass: (jobResult.brass || []).map((n) => ({ ...n, played: false })),
        woodwind: (jobResult.woodwind || []).map((n) => ({ ...n, played: false })),
        synth: (jobResult.synth || []).map((n) => ({ ...n, played: false })),
        drums: (jobResult.drums || []).map((d) => ({ ...d, played: false }))
      };

      const finalTitle = decodeDisplayTitle(jobResult.title || cleanTitle);
      registerSessionSong({
        title: finalTitle,
        shortTag: '4060 GPU',
        notes,
        duration: Number(jobResult.duration || 30),
        bpm: Number(jobResult.bpm || 120),
        sourceMode: 'tauriStems',
        badgeText: `4060 GPU · ${jobResult.accelerator || '高精6轨'}`,
        stemBuffers
      });

      applyLoadedSong({
        notes,
        duration: Number(jobResult.duration || 30),
        bpm: Number(jobResult.bpm || 120),
        beatOffset: Number(jobResult.beat_offset || 0),
        title: finalTitle,
        sourceMode: 'tauriStems',
        badgeText: `4060 GPU · ${jobResult.accelerator || '高精6轨'}`
      });
      hideAnalyzeOverlay();
      startPlayback();
      showToast(`远程 GPU 解析完成：${finalTitle}`);
    }
  } finally {
    stopAnalysisKeepAlive();
  }
}

async function runLocalTauriAnalysis(targetPath, baseName, title) {
  const cleanTitle = decodeDisplayTitle(title || baseName);
  showAnalyzeOverlay(`正在本地解析：${cleanTitle}`, '准备本地解封装与 9 乐器分轨引擎...', 6);
  await startAnalysisKeepAlive(`本地 AI 解析：${cleanTitle}`, '端侧分轨与扒谱运行中...');
  try {
    if (state.engineMode !== 'fast_dsp') {
      await maybeExtractBundledMobileModel();
    }
    const res = await window.__TAURI__.core.invoke('analyze_media_file', {
      filePath: targetPath,
      engineMode: state.engineMode,
      thermalMode: state.thermalMode,
      displayTitle: cleanTitle
    });
    await applyTauriAnalysisResult(res);
    hideAnalyzeOverlay();
    showToast(`本地解析完成：${decodeDisplayTitle(res.title)}（${res.mode === 'htdemucs_6s' ? 'AI 6轨精分' : '极速 DSP 6轨'} · 9乐器）`);
  } finally {
    stopAnalysisKeepAlive();
  }
}

function loadMidiBytesDirectly(arrayBuf, rawTitle) {
  activeSongLoadToken++;
  state.activeSongHash = null;
  state.ripxPartials = [];
  state.hasDrumSubStems = false;
  state.pendingDrumStemPaths = null;
  state.drumSubStemsLoaded = false;
  audio.releaseAudioBuffers(els.hiddenVideo);

  const cleanTitle = decodeDisplayTitle(rawTitle || 'MIDI 乐谱').replace(/\.(mid|midi|kar)$/i, '');
  const parsed = parseMidiFile(arrayBuf);
  registerSessionSong({
    title: cleanTitle,
    shortTag: 'MIDI',
    notes: parsed,
    duration: parsed.duration,
    bpm: parsed.bpm,
    sourceMode: 'synth',
    badgeText: '本地 MIDI 9轨'
  });
  applyLoadedSong({
    notes: parsed,
    duration: parsed.duration,
    bpm: parsed.bpm,
    beatOffset: 0,
    title: cleanTitle,
    sourceMode: 'synth',
    badgeText: '本地 MIDI 9轨'
  });
  hideAnalyzeOverlay();
  showToast(`已载入多轨 MIDI：${cleanTitle}（${parsed.bpm} BPM）`);
  startPlayback();
}

async function processTauriSelectedPath(selected) {
  if (!selected || typeof selected !== 'string') return;
  const decodedPath = decodeDisplayTitle(selected);
  const lower = decodedPath.toLowerCase();
  const baseName = decodedPath.split(/[\\/]/).pop() || '本地曲目';
  let title = baseName.replace(/\.[^.]+$/, '');

  try {
    // 0A. Friendly DRM encrypted audio interception by extension upfront
    const drmExtMsg = detectDrmEncryptedNameOrBytes(baseName, null);
    if (drmExtMsg) {
      showToast(drmExtMsg, 5200);
      return;
    }

    // 0B. One-click SoundFont2 (.sf2) or SoundFont Pack (.zip) import via Drag & Drop or Import button!
    if (lower.endsWith('.sf2')) {
      let sf2Target = selected;
      if (selected.startsWith('content://')) {
        showAnalyzeOverlay(`正在读取 SF2 音色库：${baseName}`, '复制到应用临时缓存以便校验...', 20);
        const bytes = await window.__TAURI__.fs.readFile(selected);
        const BaseDir = (window.__TAURI__.fs && window.__TAURI__.fs.BaseDirectory)
          || (window.__TAURI__.path && window.__TAURI__.path.BaseDirectory);
        await window.__TAURI__.fs.writeFile('import_sf2_tmp.sf2', bytes, { baseDir: BaseDir.AppCache });
        sf2Target = '__APPCACHE__/import_sf2_tmp.sf2';
      }
      await importSoundFontPackFromPath(sf2Target);
      return;
    }

    // 0C. One-click AI model / SoundFont pack (.zip / .onnx) import via Drag & Drop or Import button!
    if (lower.endsWith('.onnx') || lower.endsWith('.zip')) {
      const looksLikeSf2Zip = lower.endsWith('.zip') && (lower.includes('sf2') || lower.includes('soundfont'));
      let packTarget = selected;
      if (selected.startsWith('content://')) {
        showAnalyzeOverlay(`正在读取扩展包：${baseName}`, '复制到应用临时缓存以便解压...', 20);
        const bytes = await window.__TAURI__.fs.readFile(selected);
        const BaseDir = (window.__TAURI__.fs && window.__TAURI__.fs.BaseDirectory)
          || (window.__TAURI__.path && window.__TAURI__.path.BaseDirectory);
        const tmpName = looksLikeSf2Zip
          ? 'import_sf2_tmp.zip'
          : (lower.endsWith('.zip') ? 'import_model_tmp.zip' : 'import_model_tmp.onnx');
        await window.__TAURI__.fs.writeFile(tmpName, bytes, { baseDir: BaseDir.AppCache });
        packTarget = `__APPCACHE__/${tmpName}`;
      }
      if (looksLikeSf2Zip) {
        await importSoundFontPackFromPath(packTarget);
      } else {
        await importModelPackFromPath(packTarget);
      }
      return;
    }

    // 1. Direct MIDI (.mid / .midi / .kar) handling inside Tauri (never send MIDI to Symphonia or 4060!)
    if (lower.endsWith('.mid') || lower.endsWith('.midi') || lower.endsWith('.kar')) {
      const bytes = await window.__TAURI__.fs.readFile(selected);
      loadMidiBytesDirectly(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), title);
      return;
    }

    showAnalyzeOverlay(`正在准备：${title}`, '正在识别文件类型与读取音视频元数据...', 4);

    let targetPath = selected;
    if (selected.startsWith('content://')) {
      els.analyzeDesc.textContent = '正在读取安卓媒体文件并检测格式魔数...';
      const bytes = await window.__TAURI__.fs.readFile(selected);
      // Android SAF `content://` URIs often strip `.mid` extension! Detect `MThd` magic bytes BEFORE decoding!
      if (hasMidiMagicBytes(bytes)) {
        loadMidiBytesDirectly(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), title);
        return;
      }
      const drmByteMsg = detectDrmEncryptedNameOrBytes(baseName, bytes);
      if (drmByteMsg) {
        hideAnalyzeOverlay();
        showToast(drmByteMsg, 5200);
        return;
      }
      const BaseDir = (window.__TAURI__.fs && window.__TAURI__.fs.BaseDirectory)
        || (window.__TAURI__.path && window.__TAURI__.path.BaseDirectory);
      await window.__TAURI__.fs.writeFile('import_tmp.media', bytes, {
        baseDir: BaseDir.AppCache
      });
      targetPath = '__APPCACHE__/import_tmp.media';
    }

    // Probe file magic header (`MThd` MIDI / DRM headers) and embedded ID3/MP4/FLAC Title+Artist in Rust!
    try {
      const probe = await window.__TAURI__.core.invoke('probe_media_info', {
        filePath: targetPath,
        rawName: baseName
      });
      if (probe) {
        if (probe.is_midi) {
          const rawBuf = await window.__TAURI__.core.invoke('read_media_binary', { filePath: targetPath });
          loadMidiBytesDirectly(rawBuf, probe.clean_title || title);
          return;
        }
        if (probe.drm_error) {
          hideAnalyzeOverlay();
          showToast(probe.drm_error, 5200);
          return;
        }
        if (probe.clean_title) {
          title = probe.clean_title;
        }
      }
    } catch (_) {}

    // 2. Route to Remote RTX 4060 GPU Engine or Local Offline Engine
    if (state.computeMode === 'remote_gpu') {
      try {
        await runRemoteGpuAnalysis({ targetPath, browserFile: null, baseName, title });
      } catch (remoteErr) {
        hideAnalyzeOverlay();
        const errMsg = String(remoteErr.message || remoteErr);
        if (errMsg.includes('平台加密')) {
          showToast(errMsg, 5200);
          return;
        }
        showRemoteErrorModal(
          `${errMsg}（目标：${normalizeRemoteUrl(state.remoteUrl) || '未填写'}）`,
          async () => {
            try {
              await runLocalTauriAnalysis(targetPath, baseName, title);
            } catch (localErr) {
              hideAnalyzeOverlay();
              showToast(`本地离线解析失败：${localErr}`, 4800);
            }
          }
        );
      }
      return;
    }

    await runLocalTauriAnalysis(targetPath, baseName, title);
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`原生解析失败：${err}`, 4800);
  }
}

async function openTauriNativeImport() {
  try {
    const selected = await window.__TAURI__.dialog.open({
      multiple: false,
      filters: [
        {
          name: '音视频 / MIDI / 音色库 / 模型包',
          extensions: [
            'mp3', 'wav', 'flac', 'ogg', 'oga', 'opus', 'm4a', 'm4b', 'aac', 'alac', 'aiff', 'aif', 'caf',
            'mp4', 'm4v', 'mov', 'mkv', 'mka', 'webm', '3gp', 'avi', 'wmv', 'flv', 'ts', 'wma', 'amr', 'ac3',
            'mid', 'midi', 'kar', 'sf2', 'zip', 'onnx'
          ]
        },
        {
          name: 'SF2 音色库 / AI 模型包 (.sf2 / .zip / .onnx)',
          extensions: ['sf2', 'zip', 'onnx']
        }
      ]
    });
    if (selected) await processTauriSelectedPath(selected);
  } catch (err) {
    showToast(`打开文件失败：${err}`);
  }
}

async function handleBrowserImportedFile(file) {
  if (!file) return;
  state.playing = false;
  audio.releaseAudioBuffers(els.hiddenVideo);
  updatePlayButtonUI();

  const decodedName = decodeDisplayTitle(file.name);
  const name = decodedName.toLowerCase();
  const title = decodedName.replace(/\.[^.]+$/, '');
  try {
    // Check first 16 magic bytes BEFORE audio decoding (detects MThd MIDI & DRM headers!)
    const headBuf = await file.slice(0, 16).arrayBuffer();
    const headU8 = new Uint8Array(headBuf);

    const drmMsg = detectDrmEncryptedNameOrBytes(decodedName, headU8);
    if (drmMsg) {
      showToast(drmMsg, 5200);
      return;
    }

    if (name.endsWith('.sf2')) {
      const buf = await file.arrayBuffer();
      const info = audio.loadSf2FromArrayBuffer(buf, {
        id: `browser:${name}`,
        name: decodedName.replace(/\.sf2$/i, ''),
        file_name: decodedName,
        size_mb: Number((buf.byteLength / 1048576).toFixed(2)),
        source: 'user',
        tier: 'custom',
        style: 'custom'
      });
      state.activeSf2Id = `browser:${name}`;
      audio.setUseSf2(true);
      updateSf2StatusBadge(`SF2: ${decodedName.replace(/\.sf2$/i, '')} (${(info.byteLength / 1048576).toFixed(1)}MB)`, true);
      updateMixModeUI();
      showToast(`已加载实时 SF2 音色库：${info.name}（${info.presetCount} 音色）`, 4200);
      return;
    }

    if (name.endsWith('.mid') || name.endsWith('.midi') || name.endsWith('.kar') || hasMidiMagicBytes(headU8)) {
      const buf = await file.arrayBuffer();
      loadMidiBytesDirectly(buf, title);
      return;
    }

    if (state.computeMode === 'remote_gpu') {
      try {
        showAnalyzeOverlay(`远程 RTX 4060 解析：${decodedName}`, '准备上传音视频至远程 GPU 服务...', 6);
        await runRemoteGpuAnalysis({ targetPath: null, browserFile: file, baseName: decodedName, title });
      } catch (remoteErr) {
        hideAnalyzeOverlay();
        showRemoteErrorModal(
          `${remoteErr.message || remoteErr}（目标：${normalizeRemoteUrl(state.remoteUrl) || '未填写'}）`,
          async () => {
            await handleBrowserImportedFile(file);
          }
        );
      }
      return;
    }

    showAnalyzeOverlay(`正在本地解析：${decodedName}`, '正在提取音频并执行 9 乐器端侧频谱分离与扒谱...', 12);
    const ctx = audio.ensureCtx();
    const arrayBuf = await file.arrayBuffer();
    let decoded = null;
    try {
      decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
    } catch (_) {
      decoded = null;
    }

    if (decoded && decoded.sampleRate === 0) {
      hideAnalyzeOverlay();
      showToast('该文件采样率为 0，可能为平台加密格式或已损坏，请导入未加密的标准音视频', 5200);
      return;
    }

    if (decoded) {
      const analyzed = await analyzeAudioBufferLocal(decoded, (p) => {
        updateAnalyzeProgress(Math.round(p * 100));
      });
      audio.audioBuffer = decoded;
      audio.stemBuffers = null;
      registerSessionSong({
        title,
        shortTag: '本地音频',
        notes: analyzed,
        duration: analyzed.duration,
        bpm: analyzed.bpm,
        sourceMode: 'audioBuffer',
        badgeText: '本地音频+9轨扒谱',
        audioBuffer: decoded
      });
      applyLoadedSong({
        notes: analyzed,
        duration: analyzed.duration,
        bpm: analyzed.bpm,
        beatOffset: 0,
        title,
        sourceMode: 'audioBuffer',
        badgeText: '本地音频+9轨扒谱'
      });
      hideAnalyzeOverlay();
      showToast(`解析完成：${decodedName}（已拆分为 9 乐器轨道）`);
      startPlayback();
    } else {
      const url = URL.createObjectURL(file);
      els.hiddenVideo.src = url;
      await new Promise((res, rej) => {
        els.hiddenVideo.onloadedmetadata = res;
        els.hiddenVideo.onerror = () => rej(new Error('当前 WebView 无法解码该编码，若为平台加密音频请导入未加密的标准 MP3/FLAC/WAV/MP4'));
      });
      audio.attachVideoElement(els.hiddenVideo);
      audio.audioBuffer = null;
      audio.stemBuffers = null;
      applyLoadedSong({
        notes: createEmptyNotes(),
        duration: els.hiddenVideo.duration || 60,
        bpm: 120,
        beatOffset: 0,
        title,
        sourceMode: 'videoStream',
        badgeText: '视频流实时频谱'
      });
      hideAnalyzeOverlay();
      showToast(`已载入视频流：${decodedName}`);
      startPlayback();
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
    const activeCount = INSTRUMENTS.filter((i) => (state.notes[i.id] || []).length > 0).length;
    if (activeCount === 0) {
      showToast('当前没有可导出的音符轨道');
      return;
    }
    const bytes = exportSongToMidiBytes(
      state.notes,
      state.bpm,
      state.title,
      state.beatOffset || 0,
      {
        guitarTone: state.guitarTone,
        bassTone: state.bassTone,
        includePitchBend: true
      }
    );
    const safeName = `${(state.title || 'aerostage_export').replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}_${activeCount}tracks.mid`;

    if (isTauriApp && window.__TAURI__.dialog && window.__TAURI__.dialog.save) {
      const savePath = await window.__TAURI__.dialog.save({
        defaultPath: safeName,
        filters: [{ name: 'Standard MIDI', extensions: ['mid'] }]
      });
      if (!savePath) return;
      await window.__TAURI__.fs.writeFile(savePath, bytes);
      showToast(`已导出 ${activeCount} 条有效轨道 MIDI（含弯音与乐器声像）至：${savePath}`);
    } else {
      const blob = new Blob([bytes], { type: 'audio/midi' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = safeName;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast(`已导出 ${activeCount} 条有效轨道 MIDI（含弯音与乐器声像）：${safeName}`);
    }
  } catch (err) {
    showToast(`导出 MIDI 失败：${err}`);
  }
}

async function exportCurrentMixToWav() {
  try {
    if (state.sourceMode === 'videoStream') {
      showToast('视频流模式不支持离线导出，请先使用本地或 4060 引擎完成分轨解析');
      return;
    }
    const modeTag = (state.sourceMode === 'tauriStems' && state.mixMode === 'stems')
      ? 'stems'
      : ((state.sourceMode === 'tauriStems' && state.mixMode === 'hybrid') ? 'hybrid' : 'synth');
    const safeName = `${(state.title || 'aerostage_mix').replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}_${modeTag}.wav`;

    showAnalyzeOverlay('正在离线母带导出 WAV 音频', '应用当前静音/独奏/音量推子与 4×12 箱体效果链...', 15);
    const wavBytes = await audio.renderMixdownToWavBytes(state, isTrackAudible, (p, msg) => {
      updateAnalyzeProgress(Math.round(p * 100), msg);
    });
    hideAnalyzeOverlay();

    if (isTauriApp && window.__TAURI__.dialog && window.__TAURI__.dialog.save) {
      const savePath = await window.__TAURI__.dialog.save({
        defaultPath: safeName,
        filters: [{ name: 'WAV Audio (16-bit Stereo)', extensions: ['wav'] }]
      });
      if (!savePath) return;
      await window.__TAURI__.fs.writeFile(savePath, wavBytes);
      showToast(`已导出立体声 WAV 音频（${(wavBytes.byteLength / 1048576).toFixed(1)} MB）至：${savePath}`, 4500);
    } else {
      const blob = new Blob([wavBytes], { type: 'audio/wav' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = safeName;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      showToast(`已导出立体声 WAV 音频（${(wavBytes.byteLength / 1048576).toFixed(1)} MB）：${safeName}`, 4500);
    }
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`导出 WAV 失败：${err.message || err}`, 4500);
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
    state.cachedSongs = songs || [];
    rebuildSongSelectDropdown();

    if (!songs || songs.length === 0) {
      els.cachedSongsList.innerHTML = '<div class="text-slate-500 text-[11px]">暂无本地缓存曲目，导入任意音视频后将自动缓存并同步到顶部下拉列表</div>';
      return;
    }

    els.cachedSongsList.innerHTML = '';
    for (const s of songs) {
      const displayTitle = decodeDisplayTitle(s.title);
      const row = document.createElement('div');
      row.className = 'w-full px-2.5 py-2 rounded-xl bg-slate-900/80 hover:bg-slate-800/90 border border-slate-800 flex items-center justify-between gap-2 transition';
      const isGpuCached = (s.mode || '').startsWith('remote');
      const modeTag = isGpuCached
        ? `4060 · ${(s.accelerator || '').includes('RoFormer') ? 'RoFormer' : '高精6轨'}`
        : (s.mode === 'htdemucs_6s' ? 'AI 6轨' : 'DSP 6轨');

      const mainBtn = document.createElement('button');
      mainBtn.type = 'button';
      mainBtn.className = 'flex-1 min-w-0 text-left cursor-pointer';
      mainBtn.innerHTML = `
        <div class="text-xs font-medium text-slate-100 truncate"></div>
        <div class="text-[10px] text-slate-400 truncate">${formatTime(s.duration)} · ${Math.round(s.bpm)} BPM · ${modeTag} · ${s.note_count} 音符</div>
      `;
      mainBtn.firstElementChild.textContent = displayTitle;
      mainBtn.addEventListener('click', () => loadCachedSongByHash(s.song_hash, displayTitle));

      const actions = document.createElement('div');
      actions.className = 'flex items-center gap-1 shrink-0';

      const renameBtn = document.createElement('button');
      renameBtn.type = 'button';
      renameBtn.className = 'text-[10px] px-1.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer';
      renameBtn.textContent = '重命名';
      renameBtn.addEventListener('click', async (ev) => {
        ev.stopPropagation();
        const nextName = window.prompt('请输入新的曲目名称：', displayTitle);
        if (!nextName || !nextName.trim() || nextName.trim() === displayTitle) return;
        try {
          const updated = await window.__TAURI__.core.invoke('rename_cached_song', {
            songHash: s.song_hash,
            newTitle: nextName.trim()
          });
          if (state.activeSongHash === s.song_hash) {
            state.title = decodeDisplayTitle(updated.title);
            syncMediaSession();
          }
          await refreshRuntimeAndCacheUI();
          showToast(`已重命名为：${updated.title}`);
        } catch (err) {
          showToast(`重命名失败：${err}`);
        }
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'text-[10px] px-1.5 py-1 rounded-lg bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 border border-rose-500/35 cursor-pointer';
      delBtn.textContent = '删除';
      delBtn.addEventListener('click', async (ev) => {
        ev.stopPropagation();
        if (!window.confirm(`确定删除离线缓存「${displayTitle}」？`)) return;
        try {
          const freed = await window.__TAURI__.core.invoke('delete_cached_song', { songHash: s.song_hash });
          if (state.activeSongHash === s.song_hash) {
            loadDemo('cyber_rock');
          }
          await refreshRuntimeAndCacheUI();
          showToast(`已删除「${displayTitle}」，释放 ${(freed / 1048576).toFixed(1)} MB`);
        } catch (err) {
          showToast(`删除缓存失败：${err}`);
        }
      });

      actions.appendChild(renameBtn);
      actions.appendChild(delBtn);
      row.appendChild(mainBtn);
      row.appendChild(actions);
      els.cachedSongsList.appendChild(row);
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

  renderModeBadge();
  stage3d.resize();
  if (state.viewMode === '2d') daw2d.resize();
  if (state.viewMode === 'ripx') ripxView.resize();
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
  if (state.viewMode === 'ripx') ripxView.resize();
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
const INST_TO_STEM_KEY = {
  piano: 'piano',
  guitar: 'guitar',
  bass: 'bass',
  vocals: 'vocals',
  strings: 'other',
  brass: 'other',
  woodwind: 'other',
  synth: 'other',
  drums: 'drums'
};

let ripxEditBusy = false;

async function hotReloadSingleStem(stemKey, newFilePath) {
  const ctx = audio.ensureCtx();
  const url = window.__TAURI__.core.convertFileSrc(newFilePath);
  const resp = await fetchWithTimeout(url, {}, 25000);
  if (!resp.ok) throw new Error(`重载分轨失败 (${stemKey}: HTTP ${resp.status})`);
  const decoded = await ctx.decodeAudioData(await resp.arrayBuffer());
  if (!audio.stemBuffers) audio.stemBuffers = {};
  audio.stemBuffers[stemKey] = decoded;
  if (state.playing && state.sourceMode === 'tauriStems') {
    audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
  }
}

async function applyRipxHarmonicEdit(action, semitones = 0) {
  const sel = ripxView.selected;
  if (!sel || !sel.note || ripxEditBusy) return;
  const { instId, note } = sel;
  const stemKey = INST_TO_STEM_KEY[instId] || 'other';
  const prevMidi = note.midi;

  if (action === 'shift') {
    const nextMidi = Math.max(21, Math.min(108, prevMidi + semitones));
    if (nextMidi === prevMidi) return;
    note.midi = nextMidi;
    syncRipxSelectionUI(sel);
  }

  // If playing a cached Tauri multi-stem song, run real pure-Rust STFT harmonic resynthesis on the stem!
  if (isTauriApp && state.activeSongHash && state.sourceMode === 'tauriStems') {
    ripxEditBusy = true;
    try {
      const updatedPath = await window.__TAURI__.core.invoke('apply_ripx_note_edit', {
        songHash: state.activeSongHash,
        stemName: stemKey,
        startSec: note.time,
        durationSec: note.duration || 0.25,
        midi: prevMidi,
        pitchCurve: note.pitch_curve || null,
        action,
        semitones
      });
      await hotReloadSingleStem(stemKey, updatedPath);
      if (action === 'mute') {
        const list = state.notes[instId] || [];
        const idx = list.indexOf(note);
        if (idx >= 0) list.splice(idx, 1);
        ripxView.clearSelection();
        ripxView.syncLayersPanel();
        showToast(`已从 ${stemKey} 原声分轨中谐波消除该音符（可点「还原分轨」恢复）`);
      } else {
        audio.auditionNoteFromStem(instId, note);
        showToast(`原声谐波移调完成：${midiToName(prevMidi)} → ${midiToName(note.midi)}`);
      }
      // Keep rawNotes synced and invalidate ONLY this edited track's SF2 cache!
      state.rawNotes[instId] = (state.notes[instId] || []).map((n) => Object.assign({}, n));
      void invalidateAndRefreshSf2Tracks([instId], true);
    } catch (err) {
      if (action === 'shift') {
        note.midi = prevMidi;
        syncRipxSelectionUI(sel);
      }
      showToast(`音符重合成失败：${err}`);
    } finally {
      ripxEditBusy = false;
    }
  } else {
    // Pure MIDI / Demo / Browser mode: direct instant note edit + SF2 cache invalidation
    if (action === 'mute') {
      const list = state.notes[instId] || [];
      const idx = list.indexOf(note);
      if (idx >= 0) list.splice(idx, 1);
      ripxView.clearSelection();
      ripxView.syncLayersPanel();
      showToast('已删除选中音符');
    } else {
      audio.auditionNoteFromStem(instId, note);
      showToast(`已移调：${midiToName(prevMidi)} → ${midiToName(note.midi)}`);
    }
    state.rawNotes[instId] = (state.notes[instId] || []).map((n) => Object.assign({}, n));
    void invalidateAndRefreshSf2Tracks([instId], true);
  }
}

async function resetRipxSelectedStem() {
  const sel = ripxView.selected;
  if (!sel || ripxEditBusy) return;
  if (!isTauriApp || !state.activeSongHash || state.sourceMode !== 'tauriStems') {
    showToast('仅对已分离缓存的原声分轨支持还原');
    return;
  }
  const stemKey = INST_TO_STEM_KEY[sel.instId] || 'other';
  ripxEditBusy = true;
  try {
    const origPath = await window.__TAURI__.core.invoke('reset_ripx_stem_edits', {
      songHash: state.activeSongHash,
      stemName: stemKey
    });
    await hotReloadSingleStem(stemKey, origPath);
    showToast(`已还原 ${stemKey} 原始未编辑音频`);
  } catch (err) {
    showToast(`还原失败：${err}`);
  } finally {
    ripxEditBusy = false;
  }
}

function setViewMode(mode) {
  state.viewMode = mode;
  const is3d = mode === '3d';
  const is2d = mode === '2d';
  const isRipx = mode === 'ripx';

  els.daw2dView.classList.toggle('hidden', !is2d);
  els.daw2dView.classList.toggle('flex', is2d);
  if (els.ripxView) {
    els.ripxView.classList.toggle('hidden', !isRipx);
    els.ripxView.classList.toggle('flex', isRipx);
  }
  els.camControls.classList.toggle('hidden', !is3d);
  // Explicitly set inline display so Tailwind `md:block` / `md:flex` never leaks 3D-only HUD into 2D/RipX!
  els.hintChip.style.display = is3d ? '' : 'none';
  els.speedWrap.style.display = is3d ? '' : 'none';

  const activeCls = 'pill-btn text-xs px-2 py-1 rounded-lg bg-cyan-500 text-slate-950 font-semibold whitespace-nowrap cursor-pointer';
  const activeRipxCls = 'pill-btn text-xs px-2 py-1 rounded-lg bg-fuchsia-500 text-white font-semibold whitespace-nowrap cursor-pointer';
  const idleCls = 'pill-btn text-xs px-2 py-1 rounded-lg text-slate-300 hover:text-white whitespace-nowrap cursor-pointer';

  els.mode3dBtn.className = is3d ? activeCls : idleCls;
  els.mode2dBtn.className = is2d ? activeCls : idleCls;
  if (els.modeRipxBtn) els.modeRipxBtn.className = isRipx ? activeRipxCls : idleCls;

  if (is2d) {
    syncDynamicLayoutMetrics();
    daw2d.resize();
    daw2d.render(isTrackAudible);
  } else if (isRipx) {
    // RipX mode is built for real-audio stem editing/audition: auto-switch off synth-only mode if stems are loaded!
    if (state.sourceMode === 'tauriStems' && state.mixMode === 'synth') {
      state.mixMode = 'stems';
      updateMixModeUI();
      if (state.playing) {
        audio.startExternal(state.sourceMode, state.currentTime, state.playbackRate, state, els.hiddenVideo);
      } else {
        audio.updateLiveStemGains(state);
      }
      showToast('RipX 视图已自动切回「AI 原声分轨」实时播控');
    }
    syncDynamicLayoutMetrics();
    ripxView.syncLayersPanel();
    ripxView.resize();
    ripxView.render(isTrackAudible);
  }
}

els.mode3dBtn.addEventListener('click', () => setViewMode('3d'));
els.mode2dBtn.addEventListener('click', () => setViewMode('2d'));
if (els.modeRipxBtn) els.modeRipxBtn.addEventListener('click', () => setViewMode('ripx'));

// RipX Toolbar & Mobile Layers Drawer Bindings
if (els.ripxLayersToggle && els.ripxSidebar) {
  els.ripxLayersToggle.addEventListener('click', () => {
    const isHidden = els.ripxSidebar.classList.contains('hidden');
    els.ripxSidebar.classList.toggle('hidden', !isHidden);
    els.ripxSidebar.classList.toggle('flex', isHidden);
    setTimeout(() => ripxView.resize(), 20);
  });
}
if (els.ripxZoomXSlider) {
  els.ripxZoomXSlider.addEventListener('input', (e) => {
    state.ripx.pxPerSec = parseInt(e.target.value, 10);
    if (els.ripxZoomXLabel) els.ripxZoomXLabel.textContent = `${state.ripx.pxPerSec}px/s`;
  });
}
if (els.ripxZoomYSlider) {
  els.ripxZoomYSlider.addEventListener('input', (e) => {
    state.ripx.pxPerSemi = parseInt(e.target.value, 10);
  });
}
if (els.ripxPartialsToggle) {
  els.ripxPartialsToggle.addEventListener('click', () => {
    state.ripx.showPartials = !state.ripx.showPartials;
    els.ripxPartialsToggle.textContent = state.ripx.showPartials ? '泛音细线: 开' : '泛音细线: 关';
    els.ripxPartialsToggle.className = state.ripx.showPartials
      ? 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-fuchsia-500/20 text-fuchsia-200 border border-fuchsia-400/40 whitespace-nowrap cursor-pointer'
      : 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
  });
}
if (els.ripxFollowToggle) {
  els.ripxFollowToggle.addEventListener('click', () => {
    state.ripx.followPlayhead = !state.ripx.followPlayhead;
    els.ripxFollowToggle.textContent = state.ripx.followPlayhead ? '跟随: 开' : '跟随: 关';
    els.ripxFollowToggle.className = state.ripx.followPlayhead
      ? 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-cyan-500/20 text-cyan-300 border border-cyan-400/40 whitespace-nowrap cursor-pointer'
      : 'pill-btn text-[11px] px-2 py-1 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 whitespace-nowrap cursor-pointer';
  });
}
if (els.ripxAuditionBtn) {
  els.ripxAuditionBtn.addEventListener('click', () => {
    if (ripxView.selected) audio.auditionNoteFromStem(ripxView.selected.instId, ripxView.selected.note);
  });
}
if (els.ripxShiftDownBtn) els.ripxShiftDownBtn.addEventListener('click', () => applyRipxHarmonicEdit('shift', -1));
if (els.ripxShiftUpBtn) els.ripxShiftUpBtn.addEventListener('click', () => applyRipxHarmonicEdit('shift', 1));
if (els.ripxMuteNoteBtn) els.ripxMuteNoteBtn.addEventListener('click', () => applyRipxHarmonicEdit('mute', 0));
if (els.ripxResetStemBtn) els.ripxResetStemBtn.addEventListener('click', () => resetRipxSelectedStem());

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

els.songSelect.addEventListener('change', async (e) => {
  const val = e.target.value || '';
  els.songSelect.blur();
  if (val.startsWith('cache:')) {
    const hash = val.slice(6);
    const meta = (state.cachedSongs || []).find((s) => s.song_hash === hash);
    await loadCachedSongByHash(hash, meta ? meta.title : '缓存曲目');
    return;
  }
  if (val.startsWith('session:')) {
    activeSongLoadToken++;
    state.activeSongHash = null;
    state.pendingDrumStemPaths = null;
    state.drumSubStemsLoaded = false;
    state.hasDrumSubStems = false;
    audio.releaseAudioBuffers(els.hiddenVideo);
    const sid = val.slice(8);
    const item = (state.sessionSongs || []).find((s) => s.id === sid);
    if (item) {
      audio.audioBuffer = item.audioBuffer || null;
      audio.stemBuffers = item.stemBuffers || null;
      state.activeSongKey = val;
      const cloned = {};
      for (const inst of INSTRUMENTS) {
        cloned[inst.id] = (item.notes[inst.id] || []).map((n) => ({ ...n, played: false }));
      }
      applyLoadedSong({
        notes: cloned,
        duration: item.duration,
        bpm: item.bpm,
        beatOffset: 0,
        title: item.title,
        sourceMode: item.sourceMode,
        badgeText: item.badgeText
      });
      showToast(`已切换：${decodeDisplayTitle(item.title)}`);
      startPlayback();
    }
    return;
  }
  const demoId = val.startsWith('demo:') ? val.slice(5) : val;
  loadDemo(demoId);
  showToast(`已切换：${els.songSelect.options[els.songSelect.selectedIndex].text}`);
});

// Playback speed cycle (0.5x – 1.5x)
const RATES = [1.0, 0.75, 0.5, 1.25, 1.5];
els.rateBtn.addEventListener('click', () => {
  const idx = RATES.indexOf(state.playbackRate);
  const cur = getAuthoritativeSongTime();
  state.currentTime = cur;
  state.playbackRate = RATES[(idx + 1) % RATES.length];
  els.rateBtn.textContent = `${state.playbackRate.toFixed(state.playbackRate % 1 === 0 ? 1 : 2)}x`;
  if (state.playing) {
    audioScheduler.stop(true);
    const anchor = audio.startExternal(state.sourceMode, cur, state.playbackRate, state, els.hiddenVideo);
    audioScheduler.start(cur, state.playbackRate, anchor);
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
const QUICK_SOURCE_MODES = ['stem', 'sf2', 'synth'];
els.mixModeBtn.addEventListener('click', async () => {
  const curSrc = audio.getEffectiveTrackSource('guitar', state);
  const idx = QUICK_SOURCE_MODES.indexOf(curSrc);
  const nextSrc = QUICK_SOURCE_MODES[(idx + 1) % QUICK_SOURCE_MODES.length];
  state.mixMode = nextSrc === 'stem' ? 'stems' : 'synth';
  for (const inst of INSTRUMENTS) {
    state.trackSources[inst.id] = nextSrc;
  }
  syncTrackSourceSelectsUI();
  updateMixModeUI();
  syncTrackButtonsUI();
  if (nextSrc === 'sf2') {
    await ensureRustySynthSf2Tracks(INSTRUMENTS.map((i) => i.id), false);
  }
  if (state.playing) {
    const cur = getAuthoritativeSongTime();
    audioScheduler.stop(true);
    const anchor = audio.startExternal(state.sourceMode, cur, state.playbackRate, state, els.hiddenVideo);
    audioScheduler.start(cur, state.playbackRate, anchor);
  } else {
    audio.updateLiveStemGains(state);
  }
  const desc = {
    stem: '全部轨道切换为 AI 原声分轨',
    sf2: (audio.sf2StemBuffers || audio.hasActiveSf2()) ? '全部轨道切换为 SF2 采样音源' : '无 SF2 音色库，已回退为内置轻量合成',
    synth: '全部轨道切换为内置轻量合成器'
  };
  showToast(`音源切换：${desc[nextSrc]}`);
});

els.exportMidiBtn.addEventListener('click', exportCurrentSongToMidi);
if (els.exportWavBtn) {
  els.exportWavBtn.addEventListener('click', exportCurrentMixToWav);
}
if (els.settingsExportWavBtn) {
  els.settingsExportWavBtn.addEventListener('click', () => {
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    exportCurrentMixToWav();
  });
}
if (els.settingsExportMidiBtn) {
  els.settingsExportMidiBtn.addEventListener('click', () => {
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    exportCurrentSongToMidi();
  });
}
if (els.quantizeSelect) {
  els.quantizeSelect.value = String(state.quantizeStrength || 0);
  els.quantizeSelect.addEventListener('change', async (e) => {
    const val = Math.max(0, Math.min(1, Number(e.target.value) || 0));
    state.quantizeStrength = val;
    saveEngineConfig();
    await applyQuantizeToActiveSong(false);
  });
}
if (els.guitarToneSelect) {
  els.guitarToneSelect.addEventListener('change', async (e) => {
    const v = e.target.value;
    state.guitarTone = GUITAR_TONE_PRESETS[v] ? v : 'crunch';
    state.trackPrograms.guitar = GUITAR_TONE_PRESETS[state.guitarTone].gmProgram;
    audio.setGuitarTone(state.guitarTone);
    syncTrackSourceSelectsUI();
    saveEngineConfig();
    if (state.sf2Selection === 'auto') await syncSoundFontForCurrentSong(true);
    await invalidateAndRefreshSf2Tracks(['guitar'], true);
    showToast(`电吉他音色已切换：${GUITAR_TONE_PRESETS[state.guitarTone].label}（同步 MIDI/SF2）`);
  });
}
if (els.bassToneSelect) {
  els.bassToneSelect.addEventListener('change', async (e) => {
    const v = e.target.value;
    state.bassTone = BASS_TONE_PRESETS[v] ? v : 'finger';
    state.trackPrograms.bass = BASS_TONE_PRESETS[state.bassTone].gmProgram;
    audio.setBassTone(state.bassTone);
    syncTrackSourceSelectsUI();
    saveEngineConfig();
    await invalidateAndRefreshSf2Tracks(['bass'], true);
    showToast(`贝斯音色已切换：${BASS_TONE_PRESETS[state.bassTone].label}（同步 MIDI/SF2）`);
  });
}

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
  if (state.viewMode === 'ripx') ripxView.resize();
  els.ecoToggle.textContent = state.ecoMode ? '省电: 开' : '省电: 关';
  els.ecoToggle.className = state.ecoMode
    ? 'pill-btn text-xs px-2 py-1 rounded-xl text-slate-950 bg-emerald-400 font-semibold border border-emerald-300 whitespace-nowrap cursor-pointer'
    : 'pill-btn text-xs px-2 py-1 rounded-xl text-emerald-300 bg-emerald-500/15 border border-emerald-400/30 whitespace-nowrap cursor-pointer';
  showToast(state.ecoMode ? '省电控温模式已开启（30 FPS / 1.0 DPR）' : '已切换流畅高画质模式（60 FPS）');
});

// Settings Modal
els.settingsBtn.addEventListener('click', () => {
  syncEngineModeUI();
  syncMobileSystemSettingsUI();
  els.settingsModal.classList.remove('hidden');
  els.settingsModal.classList.add('flex');
  refreshRuntimeAndCacheUI();
  refreshLocal4060HostUI();
});

// Mobile System Controls (Auto-Rotate / Background Auto-Pause / Battery Optimization)
if (els.autoRotateToggle) {
  els.autoRotateToggle.addEventListener('click', () => {
    state.autoRotate = !state.autoRotate;
    saveEngineConfig();
    applyAutoRotateSetting(true);
    syncMobileSystemSettingsUI();
    showToast(state.autoRotate ? '已开启屏幕自动旋转（可自由切换横竖屏）' : '已锁定当前屏幕方向');
  });
}
if (els.bgAutoPauseToggle) {
  els.bgAutoPauseToggle.addEventListener('click', () => {
    state.autoPauseOnBackground = !state.autoPauseOnBackground;
    saveEngineConfig();
    syncMobileSystemSettingsUI();
    showToast(state.autoPauseOnBackground ? '已开启切后台自动暂停播放（更省电）' : '已允许切后台继续播放音乐');
  });
}
if (els.batteryOptBtn) {
  els.batteryOptBtn.addEventListener('click', () => {
    const ab = getAndroidBridge();
    if (ab && typeof ab.openBatteryOptimizationSettings === 'function') {
      ab.openBatteryOptimizationSettings();
      setTimeout(syncMobileSystemSettingsUI, 1500);
    } else {
      showToast('请在手机系统设置 → 应用电池管理中开启「无限制/允许后台运行」');
    }
  });
}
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

// Dual-Engine Switcher & Remote GPU Settings Persistence
els.computeModeLocalBtn.addEventListener('click', () => {
  state.computeMode = 'local';
  saveEngineConfig();
  syncEngineModeUI();
  showToast('已切换为「手机本地离线引擎」（断网可用）');
});
els.computeModeRemoteBtn.addEventListener('click', () => {
  state.computeMode = 'remote_gpu';
  saveEngineConfig();
  syncEngineModeUI();
  refreshLocal4060HostUI();
  showToast('已切换为「远程 GPU 高精引擎（RTX 4060 / 云端）」');
});
els.remoteUrlInput.addEventListener('change', (e) => {
  state.remoteUrl = normalizeRemoteUrl(e.target.value);
  e.target.value = state.remoteUrl;
  saveEngineConfig();
});
els.remoteTokenInput.addEventListener('change', (e) => {
  state.remoteToken = e.target.value.trim();
  saveEngineConfig();
});
els.remoteFormatSelect.addEventListener('change', (e) => {
  state.remoteStemFormat = e.target.value === 'ogg' ? 'ogg' : 'mp3';
  saveEngineConfig();
});
els.testRemoteBtn.addEventListener('click', testRemoteGpuConnection);

// Desktop-only One-Click Local RTX 4060 Deploy / Start / Stop
if (els.localGpuProxyInput) {
  els.localGpuProxyInput.addEventListener('change', (e) => {
    state.localGpuProxy = e.target.value.trim();
    saveEngineConfig();
  });
}
if (els.install4060Btn) {
  els.install4060Btn.addEventListener('click', async () => {
    if (!isTauriApp) return;
    state.localGpuProxy = (els.localGpuProxyInput.value || '').trim();
    saveEngineConfig();
    try {
      const workDir = await window.__TAURI__.core.invoke('install_local_gpu_server', {
        proxy: state.localGpuProxy || null,
        port: 8765
      });
      showToast(`已弹出 PowerShell 安装窗口（目录：${workDir}），完成后点击「一键启动」`, 5500);
      setTimeout(refreshLocal4060HostUI, 3000);
    } catch (err) {
      showToast(`启动部署脚本失败：${err}`, 5000);
    }
  });
}
if (els.start4060Btn) {
  els.start4060Btn.addEventListener('click', async () => {
    if (!isTauriApp) return;
    state.localGpuProxy = (els.localGpuProxyInput.value || '').trim();
    state.remoteToken = (els.remoteTokenInput.value || '').trim();
    saveEngineConfig();
    els.start4060Btn.disabled = true;
    els.start4060Btn.textContent = '启动中...';
    try {
      const st = await window.__TAURI__.core.invoke('start_local_gpu_server', {
        token: state.remoteToken || null,
        proxy: state.localGpuProxy || null,
        port: 8765
      });
      state.remoteUrl = st.local_url || 'http://127.0.0.1:8765';
      els.remoteUrlInput.value = state.remoteUrl;
      saveEngineConfig();

      // Wait up to 16s for uvicorn /health to come online
      let ready = false;
      for (let i = 0; i < 20; i++) {
        await new Promise((r) => setTimeout(r, 800));
        try {
          const r = await fetchWithTimeout(`${state.remoteUrl}/health`, {
            method: 'GET',
            headers: buildRemoteHeaders()
          }, 1500);
          if (r.ok) { ready = true; break; }
        } catch (_) {}
      }
      await refreshLocal4060HostUI();
      if (ready) {
        await testRemoteGpuConnection();
      } else {
        showToast('本机 4060 服务已拉起（首次加载模型可能需数秒），可稍候点击「测试连接」查看状态', 5000);
      }
    } catch (err) {
      showToast(`${err}`, 5200);
      await refreshLocal4060HostUI();
    } finally {
      els.start4060Btn.disabled = false;
    }
  });
}
if (els.stop4060Btn) {
  els.stop4060Btn.addEventListener('click', async () => {
    if (!isTauriApp) return;
    try {
      await window.__TAURI__.core.invoke('stop_local_gpu_server', {
        port: 8765,
        token: state.remoteToken || null
      });
      await refreshLocal4060HostUI();
      showToast('已停止本机 RTX 4060 服务并释放显存');
    } catch (err) {
      showToast(`停止失败：${err}`);
    }
  });
}
if (els.local4060AutoStopToggle) {
  els.local4060AutoStopToggle.addEventListener('click', async () => {
    state.localGpuAutoStop = !state.localGpuAutoStop;
    saveEngineConfig();
    syncLocal4060AutoStopUI();
    if (isTauriApp) {
      try {
        await window.__TAURI__.core.invoke('set_local_gpu_auto_stop', { enabled: state.localGpuAutoStop });
      } catch (_) {}
    }
    showToast(
      state.localGpuAutoStop
        ? '已开启：关闭软件窗口时自动停止本机 4060 服务并释放显存'
        : '已关闭：关闭软件窗口后将保留 4060 服务在后台继续供手机连接'
    );
  });
}

// Remote Failure / Timeout Modal Actions
els.remoteFallbackLocalBtn.addEventListener('click', async () => {
  hideRemoteErrorModal();
  state.computeMode = 'local';
  saveEngineConfig();
  syncEngineModeUI();
  showToast('已一键切回手机本地离线引擎，正在继续解析...');
  const fn = pendingRemoteFallbackAction;
  pendingRemoteFallbackAction = null;
  if (fn) await fn();
});
els.remoteOpenSettingsBtn.addEventListener('click', () => {
  hideRemoteErrorModal();
  pendingRemoteFallbackAction = null;
  syncEngineModeUI();
  els.settingsModal.classList.remove('hidden');
  els.settingsModal.classList.add('flex');
  refreshRuntimeAndCacheUI();
});
els.remoteErrorCancelBtn.addEventListener('click', () => {
  hideRemoteErrorModal();
  pendingRemoteFallbackAction = null;
});

els.engineSelect.addEventListener('change', (e) => {
  state.engineMode = e.target.value;
  saveEngineConfig();
  showToast(`已切换本地分离引擎：${els.engineSelect.options[els.engineSelect.selectedIndex].text}`);
});
els.thermalSelect.addEventListener('change', (e) => {
  state.thermalMode = e.target.value;
  saveEngineConfig();
  showToast(`已切换温控策略：${els.thermalSelect.options[els.thermalSelect.selectedIndex].text}`);
});

els.resetMixBtn.addEventListener('click', () => {
  state.solo = null;
  state.masterVolume = 0.82;
  state.masterMuted = false;
  audio.setMasterVolume(0.82);
  audio.setMasterMuted(false);
  syncMasterVolumeUI();
  saveEngineConfig();
  for (const inst of INSTRUMENTS) {
    state.mute[inst.id] = false;
    state.volumes[inst.id] = 1.0;
  }
  els.volumeSlidersGrid.querySelectorAll('.vol-slider').forEach((s) => { s.value = 100; });
  els.volumeSlidersGrid.querySelectorAll('[data-vol-label]').forEach((l) => { l.textContent = '100%'; });
  syncTrackButtonsUI();
  showToast('已重置主音量（82%）及 9 乐器混音推子');
});

function handleMasterVolumeInput(rawPct) {
  const pct = Math.max(0, Math.min(125, parseInt(rawPct, 10) || 0));
  state.masterVolume = pct / 100;
  state.masterMuted = pct <= 0;
  audio.setMasterVolume(state.masterVolume);
  audio.setMasterMuted(state.masterMuted);
  syncMasterVolumeUI();
  saveEngineConfig();
}

if (els.masterVolSlider) {
  els.masterVolSlider.addEventListener('input', (e) => handleMasterVolumeInput(e.target.value));
}
if (els.settingsMasterVolSlider) {
  els.settingsMasterVolSlider.addEventListener('input', (e) => handleMasterVolumeInput(e.target.value));
}
if (els.masterMuteBtn) {
  els.masterMuteBtn.addEventListener('click', () => {
    if (state.masterMuted || state.masterVolume <= 0) {
      if (state.masterVolume <= 0) state.masterVolume = 0.82;
      state.masterMuted = false;
    } else {
      state.masterMuted = true;
    }
    audio.setMasterVolume(state.masterVolume);
    audio.setMasterMuted(state.masterMuted);
    syncMasterVolumeUI();
    saveEngineConfig();
  });
}

if (els.sf2Select) {
  els.sf2Select.addEventListener('change', async (e) => {
    state.sf2Selection = e.target.value || 'auto';
    saveEngineConfig();
    await syncSoundFontForCurrentSong(false);
  });
}

if (els.importSf2PackBtn) {
  els.importSf2PackBtn.addEventListener('click', async () => {
    if (!isTauriApp) {
      showToast('请在桌面或手机客户端导入 .sf2 / .zip 音色库包');
      return;
    }
    try {
      const selected = await window.__TAURI__.dialog.open({
        multiple: false,
        filters: [{ name: 'SoundFont2 音色库 (.sf2 / .zip)', extensions: ['sf2', 'zip'] }]
      });
      if (!selected) return;
      await importSoundFontPackFromPath(selected);
    } catch (err) {
      hideAnalyzeOverlay();
      showToast(`导入 SF2 失败：${err}`);
    }
  });
}

els.importOnnxBtn.addEventListener('click', async () => {
  if (!isTauriApp) { showToast('请在 Tauri 桌面或手机客户端导入 .zip 模型包或 .onnx 模型'); return; }
  try {
    const selected = await window.__TAURI__.dialog.open({
      multiple: false,
      filters: [{ name: 'AI 模型包 (.zip / .onnx)', extensions: ['zip', 'onnx'] }]
    });
    if (!selected) return;
    await importModelPackFromPath(selected);
  } catch (err) {
    hideAnalyzeOverlay();
    showToast(`模型导入失败：${err}`);
  }
});

els.importSf2Btn.addEventListener('click', async () => {
  if (!isTauriApp) { showToast('SF2 SoundFont 高拟真渲染仅在 Tauri 客户端可用'); return; }
  try {
    const activeMeta = audio.getActiveSf2Meta();
    let sf2Path = activeMeta && activeMeta.path ? activeMeta.path : '';
    if (!sf2Path) {
      sf2Path = await window.__TAURI__.dialog.open({
        multiple: false,
        filters: [{ name: 'SoundFont2', extensions: ['sf2'] }]
      });
      if (!sf2Path) return;
    }
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    showAnalyzeOverlay('正在用 SoundFont2 离线精渲 9 乐器音频', 'Rustysynth 高拟真整轨渲染中...', 55);
    const gPreset = GUITAR_TONE_PRESETS[state.guitarTone] || GUITAR_TONE_PRESETS.crunch;
    const bPreset = BASS_TONE_PRESETS[state.bassTone] || BASS_TONE_PRESETS.finger;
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
        drums: state.notes.drums,
        guitar_program: gPreset.gmProgram,
        bass_program: bPreset.gmProgram
      }
    });
    const ctx = audio.ensureCtx();
    const url = window.__TAURI__.core.convertFileSrc(wavPath);
    const resp = await fetch(url);
    audio.audioBuffer = await ctx.decodeAudioData(await resp.arrayBuffer());
    audio.stemBuffers = null;
    state.sourceMode = 'audioBuffer';
    els.modeBadge.textContent = 'SF2 离线精渲';
    updateMixModeUI();
    hideAnalyzeOverlay();
    seekTo(0);
    togglePlay();
    showToast('SoundFont2 9乐器离线精渲完成！');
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
  if ((e.key === 'Delete' || e.key === 'Backspace') && state.viewMode === 'ripx' && ripxView.selected) {
    e.preventDefault();
    applyRipxHarmonicEdit('mute', 0);
    return;
  }
  if (e.key === 'Escape') {
    document.body.classList.remove('hud-hidden');
    els.settingsModal.classList.add('hidden');
    els.settingsModal.classList.remove('flex');
    hideRemoteErrorModal();
    return;
  }
  const m = kbMap[e.key.toLowerCase()];
  if (m) {
    if (isTrackAudible('piano')) audio.playPiano(m, 0.55, 0.85 * (state.volumes.piano ?? 1.0));
    stage3d.triggerManualKeyVisual(m, state.ecoMode);
  }
});

// =============================================================================
// 10. MAIN ANIMATION LOOP + BACKGROUND LIFECYCLE + MEDIASESSION CONTROLS
// =============================================================================
let lastDrawTime = 0;
let rafId = null;

// Visual-only callback: audio notes are strictly scheduled by AudioClockScheduler on AudioContext.currentTime!
function noopVisualTrigger() {}

function stopAnimationLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function startAnimationLoop() {
  if (rafId !== null || document.hidden) return;
  lastDrawTime = 0;
  rafId = requestAnimationFrame(animate);
}

function switchPlaylistTrack(delta) {
  const sel = els.songSelect;
  if (!sel || sel.options.length === 0) return;
  const idx = Math.max(0, sel.selectedIndex);
  const nextIdx = (idx + delta + sel.options.length) % sel.options.length;
  sel.selectedIndex = nextIdx;
  sel.dispatchEvent(new Event('change'));
}

function handleMediaAction(action, value) {
  if (action === 'play') startPlayback();
  else if (action === 'pause') pausePlayback();
  else if (action === 'prev') switchPlaylistTrack(-1);
  else if (action === 'next') switchPlaylistTrack(1);
  else if (action === 'seek' && typeof value === 'number' && Number.isFinite(value)) seekTo(value);
}

window.__AEROSTAGE_MEDIA_ACTION__ = handleMediaAction;

if ('mediaSession' in navigator) {
  try {
    navigator.mediaSession.setActionHandler('play', () => handleMediaAction('play'));
    navigator.mediaSession.setActionHandler('pause', () => handleMediaAction('pause'));
    navigator.mediaSession.setActionHandler('previoustrack', () => handleMediaAction('prev'));
    navigator.mediaSession.setActionHandler('nexttrack', () => handleMediaAction('next'));
    navigator.mediaSession.setActionHandler('seekto', (details) => {
      if (details && typeof details.seekTime === 'number') handleMediaAction('seek', details.seekTime);
    });
  } catch (_) {}
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    // Always suspend 3D/2D canvas rAF while in background to save battery & heat!
    stopAnimationLoop();
    // Auto-pause music playback if enabled (AI analysis stays 100% alive in Rust + KeepAliveService!)
    if (state.autoPauseOnBackground && state.playing && !state.isAnalyzing) {
      pausePlayback();
    }
  } else {
    startAnimationLoop();
    syncMobileSystemSettingsUI();
  }
});

function animate(now) {
  if (document.hidden) {
    rafId = null;
    return;
  }
  rafId = requestAnimationFrame(animate);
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

  // Read authoritative AudioContext playback position (NEVER advance music clock by rAF dt!)
  if (state.playing) {
    state.currentTime = getAuthoritativeSongTime();

    // A-B Loop / end fallback for videoStream/audioBuffer (synth/stems already handled on audio clock)
    if (state.sourceMode === 'videoStream' || state.sourceMode === 'audioBuffer') {
      if (state.loopA !== null && state.loopB !== null && state.currentTime >= state.loopB) {
        seekTo(state.loopA);
      } else if (state.currentTime >= state.duration) {
        state.currentTime = state.duration;
        pausePlayback();
      }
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
    noopVisualTrigger,
    liveFreqBins,
    audio.streamAnalyser
  );

  for (const inst of INSTRUMENTS) {
    if (leds[inst.id]) leds[inst.id].classList.toggle('led-active', !!hitFlags[inst.id]);
  }

  if (state.viewMode === '2d') {
    daw2d.render(isTrackAudible);
  } else if (state.viewMode === 'ripx') {
    ripxView.render(isTrackAudible);
  }
}

// =============================================================================
// 11. BOOT
// =============================================================================
audio.setGuitarTone(state.guitarTone);
audio.setBassTone(state.bassTone);
audio.setMasterVolume(state.masterVolume);
audio.setMasterMuted(state.masterMuted);
syncMasterVolumeUI();
buildInstrumentMixerUI();
syncEngineModeUI();
syncMobileSystemSettingsUI();
applyAutoRotateSetting(false);
loadDemo('cyber_rock');
syncTrackButtonsUI();
syncDynamicLayoutMetrics();
stage3d.applyCamera(1);
if (isTauriApp) {
  window.__TAURI__.core.invoke('set_local_gpu_auto_stop', { enabled: state.localGpuAutoStop }).catch(() => {});
  refreshRuntimeAndCacheUI();
}
void refreshSoundFontsAndAutoLoad(true);
startAnimationLoop();
