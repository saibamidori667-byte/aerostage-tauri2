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
import { ProgressTracker, FrameStatsTracker, deduplicateQuantizedTrack } from './stabilityUtils.js';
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
  // Default OFF so locking screen or switching apps keeps playing music continuously!
  autoPauseOnBackground: savedEngineCfg.autoPauseOnBackground === true,
  isAnalyzing: false,
  sourceMode: 'synth', // 'synth' | 'tauriStems' | 'audioBuffer' | 'videoStream'
  mixMode: 'stems',    // 'stems' | 'synth' | 'hybrid' (when tauriStems active)
  computeMode: savedEngineCfg.computeMode === 'remote_gpu' ? 'remote_gpu' : 'local',
  engineMode: savedEngineCfg.engineMode || 'auto',  // 'auto' | 'ai' | 'fast_dsp'
  thermalMode: savedEngineCfg.thermalMode || 'balanced',
  remoteUrl: savedEngineCfg.remoteUrl || 'http://192.168.1.100:8765',
  remoteToken: savedEngineCfg.remoteToken || '',
  remoteGpuName: savedEngineCfg.remoteGpuName || '',
  remoteCloudBilled: !!savedEngineCfg.remoteCloudBilled,
  remoteGpuRatePerSec: Number(savedEngineCfg.remoteGpuRatePerSec || 0),
  monthlyCreditUsd: Number(savedEngineCfg.monthlyCreditUsd || 30),
  recentTaskDurations: [],
  remoteStemFormat: savedEngineCfg.remoteStemFormat === 'ogg' ? 'ogg' : 'mp3',
  remoteTranscriptionMode: ['stems_default', 'dettato_mix', 'yourmt3_mix', 'muscriptor_mix'].includes(savedEngineCfg.remoteTranscriptionMode)
    ? savedEngineCfg.remoteTranscriptionMode
    : 'stems_default',
  localGpuProxy: savedEngineCfg.localGpuProxy || '',
  localGpuAutoStop: savedEngineCfg.localGpuAutoStop !== false,
  taskQueue: [],
  activeQueueTaskId: null,
  queueOverlayHidden: false,
  activeRemoteFetch: null,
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
  activeStemPaths: null,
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
      remoteGpuName: state.remoteGpuName,
      remoteCloudBilled: state.remoteCloudBilled,
      remoteGpuRatePerSec: state.remoteGpuRatePerSec,
      monthlyCreditUsd: state.monthlyCreditUsd,
      remoteStemFormat: state.remoteStemFormat,
      remoteTranscriptionMode: state.remoteTranscriptionMode,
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

function formatShortGpuName(raw) {
  const s = String(raw || '').trim();
  if (!s) return '';
  const rtx = s.match(/RTX\s*\d{4}(?:\s*Ti|\s*SUPER)?/i);
  if (rtx) return rtx[0].toUpperCase().replace(/\s+/g, ' ');
  if (/A100/i.test(s)) return 'A100';
  if (/A10G/i.test(s)) return 'A10G';
  if (/A10\b/i.test(s)) return 'A10';
  if (/\bL40S?\b/i.test(s)) return s.match(/\bL40S?\b/i)[0].toUpperCase();
  if (/\bL4\b/i.test(s)) return 'L4';
  if (/\bT4\b/i.test(s)) return 'T4';
  if (/Modal Serverless/i.test(s)) return '云端 GPU';
  return s.replace(/NVIDIA\s*GeForce\s*/i, '').replace(/NVIDIA\s*/i, '').replace(/\(.*?\)/g, '').trim().slice(0, 18);
}

function getRemoteGpuDisplayName() {
  return formatShortGpuName(state.remoteGpuName) || '远程 GPU';
}

function getRemoteGpuShortLabel() {
  const short = formatShortGpuName(state.remoteGpuName);
  if (!short || short === '云端 GPU') return '远程 GPU';
  return /GPU/i.test(short) ? short : `${short} GPU`;
}

function makeShortModeBadge(fullText) {
  const s = String(fullText || '');
  const gpuShort = formatShortGpuName(s);
  if (s.includes('RoFormer')) return gpuShort ? `${gpuShort} · RoFormer` : 'GPU · RoFormer';
  if (gpuShort && /demucs/i.test(s)) return `${gpuShort} · Demucs`;
  if (gpuShort) return `${gpuShort} · GPU`;
  if (/remote|gpu/i.test(s)) return `${getRemoteGpuShortLabel()}`;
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
  queueBtn: $('queue-btn'),
  queueBtnDot: $('queue-btn-dot'),
  queueBtnLabel: $('queue-btn-label'),
  engineStatusDot: $('engine-status-dot'),
  engineBtnLabel: $('engine-btn-label'),
  settingsModal: $('settings-modal'),
  settingsCloseBtn: $('settings-close-btn'),
  runtimeSummary: $('runtime-summary'),
  computeModeLocalBtn: $('compute-mode-local'),
  computeModeRemoteBtn: $('compute-mode-remote'),
  remoteGpuCardBadge: $('remote-gpu-card-badge'),
  remoteGpuPanel: $('remote-gpu-panel'),
  localEnginePanel: $('local-engine-panel'),
  remoteUrlInput: $('remote-url-input'),
  remoteTokenInput: $('remote-token-input'),
  remoteFormatSelect: $('remote-format-select'),
  remoteTranscriptionModeSelect: $('remote-transcription-mode-select'),
  testRemoteBtn: $('test-remote-btn'),
  remoteHealthBox: $('remote-health-box'),
  cloudBudgetBox: $('cloud-budget-box'),
  cloudRateText: $('cloud-rate-text'),
  cloudBudgetText: $('cloud-budget-text'),
  cloudBudgetBar: $('cloud-budget-bar'),
  cloudBudgetResetBtn: $('cloud-budget-reset-btn'),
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
  diagEngineBadge: $('diag-engine-badge'),
  diagMetricsBox: $('diag-metrics-box'),
  diagRefreshBtn: $('diag-refresh-btn'),
  diagResetBtn: $('diag-reset-btn'),
  diagExportJsonBtn: $('diag-export-json-btn'),
  diagPrerenderSegBtn: $('diag-prerender-seg-btn'),
  cachedSongsList: $('cached-songs-list'),
  clearCacheBtn: $('clear-cache-btn'),
  analyzeOverlay: $('analyze-overlay'),
  analyzeTitle: $('analyze-title'),
  analyzeDesc: $('analyze-desc'),
  analyzeBar: $('analyze-bar'),
  analyzePct: $('analyze-pct'),
  analyzeOverallSub: $('analyze-overall-sub'),
  analyzeElapsed: $('analyze-elapsed'),
  analyzeEta: $('analyze-eta'),
  analyzeCostSep: $('analyze-cost-sep'),
  analyzeCost: $('analyze-cost'),
  analyzeHeartbeat: $('analyze-heartbeat'),
  analyzeStages: $('analyze-stages'),
  analyzeStepLabel: $('analyze-step-label'),
  analyzeStepPct: $('analyze-step-pct'),
  analyzeStepBar: $('analyze-step-bar'),
  analyzeQueueInfo: $('analyze-queue-info'),
  analyzeBgBtn: $('analyze-bg-btn'),
  analyzeCancelBtn: $('analyze-cancel-btn'),
  queueModal: $('queue-modal'),
  queueSummary: $('queue-summary'),
  queueCloseBtn: $('queue-close-btn'),
  queueList: $('queue-list'),
  queueClearDoneBtn: $('queue-clear-done-btn'),
  queueCancelAllBtn: $('queue-cancel-all-btn'),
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
  if (ab && typeof ab.updateMediaNotification === 'function' && !(nativeClock && nativeClock.active)) {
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

const progressTracker = new ProgressTracker();
const frameStats = new FrameStatsTracker(120);
let analyzeTimerId = null;
let analyzeStartMs = 0;

function inferAnalyzeStageAndStep(pct, desc, explicitStage = null) {
  const s = String(desc || '');
  let stage = 0;
  if (explicitStage === 'load_audio') stage = 4;
  else if (explicitStage === 'commit_cache' || explicitStage === 'stage4_export') stage = 4;
  else if (explicitStage === 'musicology' || explicitStage === 'stage3_musicology' || explicitStage === 'download_stems') stage = 3;
  else if (explicitStage === 'transcription' || explicitStage === 'stage2_transcription') stage = 2;
  else if (explicitStage === 'separation' || explicitStage === 'stage1_separation') stage = 1;
  else if (/阶段\s*1|RoFormer|htdemucs|分离|HPSS|频谱分轨/.test(s)) stage = 1;
  else if (/阶段\s*2|扒谱|转录|钢琴|吉他|贝斯|人声|DrumSep|鼓件|RipX/.test(s)) stage = 2;
  else if (/阶段\s*3|节拍|BPM|量化|调性|去重|乐理/.test(s)) stage = 3;
  else if (/阶段\s*4|回传|解码|缓存|封装|提交|完成|母带|SoundFont|播放器|音轨/.test(s)) stage = 4;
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
    stepPct = Math.max(0, Math.min(100, Math.round(((pct - meta.min) / span) * 100)));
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

const CLOUD_USAGE_STORAGE_KEY = 'aerostage_cloud_usage_v1';

function _currentMonthKey() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}`;
}

function loadCloudUsage() {
  const curMonth = _currentMonthKey();
  try {
    const raw = JSON.parse(localStorage.getItem(CLOUD_USAGE_STORAGE_KEY) || '{}');
    if (raw && raw.month === curMonth) {
      return {
        month: curMonth,
        totalCostUsd: Number(raw.totalCostUsd || 0),
        totalGpuSec: Number(raw.totalGpuSec || 0),
        songCount: Number(raw.songCount || 0)
      };
    }
  } catch (_) {}
  return { month: curMonth, totalCostUsd: 0, totalGpuSec: 0, songCount: 0 };
}

function saveCloudUsage(usage) {
  try {
    localStorage.setItem(CLOUD_USAGE_STORAGE_KEY, JSON.stringify(usage));
  } catch (_) {}
}

function recordCloudUsage(gpuSec, costUsd) {
  const u = loadCloudUsage();
  u.totalGpuSec += Math.max(0, Number(gpuSec || 0));
  u.totalCostUsd += Math.max(0, Number(costUsd || 0));
  u.songCount += 1;
  saveCloudUsage(u);
  renderCloudBudgetUI();
}

function resetCloudUsage() {
  saveCloudUsage({ month: _currentMonthKey(), totalCostUsd: 0, totalGpuSec: 0, songCount: 0 });
  renderCloudBudgetUI();
  showToast('已重置本月云端消耗估算统计');
}

function isCloudBilledEndpoint(url = state.remoteUrl) {
  if (state.computeMode !== 'remote_gpu') return false;
  if (/modal\.run/i.test(String(url || ''))) return true;
  return !!state.remoteCloudBilled && !/^https?:\/\/(127\.0\.0\.1|localhost|192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(String(url || ''));
}

function getEstimatedGpuRatePerSec() {
  if (Number(state.remoteGpuRatePerSec) > 0) return Number(state.remoteGpuRatePerSec);
  const g = String(state.remoteGpuName || '').toUpperCase();
  if (g.includes('A100')) return 0.000671;
  if (g.includes('A10')) return 0.000394;
  if (g.includes('T4')) return 0.000252;
  return 0.000310; // L4 + 4vCPU + 16GiB RAM
}

function getDefaultTaskDurationSec() {
  if (state.recentTaskDurations && state.recentTaskDurations.length > 0) {
    const avg = state.recentTaskDurations.reduce((a, b) => a + b, 0) / state.recentTaskDurations.length;
    return Math.max(15, Math.round(avg));
  }
  if (state.computeMode !== 'remote_gpu') return 75;
  if (state.remoteTranscriptionMode === 'yourmt3_mix') return 65;
  if (state.remoteTranscriptionMode === 'dettato_mix') return 55;
  return 95;
}

function recordTaskDuration(sec) {
  const s = Number(sec);
  if (!Number.isFinite(s) || s < 3 || s > 1800) return;
  state.recentTaskDurations = [...(state.recentTaskDurations || []).slice(-7), s];
}

function formatDurationShort(sec) {
  const s = Math.max(0, Math.round(Number(sec || 0)));
  const m = Math.floor(s / 60);
  const r = s % 60;
  if (m === 0) return `${r}s`;
  return `${m}:${r < 10 ? '0' : ''}${r}`;
}

function formatUsd(val) {
  const n = Math.max(0, Number(val || 0));
  if (n >= 1) return `$${n.toFixed(2)}`;
  return `$${n.toFixed(3)}`;
}

function renderCloudBudgetUI() {
  if (!els.cloudBudgetBox) return;
  const show = state.computeMode === 'remote_gpu' && isCloudBilledEndpoint(state.remoteUrl);
  els.cloudBudgetBox.classList.toggle('hidden', !show);
  if (!show) return;
  const rate = getEstimatedGpuRatePerSec();
  const credit = Number(state.monthlyCreditUsd || 30);
  const usage = loadCloudUsage();
  const remaining = Math.max(0, credit - usage.totalCostUsd);
  const pct = Math.max(0, Math.min(100, (usage.totalCostUsd / Math.max(1, credit)) * 100));
  const gpuShort = getRemoteGpuDisplayName();
  const estPerSong = rate * getDefaultTaskDurationSec();
  if (els.cloudRateText) {
    els.cloudRateText.textContent = `${gpuShort} 约 ${formatUsd(estPerSong)}/首（${(rate * 3600).toFixed(2)} $/h）`;
  }
  if (els.cloudBudgetText) {
    els.cloudBudgetText.textContent = `本月估算消耗 ${formatUsd(usage.totalCostUsd)} / $${credit.toFixed(2)}（${usage.songCount} 首）· 剩余约 ${formatUsd(remaining)}`;
  }
  if (els.cloudBudgetBar) {
    els.cloudBudgetBar.style.width = `${pct.toFixed(1)}%`;
  }
}

let analyzeEtaSec = null;
let analyzeLastPct = 0;
let analyzeServerCostUsd = null;

function refreshAnalyzeTelemetry(pctOverride = null) {
  const elapsedSec = analyzeStartMs > 0 ? Math.max(0, (performance.now() - analyzeStartMs) / 1000) : 0;
  const pct = pctOverride !== null ? pctOverride : analyzeLastPct;
  if (els.analyzeEta) {
    if (pct >= 98) {
      els.analyzeEta.textContent = '即将完成';
    } else if (analyzeEtaSec !== null) {
      els.analyzeEta.textContent = `预计剩余 ~${formatDurationShort(analyzeEtaSec)}`;
    } else {
      els.analyzeEta.textContent = '正在估算剩余时长...';
    }
  }
  const showCost = state.computeMode === 'remote_gpu' && isCloudBilledEndpoint(state.remoteUrl);
  if (els.analyzeCostSep) els.analyzeCostSep.classList.toggle('hidden', !showCost);
  if (els.analyzeCost) {
    els.analyzeCost.classList.toggle('hidden', !showCost);
    if (showCost) {
      const rate = getEstimatedGpuRatePerSec();
      const remSec = analyzeEtaSec !== null ? analyzeEtaSec : Math.max(10, getDefaultTaskDurationSec() - elapsedSec);
      const estTotalCost = Math.max(analyzeServerCostUsd || 0, (elapsedSec + remSec) * rate);
      els.analyzeCost.textContent = analyzeServerCostUsd !== null
        ? `已用 ${formatUsd(analyzeServerCostUsd)} / 预计 ~${formatUsd(estTotalCost)}`
        : `预计消耗 ~${formatUsd(estTotalCost)}`;
    }
  }
}

function updateAnalyzeProgress(pct, desc = null, meta = {}) {
  const res = progressTracker.apply({
    taskId: meta.taskId || null,
    stage: meta.stage || null,
    seq: meta.seq ?? null,
    pct
  });
  if (!res.accepted) return false;

  const safePct = res.pct;
  if (desc !== null && desc !== undefined && els.analyzeDesc) {
    els.analyzeDesc.textContent = String(desc);
  }
  const curDesc = els.analyzeDesc ? els.analyzeDesc.textContent : '';
  const { stage, stepPct } = inferAnalyzeStageAndStep(safePct, curDesc, res.stage);

  if (els.analyzeBar) els.analyzeBar.style.width = `${safePct}%`;
  if (els.analyzePct) els.analyzePct.textContent = `${safePct}%`;
  if (els.analyzeOverallSub) els.analyzeOverallSub.textContent = `${safePct}%`;
  if (els.analyzeStepLabel) els.analyzeStepLabel.textContent = ANALYZE_STAGE_META[stage].label;
  if (els.analyzeStepPct) els.analyzeStepPct.textContent = `${stepPct}%`;
  if (els.analyzeStepBar) els.analyzeStepBar.style.width = `${stepPct}%`;
  renderAnalyzeStagePills(stage);

  analyzeLastPct = safePct;
  if (meta.serverCostUsd !== undefined && meta.serverCostUsd !== null && Number.isFinite(Number(meta.serverCostUsd))) {
    analyzeServerCostUsd = Number(meta.serverCostUsd);
  }
  const elapsedSec = analyzeStartMs > 0 ? Math.max(0, (performance.now() - analyzeStartMs) / 1000) : 0;
  if (safePct >= 12 && safePct < 99 && elapsedSec >= 4) {
    const rawRem = Math.max(1, Math.min(900, (elapsedSec * (100 - safePct)) / safePct));
    analyzeEtaSec = analyzeEtaSec === null ? rawRem : (analyzeEtaSec * 0.72 + rawRem * 0.28);
  } else if (safePct >= 99) {
    analyzeEtaSec = 1;
  }
  refreshAnalyzeTelemetry(safePct);

  if (state.activeQueueTaskId) {
    const qItem = state.taskQueue.find((t) => t.id === state.activeQueueTaskId);
    if (qItem && qItem.status === 'running') {
      qItem.progress = safePct;
      qItem.message = curDesc;
      renderQueueUI();
    }
  }
  return true;
}

function showAnalyzeOverlay(title, desc, pct = 4, stage = 'prepare_decode') {
  const taskId = progressTracker.beginTask(pct, stage);
  if (!state.queueOverlayHidden) {
    els.analyzeOverlay.classList.remove('hidden');
    els.analyzeOverlay.classList.add('flex');
  }
  els.analyzeTitle.textContent = title;
  analyzeStartMs = performance.now();
  analyzeEtaSec = null;
  analyzeLastPct = pct;
  analyzeServerCostUsd = null;
  if (els.analyzeElapsed) els.analyzeElapsed.textContent = '已用 0:00';
  if (els.analyzeHeartbeat) els.analyzeHeartbeat.textContent = '实时运行中';
  updateAnalyzeProgress(pct, desc, { taskId, stage });

  if (analyzeTimerId) clearInterval(analyzeTimerId);
  let dotPhase = 0;
  // Real elapsed-time & liveness indicator ONLY — NEVER fabricates or inflates percentages!
  analyzeTimerId = setInterval(() => {
    const now = performance.now();
    const sec = Math.max(0, Math.floor((now - analyzeStartMs) / 1000));
    const m = Math.floor(sec / 60);
    const r = sec % 60;
    if (els.analyzeElapsed) {
      els.analyzeElapsed.textContent = `已用 ${m}:${r < 10 ? '0' : ''}${r}`;
    }
    if (analyzeEtaSec !== null && analyzeEtaSec > 1) {
      analyzeEtaSec = Math.max(1, analyzeEtaSec - 0.5);
    }
    refreshAnalyzeTelemetry();
    dotPhase = (dotPhase + 1) % 4;
    if (els.analyzeHeartbeat) {
      els.analyzeHeartbeat.textContent = `实时运行中${'.'.repeat(dotPhase)}`;
    }
  }, 500);
  return taskId;
}

function hideAnalyzeOverlay() {
  if (analyzeTimerId) {
    clearInterval(analyzeTimerId);
    analyzeTimerId = null;
  }
  progressTracker.endTask();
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
      void auditionNoteWithLazyStem(instId, note);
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
      syncNativeAudioMix();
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
      if (nativeClock.active) {
        syncNativeAudioMix();
        updateMixModeUI();
        return;
      }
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
      if (nativeClock.active) {
        syncNativeAudioMix();
        return;
      }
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
  syncNativeAudioMix();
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
  else if (only === 'sf2') els.mixModeBtn.textContent = (nativeClock.active || audio.sf2StemBuffers || audio.hasActiveSf2()) ? 'SF2采样音源' : '轻量合成(回退)';
  else els.mixModeBtn.textContent = '内置轻量合成';
}

// =============================================================================
// 5A. NATIVE RUST MULTI-TRACK STREAMING AUDIO & SF2 CLOCK BRIDGE
// =============================================================================
const nativeClock = {
  active: false,
  playing: false,
  posSec: 0,
  rate: 1.0,
  syncedAtMs: 0,
  backend: '',
  pollId: null,
  syncSeq: 0
};

function isNativeRuntimeAvailable() {
  return typeof window !== 'undefined' && !!(window.__TAURI__ && window.__TAURI__.core);
}

function shouldUseNativeAudio() {
  return isNativeRuntimeAvailable() && (state.sourceMode === 'tauriStems' || state.sourceMode === 'synth');
}

function resolveSf2PathForNative() {
  if (state.sf2Selection === 'builtin_synth') return null;
  const activeMeta = audio.getActiveSf2Meta();
  if (activeMeta && activeMeta.path) return activeMeta.path;
  const catalog = state.sf2Catalog || [];
  let chosen = state.sf2Selection === 'auto'
    ? pickAutoSoundFont(catalog, state.notes)
    : (catalog.find((c) => c.id === state.sf2Selection) || pickAutoSoundFont(catalog, state.notes));
  if (!chosen) return ''; // empty string lets Rust auto-scan soundfonts dirs
  if (chosen.path) return chosen.path;
  if (chosen.file_name) return `__APPDATA__/soundfonts/${chosen.file_name}`;
  return '';
}

function buildNativeMixConfig() {
  const sources = {};
  const volumes = {};
  const mutes = {};
  const programs = {};
  const hasStems = state.sourceMode === 'tauriStems' && !!(state.activeStemPaths && Object.keys(state.activeStemPaths).length > 0);
  for (const inst of INSTRUMENTS) {
    const id = inst.id;
    let src = state.trackSources[id] || (hasStems ? 'stem' : 'sf2');
    if (src === 'stem' && !hasStems) src = state.sf2Selection === 'builtin_synth' ? 'synth' : 'sf2';
    if (src === 'sf2' && state.sf2Selection === 'builtin_synth') src = 'synth';
    sources[id] = src;
    volumes[id] = Number(state.volumes[id] ?? 1.0);
    mutes[id] = !!state.mute[id];
    programs[id] = Number(state.trackPrograms[id] ?? 0);
  }
  return {
    master_volume: Number(state.masterVolume ?? 0.82),
    master_muted: !!state.masterMuted,
    sources,
    volumes,
    mutes,
    drum_sub_mutes: {
      kick: !!(state.drumSubMute && state.drumSubMute.kick),
      snare: !!(state.drumSubMute && state.drumSubMute.snare),
      hihat: !!(state.drumSubMute && state.drumSubMute.hihat),
      drums_other: !!(state.drumSubMute && state.drumSubMute.drums_other)
    },
    solo: state.solo || null,
    programs,
    has_stems: hasStems,
    hybrid_mode: state.mixMode === 'hybrid'
  };
}

function syncNativeAudioMix() {
  if (!nativeClock.active || !isNativeRuntimeAvailable()) return;
  window.__TAURI__.core.invoke('native_audio_update_mix', { mix: buildNativeMixConfig() }).catch(() => {});
}

function startAndroidNativeMediaServiceIfNeeded() {
  const ab = getAndroidBridge();
  if (ab && typeof ab.startNativePlaybackService === 'function') {
    const title = decodeDisplayTitle(state.title || 'AeroStage 3D');
    const artist = `${state.bpm} BPM · ${state.shortModeBadge || '9乐器演奏台'}`;
    try { ab.startNativePlaybackService(title, artist); } catch (_) {}
  }
}

function stopAndroidNativeMediaServiceIfNeeded() {
  const ab = getAndroidBridge();
  if (ab && typeof ab.stopNativePlaybackService === 'function') {
    try { ab.stopNativePlaybackService(); } catch (_) {}
  }
}

function applyNativeStateSnapshot(ns) {
  if (!ns || typeof ns !== 'object') return;
  const now = performance.now();
  const prevPos = nativeClock.posSec;
  nativeClock.posSec = Number(ns.position_sec) || 0;
  nativeClock.rate = Number(ns.playback_rate) || 1.0;
  nativeClock.playing = !!ns.playing;
  nativeClock.syncedAtMs = now;
  if (ns.backend) nativeClock.backend = ns.backend;

  // Detect external lock-screen / Android MediaSession Play/Pause/Seek changes!
  if (Math.abs(nativeClock.posSec - prevPos) > 0.65) {
    resetPlayedFlags(nativeClock.posSec);
  }
  if (nativeClock.playing !== state.playing) {
    state.playing = nativeClock.playing;
    state.currentTime = nativeClock.posSec;
    updatePlayButtonUI();
    els.seekSlider.value = state.currentTime;
    els.timeCurrent.textContent = formatTime(state.currentTime);
    syncMediaSession();
  } else if (!state.playing) {
    state.currentTime = nativeClock.posSec;
  }
}

function ensureNativeStatePoller() {
  if (nativeClock.pollId !== null) return;
  nativeClock.pollId = setInterval(() => {
    if (!nativeClock.active || document.hidden || !isNativeRuntimeAvailable()) return;
    window.__TAURI__.core.invoke('native_audio_get_state')
      .then((ns) => applyNativeStateSnapshot(ns))
      .catch(() => {});
  }, 160);
}

function deactivateNativeAudio() {
  if (nativeClock.active && isNativeRuntimeAvailable()) {
    window.__TAURI__.core.invoke('native_audio_pause').catch(() => {});
  }
  nativeClock.active = false;
  nativeClock.playing = false;
  stopAndroidNativeMediaServiceIfNeeded();
}

async function syncSongToNativeAudio({ preservePosition = false, autoPlay = false } = {}) {
  if (!shouldUseNativeAudio()) {
    deactivateNativeAudio();
    return false;
  }
  const seq = ++nativeClock.syncSeq;
  const savedPos = preservePosition ? Math.max(0, Math.min(state.duration, getAuthoritativeSongTime())) : 0;
  const wasPlaying = preservePosition ? state.playing : autoPlay;

  const tracks = {};
  for (const inst of INSTRUMENTS) {
    if (inst.id === 'drums') continue;
    tracks[inst.id] = (state.notes[inst.id] || []).map((n) => ({
      midi: Math.round(Number(n.midi) || 60),
      time: Number(n.time) || 0,
      duration: Math.max(0.04, Number(n.duration) || 0.2),
      velocity: Math.max(0.1, Math.min(1.0, Number(n.velocity) || 0.72)),
      pitch_curve: Array.isArray(n.pitch_curve) ? n.pitch_curve : null,
      amplitude_envelope: Array.isArray(n.amplitude_envelope) ? n.amplitude_envelope : null,
      confidence: Number.isFinite(Number(n.confidence)) ? Number(n.confidence) : null
    }));
  }
  const drums = (state.notes.drums || []).map((d) => ({
    type: d.type || 'hihat',
    midi: Math.round(Number(d.midi) || 42),
    time: Number(d.time) || 0,
    duration: Math.max(0.08, Number(d.duration) || 0.14),
    velocity: Math.max(0.1, Math.min(1.0, Number(d.velocity) || 0.8))
  }));

  const payload = {
    title: decodeDisplayTitle(state.title || 'AeroStage 3D'),
    artist: `${state.bpm} BPM · ${state.shortModeBadge || '9乐器演奏台'}`,
    duration: Math.max(1, Number(state.duration) || 20),
    bpm: Number(state.bpm) || 120,
    stem_paths: state.sourceMode === 'tauriStems' && state.activeStemPaths ? state.activeStemPaths : {},
    sf2_path: resolveSf2PathForNative(),
    tracks,
    drums,
    mix: buildNativeMixConfig()
  };

  try {
    const ns = await window.__TAURI__.core.invoke('native_audio_load_song', { payload });
    if (seq !== nativeClock.syncSeq) return false;
    if (!ns || !ns.active || ns.backend === 'cpal_unavailable') {
      nativeClock.active = false;
      return false;
    }
    nativeClock.active = true;
    nativeClock.backend = ns.backend || 'native';
    ensureNativeStatePoller();

    // Stop any WebAudio voices/buffers so native Rust engine is the sole audio output!
    audioScheduler.stop(true);
    audio.stopAllExternal(els.hiddenVideo);

    if (state.playbackRate !== 1.0) {
      await window.__TAURI__.core.invoke('native_audio_set_rate', { rate: state.playbackRate }).catch(() => {});
    }
    if (state.loopA !== null && state.loopB !== null) {
      await window.__TAURI__.core.invoke('native_audio_set_loop', {
        loopA: state.loopA,
        loopB: state.loopB
      }).catch(() => {});
    }
    if (savedPos > 0.01) {
      const sNs = await window.__TAURI__.core.invoke('native_audio_seek', { sec: savedPos }).catch(() => ns);
      applyNativeStateSnapshot(sNs);
    } else {
      applyNativeStateSnapshot(ns);
    }
    if (wasPlaying || state.playing) {
      startAndroidNativeMediaServiceIfNeeded();
      const pNs = await window.__TAURI__.core.invoke('native_audio_play').catch(() => null);
      if (pNs) applyNativeStateSnapshot(pNs);
      state.playing = true;
      updatePlayButtonUI();
    }
    updateMixModeUI();
    return true;
  } catch (err) {
    console.warn('[AeroStage NativeAudio] load_song failed, keeping WebAudio fallback:', err);
    nativeClock.active = false;
    return false;
  }
}

async function ensureSingleStemDecodedForRipx(stemKey) {
  if (audio.stemBuffers && audio.stemBuffers[stemKey]) return true;
  if (!isNativeRuntimeAvailable() || !state.activeStemPaths || !state.activeStemPaths[stemKey]) return false;
  try {
    const ctx = audio.ensureCtx();
    const url = window.__TAURI__.core.convertFileSrc(state.activeStemPaths[stemKey]);
    const resp = await fetchWithTimeout(url, {}, 25000);
    if (!resp.ok) return false;
    const decoded = await ctx.decodeAudioData(await resp.arrayBuffer());
    if (!audio.stemBuffers) audio.stemBuffers = {};
    audio.stemBuffers[stemKey] = decoded;
    return true;
  } catch (_) {
    return false;
  }
}

async function auditionNoteWithLazyStem(instId, note) {
  const stemKey = INST_TO_STEM_KEY[instId] || 'other';
  if (state.sourceMode === 'tauriStems' && (!audio.stemBuffers || !audio.stemBuffers[stemKey])) {
    await ensureSingleStemDecodedForRipx(stemKey);
  }
  audio.auditionNoteFromStem(instId, note);
}

async function ensureAllStemsDecodedForOfflineExport(onProgress = null) {
  if (state.sourceMode !== 'tauriStems' || !state.activeStemPaths || !isNativeRuntimeAvailable()) return false;
  const ctx = audio.ensureCtx();
  const baseKeys = ['drums', 'bass', 'guitar', 'piano', 'vocals', 'other'].filter((k) => state.activeStemPaths[k]);
  let decodedTemporary = false;
  if (!audio.stemBuffers) audio.stemBuffers = {};
  for (let i = 0; i < baseKeys.length; i++) {
    const k = baseKeys[i];
    if (audio.stemBuffers[k]) continue;
    if (onProgress) onProgress(0.05 + (i / Math.max(1, baseKeys.length)) * 0.15, `按需解码导出分轨 (${i + 1}/${baseKeys.length}: ${k})...`);
    const url = window.__TAURI__.core.convertFileSrc(state.activeStemPaths[k]);
    const resp = await fetchWithTimeout(url, {}, 25000);
    if (!resp.ok) continue;
    audio.stemBuffers[k] = await ctx.decodeAudioData(await resp.arrayBuffer());
    decodedTemporary = true;
  }
  return decodedTemporary;
}

function getAuthoritativeSongTime() {
  if (nativeClock.active) {
    if (!nativeClock.playing) return nativeClock.posSec;
    const dtSec = Math.max(0, (performance.now() - nativeClock.syncedAtMs) / 1000);
    let est = nativeClock.posSec + dtSec * (nativeClock.rate || 1.0);
    if (state.loopA !== null && state.loopB !== null && state.loopB > state.loopA + 0.05 && est >= state.loopB) {
      const span = state.loopB - state.loopA;
      est = state.loopA + ((est - state.loopA) % span);
    }
    return Math.max(0, Math.min(state.duration, est));
  }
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
    const snapped = (rawMap[inst.id] || []).map((n) => {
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
    });
    // Strictly collapse same-tick/near-exact same-pitch collisions introduced by grid quantization!
    out[inst.id] = deduplicateQuantizedTrack(snapped, isDrum, minDur, 0.018, 0.012);
  }
  return out;
}

async function applyQuantizeToActiveSong(silent = false) {
  state.notes = quantizeTrackNotesFromRaw(state.rawNotes, state.bpm, state.beatOffset, state.quantizeStrength);
  resetPlayedFlags(state.currentTime);
  audioScheduler.resetCursors(state.currentTime);
  ripxView.clearSelection();
  ripxView.syncLayersPanel();
  if (nativeClock.active) {
    await syncSongToNativeAudio({ preservePosition: true });
  } else {
    const sf2Ids = INSTRUMENTS.map((i) => i.id).filter((id) => audio.getEffectiveTrackSource(id, state) === 'sf2');
    if (sf2Ids.length > 0) {
      await invalidateAndRefreshSf2Tracks(sf2Ids, true);
    }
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
  if (nativeClock.active && isNativeRuntimeAvailable()) {
    nativeClock.playing = false;
    nativeClock.posSec = state.currentTime;
    nativeClock.syncedAtMs = performance.now();
    window.__TAURI__.core.invoke('native_audio_pause')
      .then((ns) => applyNativeStateSnapshot(ns))
      .catch(() => {});
  } else {
    audioScheduler.stop(true);
    audio.stopAllExternal(els.hiddenVideo);
  }
  updatePlayButtonUI();
  syncMediaSession();
}

function startPlayback() {
  if (state.playing) return;
  if (state.currentTime >= state.duration - 0.1) {
    state.currentTime = 0;
    resetPlayedFlags(0);
  }
  if (nativeClock.active && isNativeRuntimeAvailable()) {
    state.playing = true;
    nativeClock.playing = true;
    nativeClock.posSec = state.currentTime;
    nativeClock.syncedAtMs = performance.now();
    startAndroidNativeMediaServiceIfNeeded();
    window.__TAURI__.core.invoke('native_audio_play')
      .then((ns) => applyNativeStateSnapshot(ns))
      .catch(() => {});
    updatePlayButtonUI();
    syncMediaSession();
    return;
  }
  audio.ensureCtx();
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
  if (nativeClock.active && isNativeRuntimeAvailable()) {
    nativeClock.posSec = state.currentTime;
    nativeClock.syncedAtMs = performance.now();
    window.__TAURI__.core.invoke('native_audio_seek', { sec: state.currentTime })
      .then((ns) => applyNativeStateSnapshot(ns))
      .catch(() => {});
  } else if (state.playing) {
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

function applyLoadedSong({ notes, duration, bpm, beatOffset = 0, title, sourceMode, badgeText, skipNativeSync = false }) {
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
  if (!skipNativeSync) {
    if (shouldUseNativeAudio()) {
      void syncSongToNativeAudio({ preservePosition: false, autoPlay: false });
    } else {
      deactivateNativeAudio();
    }
  }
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
      const accShort = formatShortGpuName(s.accelerator);
      const tag = isGpu ? (accShort ? `${accShort} GPU` : '远程 GPU') : (s.mode === 'htdemucs_6s' ? 'AI 6轨' : 'DSP 6轨');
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
  state.activeStemPaths = null;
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
    const { task_id, stage, seq, progress, message } = ev.payload || {};
    const accepted = updateAnalyzeProgress(Math.round((progress || 0) * 100), message || null, {
      taskId: task_id || null,
      stage: stage || null,
      seq: seq ?? null
    });
    if (accepted) {
      updateAnalysisKeepAlive(message || '正在后台解析...', progress || 0);
    }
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
          enqueueImportItems(paths.map((p) => ({ kind: 'tauriPath', path: p })));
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

  // Explicitly stop & disconnect old audio and release old stereo PCM stems BEFORE loading next song!
  state.playing = false;
  state.activeStemPaths = null;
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

  const drumSubObj = res.drum_stems && typeof res.drum_stems === 'object' ? res.drum_stems : null;
  const drumSubKeys = drumSubObj
    ? ['kick', 'snare', 'hihat', 'drums_other'].filter((k) => drumSubObj[k])
    : [];
  const hasDrumSubs = drumSubKeys.length >= 3;

  // Store filesystem paths for bounded chunked streaming in Native Rust Audio Engine (~8.5 MB total RAM!)
  const stemPathsMap = { ...(res.stems || {}) };
  if (hasDrumSubs) {
    for (const k of drumSubKeys) stemPathsMap[k] = drumSubObj[k];
  }
  state.activeStemPaths = stemPathsMap;
  state.mixMode = 'stems';
  state.hasDrumSubStems = hasDrumSubs;
  state.pendingDrumStemPaths = hasDrumSubs ? drumSubObj : null;
  state.drumSubStemsLoaded = hasDrumSubs;
  state.drumSubMute = { kick: false, snare: false, hihat: false, drums_other: false };
  // Strict empty-track partials guard on client side too (covers legacy cached songs)
  const rawPartials = Array.isArray(res.ripx_partials) ? res.ripx_partials : [];
  state.ripxPartials = rawPartials.filter((p) => p && notes[p.inst] && notes[p.inst].length > 0);
  state.ripxPartials.sort((a, b) => a.t - b.t);

  const cleanTitle = decodeDisplayTitle(res.title || '本地曲目');
  const isRemoteRes = (res.mode || '').startsWith('remote');
  if (isRemoteRes && res.accelerator) {
    const detected = formatShortGpuName(res.accelerator);
    if (detected && detected !== '云端 GPU') {
      state.remoteGpuName = detected;
      saveEngineConfig();
      syncEngineModeUI();
    }
  }
  const modeLabel = isRemoteRes
    ? (res.accelerator || getRemoteGpuShortLabel())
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
    badgeText: modeLabel,
    skipNativeSync: true
  });
  rebuildSongSelectDropdown();

  const loadBasePct = Math.max(progressTracker.lastPct, 92);
  if (!els.analyzeOverlay.classList.contains('hidden')) {
    updateAnalyzeProgress(
      Math.min(97, Math.max(loadBasePct, 95)),
      '正在启动原生 Rust 分块流式音频引擎（有界 4s 环形缓冲）...',
      { taskId: progressTracker.activeTaskId, stage: 'load_audio' }
    );
  }

  // Primary path: Native Rust chunked streaming decoder + bounded ring buffers (NO upfront full-song PCM decode!)
  const nativeOk = await syncSongToNativeAudio({ preservePosition: false, autoPlay: true });
  if (loadToken !== activeSongLoadToken) return false;

  if (!nativeOk) {
    // Fallback path: decode ONLY the 6 base stems sequentially in WebAudio if native output is unavailable
    const ctx = audio.ensureCtx();
    const entries = Object.entries(res.stems || {});
    const decodedStems = {};
    const loadSpan = Math.max(1, 100 - loadBasePct);
    for (let i = 0; i < entries.length; i++) {
      if (loadToken !== activeSongLoadToken) return false;
      const [k, p] = entries[i];
      if (!els.analyzeOverlay.classList.contains('hidden')) {
        updateAnalyzeProgress(
          Math.min(100, Math.round(loadBasePct + ((i + 1) / Math.max(1, entries.length)) * loadSpan)),
          `正在顺序加载音轨 (${i + 1}/${entries.length}：${k})...`,
          { taskId: progressTracker.activeTaskId, stage: 'load_audio' }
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
    state.drumSubStemsLoaded = false;
    if (ctx.state === 'suspended') {
      await Promise.race([
        ctx.resume().catch(() => {}),
        new Promise((resolve) => setTimeout(resolve, 1200))
      ]);
    }
    if (loadToken !== activeSongLoadToken) return false;
    startPlayback();
  }

  if (!els.analyzeOverlay.classList.contains('hidden')) {
    updateAnalyzeProgress(100, '音轨加载完成，开始播放...', {
      taskId: progressTracker.activeTaskId,
      stage: 'load_audio'
    });
  }

  if (!skipCacheRefresh) {
    refreshRuntimeAndCacheUI();
  }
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
  if (nativeClock.active) {
    syncNativeAudioMix();
    updateMixModeUI();
    return true;
  }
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
    if (nativeClock.active) {
      await syncSongToNativeAudio({ preservePosition: true });
    }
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

  // Trigger RustySynth per-track rendering (WebAudio fallback) or reload native SF2 bank
  if (nativeClock.active) {
    if (bankChanged) {
      await syncSongToNativeAudio({ preservePosition: true });
    } else {
      syncNativeAudioMix();
    }
    return;
  }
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
  els.engineBtnLabel.textContent = isRemote ? getRemoteGpuShortLabel() : '引擎设置';
  if (els.remoteGpuCardBadge) {
    els.remoteGpuCardBadge.textContent = formatShortGpuName(state.remoteGpuName) || '云端 / 局域网';
  }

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
  if (els.remoteTranscriptionModeSelect) els.remoteTranscriptionModeSelect.value = state.remoteTranscriptionMode || 'stems_default';
  if (els.localGpuProxyInput) els.localGpuProxyInput.value = state.localGpuProxy;
  syncLocal4060AutoStopUI();
  els.engineSelect.value = state.engineMode;
  els.thermalSelect.value = state.thermalMode;
  if (els.guitarToneSelect) els.guitarToneSelect.value = state.guitarTone;
  if (els.bassToneSelect) els.bassToneSelect.value = state.bassTone;
  renderCloudBudgetUI();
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
      els.start4060Btn.textContent = '一键启动本机 GPU 服务';
      els.stop4060Btn.classList.add('hidden');
    } else {
      els.local4060Badge.textContent = '尚未部署 CUDA 环境';
      els.local4060Badge.className = 'text-[10px] px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-200';
      els.start4060Btn.textContent = '一键启动本机 GPU 服务';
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
    state.remoteGpuName = formatShortGpuName(gpuName) || gpuName;
    state.remoteCloudBilled = !!info.is_cloud_billed;
    if (Number(info.gpu_rate_per_sec) > 0) state.remoteGpuRatePerSec = Number(info.gpu_rate_per_sec);
    if (Number(info.monthly_credit_usd) > 0) state.monthlyCreditUsd = Number(info.monthly_credit_usd);
    saveEngineConfig();
    syncEngineModeUI();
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
    els.remoteHealthBox.textContent = `连接失败：${err.message || err}。请确认远程 GPU 服务已运行，地址与 Token 正确且网络连通。`;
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

async function runRemoteGpuAnalysis({ targetPath, browserFile, baseName, title, autoApply = true }) {
  const baseUrl = normalizeRemoteUrl(state.remoteUrl);
  if (!baseUrl) {
    throw new Error('未配置远程 GPU 服务地址，请先在「引擎设置」填写局域网或云端地址');
  }

  const cleanTitle = decodeDisplayTitle(title || baseName);
  const gpuLabel = getRemoteGpuDisplayName();
  await startAnalysisKeepAlive(`${gpuLabel} 后台解析：${cleanTitle}`, `正在连接 ${baseUrl} ...`);
  try {
    // 1. NATIVE RUST TOKIO PIPELINE (for both http:// LAN GPU & https:// Modal Cloud in Tauri App!)
    // Runs completely outside Android WebView JS — locking screen or switching apps NEVER interrupts!
    if (isTauriApp && targetPath && !browserFile && /^https?:\/\//i.test(baseUrl)) {
      const taskId = showAnalyzeOverlay(
        `远程 ${gpuLabel} 高精解析：${cleanTitle}`,
        `正在通过 Rust 后台保活线程上传并轮询 ${gpuLabel}...`,
        4,
        'prepare_upload'
      );

      const tNativeStart = performance.now();
      const committed = await window.__TAURI__.core.invoke('analyze_remote_gpu_native', {
        filePath: targetPath,
        baseUrl,
        token: (state.remoteToken || '').trim() || null,
        stemFormat: state.remoteStemFormat || 'mp3',
        transcriptionMode: state.remoteTranscriptionMode || 'stems_default',
        displayTitle: cleanTitle,
        taskId
      });
      const nativeElapsedSec = Math.max(1, (performance.now() - tNativeStart) / 1000);
      recordTaskDuration(nativeElapsedSec);
      let costTag = '';
      if (isCloudBilledEndpoint(baseUrl)) {
        const estCost = nativeElapsedSec * getEstimatedGpuRatePerSec();
        recordCloudUsage(nativeElapsedSec, estCost);
        costTag = ` · 估算消耗 ~${formatUsd(estCost)}`;
      }
      if (autoApply) {
        await applyTauriAnalysisResult(committed);
        hideAnalyzeOverlay();
      } else {
        await refreshRuntimeAndCacheUI();
      }
      const doneGpu = formatShortGpuName(committed.accelerator) || getRemoteGpuDisplayName();
      showToast(`${doneGpu} 高精解析完成并已离线缓存：${decodeDisplayTitle(committed.title)}（${Math.round(committed.bpm)} BPM${costTag}）`, 4600);
      return committed;
    }

    // 2. Fallback JS Fetch Pipeline (for pure Web Browser mode or browserFile)
    const fallbackTaskId = progressTracker.activeTaskId || showAnalyzeOverlay(
      `远程 ${gpuLabel} 高精解析：${cleanTitle}`,
      `正在连接 ${baseUrl} ...`,
      4,
      'prepare_upload'
    );
    let songHash = null;
    if (isTauriApp && targetPath) {
      try {
        const check = await window.__TAURI__.core.invoke('prepare_remote_cache_check', { filePath: targetPath });
        songHash = check.song_hash;
        if (check.cached) {
          updateAnalyzeProgress(90, `命中本地 ${gpuLabel} 高精离线缓存，正在加载音轨...`, {
            taskId: fallbackTaskId,
            stage: 'commit_cache'
          });
          if (autoApply) {
            await applyTauriAnalysisResult(check.cached, { skipCacheRefresh: true });
            hideAnalyzeOverlay();
          }
          showToast(`离线缓存秒播（${gpuLabel} 高精版）：${decodeDisplayTitle(check.cached.title)}`);
          return check.cached;
        }
      } catch (_) {}
    }

    els.analyzeTitle.textContent = `远程 ${gpuLabel} 高精解析：${cleanTitle}`;
    updateAnalyzeProgress(8, `正在上传音视频至 ${baseUrl} ...`, {
      taskId: fallbackTaskId,
      stage: 'prepare_upload'
    });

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
    form.append('transcription_mode', state.remoteTranscriptionMode || 'stems_default');

    const abortCtrl = new AbortController();
    state.activeRemoteFetch = { baseUrl, jobId: null, abortCtrl, cancelled: false };

    const submitResp = await fetchWithTimeout(`${baseUrl}/api/analyze`, {
      method: 'POST',
      headers: buildRemoteHeaders(),
      body: form,
      signal: abortCtrl.signal
    }, 60000);

    if (!submitResp.ok) {
      let detail = `HTTP ${submitResp.status}`;
      try {
        const j = await submitResp.json();
        if (j && j.detail) detail = `${detail}: ${j.detail}`;
      } catch (_) {}
      throw new Error(`提交远程解析任务失败（${detail}）`);
    }

    const { job_id: jobId, gpu_name: submitGpu } = await submitResp.json();
    if (!jobId) throw new Error('远程服务未返回有效的 job_id');
    if (state.activeRemoteFetch) state.activeRemoteFetch.jobId = jobId;
    if (submitGpu) {
      const short = formatShortGpuName(submitGpu);
      if (short && short !== '云端 GPU') {
        state.remoteGpuName = short;
        saveEngineConfig();
        syncEngineModeUI();
      }
    }

    let jobResult = null;
    let stemExt = state.remoteStemFormat || 'mp3';
    const pollStart = Date.now();
    let lastProgressTs = Date.now();
    let lastPct = -1;

    while (true) {
      if (state.activeRemoteFetch && state.activeRemoteFetch.cancelled) {
        throw new Error('任务已取消');
      }
      await new Promise((r) => setTimeout(r, 850));
      if (state.activeRemoteFetch && state.activeRemoteFetch.cancelled) {
        throw new Error('任务已取消');
      }
      const pollResp = await fetchWithTimeout(`${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`, {
        method: 'GET',
        headers: buildRemoteHeaders(),
        signal: abortCtrl.signal
      }, 15000);
      if (!pollResp.ok) {
        throw new Error(`查询远程任务进度失败（HTTP ${pollResp.status}）`);
      }
      const job = await pollResp.json();
      if (job.gpu_name) {
        const short = formatShortGpuName(job.gpu_name);
        if (short && short !== '云端 GPU' && short !== state.remoteGpuName) {
          state.remoteGpuName = short;
          saveEngineConfig();
          syncEngineModeUI();
        }
      }
      if (Number(job.gpu_rate_per_sec) > 0) {
        state.remoteGpuRatePerSec = Number(job.gpu_rate_per_sec);
      }
      const pct = Math.max(0, Math.min(1, Number(job.progress || 0)));
      if (pct !== lastPct) {
        lastPct = pct;
        lastProgressTs = Date.now();
      }
      const mappedP = 0.12 + pct * 0.62;
      updateAnalyzeProgress(Math.round(mappedP * 100), job.message || null, {
        taskId: fallbackTaskId,
        stage: job.stage || null,
        seq: job.seq || null,
        serverCostUsd: job.estimated_cost_usd
      });
      updateAnalysisKeepAlive(job.message || `${getRemoteGpuDisplayName()} 解析中...`, mappedP);

      if (job.status === 'completed' && job.result) {
        jobResult = job.result;
        if (job.stem_format) stemExt = job.stem_format;
        const gpuSec = Number(jobResult.billing_estimate?.gpu_seconds || jobResult.stage_timings?.total_s || (Date.now() - pollStart) / 1000);
        recordTaskDuration(gpuSec);
        if (isCloudBilledEndpoint(baseUrl)) {
          const finalCost = Number(job.estimated_cost_usd || jobResult.billing_estimate?.estimated_cost_usd || (gpuSec * getEstimatedGpuRatePerSec()));
          recordCloudUsage(gpuSec, finalCost);
        }
        break;
      }
      if (job.status === 'cancelled') {
        throw new Error('任务已取消');
      }
      if (job.status === 'failed') {
        throw new Error(job.error || job.message || '远程 GPU 解析失败');
      }
      if (Date.now() - lastProgressTs > 150000 || Date.now() - pollStart > 600000) {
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

      updateAnalyzeProgress(91, '正在原子写入多轨乐谱至离线缓存...', {
        taskId: fallbackTaskId,
        stage: 'commit_cache'
      });

      const payload = {
        schema_version: 3,
        song_hash: finalHash,
        title: decodeDisplayTitle(jobResult.title || cleanTitle),
        duration: Number(jobResult.duration || 30),
        bpm: Number(jobResult.bpm || 120),
        beat_offset: Number(jobResult.beat_offset || 0),
        mode: jobResult.mode || 'remote_gpu_bs_roformer',
        accelerator: jobResult.accelerator || getRemoteGpuShortLabel(),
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
      if (autoApply) {
        await applyTauriAnalysisResult(committed);
        hideAnalyzeOverlay();
      } else {
        await refreshRuntimeAndCacheUI();
      }
      const keyTag = jobResult.key ? ` · 调性 ${jobResult.key}` : '';
      const doneGpu = formatShortGpuName(committed.accelerator) || getRemoteGpuDisplayName();
      showToast(`${doneGpu} 高精解析完成并已离线缓存：${decodeDisplayTitle(committed.title)}（${Math.round(committed.bpm)} BPM${keyTag}）`, 4600);
      return committed;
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
      const shortTag = getRemoteGpuShortLabel();
      const badgeText = jobResult.accelerator || shortTag;
      const sessionEntry = {
        title: finalTitle,
        shortTag,
        notes,
        duration: Number(jobResult.duration || 30),
        bpm: Number(jobResult.bpm || 120),
        sourceMode: 'tauriStems',
        badgeText,
        stemBuffers
      };
      registerSessionSong(sessionEntry);

      if (autoApply) {
        applyLoadedSong({
          notes,
          duration: Number(jobResult.duration || 30),
          bpm: Number(jobResult.bpm || 120),
          beatOffset: Number(jobResult.beat_offset || 0),
          title: finalTitle,
          sourceMode: 'tauriStems',
          badgeText
        });
        hideAnalyzeOverlay();
        startPlayback();
      }
      showToast(`远程 GPU 解析完成：${finalTitle}`);
      return sessionEntry;
    }
  } finally {
    state.activeRemoteFetch = null;
    stopAnalysisKeepAlive();
  }
}

async function runLocalTauriAnalysis(targetPath, baseName, title, { autoApply = true } = {}) {
  const cleanTitle = decodeDisplayTitle(title || baseName);
  const taskId = showAnalyzeOverlay(`正在本地解析：${cleanTitle}`, '准备本地解封装与 9 乐器分轨引擎...', 4, 'prepare_decode');
  await startAnalysisKeepAlive(`本地 AI 解析：${cleanTitle}`, '端侧分轨与扒谱运行中...');
  try {
    if (state.engineMode !== 'fast_dsp') {
      await maybeExtractBundledMobileModel();
    }
    const res = await window.__TAURI__.core.invoke('analyze_media_file', {
      filePath: targetPath,
      engineMode: state.engineMode,
      thermalMode: state.thermalMode,
      displayTitle: cleanTitle,
      taskId
    });
    if (autoApply) {
      await applyTauriAnalysisResult(res);
      hideAnalyzeOverlay();
    } else {
      await refreshRuntimeAndCacheUI();
    }
    showToast(`本地解析完成：${decodeDisplayTitle(res.title)}（${res.mode === 'htdemucs_6s' ? 'AI 6轨精分' : '极速 DSP 6轨'} · 9乐器）`);
    return res;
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

async function processTauriSelectedPath(selected, { autoApply = true, onErrorThrow = false } = {}) {
  if (!selected || typeof selected !== 'string') return null;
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

    // 2. Route to Remote GPU Engine or Local Offline Engine
    if (state.computeMode === 'remote_gpu') {
      try {
        return await runRemoteGpuAnalysis({ targetPath, browserFile: null, baseName, title, autoApply });
      } catch (remoteErr) {
        if (autoApply) hideAnalyzeOverlay();
        const errMsg = String(remoteErr.message || remoteErr);
        if (errMsg.includes('任务已取消')) {
          throw remoteErr;
        }
        if (errMsg.includes('平台加密')) {
          showToast(errMsg, 5200);
          if (onErrorThrow) throw remoteErr;
          return null;
        }
        if (onErrorThrow) throw remoteErr;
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
      return null;
    }

    return await runLocalTauriAnalysis(targetPath, baseName, title, { autoApply });
  } catch (err) {
    if (autoApply) hideAnalyzeOverlay();
    if (onErrorThrow) throw err;
    showToast(`原生解析失败：${err}`, 4800);
    return null;
  }
}

async function openTauriNativeImport() {
  try {
    const selected = await window.__TAURI__.dialog.open({
      multiple: true,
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
    const list = Array.isArray(selected) ? selected : (selected ? [selected] : []);
    if (list.length > 0) {
      enqueueImportItems(list.map((p) => ({ kind: 'tauriPath', path: p })));
    }
  } catch (err) {
    showToast(`打开文件失败：${err}`);
  }
}

let queueWorkerRunning = false;
let queueIdCounter = 1;

function _itemFileName(item) {
  if (item.kind === 'tauriPath') {
    return decodeDisplayTitle(String(item.path).split(/[\\/]/).pop() || '曲目');
  }
  return decodeDisplayTitle(item.file?.name || '曲目');
}

function _isNonQueueSingleAsset(name) {
  const low = name.toLowerCase();
  return low.endsWith('.sf2') || low.endsWith('.zip') || low.endsWith('.onnx') || low.endsWith('.mid') || low.endsWith('.midi') || low.endsWith('.kar');
}

function renderQueueUI() {
  const q = state.taskQueue || [];
  const pendingOrRunning = q.filter((t) => t.status === 'pending' || t.status === 'running');
  const active = q.find((t) => t.id === state.activeQueueTaskId);
  const pendingCount = q.filter((t) => t.status === 'pending').length;
  const perPendingSec = getDefaultTaskDurationSec();
  const activeRemSec = active ? Math.max(5, analyzeEtaSec !== null ? analyzeEtaSec : perPendingSec * (1 - (active.progress || 0) / 100)) : 0;
  const totalRemSec = Math.round(activeRemSec + pendingCount * perPendingSec);
  const cloudBilled = isCloudBilledEndpoint(state.remoteUrl);
  const totalRemCostUsd = cloudBilled ? totalRemSec * getEstimatedGpuRatePerSec() : 0;

  if (els.queueBtn) {
    if (q.length === 0) {
      els.queueBtn.classList.add('hidden');
    } else {
      els.queueBtn.classList.remove('hidden');
      const doneCount = q.filter((t) => t.status === 'completed').length;
      if (pendingOrRunning.length > 0) {
        const idx = active ? q.indexOf(active) + 1 : doneCount + 1;
        els.queueBtnDot?.classList.add('animate-pulse', 'bg-fuchsia-400');
        els.queueBtnDot?.classList.remove('bg-emerald-400');
        const etaTag = totalRemSec > 0 ? ` · ~${formatDurationShort(totalRemSec)}` : '';
        if (els.queueBtnLabel) els.queueBtnLabel.textContent = `队列 ${idx}/${q.length}${etaTag}`;
      } else {
        els.queueBtnDot?.classList.remove('animate-pulse', 'bg-fuchsia-400');
        els.queueBtnDot?.classList.add('bg-emerald-400');
        if (els.queueBtnLabel) els.queueBtnLabel.textContent = `队列 ${doneCount}/${q.length}`;
      }
    }
  }

  if (els.analyzeQueueInfo) {
    if (pendingCount > 0) {
      els.analyzeQueueInfo.classList.remove('hidden');
      const extraCost = cloudBilled ? ` · 队列总预计 ~${formatUsd(totalRemCostUsd)}` : '';
      els.analyzeQueueInfo.textContent = `队列中还有 ${pendingCount} 首等待 · 全部预计剩余 ~${formatDurationShort(totalRemSec)}${extraCost}`;
    } else {
      els.analyzeQueueInfo.classList.add('hidden');
    }
  }

  if (!els.queueList) return;
  if (q.length === 0) {
    els.queueList.innerHTML = '<div class="text-center text-slate-500 py-8">暂无排队任务</div>';
    if (els.queueSummary) els.queueSummary.textContent = '支持多首音视频排队自动解析与单任务取消';
    return;
  }

  if (els.queueSummary) {
    const done = q.filter((t) => t.status === 'completed').length;
    const wait = pendingOrRunning.length;
    if (wait > 0) {
      const costPart = cloudBilled ? ` · 预计消耗 ~${formatUsd(totalRemCostUsd)}` : '';
      els.queueSummary.textContent = `共 ${q.length} 首 · 剩余 ${wait} 首 · 预计总剩余 ~${formatDurationShort(totalRemSec)}${costPart}`;
    } else {
      els.queueSummary.textContent = `共 ${q.length} 首 · 已全部完成 (${done}/${q.length})`;
    }
  }

  els.queueList.innerHTML = q.map((t) => {
    const statusMap = {
      pending: ['等待中', 'bg-slate-700 text-slate-200'],
      running: ['解析中', 'bg-fuchsia-500/25 text-fuchsia-200'],
      completed: ['已完成', 'bg-emerald-500/25 text-emerald-200'],
      failed: ['失败', 'bg-rose-500/25 text-rose-200'],
      cancelled: ['已取消', 'bg-amber-500/20 text-amber-200']
    };
    const [badgeText, badgeCls] = statusMap[t.status] || ['未知', 'bg-slate-800 text-slate-300'];
    const safeTitle = String(t.title || '').replace(/[<>&"]/g, (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;' }[c]));
    const safeMsg = String(t.message || '').replace(/[<>&"]/g, (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;' }[c]));
    const canCancel = t.status === 'pending' || t.status === 'running';
    const canPlay = t.status === 'completed' && (t.songHash || t.sessionEntry);
    return `
      <div class="rounded-xl border border-slate-800 bg-slate-900/75 p-2.5 space-y-1.5">
        <div class="flex items-center justify-between gap-2">
          <div class="font-medium text-slate-100 truncate">${safeTitle}</div>
          <div class="flex items-center gap-1.5 shrink-0">
            <span class="text-[10px] px-1.5 py-0.5 rounded ${badgeCls}">${badgeText}</span>
            ${canPlay ? `<button type="button" data-q-play="${t.id}" class="pill-btn text-[10px] px-2 py-0.5 rounded bg-cyan-500/25 hover:bg-cyan-500/40 text-cyan-200 cursor-pointer">播放</button>` : ''}
            ${canCancel ? `<button type="button" data-q-cancel="${t.id}" class="pill-btn text-[10px] px-2 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 cursor-pointer">取消</button>` : ''}
            ${!canCancel ? `<button type="button" data-q-remove="${t.id}" class="pill-btn text-[10px] px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-400 cursor-pointer">移除</button>` : ''}
          </div>
        </div>
        <div class="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
          <div class="h-full bg-gradient-to-r from-cyan-400 to-fuchsia-500 transition-all duration-200" style="width: ${Math.max(0, Math.min(100, t.progress || 0))}%"></div>
        </div>
        <div class="text-[10px] text-slate-400 truncate">${safeMsg || (t.status === 'pending' ? '排队等待上一首完成...' : '')}</div>
      </div>
    `;
  }).join('');
}

async function cancelActiveAnalysis() {
  const active = state.taskQueue.find((t) => t.id === state.activeQueueTaskId);
  if (active) {
    active.status = 'cancelled';
    active.message = '正在取消...';
  }
  if (state.activeRemoteFetch) {
    state.activeRemoteFetch.cancelled = true;
    const { baseUrl, jobId, abortCtrl } = state.activeRemoteFetch;
    if (baseUrl && jobId) {
      fetch(`${baseUrl}/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: 'POST',
        headers: buildRemoteHeaders()
      }).catch(() => {});
    }
    try { abortCtrl.abort(); } catch (_) {}
  }
  if (isTauriApp) {
    try {
      await window.__TAURI__.core.invoke('cancel_remote_gpu_native');
    } catch (_) {}
  }
  hideAnalyzeOverlay();
  renderQueueUI();
  showToast('已请求取消当前解析任务');
}

async function cancelQueueTask(taskId) {
  const item = state.taskQueue.find((t) => t.id === taskId);
  if (!item) return;
  if (item.status === 'pending') {
    item.status = 'cancelled';
    item.message = '已从队列取消';
    renderQueueUI();
    return;
  }
  if (item.status === 'running') {
    await cancelActiveAnalysis();
  }
}

async function cancelAllQueueTasks() {
  for (const t of state.taskQueue) {
    if (t.status === 'pending') {
      t.status = 'cancelled';
      t.message = '已取消';
    }
  }
  await cancelActiveAnalysis();
  renderQueueUI();
}

function clearDoneQueueTasks() {
  state.taskQueue = state.taskQueue.filter((t) => t.status === 'pending' || t.status === 'running');
  renderQueueUI();
}

function enqueueImportItems(items) {
  if (!Array.isArray(items) || items.length === 0) return;
  if (items.length === 1) {
    const first = items[0];
    const name = _itemFileName(first);
    if (_isNonQueueSingleAsset(name)) {
      if (first.kind === 'tauriPath') void processTauriSelectedPath(first.path);
      else void handleBrowserImportedFile(first.file);
      return;
    }
  }

  const added = [];
  for (const raw of items) {
    const name = _itemFileName(raw);
    const title = name.replace(/\.[^.]+$/, '');
    const task = {
      id: `q_${Date.now()}_${queueIdCounter++}`,
      kind: raw.kind,
      path: raw.path || null,
      file: raw.file || null,
      title,
      status: 'pending',
      progress: 0,
      message: '等待排队解析...',
      songHash: null,
      sessionEntry: null
    };
    state.taskQueue.push(task);
    added.push(task);
  }

  if (added.length > 1 || queueWorkerRunning) {
    showToast(`已加入解析队列（新增 ${added.length} 首，共 ${state.taskQueue.filter((t) => t.status === 'pending' || t.status === 'running').length} 首待处理）`);
  }
  renderQueueUI();
  if (!queueWorkerRunning) {
    void processNextQueueItem();
  }
}

async function processNextQueueItem() {
  if (queueWorkerRunning) return;
  queueWorkerRunning = true;
  let loadedAnyInBatch = false;
  try {
    while (true) {
      const next = state.taskQueue.find((t) => t.status === 'pending');
      if (!next) break;

      state.activeQueueTaskId = next.id;
      next.status = 'running';
      next.progress = 2;
      next.message = '正在启动解析...';
      const itemStartMs = performance.now();
      renderQueueUI();

      const autoApply = !loadedAnyInBatch && !state.playing;
      try {
        let res = null;
        if (next.kind === 'tauriPath') {
          res = await processTauriSelectedPath(next.path, { autoApply, onErrorThrow: true });
        } else {
          res = await handleBrowserImportedFile(next.file, { autoApply, onErrorThrow: true });
        }
        if (next.status === 'cancelled') {
          next.message = '任务已取消';
        } else {
          const itemSec = Math.max(1, Math.round((performance.now() - itemStartMs) / 1000));
          const itemCostTag = isCloudBilledEndpoint(state.remoteUrl)
            ? ` · 估算 ~${formatUsd(itemSec * getEstimatedGpuRatePerSec())}`
            : '';
          next.status = 'completed';
          next.progress = 100;
          next.message = `解析完成（用时 ${formatDurationShort(itemSec)}${itemCostTag}）`;
          if (res && res.song_hash) next.songHash = res.song_hash;
          else if (res && res.title) next.sessionEntry = res;
          if (autoApply) loadedAnyInBatch = true;
        }
      } catch (err) {
        const msg = String(err?.message || err || '解析失败');
        if (next.status === 'cancelled' || msg.includes('任务已取消')) {
          next.status = 'cancelled';
          next.message = '任务已取消';
        } else {
          next.status = 'failed';
          next.message = msg;
          showToast(`${next.title} 解析失败：${msg}`, 4200);
        }
      } finally {
        state.activeQueueTaskId = null;
        hideAnalyzeOverlay();
        renderQueueUI();
      }
    }
  } finally {
    queueWorkerRunning = false;
    state.queueOverlayHidden = false;
    state.activeQueueTaskId = null;
    renderQueueUI();
  }
}

async function handleBrowserImportedFile(file, { autoApply = true, onErrorThrow = false } = {}) {
  if (!file) return null;
  if (autoApply) {
    state.playing = false;
    audio.releaseAudioBuffers(els.hiddenVideo);
    updatePlayButtonUI();
  }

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
        showAnalyzeOverlay(`远程 ${getRemoteGpuDisplayName()} 解析：${decodedName}`, '准备上传音视频至远程 GPU 服务...', 6);
        return await runRemoteGpuAnalysis({ targetPath: null, browserFile: file, baseName: decodedName, title, autoApply });
      } catch (remoteErr) {
        if (autoApply) hideAnalyzeOverlay();
        if (onErrorThrow) throw remoteErr;
        showRemoteErrorModal(
          `${remoteErr.message || remoteErr}（目标：${normalizeRemoteUrl(state.remoteUrl) || '未填写'}）`,
          async () => {
            await handleBrowserImportedFile(file);
          }
        );
      }
      return null;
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

    showAnalyzeOverlay('正在离线母带导出 WAV 音频', '应用当前静音/独奏/音量推子与 4×12 箱体效果链...', 15, 'stage4_export');
    const decodedTemp = await ensureAllStemsDecodedForOfflineExport((p, msg) => {
      updateAnalyzeProgress(Math.round(p * 100), msg, { taskId: progressTracker.activeTaskId, stage: 'stage4_export' });
    });
    const wavBytes = await audio.renderMixdownToWavBytes(state, isTrackAudible, (p, msg) => {
      updateAnalyzeProgress(Math.round(p * 100), msg, { taskId: progressTracker.activeTaskId, stage: 'stage4_export' });
    });
    if (decodedTemp && nativeClock.active) {
      audio.stemBuffers = null;
    }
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
  if (state.activeStemPaths) {
    state.activeStemPaths[stemKey] = newFilePath;
  }
  if (nativeClock.active) {
    await syncSongToNativeAudio({ preservePosition: true });
    if (audio.stemBuffers && audio.stemBuffers[stemKey]) {
      delete audio.stemBuffers[stemKey];
      await ensureSingleStemDecodedForRipx(stemKey);
    }
    return;
  }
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
      // Keep rawNotes synced and invalidate ONLY this edited track's SF2 cache (or refresh native notes)!
      state.rawNotes[instId] = (state.notes[instId] || []).map((n) => Object.assign({}, n));
      if (nativeClock.active) {
        void syncSongToNativeAudio({ preservePosition: true });
      } else {
        void invalidateAndRefreshSf2Tracks([instId], true);
      }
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
    if (nativeClock.active) {
      void syncSongToNativeAudio({ preservePosition: true });
    } else {
      void invalidateAndRefreshSf2Tracks([instId], true);
    }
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
      for (const inst of INSTRUMENTS) state.trackSources[inst.id] = 'stem';
      syncTrackSourceSelectsUI();
      updateMixModeUI();
      if (nativeClock.active) {
        syncNativeAudioMix();
      } else if (state.playing) {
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
    if (ripxView.selected) void auditionNoteWithLazyStem(ripxView.selected.instId, ripxView.selected.note);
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
  const files = Array.from(e.target.files || []);
  els.fileInput.value = '';
  if (files.length > 0) enqueueImportItems(files.map((f) => ({ kind: 'browserFile', file: f })));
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
  const files = Array.from((e.dataTransfer && e.dataTransfer.files) || []);
  if (files.length > 0) enqueueImportItems(files.map((f) => ({ kind: 'browserFile', file: f })));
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
  if (nativeClock.active && isNativeRuntimeAvailable()) {
    nativeClock.rate = state.playbackRate;
    nativeClock.posSec = cur;
    nativeClock.syncedAtMs = performance.now();
    window.__TAURI__.core.invoke('native_audio_set_rate', { rate: state.playbackRate })
      .then((ns) => applyNativeStateSnapshot(ns))
      .catch(() => {});
  } else if (state.playing) {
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
  if (nativeClock.active && isNativeRuntimeAvailable()) {
    window.__TAURI__.core.invoke('native_audio_set_loop', {
      loopA: state.loopA,
      loopB: state.loopB
    }).catch(() => {});
  }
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
  if (nativeClock.active) {
    syncNativeAudioMix();
  } else {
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
  }
  const desc = {
    stem: '全部轨道切换为 AI 原声分轨',
    sf2: (nativeClock.active || audio.sf2StemBuffers || audio.hasActiveSf2()) ? '全部轨道切换为 SF2 采样音源' : '无 SF2 音色库，已回退为内置轻量合成',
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
    if (nativeClock.active) {
      syncNativeAudioMix();
    } else {
      await invalidateAndRefreshSf2Tracks(['guitar'], true);
    }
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
    if (nativeClock.active) {
      syncNativeAudioMix();
    } else {
      await invalidateAndRefreshSf2Tracks(['bass'], true);
    }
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
  void refreshAudioDiagnosticsUI();
});

let diagWindowBaseline = null;

function captureDiagWindowBaseline(snap) {
  const na = snap.nativeAudio;
  return {
    wallMs: Date.now(),
    songSec: snap.songPositionSec || 0,
    rustUnderruns: na ? Number(na.rust_underrun_count ?? na.underrun_count ?? 0) : 0,
    deviceUnderruns: (na && na.device_underrun_supported && na.device_underrun_count !== null && na.device_underrun_count !== undefined)
      ? Number(na.device_underrun_count)
      : null,
    deviceShortWrites: na ? Number(na.device_short_write_count ?? 0) : 0,
    deviceZeroWrites: na ? Number(na.device_zero_write_count ?? 0) : 0,
    deviceWriteErrors: na ? Number(na.device_write_error_count ?? 0) : 0,
    threadExceptions: na ? Number(na.audio_thread_exception_count ?? 0) : 0,
    webAudioSteals: Number(snap.voices?.totalSteals ?? 0),
    rustBuiltinSteals: na ? Number(na.builtin_voice_steals ?? 0) : 0,
    slowFrames: Number(snap.frame?.droppedFrames ?? 0)
  };
}

async function buildDiagnosticsSnapshot() {
  const voiceDiag = audio.getVoiceDiagnostics();
  const schedDiag = audioScheduler.getTelemetry();
  const frameDiag = frameStats.getSummary();
  const jsMemMb = (typeof performance !== 'undefined' && performance.memory && performance.memory.usedJSHeapSize)
    ? Number((performance.memory.usedJSHeapSize / 1048576).toFixed(1))
    : null;
  let stemRamMb = 0;
  for (const map of [audio.stemBuffers, audio.sf2StemBuffers]) {
    if (!map) continue;
    for (const buf of Object.values(map)) {
      if (buf && buf.length && buf.numberOfChannels) {
        stemRamMb += (buf.length * buf.numberOfChannels * 4) / 1048576;
      }
    }
  }
  let nativeDiag = null;
  if (isTauriApp) {
    try {
      nativeDiag = await window.__TAURI__.core.invoke('native_audio_get_telemetry');
    } catch (_) {}
  }
  const snap = {
    timestamp: new Date().toISOString(),
    title: state.title,
    songPositionSec: Number((state.currentTime || 0).toFixed(3)),
    sourceMode: state.sourceMode,
    mixMode: state.mixMode,
    isMobile: audio.isMobile,
    autoPauseOnBackground: state.autoPauseOnBackground,
    frame: frameDiag,
    scheduler: schedDiag,
    voices: voiceDiag,
    memory: {
      jsHeapMb: jsMemMb,
      webAudioDecodedStemsMb: Number(stemRamMb.toFixed(1))
    },
    nativeAudio: nativeDiag,
    progressRejectedStaleEvents: progressTracker.rejectedStaleCount
  };
  if (!diagWindowBaseline) {
    diagWindowBaseline = captureDiagWindowBaseline(snap);
  }
  const base = diagWindowBaseline;
  const curRustUnderrun = nativeDiag ? Number(nativeDiag.rust_underrun_count ?? nativeDiag.underrun_count ?? 0) : 0;
  const curDevUnderrun = (nativeDiag && nativeDiag.device_underrun_supported && nativeDiag.device_underrun_count !== null && nativeDiag.device_underrun_count !== undefined)
    ? Number(nativeDiag.device_underrun_count)
    : null;
  snap.windowDelta = {
    elapsedSec: Number(((Date.now() - base.wallMs) / 1000).toFixed(1)),
    startSongSec: base.songSec,
    endSongSec: snap.songPositionSec,
    rustUnderruns: Math.max(0, curRustUnderrun - base.rustUnderruns),
    deviceUnderruns: (curDevUnderrun !== null && base.deviceUnderruns !== null)
      ? Math.max(0, curDevUnderrun - base.deviceUnderruns)
      : null,
    deviceShortWrites: Math.max(0, Number(nativeDiag?.device_short_write_count ?? 0) - base.deviceShortWrites),
    deviceZeroWrites: Math.max(0, Number(nativeDiag?.device_zero_write_count ?? 0) - base.deviceZeroWrites),
    deviceWriteErrors: Math.max(0, Number(nativeDiag?.device_write_error_count ?? 0) - base.deviceWriteErrors),
    threadExceptions: Math.max(0, Number(nativeDiag?.audio_thread_exception_count ?? 0) - base.threadExceptions),
    webAudioSteals: Math.max(0, Number(voiceDiag.totalSteals ?? 0) - base.webAudioSteals),
    rustBuiltinSteals: Math.max(0, Number(nativeDiag?.builtin_voice_steals ?? 0) - base.rustBuiltinSteals),
    slowFrames: Math.max(0, Number(frameDiag.droppedFrames ?? 0) - base.slowFrames)
  };
  return snap;
}

async function refreshAudioDiagnosticsUI() {
  if (!els.diagMetricsBox) return;
  const snap = await buildDiagnosticsSnapshot();
  const na = snap.nativeAudio;
  const wd = snap.windowDelta;
  if (els.diagEngineBadge) {
    els.diagEngineBadge.textContent = na && na.active
      ? `Native Rust (${na.backend || 'audio'})`
      : `WebAudio (${snap.voices.sampleRate || '--'}Hz)`;
  }
  const f = snap.frame;
  const sc = snap.scheduler;
  const vd = snap.voices;
  const lines = [
    `测试窗口: Δt=${wd.elapsedSec}s | 歌曲区间 ${formatTime(wd.startSongSec)} -> ${formatTime(wd.endSongSec)}`,
    `真实帧率: ${f.fps} FPS | 帧时间 P50/P95/Max: ${f.frameP50Ms}/${f.frameP95Ms}/${f.frameMaxMs} ms (慢帧次数 ${f.droppedFrames}, 窗口 +${wd.slowFrames})`,
    `调度抖动 P95/Max: ${sc.schedJitterP95Ms}/${sc.schedJitterMaxMs} ms | 延迟音符: ${sc.lateNotes} (最大 ${sc.maxNoteDelayMs} ms) | 时钟卡顿: ${sc.audioClockStalls}`,
    `WebAudio 抢占(上限 ${vd.maxVoices}): 当前 ${vd.currentActiveVoices} / 峰值 ${vd.peakActiveVoices} | 总计 ${vd.totalSteals} (窗口 +${wd.webAudioSteals}; 持续音 ${vd.sustainedSteals} / 释放尾音 ${vd.releaseSteals})`,
    `Rust 内置合成器抢占: ${na ? `${na.builtin_voice_steals} (窗口 +${wd.rustBuiltinSteals})` : '未采集'} | SF2 活跃 MIDI 音符数: ${na ? na.active_sf2_voices : '--'} | RustySynth 内部抢占: 未采集`,
    `AudioContext 延迟: base=${vd.baseLatencyMs ?? '--'}ms / out=${vd.outputLatencyMs ?? '--'}ms | WebPCM 内存: ${snap.memory.webAudioDecodedStemsMb} MB${snap.memory.jsHeapMb !== null ? ` | JS堆: ${snap.memory.jsHeapMb} MB` : ''}`
  ];
  if (na) {
    const devUnderrunText = (na.device_underrun_supported && na.device_underrun_count !== null && na.device_underrun_count !== undefined)
      ? `${na.device_underrun_count} (窗口 +${wd.deviceUnderruns ?? 0})`
      : '未采集';
    lines.push(
      `Rust 内部欠载: ${na.rust_underrun_count ?? na.underrun_count} (窗口 +${wd.rustUnderruns}) | 回调P95/Max: ${na.callback_p95_us}/${na.callback_max_us} us | 有界缓冲RAM: ${(na.estimated_ram_bytes / 1048576).toFixed(2)} MB`
    );
    lines.push(
      `设备侧欠载 (AudioTrack): ${devUnderrunText} | 短写次数: ${na.device_short_write_count ?? 0} (窗口 +${wd.deviceShortWrites}) | 零返回: ${na.device_zero_write_count ?? 0} (窗口 +${wd.deviceZeroWrites})`
    );
    lines.push(
      `写入错误: 次数 ${na.device_write_error_count ?? 0} (窗口 +${wd.deviceWriteErrors}) / 最近错误码 ${na.device_last_write_error_code ?? 0} | 播放线程异常: ${na.audio_thread_exception_count ?? 0} (窗口 +${wd.threadExceptions})${na.audio_thread_last_error ? ` [${na.audio_thread_last_error}]` : ''}`
    );
  }
  // Highlight 2:23-2:33 (143s-153s) per-second table if populated
  const winRows = (vd.perSecond || []).filter((r) => r.sec >= 143 && r.sec <= 153);
  if (winRows.length > 0) {
    lines.push('--- 2:23-2:33 每秒 WebAudio 声部与抢占 ---');
    for (const r of winRows) {
      lines.push(`  ${formatTime(r.sec)}: 峰值=${r.activePeak} 均=${r.activeAvg} 抢占=${r.stealsTotal} (持续=${r.stealsSustained} 尾音=${r.stealsRelease})`);
    }
  }
  els.diagMetricsBox.textContent = lines.join('\n');
}

if (els.diagRefreshBtn) {
  els.diagRefreshBtn.addEventListener('click', () => { void refreshAudioDiagnosticsUI(); });
}
if (els.diagResetBtn) {
  els.diagResetBtn.addEventListener('click', () => {
    audio.resetVoiceDiagnostics();
    audioScheduler.resetTelemetry();
    frameStats.reset();
    diagWindowBaseline = null;
    void refreshAudioDiagnosticsUI();
    showToast('已重置测试窗口基线与统计计数');
  });
}
if (els.diagExportJsonBtn) {
  els.diagExportJsonBtn.addEventListener('click', async () => {
    try {
      const snap = await buildDiagnosticsSnapshot();
      const text = JSON.stringify(snap, null, 2);
      const bytes = new TextEncoder().encode(text);
      const safeName = `aerostage_diag_${Date.now()}.json`;
      if (isTauriApp && window.__TAURI__.dialog && window.__TAURI__.dialog.save) {
        const savePath = await window.__TAURI__.dialog.save({
          defaultPath: safeName,
          filters: [{ name: 'Diagnostics JSON', extensions: ['json'] }]
        });
        if (!savePath) return;
        await window.__TAURI__.fs.writeFile(savePath, bytes);
        showToast(`诊断报告已导出至：${savePath}`);
      } else {
        const blob = new Blob([bytes], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = safeName;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        showToast(`已导出诊断报告：${safeName}`);
      }
    } catch (err) {
      showToast(`导出诊断报告失败：${err}`);
    }
  });
}
if (els.diagPrerenderSegBtn) {
  els.diagPrerenderSegBtn.addEventListener('click', async () => {
    try {
      const segStart = state.duration >= 153 ? 143 : Math.max(0, Math.floor(state.currentTime || 0));
      const segEnd = Math.min(state.duration, segStart + 10);
      els.settingsModal.classList.add('hidden');
      els.settingsModal.classList.remove('flex');
      showAnalyzeOverlay(
        `正在预渲染 ${formatTime(segStart)}–${formatTime(segEnd)} 对照片段`,
        '使用与实时播放完全相同的乐谱和内置音色链进行离线渲染...',
        15,
        'stage4_export'
      );
      const wavBytes = await audio.renderSegmentToWavBytes(state, isTrackAudible, segStart, segEnd, (p, msg) => {
        updateAnalyzeProgress(Math.round(p * 100), msg, { taskId: progressTracker.activeTaskId, stage: 'stage4_export' });
      });
      hideAnalyzeOverlay();
      const safeName = `${(state.title || 'aerostage').replace(/[^\w\u4e00-\u9fa5-]+/g, '_')}_prerender_${segStart}s_${segEnd}s.wav`;
      if (isTauriApp && window.__TAURI__.dialog && window.__TAURI__.dialog.save) {
        const savePath = await window.__TAURI__.dialog.save({
          defaultPath: safeName,
          filters: [{ name: 'WAV Audio', extensions: ['wav'] }]
        });
        if (!savePath) return;
        await window.__TAURI__.fs.writeFile(savePath, wavBytes);
        showToast(`预渲染对照片段已保存：${savePath}`, 4500);
      } else {
        const blob = new Blob([wavBytes], { type: 'audio/wav' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = safeName;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
        showToast(`预渲染对照片段已导出：${safeName}`, 4500);
      }
    } catch (err) {
      hideAnalyzeOverlay();
      showToast(`预渲染对照片段失败：${err.message || err}`, 4500);
    }
  });
}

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
  showToast('已切换为「远程 GPU 高精引擎（云端 / 局域网）」');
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
if (els.remoteTranscriptionModeSelect) {
  els.remoteTranscriptionModeSelect.addEventListener('change', (e) => {
    const v = String(e.target.value || 'stems_default');
    state.remoteTranscriptionMode = ['stems_default', 'dettato_mix', 'yourmt3_mix', 'muscriptor_mix'].includes(v) ? v : 'stems_default';
    saveEngineConfig();
    showToast(`已切换远程 GPU 转录模式：${els.remoteTranscriptionModeSelect.options[els.remoteTranscriptionModeSelect.selectedIndex].text}`);
  });
}
els.testRemoteBtn.addEventListener('click', testRemoteGpuConnection);
if (els.cloudBudgetResetBtn) {
  els.cloudBudgetResetBtn.addEventListener('click', resetCloudUsage);
}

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
        showToast('本机 GPU 服务已拉起（首次加载模型可能需数秒），可稍候点击「测试连接」查看状态', 5000);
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
      showToast('已停止本机 GPU 服务并释放显存');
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
        ? '已开启：关闭软件窗口时自动停止本机 GPU 服务并释放显存'
        : '已关闭：关闭软件窗口后将保留本机 GPU 服务在后台继续供手机连接'
    );
  });
}

if (els.analyzeBgBtn) {
  els.analyzeBgBtn.addEventListener('click', () => {
    state.queueOverlayHidden = true;
    els.analyzeOverlay.classList.add('hidden');
    els.analyzeOverlay.classList.remove('flex');
    renderQueueUI();
    showToast('已转入后台队列解析，可点击顶部「队列」按钮查看进度');
  });
}
if (els.analyzeCancelBtn) {
  els.analyzeCancelBtn.addEventListener('click', () => {
    void cancelActiveAnalysis();
  });
}
if (els.queueBtn) {
  els.queueBtn.addEventListener('click', () => {
    renderQueueUI();
    els.queueModal?.classList.remove('hidden');
    els.queueModal?.classList.add('flex');
  });
}
if (els.queueCloseBtn) {
  els.queueCloseBtn.addEventListener('click', () => {
    els.queueModal?.classList.add('hidden');
    els.queueModal?.classList.remove('flex');
  });
}
if (els.queueModal) {
  els.queueModal.addEventListener('click', (e) => {
    if (e.target === els.queueModal) {
      els.queueModal.classList.add('hidden');
      els.queueModal.classList.remove('flex');
    }
  });
}
if (els.queueClearDoneBtn) {
  els.queueClearDoneBtn.addEventListener('click', clearDoneQueueTasks);
}
if (els.queueCancelAllBtn) {
  els.queueCancelAllBtn.addEventListener('click', () => {
    void cancelAllQueueTasks();
  });
}
if (els.queueList) {
  els.queueList.addEventListener('click', async (e) => {
    const cancelId = e.target?.getAttribute?.('data-q-cancel');
    if (cancelId) {
      await cancelQueueTask(cancelId);
      return;
    }
    const removeId = e.target?.getAttribute?.('data-q-remove');
    if (removeId) {
      state.taskQueue = state.taskQueue.filter((t) => t.id !== removeId);
      renderQueueUI();
      return;
    }
    const playId = e.target?.getAttribute?.('data-q-play');
    if (playId) {
      const item = state.taskQueue.find((t) => t.id === playId);
      if (item?.songHash) {
        els.queueModal?.classList.add('hidden');
        els.queueModal?.classList.remove('flex');
        await loadCachedSongByHash(item.songHash, item.title);
      } else if (item?.sessionEntry) {
        els.queueModal?.classList.add('hidden');
        els.queueModal?.classList.remove('flex');
        applyLoadedSong({
          notes: item.sessionEntry.notes,
          duration: item.sessionEntry.duration,
          bpm: item.sessionEntry.bpm,
          beatOffset: 0,
          title: item.sessionEntry.title,
          sourceMode: item.sessionEntry.sourceMode,
          badgeText: item.sessionEntry.badgeText
        });
        startPlayback();
      }
    }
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
  syncNativeAudioMix();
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
    syncNativeAudioMix();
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
    if (nativeClock.active && isNativeRuntimeAvailable()) {
      window.__TAURI__.core.invoke('native_audio_get_state')
        .then((ns) => applyNativeStateSnapshot(ns))
        .catch(() => {});
    }
  }
});

let lastTimeCurrentText = '';
let lastSeekSliderStr = '';
let lastChordBadgeText = '';
const lastLedActive = Object.create(null);

function animate(now) {
  if (document.hidden) {
    rafId = null;
    return;
  }
  rafId = requestAnimationFrame(animate);
  if (state.ecoMode && now - lastDrawTime < 32) return;

  // Measure REAL unclamped wall-clock FPS & frame time separately from clamped animation `dt`!
  const fInfo = frameStats.recordFrame(now, state.ecoMode);
  const dt = Math.min(0.05, fInfo.realDeltaMs / 1000);
  lastDrawTime = now;

  if (fInfo.fpsUpdated) {
    const sum = frameStats.getSummary();
    els.perfBadge.textContent = `${Math.round(sum.fps)} FPS · ${sum.frameP95Ms.toFixed(0)}ms`;
    els.perfBadge.title = `真实帧率 ${sum.fps} FPS | 帧时间 P50=${sum.frameP50Ms}ms P95=${sum.frameP95Ms}ms Max=${sum.frameMaxMs}ms | 慢帧次数=${sum.droppedFrames}`;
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

    const sliderStr = state.currentTime.toFixed(2);
    if (sliderStr !== lastSeekSliderStr) {
      lastSeekSliderStr = sliderStr;
      els.seekSlider.value = state.currentTime;
    }
    const timeText = formatTime(state.currentTime);
    if (timeText !== lastTimeCurrentText) {
      lastTimeCurrentText = timeText;
      els.timeCurrent.textContent = timeText;
    }
  }

  // Update live chord readout (~8 Hz to stay super lightweight, skip DOM write if unchanged)
  if (now - state.lastChordUpdate > 125) {
    state.lastChordUpdate = now;
    const nextChord = detectChordAtTime(state.notes, state.currentTime);
    if (nextChord !== lastChordBadgeText) {
      lastChordBadgeText = nextChord;
      els.chordBadge.textContent = nextChord;
    }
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
    const on = !!hitFlags[inst.id];
    if (lastLedActive[inst.id] !== on) {
      lastLedActive[inst.id] = on;
      if (leds[inst.id]) leds[inst.id].classList.toggle('led-active', on);
    }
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
audio.setSongTimeProvider(() => getAuthoritativeSongTime());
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
if (state.computeMode === 'remote_gpu' && normalizeRemoteUrl(state.remoteUrl)) {
  fetchWithTimeout(`${normalizeRemoteUrl(state.remoteUrl)}/health`, {
    method: 'GET',
    headers: buildRemoteHeaders()
  }, 4000)
    .then((r) => (r.ok ? r.json() : null))
    .then((info) => {
      if (info && info.gpu_name) {
        const short = formatShortGpuName(info.gpu_name);
        if (short) state.remoteGpuName = short;
        if (info.is_cloud_billed !== undefined) state.remoteCloudBilled = !!info.is_cloud_billed;
        if (Number(info.gpu_rate_per_sec) > 0) state.remoteGpuRatePerSec = Number(info.gpu_rate_per_sec);
        if (Number(info.monthly_credit_usd) > 0) state.monthlyCreditUsd = Number(info.monthly_credit_usd);
        saveEngineConfig();
        syncEngineModeUI();
      }
    })
    .catch(() => {});
}
void refreshSoundFontsAndAutoLoad(true);
startAnimationLoop();
