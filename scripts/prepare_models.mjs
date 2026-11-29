#!/usr/bin/env node
/**
 * Cross-platform zero-Python asset fetcher for AeroStage 3D (Windows / macOS / Linux).
 * Supports HTTP/HTTPS proxy via `--proxy http://127.0.0.1:7892` or HTTP_PROXY / HTTPS_PROXY env vars.
 *
 * Usage:
 *   node scripts/prepare_models.mjs --proxy http://127.0.0.1:7892
 *   node scripts/prepare_models.mjs --proxy http://127.0.0.1:7892 --fp32
 *   node scripts/prepare_models.mjs --proxy http://127.0.0.1:7892 --ort-win
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const modelDir = path.join(rootDir, 'src-tauri', 'resources', 'models');
const ortDir = path.join(rootDir, 'src-tauri', 'resources', 'ort');

const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const argVal = (name) => {
  const idx = args.indexOf(name);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : null;
};

const proxy = argVal('--proxy') || process.env.HTTPS_PROXY || process.env.HTTP_PROXY || null;
const useFp32 = flag('--fp32');
const skipDemucs = flag('--skip-demucs');
const fetchWinOrt = flag('--ort-win') || process.platform === 'win32';
const force = flag('--force');

const HTDEMUCS_URL = useFp32
  ? 'https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s.onnx'
  : 'https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx';
const BASIC_PITCH_URL = 'https://raw.githubusercontent.com/spotify/basic-pitch/main/basic_pitch/saved_models/icassp_2022/nmp.onnx';
const ORT_DML_NUPKG_URL = 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.22.1/microsoft.ml.onnxruntime.directml.1.22.1.nupkg';

function curlDownload(url, dest) {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const part = `${dest}.part`;
  const curlBin = process.platform === 'win32' ? 'curl.exe' : 'curl';
  const curlArgs = ['-fSL', '--progress-bar', '-o', part];
  if (proxy) curlArgs.push('-x', proxy);
  curlArgs.push(url);
  console.log(`\n[下载] ${url}${proxy ? ` (proxy: ${proxy})` : ''}`);
  execFileSync(curlBin, curlArgs, { stdio: 'inherit' });
  fs.renameSync(part, dest);
}

// 1. Spotify Basic Pitch Neural Transcription Model (225 KB!)
const bpPath = path.join(modelDir, 'basic_pitch_nmp.onnx');
if (!fs.existsSync(bpPath) || force) {
  curlDownload(BASIC_PITCH_URL, bpPath);
  console.log(`[OK] Basic Pitch 神经扒谱模型已就绪: ${bpPath} (${(fs.statSync(bpPath).size / 1024).toFixed(1)} KB)`);
} else {
  console.log(`[OK] Basic Pitch 模型已存在: ${bpPath}`);
}

// 2. HTDemucs 6-Stem Separation Model (default: FP16 weights 130MB, half size for mobile!)
if (!skipDemucs) {
  const demucsPath = path.join(modelDir, 'htdemucs_6s.onnx');
  if (!fs.existsSync(demucsPath) || force) {
    curlDownload(HTDEMUCS_URL, demucsPath);
    console.log(`[OK] HTDemucs 6轨分轨模型 (${useFp32 ? 'FP32 246MB' : 'FP16 130MB'}) 已就绪: ${demucsPath}`);
  } else {
    console.log(`[OK] HTDemucs 模型已存在: ${demucsPath} (${(fs.statSync(demucsPath).size / 1048576).toFixed(1)} MB)`);
  }
}

// 3. Windows DirectML ONNX Runtime 1.22.1 DLL (matches ort 2.0.0-rc.10 C API v22)
if (fetchWinOrt && process.platform === 'win32') {
  const ortDll = path.join(ortDir, 'onnxruntime.dll');
  if (!fs.existsSync(ortDll) || force) {
    const tmpZip = path.join(ortDir, 'ort_dml_1.22.1.zip');
    const tmpExtract = path.join(ortDir, '_extract');
    curlDownload(ORT_DML_NUPKG_URL, tmpZip);
    fs.rmSync(tmpExtract, { recursive: true, force: true });
    fs.mkdirSync(tmpExtract, { recursive: true });
    // Use native Windows bsdtar (tar.exe) to avoid PowerShell 5.1 / 7 Expand-Archive module conflicts on CI
    execFileSync('tar.exe', ['-xf', tmpZip, '-C', tmpExtract], { stdio: 'inherit' });
    const nativeDir = path.join(tmpExtract, 'runtimes', 'win-x64', 'native');
    for (const file of fs.readdirSync(nativeDir)) {
      if (file.endsWith('.dll')) {
        fs.copyFileSync(path.join(nativeDir, file), path.join(ortDir, file));
      }
    }
    fs.rmSync(tmpZip, { force: true });
    fs.rmSync(tmpExtract, { recursive: true, force: true });
    console.log(`[OK] Windows DirectML ONNX Runtime 1.22.1 已就绪: ${ortDll}`);
  } else {
    console.log(`[OK] Windows ONNX Runtime 1.22.1 已存在: ${ortDll}`);
  }
}

console.log('\n[全部完成] 现在可以运行 `npm run tauri dev` 或 `npm run tauri build`！');
