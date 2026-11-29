#!/usr/bin/env node
/**
 * Generates a high-resolution 1024x1024 AeroStage 3D icon (pure Node.js, zero external deps)
 * so `npx tauri icon src-tauri/icons/icon.png` works on Windows, macOS, and Linux CI.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.resolve(__dirname, '..', 'src-tauri', 'icons');
fs.mkdirSync(outDir, { recursive: true });
const outPath = path.join(outDir, 'icon.png');

const W = 1024;
const H = 1024;
const raw = Buffer.alloc(H * (1 + W * 4));

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function mixRgb(c1, c2, t) {
  return [lerp(c1[0], c2[0], t), lerp(c1[1], c2[1], t), lerp(c1[2], c2[2], t)];
}

function distToSegment(px, py, x1, y1, x2, y2) {
  const vx = x2 - x1;
  const vy = y2 - y1;
  const wx = px - x1;
  const wy = py - y1;
  const len2 = vx * vx + vy * vy || 1;
  const t = clamp01((wx * vx + wy * vy) / len2);
  return Math.hypot(px - (x1 + t * vx), py - (y1 + t * vy));
}

function roundedRectSdf(x, y, cx, cy, hw, hh, r) {
  const qx = Math.abs(x - cx) - hw + r;
  const qy = Math.abs(y - cy) - hh + r;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
}

const bgTop = [10, 16, 36];
const bgBot = [16, 26, 58];
const cyan = [56, 189, 248];
const fuchsia = [232, 121, 249];
const amber = [251, 191, 36];
const emerald = [52, 211, 153];
const white = [245, 250, 255];

for (let y = 0; y < H; y++) {
  const rowOff = y * (1 + W * 4);
  raw[rowOff] = 0;
  const ny = y / H;

  for (let x = 0; x < W; x++) {
    const nx = x / W;
    const sdf = roundedRectSdf(x, y, 512, 512, 468, 468, 195);
    const alpha = clamp01(0.5 - sdf * 0.5);
    if (alpha <= 0.001) continue;

    // Deep midnight backdrop with dual neon aura
    let col = mixRgb(bgTop, bgBot, ny);
    const dCyan = Math.hypot(nx - 0.28, ny - 0.26);
    const dMag = Math.hypot(nx - 0.76, ny - 0.74);
    const gCyan = Math.exp(-dCyan * dCyan * 6.5) * 0.62;
    const gMag = Math.exp(-dMag * dMag * 6.5) * 0.48;
    col[0] += cyan[0] * gCyan + fuchsia[0] * gMag;
    col[1] += cyan[1] * gCyan + fuchsia[1] * gMag;
    col[2] += cyan[2] * gCyan + fuchsia[2] * gMag;

    // Glowing stage equalizer bars (behind keyboard)
    const barCount = 7;
    const barHeights = [0.22, 0.34, 0.46, 0.39, 0.50, 0.32, 0.24];
    const barColors = [amber, fuchsia, cyan, emerald, cyan, fuchsia, amber];
    for (let i = 0; i < barCount; i++) {
      const bx = 230 + i * 94;
      const bh = barHeights[i] * 480;
      const byBottom = 600;
      const byTop = byBottom - bh;
      const bSdf = roundedRectSdf(x, y, bx, (byTop + byBottom) / 2, 24, bh / 2, 16);
      if (bSdf < 24) {
        const bc = barColors[i];
        const glow = Math.exp(-Math.max(0, bSdf) * 0.14) * 0.38;
        col[0] += bc[0] * glow;
        col[1] += bc[1] * glow;
        col[2] += bc[2] * glow;
        if (bSdf < 0) {
          const vt = clamp01((y - byTop) / Math.max(1, bh));
          const fill = mixRgb(white, bc, 0.28 + vt * 0.65);
          const m = clamp01(-bSdf * 0.5);
          col = mixRgb(col, fill, m * 0.92);
        }
      }
    }

    // Stylized piano keyboard shelf at bottom
    const kbSdf = roundedRectSdf(x, y, 512, 745, 340, 108, 34);
    if (kbSdf < 0) {
      const m = clamp01(-kbSdf * 0.5);
      // 7 white keys
      const relX = (x - 172) / 680;
      const keyPos = relX * 7;
      const keyIdx = Math.floor(keyPos);
      const keyFrac = keyPos - keyIdx;
      const isGap = keyFrac < 0.05 || keyFrac > 0.95;
      const isActive = keyIdx === 2 || keyIdx === 4;
      let kCol = isGap ? [20, 30, 52] : isActive ? mixRgb(cyan, white, 0.45) : [232, 240, 252];
      // Black keys on top 58% of keyboard
      if (y < 762) {
        const blackCenters = [1, 2, 4, 5, 6];
        for (const bc of blackCenters) {
          if (Math.abs(keyPos - bc) < 0.28) {
            kCol = [17, 24, 42];
            break;
          }
        }
      }
      col = mixRgb(col, kCol, m * 0.96);
    }

    // Subtle crisp neon border ring
    const borderDist = Math.abs(sdf + 10);
    if (borderDist < 12) {
      const bt = clamp01(1 - borderDist / 12);
      const bCol = mixRgb(cyan, fuchsia, nx);
      col = mixRgb(col, bCol, bt * 0.65);
    }

    // Center glowing musical wave arc
    const dWave = distToSegment(x, y, 210, 622, 814, 622);
    if (dWave < 10) {
      const wt = clamp01(1 - dWave / 10);
      col = mixRgb(col, cyan, wt * 0.85);
    }

    const pOff = rowOff + 1 + x * 4;
    raw[pOff] = Math.min(255, Math.max(0, Math.round(col[0])));
    raw[pOff + 1] = Math.min(255, Math.max(0, Math.round(col[1])));
    raw[pOff + 2] = Math.min(255, Math.max(0, Math.round(col[2])));
    raw[pOff + 3] = Math.round(alpha * 255);
  }
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const t = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
  return Buffer.concat([len, t, data, crcBuf]);
}

const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(W, 0);
ihdr.writeUInt32BE(H, 4);
ihdr[8] = 8; // bit depth
ihdr[9] = 6; // RGBA
ihdr[10] = 0;
ihdr[11] = 0;
ihdr[12] = 0;

const png = Buffer.concat([
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
  chunk('IHDR', ihdr),
  chunk('IDAT', zlib.deflateSync(raw, { level: 6 })),
  chunk('IEND', Buffer.alloc(0))
]);

fs.writeFileSync(outPath, png);
console.log(`[OK] Generated ${W}x${H} icon at ${outPath} (${(png.length / 1024).toFixed(1)} KB)`);
