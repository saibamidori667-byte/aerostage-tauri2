#!/usr/bin/env python3
"""
AeroStage 3D — Cross-Platform SoundFont2 (.sf2) Preparer

Modes:
  --mobile   Bundle lightweight TimGM6mb.sf2 (~5.7 MB) into public/soundfonts/ for Android APK
             (writes public/soundfonts/manifest.json so mobile loads it offline automatically).
  --desktop  Bundle GeneralUser-GS.sf2 (~30 MB studio) + TimGM6mb.sf2 (~5.7 MB compact)
             into src-tauri/resources/soundfonts/ for Windows installer auto-selection.
  --pack     Package multi-bank PC SoundFont pack (GeneralUser-GS + WeedsGM3 + TimGM6mb)
             into release-assets/AeroStage3D-SoundFont-ProPack.zip for GitHub Releases.
"""

import argparse
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BANKS = {
    "Jnsgm2.sf2": {
        "name": "JNS-GM v2（CC0 轻量全能 · 手机优选）",
        "license": "CC0 1.0 Universal (Public Domain) — Jordi Navarro Subirana",
        "tier": "compact",
        "style": "compact",
        "min_bytes": 500_000,
        "required": True,
        "urls": [
            "https://raw.githubusercontent.com/wrightflyer/SF2_SoundFonts/master/Jnsgm2.sf2",
            "https://github.com/wrightflyer/SF2_SoundFonts/raw/master/Jnsgm2.sf2",
            "https://raw.githubusercontent.com/bratpeki/soundfonts/main/Jnsgm2.sf2",
        ],
    },
    "ChaosBank.sf2": {
        "name": "Chaos Bank（CC0 摇滚/节奏轻量库）",
        "license": "CC0 1.0 Universal (Public Domain)",
        "tier": "compact",
        "style": "rock",
        "min_bytes": 500_000,
        "required": False,
        "urls": [
            "https://raw.githubusercontent.com/bratpeki/soundfonts/main/ChaosBank.sf2",
            "https://github.com/bratpeki/soundfonts/raw/master/ChaosBank.sf2",
        ],
    },
    "GeneralUser-GS.sf2": {
        "name": "GeneralUser GS（Permissive 全能库）",
        "license": "GeneralUser GS License v2.0 (Permissive) — S. Christian Collins",
        "tier": "studio",
        "style": "allround",
        "min_bytes": 10_000_000,
        "required": True,
        "urls": [
            "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2",
            "https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2",
        ],
    },
}


def is_valid_sf2(path: Path, min_bytes: int = 100_000) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size < min_bytes:
        return False
    with path.open("rb") as f:
        hdr = f.read(12)
    return len(hdr) == 12 and hdr[0:4] == b"RIFF" and hdr[8:12] == b"sfbk"


def download_bank(file_name: str, dest_dir: Path) -> Path | None:
    spec = BANKS[file_name]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / file_name
    if is_valid_sf2(dest, spec["min_bytes"]):
        mb = dest.stat().st_size / 1_048_576
        print(f"[SF2] Cached & valid: {dest} ({mb:.2f} MB)")
        return dest

    last_err = None
    for url in spec["urls"]:
        tmp = dest.with_suffix(".sf2.tmp")
        try:
            print(f"[SF2] Downloading {file_name} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "AeroStage3D-CI/2.6"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=256 * 1024)
            if not is_valid_sf2(tmp, spec["min_bytes"]):
                raise RuntimeError("Invalid RIFF/sfbk header or truncated download")
            tmp.replace(dest)
            mb = dest.stat().st_size / 1_048_576
            print(f"[SF2] OK: {dest} ({mb:.2f} MB)")
            return dest
        except Exception as exc:
            last_err = exc
            print(f"[SF2] Mirror failed ({url}): {exc}", file=sys.stderr)
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    if spec["required"]:
        raise RuntimeError(f"Failed to download required SoundFont {file_name}: {last_err}")
    print(f"[SF2] Optional bank skipped: {file_name} ({last_err})")
    return None


def write_mobile_manifest(pub_dir: Path, files: list[Path]) -> None:
    entries = []
    for p in files:
        spec = BANKS.get(p.name, {})
        entries.append(
            {
                "id": f"builtin:{p.name.lower()}",
                "name": spec.get("name", p.stem),
                "file_name": p.name,
                "url": f"/soundfonts/{p.name}",
                "size_mb": round(p.stat().st_size / 1_048_576, 2),
                "source": "builtin",
                "tier": spec.get("tier", "compact"),
                "style": spec.get("style", "compact"),
            }
        )
    manifest_path = pub_dir / "manifest.json"
    manifest_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SF2] Wrote mobile manifest: {manifest_path} ({len(entries)} banks)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare SoundFont2 (.sf2) banks for AeroStage 3D")
    ap.add_argument("--mobile", action="store_true", help="Bundle compact SF2 into public/soundfonts/ for Android")
    ap.add_argument("--desktop", action="store_true", help="Bundle studio + compact SF2 into src-tauri/resources/soundfonts/ for PC")
    ap.add_argument("--pack", action="store_true", help="Build release-assets/AeroStage3D-SoundFont-ProPack.zip")
    args = ap.parse_args()

    if not (args.mobile or args.desktop or args.pack):
        ap.print_help()
        return

    cache_dir = ROOT / "src-tauri" / "resources" / "soundfonts"

    if args.mobile:
        pub_dir = ROOT / "public" / "soundfonts"
        p = download_bank("GeneralUser-GS.sf2", pub_dir)
        write_mobile_manifest(pub_dir, [p] if p else [])

    if args.desktop:
        download_bank("GeneralUser-GS.sf2", cache_dir)
        download_bank("Jnsgm2.sf2", cache_dir)

    if args.pack:
        stage_dir = ROOT / "soundfont-pack-stage"
        release_dir = ROOT / "release-assets"
        stage_dir.mkdir(parents=True, exist_ok=True)
        release_dir.mkdir(parents=True, exist_ok=True)
        packed = []
        for fn in ("GeneralUser-GS.sf2", "Jnsgm2.sf2"):
            p = download_bank(fn, stage_dir)
            if p:
                packed.append(p)
        readme = stage_dir / "README_SF2_IMPORT.txt"
        readme.write_text(
            "AeroStage 3D — 桌面端 SF2 音色包 (Permissive / CC0)\n\n"
            "无需手动解压！以下任意一种方式即可一键导入并由软件自动择优切换：\n"
            "1. 直接把本 .zip 压缩包或里面的单个 .sf2 文件拖入 AeroStage 3D 窗口松开鼠标；\n"
            "2. 打开「引擎设置」→「SF2 采样音色库」→ 点击「导入 .sf2 / .zip」。\n\n"
            "包含音色库与授权说明：\n"
            + "\n".join(
                f"- {p.name} ({p.stat().st_size / 1_048_576:.2f} MB) — {BANKS.get(p.name, {}).get('name', p.stem)} | License: {BANKS.get(p.name, {}).get('license', 'Permissive')}"
                for p in packed
            )
            + "\n",
            encoding="utf-8",
        )
        out_zip = release_dir / "AeroStage3D-SoundFont-ProPack.zip"
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            zf.write(readme, readme.name)
            for p in packed:
                zf.write(p, p.name)
        print(f"[SF2] Packaged {out_zip} ({out_zip.stat().st_size / 1_048_576:.1f} MB)")


if __name__ == "__main__":
    main()
