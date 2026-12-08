#!/usr/bin/env python3
"""Build a minimal OFL fallback font subset (`assets/fonts/galecfd_i18n_fallback.ttf`)
covering all unique characters required by `crates/galecfd-gui/locales/*.txt` and language
autonyms beyond egui's built-in default fonts (specifically `>= U+1E00`: Vietnamese
diacritics, arrows, CJK Unified Ideographs, Hiragana, Katakana, and Hangul).
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from fontTools.ttLib import TTCollection, TTFont

ROOT = Path(__file__).resolve().parent.parent
LOCALES_DIR = ROOT / "crates" / "galecfd-gui" / "locales"
DEFAULT_OUT = ROOT / "assets" / "fonts" / "galecfd_i18n_fallback.ttf"
DEFAULT_SOURCES = [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJKsc-Regular.otf",
]

AUTONYMS = (
    "English简体中文繁體中文EspañolРусскийFrançaisDeutschPortuguês"
    "日本語한국어ItalianoTürkçePolskiNederlandsBahasa IndonesiaTiếng Việt"
    "УкраїнськаČeštinaSvenskaRomânăΕλληνικάMagyarSuomiNorskDansk"
)
ESSENTIAL_EXTRA = "→"
MAX_BYTES = 600 * 1024


def find_source_font(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Font source not found: {p}")
    for cand in DEFAULT_SOURCES:
        p = Path(cand)
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Could not locate NotoSansCJK-Regular.ttc. Pass --source /path/to/NotoSansCJK-Regular.ttc"
    )


def collect_codepoints() -> set[int]:
    chars: set[str] = set(AUTONYMS) | set(ESSENTIAL_EXTRA)
    locale_files = sorted(LOCALES_DIR.glob("*.txt"))
    if len(locale_files) != 25:
        raise RuntimeError(f"Expected 25 locale files in {LOCALES_DIR}, found {len(locale_files)}")
    for path in locale_files:
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if "=" not in s:
                raise ValueError(f"Malformed line {path}:{line_no}: {raw!r}")
            _, value = s.split("=", 1)
            chars.update(value.strip())
    # Include Vietnamese Latin Extended Additional (U+1E00..U+1EFF), arrows (U+2190..U+21FF),
    # and all CJK/Kana/Hangul/Fullwidth characters (U+2E80+), excluding emoji (handled by NotoEmoji).
    def needs_fallback(cp: int) -> bool:
        return (
            (0x1E00 <= cp <= 0x1EFF)
            or (0x2190 <= cp <= 0x21FF)
            or (cp >= 0x2E80 and not (0x1F300 <= cp <= 0x1FAFF))
        )

    return {ord(c) for c in chars if not c.isspace() and needs_fallback(ord(c))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build compact GaleCFD i18n fallback font subset.")
    parser.add_argument("--source", help="Path to NotoSansCJK-Regular.ttc or NotoSansCJKsc-Regular.otf")
    parser.add_argument("--font-number", type=int, default=2, help="TTC face index (default: 2 = CJK SC)")
    parser.add_argument("--output", default=str(DEFAULT_OUT), help="Output font path")
    args = parser.parse_args()

    src = find_source_font(args.source)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    cps = sorted(collect_codepoints())
    face = TTCollection(src).fonts[args.font_number] if src.suffix.lower() == ".ttc" else TTFont(src)
    cmap = set(face.getBestCmap() or {})
    missing = [cp for cp in cps if cp not in cmap]
    if missing:
        desc = ", ".join(f"{chr(cp)} (U+{cp:04X})" for cp in missing[:20])
        raise RuntimeError(f"{len(missing)} codepoints missing in {src}: {desc}")

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tmp_path = Path(tf.name)
        for cp in cps:
            tf.write(f"U+{cp:04X}\n")

    try:
        cmd = [
            "pyftsubset",
            str(src),
            f"--unicodes-file={tmp_path}",
            f"--output-file={out}",
            "--no-hinting",
            "--layout-features=",
            "--desubroutinize",
        ]
        if src.suffix.lower() == ".ttc":
            cmd.append(f"--font-number={args.font_number}")
        subprocess.run(cmd, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)

    size_bytes = out.stat().st_size
    size_kib = size_bytes / 1024.0
    print(f"Generated {out} ({len(cps)} unique glyphs, {size_bytes} bytes / {size_kib:.1f} KiB)")
    if size_bytes > MAX_BYTES:
        raise RuntimeError(
            f"Generated subset font {size_bytes} bytes exceeds budget {MAX_BYTES} bytes"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
