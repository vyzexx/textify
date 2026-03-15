#!/usr/bin/env python3
"""
Unified local wrapper for model-vs-model benchmark.

Supports:
  - xtts
  - kokoro
  - chatterbox
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile as sf

# Ensure project-root imports work when called as benchmark wrapper.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model_manager import (
    synthesize_chatterbox,
    synthesize_kokoro,
    synthesize_xtts,
)
from text_adapter import adapt_text


def _default_voice(project_root: Path) -> str | None:
    candidate = project_root / "samples" / "arnold.wav"
    return str(candidate) if candidate.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["xtts", "kokoro", "chatterbox"])
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--voice")
    parser.add_argument("--style", default="lecture")
    parser.add_argument("--kokoro-voice", default="af_heart")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    text_file = Path(args.text_file)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    raw = text_file.read_text(encoding="utf-8")
    adapted = adapt_text(raw, language=args.language, style=args.style)

    voice = args.voice or _default_voice(project_root)

    if args.model == "kokoro":
        if args.language != "en":
            raise SystemExit("Kokoro benchmark supports only language=en in this setup.")
        wav, sr = synthesize_kokoro(adapted, voice=args.kokoro_voice)
    elif args.model == "chatterbox":
        if args.language != "en":
            raise SystemExit("Chatterbox benchmark supports only language=en in this setup.")
        if not voice:
            raise SystemExit("Chatterbox requires --voice or samples/arnold.wav.")
        wav, sr = synthesize_chatterbox(adapted, ref_audio_path=voice)
    else:
        if not voice:
            raise SystemExit("XTTS requires --voice or samples/arnold.wav.")
        wav, sr = synthesize_xtts(adapted, ref_audio_path=voice, language=args.language)

    sf.write(str(out), wav, sr)


if __name__ == "__main__":
    main()
