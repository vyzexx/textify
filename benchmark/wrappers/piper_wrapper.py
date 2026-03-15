#!/usr/bin/env python3
"""
Small Piper wrapper for benchmark command mode.
Adjust `MODEL_BY_LANG` to match your local `.onnx` model paths.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


MODEL_BY_LANG = {
    "de": "de_DE-thorsten-high.onnx",
    "en": "en_US-amy-medium.onnx",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    text_file = Path(args.text_file)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    model = MODEL_BY_LANG.get(args.language)
    if not model:
        raise SystemExit(f"No Piper model configured for language={args.language}")

    proc = subprocess.run(
        ["piper", "--model", model, "--output_file", str(output)],
        input=text_file.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit((proc.stderr or proc.stdout or "piper failed").strip())


if __name__ == "__main__":
    main()
