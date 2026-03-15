#!/usr/bin/env python3
"""
Isolated benchmark worker.
One run = one process, so memory gets released cleanly after each case.
"""

from __future__ import annotations

import argparse
import importlib
import shlex
import subprocess
import sys
from pathlib import Path

# Ensure root-level imports work when launched from benchmark/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _run_textify_xtts(
    text_file: Path,
    language: str,
    output: Path,
    style: str,
    use_llm: bool,
    voice: str | None,
) -> None:
    # `use_llm` is intentionally ignored here because this project's pipeline
    # handles style/text processing internally and may not expose an LLM flag.
    _ = use_llm

    from tts_pipeline import TTSPipeline

    raw = text_file.read_text(encoding="utf-8")

    # XTTS in this project requires a speaker reference in some DE paths.
    speaker_wav = voice
    if language == "de" and not speaker_wav:
        fallback_ref = PROJECT_ROOT / "samples" / "arnold.wav"
        if fallback_ref.exists():
            speaker_wav = str(fallback_ref)

    tts = TTSPipeline()
    tts.generate_audio(
        text=raw,
        language=language,
        output_path=str(output),
        speaker_wav=speaker_wav,
        style=style,
    )


def _default_voice() -> str | None:
    candidate = PROJECT_ROOT / "samples" / "arnold.wav"
    return str(candidate) if candidate.exists() else None


def _run_model_compare(
    model: str,
    text_file: Path,
    language: str,
    output: Path,
    style: str,
    voice: str | None,
) -> None:
    import soundfile as sf

    from models.model_manager import (
        synthesize_chatterbox,
        synthesize_kokoro,
        synthesize_xtts,
    )
    from text_adapter import adapt_text

    raw = text_file.read_text(encoding="utf-8")
    adapted = adapt_text(raw, language=language, style=style)
    speaker_wav = voice or _default_voice()

    if model == "kokoro":
        if language != "en":
            raise RuntimeError("UNAVAILABLE: Kokoro benchmark supports only English.")
        wav, sr = synthesize_kokoro(adapted, voice="af_heart")
    elif model == "chatterbox":
        if language != "en":
            raise RuntimeError("UNAVAILABLE: Chatterbox benchmark supports only English.")
        if not speaker_wav:
            raise RuntimeError("UNAVAILABLE: Missing voice reference for Chatterbox.")
        wav, sr = synthesize_chatterbox(adapted, ref_audio_path=speaker_wav)
    elif model == "xtts":
        if not speaker_wav:
            raise RuntimeError("UNAVAILABLE: Missing voice reference for XTTS.")
        wav, sr = synthesize_xtts(adapted, ref_audio_path=speaker_wav, language=language)
    elif model == "f5":
        if language != "en":
            raise RuntimeError("UNAVAILABLE: F5 benchmark supports only English in this setup.")
        if not speaker_wav:
            raise RuntimeError("UNAVAILABLE: Missing voice reference for F5.")
        wav, sr = _synthesize_f5(adapted, speaker_wav)
    else:
        raise RuntimeError(f"UNAVAILABLE: Unsupported model '{model}'.")

    sf.write(str(output), wav, sr)


def _synthesize_f5(text: str, ref_audio_path: str) -> tuple:
    """
    Best-effort F5 integration with graceful failure.
    If the package/API is unavailable on this machine, return an explicit
    UNAVAILABLE error so benchmark output remains interpretable.
    """
    try:
        api_mod = importlib.import_module("f5_tts.api")
    except Exception as exc:
        raise RuntimeError(
            "UNAVAILABLE: f5-tts is not installed in .venv. "
            "Install with: .venv/bin/pip install f5-tts"
        ) from exc

    if not hasattr(api_mod, "F5TTS"):
        raise RuntimeError("UNAVAILABLE: f5_tts.api.F5TTS not found (API mismatch).")

    F5TTS = getattr(api_mod, "F5TTS")
    f5 = None
    for kwargs in ({}, {"device": "cpu"}):
        try:
            f5 = F5TTS(**kwargs)
            break
        except Exception:
            continue
    if f5 is None:
        raise RuntimeError("UNAVAILABLE: Could not initialize F5TTS on this machine.")

    # Try a few common API variants used by different f5-tts versions.
    attempts = [
        ("infer", {"text": text, "ref_audio_path": ref_audio_path}),
        ("infer", {"gen_text": text, "ref_audio": ref_audio_path}),
        ("tts", {"text": text, "ref_audio_path": ref_audio_path}),
        ("synthesize", {"text": text, "ref_audio_path": ref_audio_path}),
    ]
    for method_name, kwargs in attempts:
        method = getattr(f5, method_name, None)
        if not callable(method):
            continue
        try:
            out = method(**kwargs)
            if isinstance(out, tuple) and len(out) >= 2:
                return out[0], int(out[1])
            if isinstance(out, dict) and "audio" in out:
                sr = int(out.get("sample_rate", 24000))
                return out["audio"], sr
        except Exception:
            continue

    raise RuntimeError("UNAVAILABLE: F5 API call failed (version mismatch or runtime issue).")


def _run_command(
    template: str,
    text_file: Path,
    language: str,
    output: Path,
) -> None:
    text = text_file.read_text(encoding="utf-8")
    cmd = template.format(
        text_file=str(text_file),
        language=language,
        output=str(output),
        text=text.replace("\n", " "),
    )
    proc = subprocess.run(
        shlex.split(cmd),
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "Command failed").strip()[:1200])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["textify_xtts", "command", "model_compare"])
    parser.add_argument("--model")
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--style", default="lecture", choices=["lecture", "podcast"])
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--voice")
    parser.add_argument("--command-template")
    args = parser.parse_args()

    text_file = Path(args.text_file)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.kind == "textify_xtts":
        _run_textify_xtts(
            text_file=text_file,
            language=args.language,
            output=output,
            style=args.style,
            use_llm=args.use_llm,
            voice=args.voice,
        )
    elif args.kind == "model_compare":
        if not args.model:
            raise SystemExit("--model is required for kind=model_compare")
        _run_model_compare(
            model=args.model,
            text_file=text_file,
            language=args.language,
            output=output,
            style=args.style,
            voice=args.voice,
        )
    else:
        if not args.command_template:
            raise SystemExit("--command-template is required for kind=command")
        _run_command(
            template=args.command_template,
            text_file=text_file,
            language=args.language,
            output=output,
        )


if __name__ == "__main__":
    main()
