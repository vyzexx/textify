#!/usr/bin/env python3
"""
Model benchmark runner for local, resource-constrained TTS comparisons.

Features:
  - sequential execution (one model run at a time)
  - per-run timeout
  - peak RSS (memory) sampling
  - optional CER via Whisper (if installed)
  - JSON + Markdown report output
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


def _character_error_rate(reference: str, hypothesis: str) -> float:
    import re

    def _clean(s: str) -> str:
        return re.sub(r"[^a-zA-ZäöüÄÖÜß0-9 ]", "", s).lower().strip()

    r = _clean(reference)
    h = _clean(hypothesis)
    m, n = len(r), len(h)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            if r[i - 1] == h[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n] / max(len(r), 1)


def _transcribe_with_whisper(audio_path: Path) -> str | None:
    try:
        import whisper  # type: ignore[import]
    except ImportError:
        return None
    model = whisper.load_model("tiny")
    result = model.transcribe(str(audio_path), language=None)
    return str(result.get("text", "")).strip()


def _duration_seconds(path: Path) -> float | None:
    try:
        import soundfile as sf
    except ImportError:
        return None
    audio, sr = sf.read(str(path), dtype="float32")
    if len(audio) == 0:
        return 0.0
    return float(len(audio) / sr)


def _rss_mb(pid: int) -> float:
    """
    Return RSS in MB for macOS/Linux using `ps`.
    """
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
        kb = int(out.strip() or "0")
        return kb / 1024.0
    except Exception:
        return 0.0


@dataclass
class RunResult:
    model_id: str
    text_id: str
    language: str
    status: str
    error: str | None
    wall_time_s: float
    peak_rss_mb: float
    output_wav: str
    chars: int
    audio_duration_s: float | None
    chars_per_audio_second: float | None
    cer: float | None


def _worker_cmd(
    worker_path: Path,
    model: dict[str, Any],
    text_path: Path,
    language: str,
    output_wav: Path,
) -> list[str]:
    cmd = [
        sys.executable,
        str(worker_path),
        "--kind",
        str(model["kind"]),
        "--text-file",
        str(text_path),
        "--language",
        language,
        "--output",
        str(output_wav),
    ]
    if model.get("model"):
        cmd += ["--model", str(model["model"])]
    if "style" in model:
        cmd += ["--style", str(model["style"])]
    if bool(model.get("use_llm", False)):
        cmd += ["--use-llm"]
    if model.get("voice"):
        cmd += ["--voice", str(model["voice"])]
    if "command_template" in model:
        cmd += ["--command-template", str(model["command_template"])]
    return cmd


def run(config_path: Path, run_asr: bool) -> None:
    cfg = json.loads(config_path.resolve().read_text(encoding="utf-8"))
    repo_root = config_path.resolve().parent.parent
    worker_path = config_path.parent / "worker.py"

    out_dir = repo_root / cfg.get("output_dir", "output/benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    timeout_s = int(cfg.get("timeout_seconds", 600))
    poll_s = float(cfg.get("poll_interval_seconds", 1.0))

    texts = [t for t in cfg.get("texts", []) if t.get("enabled", True)]
    models = [m for m in cfg.get("models", []) if m.get("enabled", True)]
    if not texts or not models:
        raise SystemExit("No enabled texts or models in config.")

    results: list[RunResult] = []

    for model in models:
        model_id = str(model["id"])
        allowed_languages = set(model.get("languages", []))
        print(f"\n=== Model: {model_id} ===")
        for text_cfg in texts:
            text_id = str(text_cfg["id"])
            lang = str(text_cfg["language"])
            text_path = repo_root / str(text_cfg["path"])
            max_chars = int(text_cfg.get("max_chars", 0))

            if allowed_languages and lang not in allowed_languages:
                results.append(
                    RunResult(
                        model_id=model_id,
                        text_id=text_id,
                        language=lang,
                        status="skipped",
                        error=f"Language '{lang}' not enabled for model '{model_id}'",
                        wall_time_s=0.0,
                        peak_rss_mb=0.0,
                        output_wav="",
                        chars=0,
                        audio_duration_s=None,
                        chars_per_audio_second=None,
                        cer=None,
                    )
                )
                continue
            if not text_path.exists():
                results.append(
                    RunResult(
                        model_id=model_id,
                        text_id=text_id,
                        language=lang,
                        status="error",
                        error=f"Text file not found: {text_path}",
                        wall_time_s=0.0,
                        peak_rss_mb=0.0,
                        output_wav="",
                        chars=0,
                        audio_duration_s=None,
                        chars_per_audio_second=None,
                        cer=None,
                    )
                )
                continue

            raw_text = text_path.read_text(encoding="utf-8")
            text = raw_text[:max_chars] if max_chars > 0 else raw_text
            case_dir = run_dir / model_id
            case_dir.mkdir(parents=True, exist_ok=True)
            case_text_file = case_dir / f"{text_id}.txt"
            case_text_file.write_text(text, encoding="utf-8")
            out_wav = case_dir / f"{text_id}.wav"

            cmd = _worker_cmd(worker_path, model, case_text_file, lang, out_wav)
            print(f"  -> {text_id} ({len(text)} chars)")

            t0 = time.perf_counter()
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            peak = 0.0
            status = "ok"
            error = None

            while proc.poll() is None:
                peak = max(peak, _rss_mb(proc.pid))
                if (time.perf_counter() - t0) > timeout_s:
                    proc.kill()
                    status = "timeout"
                    error = f"Timed out after {timeout_s}s"
                    break
                time.sleep(poll_s)

            stdout, stderr = proc.communicate()
            wall = time.perf_counter() - t0

            if status == "ok" and proc.returncode != 0:
                full_error = (stderr or stdout or f"Exit code {proc.returncode}").strip()
                if "UNAVAILABLE:" in full_error or "No module named 'f5_tts'" in full_error:
                    status = "unavailable"
                else:
                    status = "error"
                error = full_error[:1200]

            if status == "ok" and not out_wav.exists():
                status = "error"
                error = "Run finished but no output WAV was created."

            duration = _duration_seconds(out_wav) if out_wav.exists() else None
            cps = (len(text) / duration) if duration and duration > 0 else None
            cer = None
            if run_asr and out_wav.exists() and status == "ok":
                transcript = _transcribe_with_whisper(out_wav)
                if transcript is not None:
                    cer = round(_character_error_rate(text, transcript), 4)

            results.append(
                RunResult(
                    model_id=model_id,
                    text_id=text_id,
                    language=lang,
                    status=status,
                    error=error,
                    wall_time_s=round(wall, 2),
                    peak_rss_mb=round(peak, 1),
                    output_wav=str(out_wav),
                    chars=len(text),
                    audio_duration_s=round(duration, 2) if duration is not None else None,
                    chars_per_audio_second=round(cps, 1) if cps is not None else None,
                    cer=cer,
                )
            )

    results_json = run_dir / "results.json"
    results_json.write_text(
        json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    _write_markdown_report(run_dir / "report.md", results, run_asr)
    print(f"\nSaved:\n- {results_json}\n- {run_dir / 'report.md'}")


def _write_markdown_report(path: Path, results: list[RunResult], run_asr: bool) -> None:
    lines = [
        "# TTS Benchmark Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Results",
        "",
        "| Model | Text | Lang | Status | Time (s) | Peak RSS (MB) | Audio (s) | Chars/s | CER |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        cer_str = f"{r.cer:.4f}" if r.cer is not None else ("n/a" if run_asr else "-")
        lines.append(
            f"| {r.model_id} | {r.text_id} | {r.language} | {r.status} | "
            f"{r.wall_time_s:.2f} | {r.peak_rss_mb:.1f} | "
            f"{r.audio_duration_s if r.audio_duration_s is not None else 'n/a'} | "
            f"{r.chars_per_audio_second if r.chars_per_audio_second is not None else 'n/a'} | "
            f"{cer_str} |"
        )

    unavailable = [r for r in results if r.status == "unavailable" and r.error]
    skipped = [r for r in results if r.status == "skipped" and r.error]
    errors = [r for r in results if r.status == "error" and r.error]

    if unavailable:
        lines += ["", "## Unavailable", ""]
        for r in unavailable:
            lines += [f"- `{r.model_id}` + `{r.text_id}`: {r.error}"]

    if skipped:
        lines += ["", "## Skipped", ""]
        for r in skipped:
            lines += [f"- `{r.model_id}` + `{r.text_id}`: {r.error}"]

    if errors:
        lines += ["", "## Errors", ""]
        for r in errors:
            lines += [f"- `{r.model_id}` + `{r.text_id}`: {r.error}"]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run low-risk local TTS model benchmarks.")
    parser.add_argument(
        "--config",
        default="benchmark/config.json",
        help="Path to benchmark config JSON (default: benchmark/config.json)",
    )
    parser.add_argument(
        "--asr",
        action="store_true",
        help="Compute CER with Whisper tiny if installed (slower).",
    )
    args = parser.parse_args()
    run(Path(args.config), run_asr=args.asr)


if __name__ == "__main__":
    main()
