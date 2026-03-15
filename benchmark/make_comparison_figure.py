#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def _latest_run_dir(base: Path) -> Path:
    runs = sorted([p for p in base.iterdir() if p.is_dir()], reverse=True)
    if not runs:
        raise SystemExit(f"No benchmark runs found in {base}")
    return runs[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create comparison figure from benchmark results.")
    parser.add_argument("--run-dir", help="Path to run folder (e.g. output/benchmark/20260314_214121)")
    parser.add_argument("--out", default="", help="Optional output PNG path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    bench_root = project_root / "output" / "benchmark"
    run_dir = Path(args.run_dir) if args.run_dir else _latest_run_dir(bench_root)
    results_path = run_dir / "results.json"
    if not results_path.exists():
        raise SystemExit(f"results.json not found: {results_path}")

    rows = json.loads(results_path.read_text(encoding="utf-8"))
    valid = [r for r in rows if r.get("status") == "ok" and r.get("audio_duration_s")]
    labels = [f"{r['model_id']} ({r['language']})" for r in valid]
    times = [float(r["wall_time_s"]) for r in valid]
    durations = [float(r["audio_duration_s"]) for r in valid]
    rtf = [t / d if d > 0 else 0.0 for t, d in zip(times, durations)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    if valid:
        axes[0].bar(labels, times, color=["#2E86AB", "#F6C85F", "#6B5B95", "#9FD356"][:len(labels)])
    axes[0].set_title("Synthesis Time (s) — successful runs")
    axes[0].set_ylabel("seconds")
    axes[0].tick_params(axis="x", rotation=20)

    status_order = ["ok", "skipped", "unavailable", "error", "timeout"]
    status_colors = {
        "ok": "#57A773",
        "skipped": "#8D99AE",
        "unavailable": "#E9C46A",
        "error": "#E76F51",
        "timeout": "#C44536",
    }
    counts = {s: 0 for s in status_order}
    for r in rows:
        s = r.get("status", "error")
        counts[s] = counts.get(s, 0) + 1
    x = [s for s in status_order if counts.get(s, 0) > 0]
    y = [counts[s] for s in x]
    c = [status_colors.get(s, "#999999") for s in x]
    axes[1].bar(x, y, color=c)
    axes[1].set_title("Run Status Overview")
    axes[1].set_ylabel("number of cases")
    axes[1].tick_params(axis="x", rotation=15)

    plt.suptitle("TTS Model Comparison (local benchmark)")
    plt.tight_layout()

    out_png = Path(args.out) if args.out else run_dir / "comparison_figure.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")

    summary_md = run_dir / "comparison_summary.md"
    lines = [
        "# Comparison Summary",
        "",
        f"Run: `{run_dir.name}`",
        "",
        "| Model | Lang | Time (s) | Audio (s) | RTF (lower better) |",
        "|---|---|---:|---:|---:|",
    ]
    for r, rt in zip(valid, rtf):
        lines.append(
            f"| {r['model_id']} | {r['language']} | {float(r['wall_time_s']):.2f} | "
            f"{float(r['audio_duration_s']):.2f} | {rt:.2f} |"
        )
    lines += ["", "## Status by Case", "", "| Model | Lang | Status | Note |", "|---|---|---|---|"]
    for r in rows:
        note = (r.get("error") or "").splitlines()[0][:120] if r.get("error") else ""
        lines.append(f"| {r['model_id']} | {r['language']} | {r.get('status','')} | {note} |")
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved figure: {out_png}")
    print(f"Saved summary: {summary_md}")


if __name__ == "__main__":
    main()
