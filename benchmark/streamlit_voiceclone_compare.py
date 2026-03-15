#!/usr/bin/env python3
"""
Kleines Streamlit-Modul zum direkten EN Voice-Cloning-Vergleich:
- Chatterbox
- XTTS-v2
- F5 (best effort)
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model_manager import (
    synthesize_chatterbox,
    synthesize_xtts,
    unload_current_model,
)
from text_adapter import adapt_text


@dataclass
class RunResult:
    model_id: str
    status: str
    message: str
    output_wav: str | None
    wall_time_s: float
    audio_s: float | None


def _synthesize_f5(text: str, ref_audio_path: str):
    try:
        api_mod = importlib.import_module("f5_tts.api")
    except Exception as exc:
        raise RuntimeError(
            "f5-tts nicht installiert. Installiere mit: .venv/bin/pip install f5-tts"
        ) from exc

    if not hasattr(api_mod, "F5TTS"):
        raise RuntimeError("f5_tts.api.F5TTS nicht gefunden (API-Version passt nicht).")

    F5TTS = getattr(api_mod, "F5TTS")
    f5 = None
    for kwargs in ({}, {"device": "cpu"}):
        try:
            f5 = F5TTS(**kwargs)
            break
        except Exception:
            continue
    if f5 is None:
        raise RuntimeError("F5 konnte auf diesem Gerät nicht initialisiert werden.")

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
                return out["audio"], int(out.get("sample_rate", 24000))
        except Exception:
            continue

    raise RuntimeError("F5 API-Aufruf fehlgeschlagen (Versions- oder Runtime-Problem).")


def _run_model(
    model_id: str,
    text: str,
    voice_path: str,
    out_dir: Path,
    chatterbox_exaggeration: float,
    chatterbox_cfg: float,
) -> RunResult:
    t0 = time.perf_counter()
    output_wav = out_dir / f"{model_id}.wav"
    try:
        if model_id == "chatterbox":
            wav, sr = synthesize_chatterbox(
                text,
                ref_audio_path=voice_path,
                exaggeration=chatterbox_exaggeration,
                cfg_weight=chatterbox_cfg,
            )
        elif model_id == "xtts":
            wav, sr = synthesize_xtts(text, ref_audio_path=voice_path, language="en")
        elif model_id == "f5":
            wav, sr = _synthesize_f5(text, ref_audio_path=voice_path)
        else:
            raise RuntimeError(f"Unbekanntes Modell: {model_id}")

        sf.write(str(output_wav), wav, sr)
        wall = time.perf_counter() - t0
        audio_s = len(wav) / float(sr) if sr else None
        return RunResult(
            model_id=model_id,
            status="ok",
            message="",
            output_wav=str(output_wav),
            wall_time_s=wall,
            audio_s=audio_s,
        )
    except Exception as exc:
        wall = time.perf_counter() - t0
        return RunResult(
            model_id=model_id,
            status="error",
            message=str(exc),
            output_wav=None,
            wall_time_s=wall,
            audio_s=None,
        )
    finally:
        unload_current_model()


def _resolve_voice_file(uploaded_file, sample_name: str | None) -> str | None:
    if uploaded_file is not None:
        samples_dir = PROJECT_ROOT / "samples"
        samples_dir.mkdir(exist_ok=True)
        out_path = samples_dir / f"uploaded_{uploaded_file.name}"
        out_path.write_bytes(uploaded_file.read())
        return str(out_path)

    if sample_name:
        sample_path = PROJECT_ROOT / "samples" / sample_name
        if sample_path.exists():
            return str(sample_path)
    return None


def main() -> None:
    st.set_page_config(page_title="VC Compare", page_icon="🎧", layout="wide")
    st.title("English Voice Cloning Quick Compare")
    st.caption("Schneller A/B/C Test auf deinem Gerät: Chatterbox vs XTTS-v2 vs F5")

    default_text = (
        "This is a short quality check for voice cloning. "
        "Please keep the rhythm natural and the pronunciation clear."
    )
    text = st.text_area("English Test Text", value=default_text, height=140)

    samples_dir = PROJECT_ROOT / "samples"
    samples_dir.mkdir(exist_ok=True)
    sample_files = sorted([p.name for p in samples_dir.glob("*.wav")] + [p.name for p in samples_dir.glob("*.mp3")])

    c1, c2 = st.columns(2)
    with c1:
        uploaded_voice = st.file_uploader("Voice Upload (WAV/MP3)", type=["wav", "mp3"])
    with c2:
        selected_sample = st.selectbox(
            "Oder vorhandenes Sample",
            [""] + sample_files,
            format_func=lambda x: x if x else "Keins ausgewählt",
        )

    with st.expander("Erweitert"):
        chatterbox_exaggeration = st.slider("Chatterbox Exaggeration", 0.0, 1.0, 0.3, 0.05)
        chatterbox_cfg = st.slider("Chatterbox CFG", 0.1, 1.0, 0.4, 0.05)
        selected_models = st.multiselect(
            "Modelle",
            ["chatterbox", "xtts", "f5"],
            default=["chatterbox", "xtts", "f5"],
        )

    voice_path = _resolve_voice_file(uploaded_voice, selected_sample or None)
    if voice_path:
        st.audio(voice_path)
        st.success(f"Referenz: {Path(voice_path).name}")
    else:
        st.warning("Bitte Referenz-Audio hochladen oder ein Sample auswählen.")

    run = st.button("Run 3-Model Compare", type="primary", disabled=not voice_path or not text.strip())
    if not run:
        return

    clean_text = adapt_text(text.strip(), language="en", style="lecture")
    out_dir = PROJECT_ROOT / "output" / "streamlit_compare" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    st.info(f"Output: {out_dir}")
    results: list[RunResult] = []
    for model_id in selected_models:
        with st.spinner(f"Running {model_id}..."):
            res = _run_model(
                model_id=model_id,
                text=clean_text,
                voice_path=voice_path,
                out_dir=out_dir,
                chatterbox_exaggeration=chatterbox_exaggeration,
                chatterbox_cfg=chatterbox_cfg,
            )
            results.append(res)

    st.subheader("Ergebnisse")
    for r in results:
        if r.status == "ok" and r.output_wav:
            rtf = (r.wall_time_s / r.audio_s) if r.audio_s and r.audio_s > 0 else None
            st.markdown(f"**{r.model_id}**")
            st.audio(r.output_wav)
            st.write(
                f"Zeit: {r.wall_time_s:.1f}s | Audio: {r.audio_s:.1f}s"
                + (f" | RTF: {rtf:.2f}" if rtf is not None else "")
            )
        else:
            st.markdown(f"**{r.model_id}**")
            st.error(f"Fehler: {r.message}")

    st.caption("Tipp: Für faire Qualitätstests immer dieselbe Referenzstimme und denselben Text verwenden.")


if __name__ == "__main__":
    main()
