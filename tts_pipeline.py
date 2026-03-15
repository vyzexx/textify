"""
tts_pipeline.py — Zentrale TTS Pipeline
Orchestriert: Text → Chunks → Synthese → Audio zusammenfügen → Post-Processing
"""

import os
import numpy as np
from pathlib import Path

from text_adapter import adapt_text
from sentence_processor import SentenceProcessor
from audio_processor import trim_trailing_silence, process_audio, save_audio
from models.model_manager import (
    synthesize_chatterbox,
    synthesize_kokoro,
    synthesize_xtts,
    KOKORO_VOICES,
)


def _transcribe_ref_audio(path: str) -> str:
    """Auto-Transkription via faster-whisper (falls installiert)."""
    try:
        from faster_whisper import WhisperModel
        print("   Transkribiere Referenz-Audio...")
        model = WhisperModel("small", device="auto", compute_type="auto")
        segments, _ = model.transcribe(path, beam_size=5)
        result = " ".join(seg.text for seg in segments).strip()
        print(f"   Transkription: {result[:80]}...")
        return result
    except ImportError:
        print("   ⚠️  faster-whisper nicht installiert — ref_text leer")
        return ""
    except Exception as e:
        print(f"   ⚠️  Transkription fehlgeschlagen: {e}")
        return ""


class TTSPipeline:
    """
    Einheitliche Pipeline für alle TTS-Modelle.

    Modell-Auswahl:
      language=de              → XTTS (einziges Modell mit guter DE-Unterstützung)
      language=en + voice_file → Chatterbox (bestes EN Voice Cloning)
      language=en + no voice   → Kokoro (schnell, preset voices)
    """

    def __init__(self):
        self.processor = SentenceProcessor()

    def _select_model(self, language: str, has_voice: bool) -> str:
        if language == "de":
            return "xtts"
        if has_voice:
            return "chatterbox"
        return "kokoro"

    def generate_audio(
        self,
        text: str,
        language: str = "en",
        output_path: str = "output/result.wav",
        speaker_wav: str = None,
        ref_text: str = None,
        style: str = "lecture",
        kokoro_voice: str = "af_heart",
        chatterbox_exaggeration: float = 0.3,
        chatterbox_cfg: float = 0.4,
        pause_ms: int = 350,
        chunk_size: int = 280,
    ) -> str:
        """
        Generiert Audio aus Text.

        Returns: Pfad zur Output-Datei
        """
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

        has_voice = bool(speaker_wav and os.path.exists(speaker_wav))
        model_name = self._select_model(language, has_voice)

        print(f"🎙️  Modell: {model_name.upper()} | Sprache: {language} | Stil: {style}")

        # Text anpassen
        adapted = adapt_text(text, language=language, style=style)
        print(f"   Text: {len(text)} → {len(adapted)} Zeichen nach Preprocessing")

        # Für Voice Cloning: Referenz-Transkription
        if model_name in ("chatterbox", "xtts") and has_voice:
            if not ref_text:
                ref_text = _transcribe_ref_audio(speaker_wav)

        # Text in Chunks aufteilen
        chunks = self.processor.split_into_chunks(adapted, language, max_chunk_length=chunk_size)
        print(f"   Chunks: {len(chunks)}")

        segments = []
        sr_out = 24000

        for i, chunk in enumerate(chunks):
            gen = chunk.strip()
            if not gen:
                continue
            if gen[-1] not in '.!?':
                gen += '.'
            # Letzter Chunk: kleines Padding verhindert abruptes Ende
            if i == len(chunks) - 1:
                gen += ' ...'

            print(f"   [{i+1}/{len(chunks)}] {gen[:70]}{'...' if len(gen) > 70 else ''}")

            try:
                if model_name == "chatterbox":
                    wav, sr = synthesize_chatterbox(
                        gen, speaker_wav,
                        exaggeration=chatterbox_exaggeration,
                        cfg_weight=chatterbox_cfg,
                    )
                elif model_name == "kokoro":
                    wav, sr = synthesize_kokoro(gen, voice=kokoro_voice)
                elif model_name == "xtts":
                    wav, sr = synthesize_xtts(gen, speaker_wav, language=language)
                else:
                    raise ValueError(f"Unbekanntes Modell: {model_name}")

                sr_out = sr
                wav = trim_trailing_silence(wav, sr)
                segments.append(wav)

            except Exception as e:
                print(f"   ❌ Chunk {i+1} fehlgeschlagen: {e}")
                raise

        if not segments:
            raise RuntimeError("Keine Audio-Segmente generiert")

        # Zusammenfügen
        print(f"   Füge {len(segments)} Segmente zusammen...")
        combined = self.processor.merge_audio_numpy(segments, sr_out, pause_ms=pause_ms)

        # Post-Processing
        combined = process_audio(combined, sr_out)

        # Speichern (24-bit WAV)
        save_audio(combined, sr_out, output_path)

        duration = len(combined) / sr_out
        words = len(adapted.split())
        wpm = words / (duration / 60) if duration > 0 else 0
        print(f"✅ Gespeichert: {output_path}")
        print(f"   Dauer: {duration:.1f}s | {words} Wörter | {wpm:.0f} WPM")

        return output_path
