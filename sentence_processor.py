"""
sentence_processor.py — Satz-Segmentierung und Audio-Zusammenfügen
"""
import re
import numpy as np


class SentenceProcessor:
    """Verarbeitet Text satzweise für bessere Prosodie."""

    # Abkürzungen die KEINEN Satzende-Punkt markieren
    _ABBREV_DE = r'(Dr|Prof|Hr|Fr|Ing|Dipl|z\.B|d\.h|u\.a|inkl|vgl|ca|ggf|bzgl|usw|Abb|Kap|Abs|ebd|Mio|Mrd)'
    _ABBREV_EN = r'(Dr|Prof|Mr|Mrs|Ms|St|Jr|Sr|vs|Fig|Eq|Sec|Ch|Vol|No|approx|e\.g|i\.e|etc)'

    @staticmethod
    def split_into_sentences(text: str, language: str) -> list[str]:
        abbrev = SentenceProcessor._ABBREV_DE if language == "de" else SentenceProcessor._ABBREV_EN
        protected = re.sub(abbrev + r'\.', r'\1<DOT>', text)
        sentences = re.split(r'(?<=[.!?])\s+', protected)
        return [s.replace('<DOT>', '.').strip() for s in sentences if s.strip()]

    @staticmethod
    def split_into_chunks(text: str, language: str, max_chunk_length: int = 280) -> list[str]:
        sentences = SentenceProcessor.split_into_sentences(text, language)
        chunks, current, clen = [], [], 0
        for s in sentences:
            slen = len(s)
            if clen + slen > max_chunk_length and current:
                chunks.append(' '.join(current))
                current, clen = [s], slen
            else:
                current.append(s)
                clen += slen
        if current:
            chunks.append(' '.join(current))
        return chunks

    @staticmethod
    def merge_audio_numpy(segments: list, sr: int, pause_ms: int = 350) -> np.ndarray:
        """
        Fügt numpy float32 Audio-Arrays mit Pausen zusammen.
        Kein pydub — keine Konvertierungsartefakte.
        """
        pause = np.zeros(int(sr * pause_ms / 1000), dtype=np.float32)
        combined = segments[0]
        for seg in segments[1:]:
            combined = np.concatenate([combined, pause, seg])
        return combined
