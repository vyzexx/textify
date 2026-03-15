"""
audio_processor.py — Audio Post-Processing (pydub-frei, float32 domain)
Kein int16-Konversionsfehler, kein Kratzen durch pydub.
"""
import numpy as np
import soundfile as sf


def trim_trailing_silence(wav: np.ndarray, sr: int, threshold: float = 0.01, keep_ms: int = 80) -> np.ndarray:
    """Entfernt trailing silence. Behält `keep_ms` ms am Ende."""
    nonsilent = np.where(np.abs(wav) > threshold)[0]
    if len(nonsilent) == 0:
        return wav
    end = nonsilent[-1] + int(sr * keep_ms / 1000)
    return wav[:min(end, len(wav))]


def normalize_audio(wav: np.ndarray, target_peak: float = 0.92) -> np.ndarray:
    """Normalisiert auf target_peak ohne Clipping."""
    wav = np.clip(wav, -1.0, 1.0)
    peak = np.max(np.abs(wav))
    if peak > 0:
        wav = wav / peak * target_peak
    return wav


def high_pass_filter(wav: np.ndarray, sr: int, cutoff_hz: int = 80) -> np.ndarray:
    """
    Einfacher Hochpassfilter (1. Ordnung) — entfernt tieffrequentes Rumpeln.
    Kein scipy nötig.
    """
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    filtered = np.zeros_like(wav)
    filtered[0] = wav[0]
    for i in range(1, len(wav)):
        filtered[i] = alpha * (filtered[i - 1] + wav[i] - wav[i - 1])
    return filtered.astype(np.float32)


def process_audio(wav: np.ndarray, sr: int) -> np.ndarray:
    """
    Vollständiges Post-Processing:
    1. Clip sicherstellen
    2. Hochpassfilter (80 Hz)
    3. Normalisierung
    """
    wav = np.clip(wav, -1.0, 1.0).astype(np.float32)
    wav = high_pass_filter(wav, sr, cutoff_hz=80)
    wav = normalize_audio(wav, target_peak=0.92)
    return wav


def save_audio(wav: np.ndarray, sr: int, path: str, bit_depth: str = 'PCM_24') -> None:
    """Speichert Audio als 24-bit WAV (beste Qualität)."""
    sf.write(path, wav, sr, subtype=bit_depth)
