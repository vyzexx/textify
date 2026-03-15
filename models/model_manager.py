"""
model_manager.py — RAM-aware Model Loading für M2 Air (8GB)
Lädt immer nur EIN Modell gleichzeitig.

Modelle:
  - chatterbox  → Englisch, Voice Cloning (beste EN-Qualität)
  - kokoro      → Englisch, preset voices (schnell, kein Cloning)
  - xtts        → Multilingual inkl. Deutsch, Voice Cloning
"""

import gc
import torch
import numpy as np
import os
from typing import Optional


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


_loaded_model_name: Optional[str] = None
_loaded_model = None


def _free_memory():
    global _loaded_model, _loaded_model_name
    if _loaded_model is not None:
        del _loaded_model
        _loaded_model = None
        _loaded_model_name = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload_current_model():
    _free_memory()


def get_loaded_model_name() -> Optional[str]:
    return _loaded_model_name


# ─── Kokoro ───────────────────────────────────────────────────────────────────

KOKORO_VOICES = {
    "af_heart":   "Heart (EN-US, Female)",
    "af_bella":   "Bella (EN-US, Female)",
    "af_sarah":   "Sarah (EN-US, Female)",
    "am_adam":    "Adam (EN-US, Male)",
    "am_michael": "Michael (EN-US, Male)",
    "bf_emma":    "Emma (EN-GB, Female)",
    "bm_george":  "George (EN-GB, Male)",
}


def load_kokoro():
    global _loaded_model, _loaded_model_name
    if _loaded_model_name == "kokoro":
        return _loaded_model
    _free_memory()
    print("🔄 Lade Kokoro-82M...")
    from kokoro import KPipeline
    pipeline = KPipeline(lang_code="a")
    _loaded_model = pipeline
    _loaded_model_name = "kokoro"
    print("✅ Kokoro geladen")
    return pipeline


def synthesize_kokoro(text: str, voice: str = "af_heart", speed: float = 0.92) -> tuple:
    """Returns (audio_float32, sample_rate)"""
    pipeline = load_kokoro()
    chunks = []
    sr = 24000
    for _, _, audio in pipeline(text, voice=voice, speed=speed, split_pattern=r'\n+'):
        if audio is not None:
            chunks.append(audio)
    if not chunks:
        return np.zeros(1000, dtype=np.float32), sr
    return np.concatenate(chunks).astype(np.float32), sr


# ─── Chatterbox ───────────────────────────────────────────────────────────────

def load_chatterbox():
    global _loaded_model, _loaded_model_name
    if _loaded_model_name == "chatterbox":
        return _loaded_model
    _free_memory()
    print("🔄 Lade Chatterbox TTS...")
    from chatterbox.tts import ChatterboxTTS
    device = get_device()
    model = ChatterboxTTS.from_pretrained(device=device)
    _loaded_model = model
    _loaded_model_name = "chatterbox"
    print("✅ Chatterbox geladen")
    return model


def synthesize_chatterbox(
    text: str,
    ref_audio_path: str,
    exaggeration: float = 0.3,
    cfg_weight: float = 0.4,
) -> tuple:
    """Returns (audio_float32, sample_rate)"""
    model = load_chatterbox()
    wav = model.generate(
        text,
        audio_prompt_path=ref_audio_path,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
    )
    sr = model.sr
    return wav.squeeze().cpu().numpy().astype(np.float32), sr


# ─── XTTS-v2 ──────────────────────────────────────────────────────────────────

def _patch_xtts_torch_load():
    """
    Monkey-patch für PyTorch 2.6 Kompatibilität.
    PyTorch 2.6 änderte weights_only Default von False auf True —
    das blockiert den XTTS-v2 Checkpoint. Dieser Patch setzt weights_only=False.
    """
    try:
        import TTS.utils.io as tts_io

        original_load_fsspec = tts_io.load_fsspec

        def patched_load_fsspec(path, map_location=None, **kwargs):
            kwargs['weights_only'] = False
            return original_load_fsspec(path, map_location=map_location, **kwargs)

        tts_io.load_fsspec = patched_load_fsspec
        print("   ✓ XTTS PyTorch 2.6 Patch aktiv")
    except Exception as e:
        print(f"   ⚠️  Patch-Fehler: {e}")


def load_xtts():
    global _loaded_model, _loaded_model_name
    if _loaded_model_name == "xtts":
        return _loaded_model
    _free_memory()
    print("🔄 Lade XTTS-v2...")
    _patch_xtts_torch_load()
    from TTS.api import TTS
    model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
    _loaded_model = model
    _loaded_model_name = "xtts"
    print("✅ XTTS-v2 geladen")
    return model


def synthesize_xtts(
    text: str,
    ref_audio_path: str,
    language: str = "de",
) -> tuple:
    """Returns (audio_float32, sample_rate)"""
    import soundfile as sf
    import tempfile
    model = load_xtts()
    tmp = tempfile.mktemp(suffix=".wav")
    try:
        model.tts_to_file(
            text=text,
            speaker_wav=ref_audio_path,
            language=language,
            file_path=tmp,
        )
        audio, sr = sf.read(tmp)
        return audio.astype(np.float32), sr
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ─── ModelManager class (used by app.py) ──────────────────────────────────────

class ModelManager:
    """
    Thin wrapper around the module-level load/synthesize functions.
    Provides is_loaded(), load_model(), synthesize() for the Streamlit UI.
    """

    def is_loaded(self, model_name: str) -> bool:
        return get_loaded_model_name() == model_name

    def load_model(self, model_name: str):
        """Returns (success: bool, message: str)"""
        try:
            if model_name == "kokoro":
                load_kokoro()
            elif model_name == "chatterbox":
                load_chatterbox()
            elif model_name == "xtts":
                load_xtts()
            else:
                return False, f"Unknown model: {model_name}"
            return True, f"{model_name} loaded successfully"
        except Exception as e:
            return False, str(e)

    def synthesize(
        self,
        model_name: str,
        text: str,
        output_path: str = "output/result.wav",
        ref_audio_path: Optional[str] = None,
        **kwargs,
    ):
        """
        Returns (output_path, error_message).
        error_message is None on success.
        """
        import soundfile as sf

        try:
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

            if model_name == "kokoro":
                voice = kwargs.get("voice", "af_heart")
                speed = kwargs.get("speed", 0.92)
                audio, sr = synthesize_kokoro(text, voice=voice, speed=speed)

            elif model_name == "chatterbox":
                if not ref_audio_path:
                    return None, "Chatterbox requires a reference audio file"
                exaggeration = kwargs.get("exaggeration", 0.3)
                cfg_weight   = kwargs.get("cfg_weight",   0.4)
                audio, sr = synthesize_chatterbox(
                    text, ref_audio_path,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                )

            elif model_name == "xtts":
                if not ref_audio_path:
                    return None, "XTTS requires a reference audio file"
                language = kwargs.get("language", "de")
                audio, sr = synthesize_xtts(text, ref_audio_path, language=language)

            else:
                return None, f"Unknown model: {model_name}"

            sf.write(output_path, audio, sr, subtype="PCM_24")
            return output_path, None

        except Exception as e:
            return None, str(e)
