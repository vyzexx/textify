# Textify — Text-to-Speech Pipeline

Text-to-Speech pipeline with Voice Cloning for academic and general-purpose texts.  
Semester project at DHBW Ravensburg, Data Science & AI, 2026.

**Authors:** Konstantin Schumann, Salih Hanci, Kerem Kara

---

## Models

| Use Case | Model | Notes |
|---|---|---|
| Standard TTS | **Kokoro-82M** | Preset voices, EN only, ~300 MB RAM |
| Voice Cloning | **Chatterbox** | Zero-shot, 5–30s reference audio, ~2 GB RAM |

The pipeline targets **English**. Only one model is loaded at a time to stay within 8 GB RAM.

---

## Requirements

- Python 3.11 — https://www.python.org/downloads/
- ffmpeg:
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`
  - Windows: https://ffmpeg.org/download.html → extract and add `bin/` to PATH
- espeak-ng (required by Kokoro):
  - macOS: `brew install espeak-ng`
  - Linux: `sudo apt install espeak-ng`
  - Windows: https://github.com/espeak-ng/espeak-ng/releases → install `.msi`
- 8 GB RAM minimum

---

## Setup & Run

### macOS / Linux

```bash
git clone <repo-url>
cd textify_final

bash setup.sh

source .venv/bin/activate
streamlit run app.py
```

### Windows

```batch
git clone <repo-url>
cd textify_final

setup.bat

.venv\Scripts\activate
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## Project Structure

```
textify_final/
├── app.py                  # Streamlit web interface
├── main.py                 # CLI interface
├── tts_pipeline.py         # Core pipeline (used by CLI)
├── text_adapter.py         # Text preprocessing (written → spoken)
├── sentence_processor.py   # Sentence segmentation + audio merge
├── audio_processor.py      # Post-processing (normalisation, WAV output)
├── input_handler.py        # PDF / TXT loading
│
├── models/
│   └── model_manager.py    # Model loading with RAM management
│
├── benchmark/              # Model comparison scripts (see benchmark/README.md)
│
├── examples/               # Demo texts and PDF
├── samples/                # Reference audio files for voice cloning
├── output/                 # Generated audio (git-ignored)
│
├── requirements.txt
├── setup.sh                # Setup script (macOS / Linux)
└── setup.bat               # Setup script (Windows)
```

---

## Text Preprocessing

`text_adapter.py` transforms written text into speech-ready form:

| Input | Output |
|---|---|
| `95%` | *ninety-five percent* |
| `Dr.` | *Doctor* |
| `e.g.` | *for example* |
| `GPT-4` | *G P T four* |
| `14:30` | *fourteen thirty* |
| `[1]`, `(Smith 2020)` | *(removed)* |
| bullet lists | prose sentences |

### Output Styles

| Style | Description |
|---|---|
| `lecture` | Calm, structured, authoritative |
| `podcast` | Conversational, enthusiastic |
| `audiobook` | Narrative, measured |
| `news` | Direct, neutral |
| `calm` | Slow, soothing |

---

## Benchmark

To replicate the model comparison (Kokoro vs Chatterbox vs XTTS-v2):

1. Uncomment `TTS>=0.22.0` in `requirements.txt`
2. Run `pip install TTS>=0.22.0`
3. See `benchmark/README.md` for usage

The main web app does **not** require XTTS.

---

## Known Limitations

- Models cannot run simultaneously — the app handles switching automatically
- F5-TTS requires >8 GB RAM and is included in the benchmark config only
- Chatterbox generation time without a dedicated GPU: 10–30 minutes for short texts
- Voice cloning quality depends strongly on the reference audio quality
