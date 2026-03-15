# Benchmark

Compares TTS models (Kokoro, Chatterbox, XTTS-v2, F5-TTS) on the same texts.

> **Note:** The full benchmark requires XTTS-v2. Uncomment `TTS>=0.22.0` in
> `requirements.txt` and run `pip install TTS>=0.22.0` before running the benchmark.
> The main web app (`app.py`) does **not** require XTTS.

- Sequential runs (no parallel RAM spike)
- Timeout pro Lauf
- Peak-RAM-Messung (RSS)
- optionale CER-Bewertung mit Whisper (`--asr`)
- reproduzierbarer JSON- und Markdown-Report

## Schnellstart

```bash
python benchmark/run_benchmark.py --config benchmark/config.json
```

Kleines Streamlit-Vergleichsmodul (EN Voice Cloning):

```bash
streamlit run benchmark/streamlit_voiceclone_compare.py
```

Voice-Cloning-only (EN, 8GB-safe Preset):

```bash
python benchmark/run_benchmark.py --config benchmark/config_en_voiceclone_8gb.json
```

Schneller 8GB-Check (1 kurzer EN-Text, kürzeres Timeout):

```bash
python benchmark/run_benchmark.py --config benchmark/config_en_voiceclone_8gb_fast.json
```

Die Standard-Config vergleicht:
- `kokoro` (EN)
- `chatterbox` (EN)
- `xtts v2` (EN+DE)
- `f5` (EN; wird als `unavailable` markiert, falls Paket/API auf deinem Gerät nicht läuft)

Mit CER (falls `openai-whisper` installiert ist):

```bash
python benchmark/run_benchmark.py --config benchmark/config.json --asr
```

Für den EN-Voice-Cloning-Vergleich mit CER:

```bash
python benchmark/run_benchmark.py --config benchmark/config_en_voiceclone_8gb.json --asr
```

Ergebnisse liegen unter:

- `output/benchmark/<timestamp>/results.json`
- `output/benchmark/<timestamp>/report.md`

## Konfiguration

Die Datei `benchmark/config.json` steuert:

- `texts`: Testtexte (`path`, `language`, optional `max_chars`)
- `models`: zu testende Modelle
  - `kind="textify_xtts"`: nutzt diese Repo-Pipeline direkt
  - `kind="command"`: ruft ein externes CLI über `command_template` auf
- `timeout_seconds`: harter Abbruch pro Lauf

### Platzhalter in `command_template`

- `{text_file}`: Pfad zur Input-Textdatei
- `{language}`: Sprachcode (`en`, `de`, ...)
- `{output}`: Ziel-WAV
- `{text}`: Inhalt als einzeiliger String

## Beispiel-Strategie für schwache Hardware

1. `max_chars` klein halten (z. B. 300-600).
2. Erst ohne `--asr` laufen lassen.
3. Nur finale Shortlist mit `--asr` nachmessen.
4. Modelle, die timeout/OOM erzeugen, als "nicht reproduzierbar auf Zielhardware" dokumentieren.

## EN Voice-Cloning Preset (MacBook Air 8GB)

- Nutzt nur Voice-Cloning-Modelle: `chatterbox`, `xtts`, `f5`
- Nur Englisch, zwei Textlängen (`120` und `220` Zeichen)
- Höheres Timeout pro Case (`420s`), damit langsamere CPU-Runs nicht sofort abbrechen
- Falls `f5-tts` nicht installiert/lauffähig ist, erscheint der Case als `unavailable` oder `error`
