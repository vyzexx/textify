#!/usr/bin/env python3
"""
main.py — CLI Interface für die TTS Pipeline

Beispiele:
  python main.py examples/example_english.txt --voice samples/my_voice.wav
  python main.py input.pdf --language de --voice samples/voice.wav --style podcast
  python main.py input.txt --language en --style audiobook
"""

import argparse
import os
from tts_pipeline import TTSPipeline


def main():
    parser = argparse.ArgumentParser(
        description="TTS Pipeline — Text zu Sprache mit Voice Cloning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("input_file", help="Pfad zur Input-Datei (.txt oder .pdf)")
    parser.add_argument("--voice", help="Referenz-Audio für Voice Cloning (WAV/MP3, 10-30s)")
    parser.add_argument("--ref-text", dest="ref_text",
                        help="Transkription der Referenz-Audio (optional, verbessert Qualität)")
    parser.add_argument("--language", "-l", help="Sprache (de, en, ...) — überschreibt Auto-Erkennung")
    parser.add_argument("--style", "-s", choices=["lecture", "podcast", "audiobook"],
                        default="lecture", help="Audio-Stil (default: lecture)")
    parser.add_argument("--output", "-o", default="output/result.wav",
                        help="Output-Pfad (default: output/result.wav)")
    parser.add_argument("--chunk-size", type=int, default=280,
                        help="Max. Zeichen pro TTS-Chunk (default: 280)")
    parser.add_argument("--pause-ms", type=int, default=350,
                        help="Pause zwischen Sätzen in ms (default: 350)")

    args = parser.parse_args()

    print("=" * 60)
    print("🎤 TTS Pipeline")
    print("=" * 60)

    # Input laden
    print(f"\n📄 Lade: {args.input_file}")
    from input_handler import load_input
    text, detected_language = load_input(args.input_file)

    language = args.language or detected_language
    print(f"   Sprache: {language} | Zeichen: {len(text)}")

    # Voice prüfen
    speaker_wav = None
    if args.voice:
        if os.path.exists(args.voice):
            speaker_wav = args.voice
            print(f"   Voice: {speaker_wav}")
        else:
            print(f"⚠️  Voice-Datei nicht gefunden: {args.voice}")

    print(f"   Stil: {args.style}")
    print(f"   Output: {args.output}")

    # Pipeline
    pipeline = TTSPipeline()
    pipeline.generate_audio(
        text=text,
        language=language,
        output_path=args.output,
        speaker_wav=speaker_wav,
        ref_text=args.ref_text,
        style=args.style,
        chunk_size=args.chunk_size,
        pause_ms=args.pause_ms,
    )

    print("\n" + "=" * 60)
    print(f"✅ Fertig! Output: {os.path.abspath(args.output)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
