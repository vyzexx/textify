#!/bin/bash
# setup.sh — Textify TTS Pipeline Setup
# Run with: bash setup.sh

set -e

echo "============================================"
echo "  Textify TTS Pipeline — Setup"
echo "============================================"

# Check Python version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2)
echo "Python: $python_version"

# Check ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo ""
    echo "ERROR: ffmpeg not found."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Install with: brew install ffmpeg"
    else
        echo "Install with: sudo apt install ffmpeg"
    fi
    exit 1
fi
echo "ffmpeg: ok"

# Check espeak-ng (required by Kokoro)
if ! command -v espeak-ng &> /dev/null; then
    echo ""
    echo "WARNING: espeak-ng not found (required by Kokoro)."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Install with: brew install espeak-ng"
    else
        echo "Install with: sudo apt install espeak-ng"
    fi
fi

# Virtual environment
if [ ! -d ".venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate
echo "Virtual environment: ok"

# Upgrade pip
pip install --upgrade pip -q

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Create directories
mkdir -p samples output examples

echo ""
echo "============================================"
echo "  Setup complete."
echo ""
echo "  Start the app:"
echo "    source .venv/bin/activate"
echo "    streamlit run app.py"
echo ""
echo "  Or via CLI:"
echo "    python main.py examples/example_english.txt"
echo "    python main.py examples/example_english.txt --voice samples/Arnold_Schwarzenegger.wav"
echo "============================================"
