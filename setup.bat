@echo off
REM setup.bat — Textify TTS Pipeline Setup for Windows
REM Run with: setup.bat

echo ============================================
echo   Textify TTS Pipeline — Setup (Windows)
echo ============================================

REM Check Python
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo ERROR: Python not found.
    echo Install Python 3.11 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)
python --version

REM Check ffmpeg
ffmpeg -version >nul 2>&1
IF ERRORLEVEL 1 (
    echo.
    echo ERROR: ffmpeg not found.
    echo Download from https://ffmpeg.org/download.html
    echo Extract and add the bin/ folder to your system PATH.
    pause
    exit /b 1
)
echo ffmpeg: ok

REM Check espeak-ng
espeak-ng --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo.
    echo WARNING: espeak-ng not found ^(required by Kokoro^).
    echo Download from https://github.com/espeak-ng/espeak-ng/releases
    echo Install the .msi installer and restart this script.
    pause
    exit /b 1
)
echo espeak-ng: ok

REM Create virtual environment
IF NOT EXIST ".venv" (
    echo.
    echo Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate
echo Virtual environment: ok

REM Upgrade pip
python -m pip install --upgrade pip -q

REM Install dependencies
echo.
echo Installing dependencies...
pip install -r requirements.txt

REM Create directories
IF NOT EXIST "samples" mkdir samples
IF NOT EXIST "output" mkdir output
IF NOT EXIST "examples" mkdir examples

echo.
echo ============================================
echo   Setup complete.
echo.
echo   Start the app:
echo     .venv\Scripts\activate
echo     streamlit run app.py
echo ============================================
pause
