@echo off
setlocal enabledelayedexpansion
title OniraRAG | Enterprise Autonomous Workstation

echo =======================================================
echo          INITIALIZING ONIRARAG WORKSTATION
echo =======================================================
echo.

:: 1. Check Python installation
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not added to PATH.
    echo Please install Python 3.10+ from python.org.
    pause
    exit /b
)

:: 2. Setup Virtual Environment
if not exist "venv\" (
    echo [*] Creating virtual environment (venv)...
    python -m venv venv
)

:: 3. Activate Virtual Environment
call venv\Scripts\activate.bat

:: 4. Install / Update Dependencies
echo [*] Checking and installing required dependencies...
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt

:: 5. Verify & Pull Ollama Models
echo.
echo [*] Verifying local Ollama neural models...
ollama list >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] Ollama does not seem to be running. Please start Ollama.
) else (
    echo [*] Ensuring required models are pulled...
    ollama pull qwen2.5:1.5b
    ollama pull nomic-embed-text
    ollama pull moondream
)

:: 6. Launch Application
echo.
echo =======================================================
echo          LAUNCHING ONIRARAG INTERFACE
echo =======================================================
echo.
streamlit run app.py

pause