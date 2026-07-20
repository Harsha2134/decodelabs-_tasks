@echo off
title DecodeLabs AI Project 2 - KNN Classifier
echo ==========================================================
echo       DecodeLabs Artificial Intelligence - Project 2
echo       Data Classification using K-Nearest Neighbors
echo ==========================================================
echo.
echo [1/2] Checking virtual environment...
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run:
    echo python -m venv .venv
    echo .venv\Scripts\pip.exe install -r requirements.txt
    pause
    exit /b 1
)

echo [2/2] Launching Streamlit Web App...
echo Note: If your browser does not open automatically, visit http://localhost:8501
echo.
.venv\Scripts\python.exe -m streamlit run src/app.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Streamlit failed to launch.
    pause
)
