@echo off
echo ============================================================
echo   Karnataka AQI Prediction System - SETUP AND RUN
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install from https://python.org
    pause
    exit /b 1
)
echo [OK] Python found.

:: Install dependencies
echo.
echo [STEP 1] Installing Python dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install failed.
    pause
    exit /b 1
)
echo [OK] Dependencies installed.

:: Generate dataset
echo.
echo [STEP 2] Generating Karnataka AQI dataset...
python data\generate_dataset.py
if errorlevel 1 (
    echo [ERROR] Dataset generation failed.
    pause
    exit /b 1
)
echo [OK] Dataset ready.

:: Train models
echo.
echo [STEP 3] Training ML models (KNN + Random Forest)...
python ml\train.py
if errorlevel 1 (
    echo [ERROR] Training failed.
    pause
    exit /b 1
)
echo [OK] Models trained and saved.

:: Start Flask
echo.
echo [STEP 4] Starting Flask backend on http://localhost:5000
echo.
echo ============================================================
echo   Open frontend\index.html in your browser!
echo   Press Ctrl+C to stop the server.
echo ============================================================
echo.
python app.py
pause
