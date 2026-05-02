#!/bin/bash
echo "============================================================"
echo "  Karnataka AQI Prediction System - SETUP AND RUN"
echo "============================================================"
echo ""

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] python3 not found. Install from https://python.org"
    exit 1
fi
echo "[OK] Python found: $(python3 --version)"

# Install dependencies
echo ""
echo "[STEP 1] Installing Python dependencies..."
pip3 install -r requirements.txt
if [ $? -ne 0 ]; then echo "[ERROR] pip install failed."; exit 1; fi
echo "[OK] Dependencies installed."

# Generate dataset
echo ""
echo "[STEP 2] Generating Karnataka AQI dataset..."
python3 data/generate_dataset.py
if [ $? -ne 0 ]; then echo "[ERROR] Dataset generation failed."; exit 1; fi
echo "[OK] Dataset ready."

# Train models
echo ""
echo "[STEP 3] Training ML models (KNN + Random Forest)..."
python3 ml/train.py
if [ $? -ne 0 ]; then echo "[ERROR] Training failed."; exit 1; fi
echo "[OK] Models trained and saved."

# Start Flask
echo ""
echo "[STEP 4] Starting Flask backend on http://localhost:5000"
echo ""
echo "============================================================"
echo "  Open frontend/index.html in your browser!"
echo "  Press Ctrl+C to stop the server."
echo "============================================================"
echo ""
python3 app.py
