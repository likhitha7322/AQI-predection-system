# Karnataka AQI Prediction System
### Final Year Engineering Project — ML-Powered Air Quality Intelligence

---

## 📋 Project Overview

This system predicts the Air Quality Index (AQI) for Karnataka cities using real machine learning models trained on CPCB-standard pollutant data. It combines three modes of AQI output:

| Mode | Method | Use |
|------|--------|-----|
| **Live AQI** | Open-Meteo API → CPCB formula | Real-time air quality |
| **Calculated AQI** | CPCB Sub-index formula | Standards-based calculation |
| **Predicted AQI** | Random Forest / KNN ML model | ML inference |

---

## 📦 Dataset

**Primary Dataset (Real — Recommended):**
> 🔗 [Air Quality Data in India — Kaggle](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)

Download and place at `data/karnataka_aqi.csv`. Ensure these columns exist:
```
city, pm2_5, pm10, no2, so2, co, o3, aqi
```

**Synthetic Dataset (Fallback):**
If the Kaggle dataset is unavailable, generate synthetic data:
```bash
python data/generate_dataset.py
```

**Karnataka Cities Covered:**
Bengaluru, Mysuru, Mangaluru, Hubli, Shivamogga, Belagavi, Davanagere, Kalaburagi, Tumakuru, Udupi

---

## 🗂 Project Structure

```
project/
│
├── data/
│   ├── karnataka_aqi.csv        ← Dataset (download from Kaggle)
│   └── generate_dataset.py      ← Fallback synthetic data generator
│
├── ml/
│   ├── train.py                 ← Training pipeline (KNN + Random Forest)
│   ├── predict.py               ← Prediction logic + CPCB formula
│   └── models/
│       ├── model.pkl            ← Saved best model
│       ├── scaler.pkl           ← Fitted StandardScaler
│       └── meta.pkl             ← Feature list + model metadata
│
├── frontend/
│   └── index.html               ← Complete UI (HTML + CSS + JS)
│
├── app.py                       ← Flask REST API
├── requirements.txt             ← Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare dataset
```bash
# Option A: Use real Kaggle dataset (recommended)
# Download from link above and place at data/karnataka_aqi.csv

# Option B: Generate synthetic dataset
python data/generate_dataset.py
```

### 3. Train models
```bash
python ml/train.py
```
This will:
- Load and filter Karnataka cities
- Preprocess data (handle missing values, StandardScaler)
- Train KNN Regressor (k=5) and Random Forest (200 trees)
- Compare models using MAE, RMSE, R²
- Save best model to `ml/models/model.pkl`

### 4. Start Flask backend
```bash
python app.py
```
Backend runs at: `http://localhost:5000`

### 5. Open frontend
Open `frontend/index.html` in your browser.

---

## 🔌 API Endpoints

### `GET /cities`
Returns list of supported Karnataka cities.

### `GET /current?city=Bengaluru`
Fetches live AQI from Open-Meteo API.
```json
{
  "city": "Bengaluru",
  "aqi": 112.4,
  "category": "Moderate",
  "color": "#eab308",
  "dominant_pollutant": "pm2_5",
  "sub_indices": { "pm2_5": 112.4, "pm10": 87.3, ... }
}
```

### `POST /predict`
ML model prediction.
```json
// Request
{ "pm2_5": 55, "pm10": 90, "no2": 38, "so2": 15, "co": 1.2, "o3": 55 }

// Response
{ "aqi": 108.7, "category": "Moderate", "model_used": "Random Forest Regressor" }
```

### `POST /calculate-aqi`
CPCB sub-index formula.
```json
// Request
{ "pm2_5": 55, "pm10": 90, "no2": 38, "so2": 15, "co": 1.2, "o3": 55 }

// Response
{ "aqi": 112.0, "category": "Moderate", "dominant_pollutant": "pm2_5", "sub_indices": {...} }
```

---

## 🧠 Machine Learning

### Feature Vector
```
X = [PM2.5, PM10, NO2, SO2, CO, O3]
y = AQI
```

### Preprocessing
1. **Missing values** → filled with column median
2. **Invalid rows** → negative values removed
3. **AQI outliers** → clipped to [0, 500]
4. **Normalization** → StandardScaler: `(x - mean) / std`

### Models

**KNN Regressor (k=5)**
- Distance-based: predicts as weighted average of 5 nearest neighbors
- Sensitive to scale → StandardScaler is critical
- Works well when similar pollutant profiles → similar AQI

**Random Forest Regressor (200 trees)**
- Ensemble of 200 decision trees on random feature/data subsets
- Averages predictions → reduces variance, prevents overfitting
- Handles non-linear relationships and feature interactions
- Typically outperforms KNN on tabular pollution data

### Evaluation Metrics
| Metric | Formula | What it measures |
|--------|---------|-----------------|
| MAE | mean\|y - ŷ\| | Average absolute error |
| RMSE | √mean(y-ŷ)² | Error, penalizing large deviations |
| R² | 1 - SS_res/SS_tot | Variance explained (1.0 = perfect) |

---

## 🌡 CPCB AQI Formula

India's Central Pollution Control Board method:

```
AQI = max(sub-index_PM2.5, sub-index_PM10, sub-index_NO2, ...)
```

**Sub-index for each pollutant:**
```
SI = ((IHi - ILo) / (BPHi - BPLo)) × (Cp - BPLo) + ILo
```
Where:
- `Cp` = measured concentration
- `BPLo/BPHi` = concentration breakpoints
- `ILo/IHi` = corresponding AQI breakpoints

**Why MAX?** AQI represents worst-case health impact. Even one pollutant at dangerous levels makes air quality poor.

---

## 🎨 AQI Categories

| Range | Category | Color |
|-------|----------|-------|
| 0–50 | Good | 🟢 Green |
| 51–100 | Satisfactory | 🟡 Yellow-Green |
| 101–200 | Moderate | 🟡 Yellow |
| 201–300 | Poor | 🟠 Orange |
| 301–400 | Very Poor | 🔴 Red |
| 401–500 | Severe | 🟣 Purple |

---

## 📝 10 Important Viva Questions

**Q1. What is AQI and why is it important?**
AQI (Air Quality Index) is a dimensionless scale (0–500) that communicates air quality to the public. Higher values mean more pollution and greater health risk. It's important because it translates complex pollutant data into an easily understandable number for policy and public health decisions.

**Q2. What is the CPCB AQI formula?**
CPCB uses the sub-index method: for each pollutant, a sub-index is calculated using linear interpolation between concentration breakpoints and AQI breakpoints. The final AQI is the maximum of all sub-indices.

**Q3. Why did you choose Random Forest over KNN?**
Random Forest is an ensemble model that averages 200 decision trees, making it robust to noise and outliers. KNN is distance-based and sensitive to irrelevant features. On tabular pollution data with non-linear relationships, Random Forest typically achieves higher R² and lower RMSE.

**Q4. What is StandardScaler and why is it necessary?**
StandardScaler transforms each feature to zero mean and unit variance: `z = (x - μ) / σ`. It's critical for KNN because that algorithm uses Euclidean distance — without scaling, CO (small values) would be dominated by PM10 (large values). For Random Forest, scaling has less impact but is applied for consistency.

**Q5. What is the difference between MAE, RMSE, and R²?**
MAE is the mean of absolute errors — easy to interpret. RMSE squares errors before averaging, so it penalizes large prediction errors more heavily. R² measures how much variance in AQI is explained by the model (1.0 = perfect; 0 = no better than predicting the mean).

**Q6. Why is PM2.5 the dominant pollutant in most predictions?**
PM2.5 (fine particles < 2.5 µm) penetrates deep into the lungs and bloodstream. Its CPCB breakpoints are the strictest, so even moderate concentrations produce high sub-indices. It's the primary contributor to AQI in Indian cities.

**Q7. What is the difference between Live AQI and Predicted AQI?**
Live AQI fetches real-time sensor measurements from Open-Meteo and applies the CPCB formula. Predicted AQI uses a trained ML model on user-provided pollutant values — it learns patterns from historical data rather than measuring directly. They may differ due to model generalization and data source differences.

**Q8. How do you handle missing values in the dataset?**
Missing values in pollutant columns are filled with the column's median (robust to outliers). Rows with missing AQI targets are dropped since we cannot train on unknown labels. This preserves training data volume while maintaining statistical validity.

**Q9. What are overfitting and underfitting? How does Random Forest address them?**
Overfitting is when a model memorizes training data and fails on new data. Underfitting is when the model is too simple to capture patterns. Random Forest combats overfitting through bagging (training each tree on a random data subset) and feature randomness (each split considers random feature subsets), then averages all trees to reduce variance.

**Q10. What is the system architecture of your project?**
The system follows a 3-tier architecture: Frontend (HTML/JS) sends user inputs via HTTP to the Flask REST API (Backend), which either calls the Open-Meteo API for live data, applies the CPCB formula, or loads model.pkl + scaler.pkl to run ML inference. Results are returned as JSON and rendered in the UI with color-coded AQI display.

---

## 🔬 System Architecture

```
┌─────────────────────────────────────────────┐
│              FRONTEND (HTML/JS)              │
│  City Selector → Pollutant Inputs → Display │
└────────────────┬────────────────────────────┘
                 │ HTTP (JSON)
┌────────────────▼────────────────────────────┐
│           FLASK REST API (app.py)            │
│  /current   /predict   /calculate-aqi       │
└──────┬──────────────┬───────────────────────┘
       │              │
┌──────▼──────┐ ┌─────▼────────────────────────┐
│ Open-Meteo  │ │    ML Pipeline               │
│ Air Quality │ │  StandardScaler → model.pkl  │
│    API      │ │  (Random Forest / KNN)       │
└──────┬──────┘ └─────┬────────────────────────┘
       │              │
       └──────┬───────┘
              │
     ┌────────▼────────┐
     │  CPCB AQI Calc  │
     │  Sub-index max  │
     └─────────────────┘
```

---

## 📚 References

- [CPCB AQI Technical Document](https://cpcb.nic.in/displaypdf.php?id=bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvQWJvdXRfQVFJLnBkZg==)
- [Kaggle Dataset — Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)
- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [scikit-learn RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
