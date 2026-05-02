"""
AQI Prediction System - Training Pipeline (Upgraded)
Karnataka Cities | KNN + Random Forest + Gradient Boosting
Saves with joblib + metrics.json for the dashboard.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────
# STEP 1: LOAD DATASET
# ─────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'karnataka_aqi.csv')

print("=" * 60)
print("   AQI PREDICTION SYSTEM — TRAINING PIPELINE")
print("   Karnataka Cities | KNN + RF + Gradient Boosting")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Raw dataset shape: {df.shape}")
df.columns = df.columns.str.lower().str.strip()

KARNATAKA_CITIES = [
    'bengaluru', 'bangalore', 'mysuru', 'mysore',
    'mangaluru', 'mangalore', 'hubli', 'hubballi',
    'shivamogga', 'shimoga', 'belagavi', 'belgaum',
    'davanagere', 'kalaburagi', 'gulbarga', 'tumakuru'
]
if 'city' in df.columns:
    df = df[df['city'].str.lower().isin(KARNATAKA_CITIES)].copy()
    print(f"[2] After Karnataka filter: {df.shape}")

# ─────────────────────────────────────────
# STEP 2: PREPROCESS
# ─────────────────────────────────────────
FEATURES = ['pm2_5', 'pm10', 'no2', 'so2', 'co', 'o3']
TARGET = 'aqi'

# Median fill for pollutants
for col in FEATURES:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())

df = df.dropna(subset=[TARGET])
df = df[(df[TARGET] >= 0) & (df[TARGET] <= 500)]
for col in FEATURES:
    if col in df.columns:
        df = df[df[col] >= 0]

print(f"[3] After cleaning: {df.shape}")

USED_FEATURES = [f for f in FEATURES if f in df.columns]
X = df[USED_FEATURES].values
y = df[TARGET].values
print(f"[4] Features: {USED_FEATURES}  |  AQI range: {y.min():.0f}–{y.max():.0f}")

# ─────────────────────────────────────────
# STEP 3: SCALE + SPLIT
# ─────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"[5] Train={X_train.shape[0]}  Test={X_test.shape[0]}")

# ─────────────────────────────────────────
# STEP 6: TRAIN & EVALUATE  (with 5-fold CV)
# ─────────────────────────────────────────
def evaluate(name, model):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae  = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2   = float(r2_score(y_test, y_pred))
    cv_r2 = float(cross_val_score(model, X_train, y_train, cv=5, scoring='r2').mean())
    print(f"\n  {name}")
    print(f"    MAE       : {mae:.4f}")
    print(f"    RMSE      : {rmse:.4f}")
    print(f"    R²        : {r2:.4f}")
    print(f"    CV R² (5) : {cv_r2:.4f}")
    return {"model": model, "name": name, "mae": mae,
            "rmse": rmse, "r2": r2, "cv_r2": cv_r2}

print("\n[6] Training models")
print("-" * 40)

results = [
    evaluate("KNN Regressor (k=5)",
             KNeighborsRegressor(n_neighbors=5, weights='distance')),
    evaluate("Random Forest (300 trees)",
             RandomForestRegressor(n_estimators=300, max_depth=None,
                                   min_samples_split=4, random_state=42, n_jobs=-1)),
    evaluate("Gradient Boosting (300)",
             GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                       learning_rate=0.05, random_state=42)),
]

# ─────────────────────────────────────────
# STEP 7: SELECT BEST (by CV R²)
# ─────────────────────────────────────────
best = max(results, key=lambda r: r['cv_r2'])
print(f"\n[7] Best Model: {best['name']}  (CV R²={best['cv_r2']:.4f})")

importances = {}
if hasattr(best['model'], 'feature_importances_'):
    importances = dict(zip(USED_FEATURES,
                           best['model'].feature_importances_.round(4).tolist()))
    print(f"    Feature importances: {importances}")

# ─────────────────────────────────────────
# STEP 8: PERSIST WITH JOBLIB + METRICS JSON
# ─────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

joblib.dump(best['model'], os.path.join(MODELS_DIR, 'model.joblib'))
joblib.dump(scaler,        os.path.join(MODELS_DIR, 'scaler.joblib'))

meta = {
    'features':    USED_FEATURES,
    'model_name':  best['name'],
    'metrics':     {k: round(float(best[k]), 4) for k in ('mae', 'rmse', 'r2', 'cv_r2')},
    'all_models':  [{'name': r['name'],
                     'mae':   round(r['mae'],   4),
                     'rmse':  round(r['rmse'],  4),
                     'r2':    round(r['r2'],    4),
                     'cv_r2': round(r['cv_r2'], 4)} for r in results],
    'feature_importances': importances,
}
joblib.dump(meta, os.path.join(MODELS_DIR, 'meta.joblib'))

with open(os.path.join(MODELS_DIR, 'metrics.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print("\n[✓] Saved: model.joblib, scaler.joblib, meta.joblib, metrics.json")
print("=" * 60)
print("   TRAINING COMPLETE")
print("=" * 60)
