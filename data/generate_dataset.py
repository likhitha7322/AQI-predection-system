"""
Karnataka AQI Dataset Generator
Generates realistic Karnataka AQI data when the Kaggle dataset is not available.

For the REAL dataset, download from:
https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

Then rename/place it at: data/karnataka_aqi.csv
Ensure it has columns: city, pm2_5, pm10, no2, so2, co, o3, aqi
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

CITIES = {
    'Bengaluru':  {'pm25_base': 55,  'pm10_base': 90,  'aqi_base': 110},
    'Mysuru':     {'pm25_base': 40,  'pm10_base': 70,  'aqi_base': 90},
    'Mangaluru':  {'pm25_base': 35,  'pm10_base': 65,  'aqi_base': 80},
    'Hubli':      {'pm25_base': 60,  'pm10_base': 100, 'aqi_base': 120},
    'Shivamogga': {'pm25_base': 38,  'pm10_base': 68,  'aqi_base': 85},
    'Belagavi':   {'pm25_base': 50,  'pm10_base': 85,  'aqi_base': 100},
    'Davanagere': {'pm25_base': 58,  'pm10_base': 95,  'aqi_base': 115},
    'Kalaburagi': {'pm25_base': 65,  'pm10_base': 105, 'aqi_base': 130},
    'Tumakuru':   {'pm25_base': 45,  'pm10_base': 75,  'aqi_base': 95},
    'Udupi':      {'pm25_base': 30,  'pm10_base': 55,  'aqi_base': 70},
}

rows = []
for city, params in CITIES.items():
    n = 500  # 500 samples per city
    pm25 = np.random.normal(params['pm25_base'], 15, n).clip(5, 300)
    pm10 = pm25 * np.random.uniform(1.5, 1.9, n) + np.random.normal(0, 8, n)
    pm10 = pm10.clip(10, 500)
    no2  = np.random.normal(35, 12, n).clip(5, 200)
    so2  = np.random.normal(14, 7,  n).clip(2, 150)
    co   = np.random.normal(1.2, 0.5, n).clip(0.1, 10)
    o3   = np.random.normal(50, 18, n).clip(5, 300)

    # AQI correlated with PM2.5 (primary driver) + noise
    aqi = (pm25 * 1.6 + pm10 * 0.4 + no2 * 0.3 +
           np.random.normal(0, 10, n)).clip(10, 450)

    for i in range(n):
        rows.append({
            'city': city,
            'pm2_5': round(pm25[i], 2),
            'pm10':  round(pm10[i], 2),
            'no2':   round(no2[i], 2),
            'so2':   round(so2[i], 2),
            'co':    round(co[i], 2),
            'o3':    round(o3[i], 2),
            'aqi':   round(aqi[i], 2),
        })

df = pd.DataFrame(rows)

# Introduce 5% missing values randomly (realistic scenario)
for col in ['no2', 'so2', 'o3']:
    mask = np.random.rand(len(df)) < 0.05
    df.loc[mask, col] = np.nan

OUT = os.path.join(os.path.dirname(__file__), 'karnataka_aqi.csv')
df.to_csv(OUT, index=False)
print(f"[✓] Generated synthetic dataset: {OUT}")
print(f"    Shape: {df.shape}")
print(f"    Cities: {df['city'].value_counts().to_dict()}")
print(f"\n    AQI stats:")
print(df['aqi'].describe().round(2))
print(f"\nNOTE: Replace with real Kaggle dataset for production use.")
print(f"URL:  https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india")
