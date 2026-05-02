"""
AQI ML Prediction + CPCB AQI Calculation
Supports:
- Trained ML model if available
- Weather-aware prediction features
- CPCB fallback when model is missing
"""

import os
import joblib
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "aqi_model.pkl")

model = None

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
except Exception:
    model = None


# ---------------- Category ----------------

def get_category(aqi):
    aqi = float(aqi)

    if aqi <= 50:
        return {"category": "Good", "level": 1}
    if aqi <= 100:
        return {"category": "Satisfactory", "level": 2}
    if aqi <= 200:
        return {"category": "Moderate", "level": 3}
    if aqi <= 300:
        return {"category": "Poor", "level": 4}
    if aqi <= 400:
        return {"category": "Very Poor", "level": 5}

    return {"category": "Severe", "level": 6}


# ---------------- CPCB Breakpoint Logic ----------------

def calculate_sub_index(concentration, breakpoints):
    concentration = float(concentration)

    for bp_low, bp_high, i_low, i_high in breakpoints:
        if bp_low <= concentration <= bp_high:
            return ((i_high - i_low) / (bp_high - bp_low)) * (concentration - bp_low) + i_low

    if concentration > breakpoints[-1][1]:
        return breakpoints[-1][3]

    return 0


def calculate_aqi_cpcb(pm2_5, pm10, no2, so2, co, o3):
    """
    CPCB Indian AQI calculation.
    Pollutant units:
    PM2.5: µg/m³
    PM10: µg/m³
    NO2: µg/m³
    SO2: µg/m³
    CO: mg/m³
    O3: µg/m³
    """

    breakpoints = {
        "pm2_5": [
            (0, 30, 0, 50),
            (31, 60, 51, 100),
            (61, 90, 101, 200),
            (91, 120, 201, 300),
            (121, 250, 301, 400),
            (251, 500, 401, 500),
        ],
        "pm10": [
            (0, 50, 0, 50),
            (51, 100, 51, 100),
            (101, 250, 101, 200),
            (251, 350, 201, 300),
            (351, 430, 301, 400),
            (431, 600, 401, 500),
        ],
        "no2": [
            (0, 40, 0, 50),
            (41, 80, 51, 100),
            (81, 180, 101, 200),
            (181, 280, 201, 300),
            (281, 400, 301, 400),
            (401, 1000, 401, 500),
        ],
        "so2": [
            (0, 40, 0, 50),
            (41, 80, 51, 100),
            (81, 380, 101, 200),
            (381, 800, 201, 300),
            (801, 1600, 301, 400),
            (1601, 2000, 401, 500),
        ],
        "co": [
            (0, 1.0, 0, 50),
            (1.1, 2.0, 51, 100),
            (2.1, 10.0, 101, 200),
            (10.1, 17.0, 201, 300),
            (17.1, 34.0, 301, 400),
            (34.1, 50.0, 401, 500),
        ],
        "o3": [
            (0, 50, 0, 50),
            (51, 100, 51, 100),
            (101, 168, 101, 200),
            (169, 208, 201, 300),
            (209, 748, 301, 400),
            (749, 1000, 401, 500),
        ],
    }

    values = {
        "pm2_5": float(pm2_5),
        "pm10": float(pm10),
        "no2": float(no2),
        "so2": float(so2),
        "co": float(co),
        "o3": float(o3),
    }

    sub_indices = {}

    for pollutant, value in values.items():
        sub_indices[pollutant] = round(
            calculate_sub_index(value, breakpoints[pollutant]),
            2,
        )

    dominant_pollutant = max(sub_indices, key=sub_indices.get)
    aqi = sub_indices[dominant_pollutant]
    category = get_category(aqi)["category"]

    return {
        "aqi": round(aqi, 2),
        "category": category,
        "dominant_pollutant": dominant_pollutant,
        "sub_indices": sub_indices,
    }


# ---------------- ML Prediction ----------------

def predict_aqi(
    pm2_5,
    pm10,
    no2,
    so2,
    co,
    o3,
    temperature=25,
    humidity=60,
    wind_speed=8,
):
    features_6 = [
        float(pm2_5),
        float(pm10),
        float(no2),
        float(so2),
        float(co),
        float(o3),
    ]

    features_9 = features_6 + [
        float(temperature),
        float(humidity),
        float(wind_speed),
    ]

    try:
        if model is not None:
            expected_features = getattr(model, "n_features_in_", len(features_6))

            if expected_features == 9:
                x = np.array([features_9])
            else:
                x = np.array([features_6])

            predicted = float(model.predict(x)[0])
            predicted = max(0, min(predicted, 500))

            return {
                "predicted_aqi": round(predicted, 2),
                "category": get_category(predicted)["category"],
                "model": model.__class__.__name__,
            }

    except Exception:
        pass

    fallback = calculate_aqi_cpcb(
        pm2_5=pm2_5,
        pm10=pm10,
        no2=no2,
        so2=so2,
        co=co,
        o3=o3,
    )

    aqi = float(fallback.get("aqi", 0))

    return {
        "predicted_aqi": round(aqi, 2),
        "category": fallback.get("category", get_category(aqi)["category"]),
        "model": "CPCB fallback",
    }
