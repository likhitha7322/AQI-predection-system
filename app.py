"""
AQI Prediction System — FIXED BACKEND
"""

import math
import requests
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from flask_cors import CORS

from ml.predict import predict_aqi, calculate_aqi_cpcb, get_category

app = Flask(__name__)
CORS(app)

# ---------------- Cities ----------------

KARNATAKA_CITIES = {
    "Bengaluru":  {"lat": 12.9716, "lon": 77.5946},
    "Mysuru":     {"lat": 12.2958, "lon": 76.6394},
    "Mangaluru":  {"lat": 12.9141, "lon": 74.8560},
    "Hubli":      {"lat": 15.3647, "lon": 75.1240},
    "Dharwad":    {"lat": 15.4589, "lon": 75.0078},
    "Belagavi":   {"lat": 15.8497, "lon": 74.4977},
    "Kalaburagi": {"lat": 17.3297, "lon": 76.8343},
    "Ballari":    {"lat": 15.1394, "lon": 76.9214},
    "Shivamogga": {"lat": 13.9299, "lon": 75.5681},
    "Davangere":  {"lat": 14.4644, "lon": 75.9218},
}

# ---------------- Helpers ----------------

def json_error(message, status=400, details=None):
    return jsonify({
        "ok": False,
        "error": message,
        "details": str(details) if details else None
    }), status


def safe_float(value, default=0.0, min_value=0.0, max_value=None):
    try:
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        value = max(min_value, value)
        if max_value is not None:
            value = min(max_value, value)
        return value
    except Exception:
        return default


def normalize_category(value):
    if isinstance(value, dict):
        return value.get("category", "Unknown")
    return value or "Unknown"


def parse_pollutants(body):
    return {
        "pm2_5": safe_float(body.get("pm2_5"), 0),
        "pm10":  safe_float(body.get("pm10"), 0),
        "no2":   safe_float(body.get("no2"), 0),
        "so2":   safe_float(body.get("so2"), 0),
        "co":    safe_float(body.get("co"), 0),
        "o3":    safe_float(body.get("o3"), 0),
    }


# ---------------- Fetch API ----------------

def fetch_open_meteo(city):
    coords = KARNATAKA_CITIES[city]
    url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={coords['lat']}&longitude={coords['lon']}"
        "&current=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone"
    )

    data = requests.get(url, timeout=10).json().get("current", {}) or {}

    co_raw = data.get("carbon_monoxide")
    co_value = safe_float(co_raw, None) if co_raw is not None else None
    co = (co_value / 1000.0) if co_value is not None else 1.0

    return {
        "pm2_5": safe_float(data.get("pm2_5"), 50),
        "pm10":  safe_float(data.get("pm10"), 90),
        "no2":   safe_float(data.get("nitrogen_dioxide"), 40),
        "so2":   safe_float(data.get("sulphur_dioxide"), 10),
        "co":    co,
        "o3":    safe_float(data.get("ozone"), 50),
    }


# ---------------- HEALTH ----------------

@app.route("/health")
def health():
    return jsonify({"ok": True, "status": "ok"})


# ---------------- CITIES (NEW) ----------------

@app.route("/cities")
def cities():
    return jsonify({
        "ok": True,
        "cities": list(KARNATAKA_CITIES.keys())
    })


# ---------------- AQI CALCULATOR ----------------

@app.route("/calculate-aqi", methods=["POST"])
def calculate_aqi():
    try:
        body = request.get_json(silent=True) or {}
        pollutants = parse_pollutants(body)

        result = calculate_aqi_cpcb(**pollutants)
        aqi = safe_float(result.get("aqi"), 0, 0, 500)
        category = result.get("category") or normalize_category(get_category(aqi))

        return jsonify({
            "ok": True,
            "predicted_aqi": round(aqi, 2),   # frontend reads this key
            "aqi": round(aqi, 2),             # keep for compatibility
            "category": category,
            "pollutants": pollutants,
            "dominant_pollutant": result.get("dominant_pollutant", "unknown"),
            "sub_indices": result.get("sub_indices", {})
        })

    except Exception as e:
        return json_error("Calculation failed", 400, e)


# ---------------- CURRENT ----------------

@app.route("/current")
def current():
    city = request.args.get("city", "Bengaluru")

    if city not in KARNATAKA_CITIES:
        return json_error("Invalid city")

    try:
        pollutants = fetch_open_meteo(city)
        result = calculate_aqi_cpcb(**pollutants)
        aqi = safe_float(result.get("aqi"), 0, 0, 500)

        return jsonify({
            "ok": True,
            "city": city,
            "aqi": round(aqi, 2),
            "category": normalize_category(get_category(aqi)),
            "pollutants": pollutants,                      # frontend needs this
            "coordinates": KARNATAKA_CITIES[city],
            "dominant_pollutant": result.get("dominant_pollutant", "unknown"),
            "sub_indices": result.get("sub_indices", {}),
        })

    except Exception as e:
        return json_error("Failed to fetch AQI", 500, e)


# ---------------- COMPARE ----------------

@app.route("/compare")
def compare():
    rows = []

    for city, coords in KARNATAKA_CITIES.items():
        try:
            pollutants = fetch_open_meteo(city)
            result = calculate_aqi_cpcb(**pollutants)
            aqi = safe_float(result.get("aqi"), -1)

            rows.append({
                "ok": True,
                "city": city,
                "aqi": round(aqi, 2),
                "category": normalize_category(get_category(aqi)),
                "pollutants": pollutants,        # for popup
                "coordinates": coords,           # for marker placement
            })

        except Exception:
            rows.append({
                "ok": False,
                "city": city,
                "aqi": -1,
                "coordinates": coords,
            })

    valid = [r for r in rows if r["ok"] and r["aqi"] >= 0]
    valid.sort(key=lambda x: x["aqi"], reverse=True)

    return jsonify({
        "ok": True,
        "cities": valid,
        "most_polluted": valid[0] if valid else None
    })


# ---------------- FORECAST ----------------

@app.route("/forecast")
def forecast():
    city = request.args.get("city", "Bengaluru")
    try:
        days = int(request.args.get("days", 7))
    except ValueError:
        days = 7
    days = max(1, min(days, 14))

    if city not in KARNATAKA_CITIES:
        return json_error("Invalid city")

    try:
        base = fetch_open_meteo(city)
        forecast_list = []
        today = datetime.now()

        for i in range(days):
            factor = 1 + (0.02 * i)
            simulated = {k: v * factor for k, v in base.items()}

            pred = predict_aqi(**simulated)
            aqi = safe_float(pred.get("predicted_aqi", 100), 0, 0, 500)

            forecast_list.append({
                "date": (today + timedelta(days=i)).strftime("%Y-%m-%d"),
                "aqi": round(aqi, 2),
                "category": normalize_category(get_category(aqi))
            })

        return jsonify({
            "ok": True,
            "city": city,
            "forecast": forecast_list
        })

    except Exception as e:
        return json_error("Forecast failed", 500, e)


# ---------------- RUN ----------------

if __name__ == "__main__":
    app.run(debug=True, port=5000)
