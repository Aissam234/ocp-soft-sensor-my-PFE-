import requests, json, sys
sys.stdout.reconfigure(encoding="utf-8")

# Exact Row 1 from xgboost_training_data.xlsx (as parsed by COLS_DAILY mapping)
row1_daily = {
    "T 1 Entrante de gaz catalyseur": 414.200012,
    "T 2 Entrante gaz catalyseur":    432.200012,
    "T 4 Entrante de gaz catalyseur": 405.978241,
    "P 1 Entrante de gaz catalyseur": 4035.762939,
    "P 2 Entrante de gaz catalyseur": 3433.495117,
    "P 3 Entrante de gaz catalyseur": 2925.192627,
    "P4 Entrante de gaz catalyseur":  758.893921,
    "DP_total": 573.558,
    "DP_lit_3": 119.508,
    "Cadence":  17.57033,
    "Débit d'air": 217341.0,
    "RPM turbine": 11725.666992,
    # 6h extras (not used by daily model, just default)
    "DP_lit_1": 200.0,
    "DP_lit_2": 180.0,
}

print("=== Testing with Row 1 from xgboost_training_data.xlsx ===")
print(f"Air Flow: {row1_daily[\"Débit d'air\"]}  Cadence: {row1_daily['Cadence']}")
print()

for model in ["6h", "daily"]:
    try:
        r = requests.post("http://localhost:5000/predict",
                          json={"model": model, "inputs": row1_daily}, timeout=10)
        d = r.json()
        if "error" in d:
            print(f"[{model.upper()}] ERROR: {d['error']}")
        else:
            print(f"[{model.upper()}]  Prediction: {d['prediction']:.4f}%   Status: {d['insights']['status']}")
    except Exception as e:
        print(f"[{model.upper()}] Request failed: {e}")
