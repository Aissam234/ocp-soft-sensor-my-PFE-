"""Quick test of the /shap endpoint — run with: python test_shap.py"""
import urllib.request, json

payload = json.dumps({
    "model": "6h",
    "inputs": {
        "T 1 Entrante de gaz catalyseur": 420,
        "T 2 Entrante gaz catalyseur": 450,
        "T 4 Entrante de gaz catalyseur": 430,
        "P 1 Entrante de gaz catalyseur": 1.15,
        "P 2 Entrante de gaz catalyseur": 1.12,
        "P 3 Entrante de gaz catalyseur": 1.09,
        "P4 Entrante de gaz catalyseur": 1.06,
        "DP_total": 35,
        "DP_lit_1": 12,
        "DP_lit_2": 11,
        "DP_lit_3": 12,
        "Cadence": 8.5,
        "Debit d air": 185000,
        "RPM turbine": 2900
    }
}).encode()

req = urllib.request.Request(
    "http://localhost:5000/shap",
    data=payload,
    headers={"Content-Type": "application/json"}
)

try:
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())

    print("=" * 55)
    print("  SHAP ENDPOINT TEST — STATUS: 200 OK")
    print("=" * 55)
    print(f"  prediction    : {data.get('prediction')}%")
    print(f"  expected_value: {data.get('expected_value')}%")
    print(f"  n_features    : {data.get('n_features')}")
    w = data.get("model_weights", {})
    print(f"  model_weights : XGB={w.get('xgb')}  LGBM={w.get('lgbm')}  ET={w.get('et')}  MLP={w.get('mlp')}")
    print()
    print("  Top 10 SHAP Features:")
    print("  " + "-" * 50)
    for f in data.get("shap_values", [])[:10]:
        arrow = "+" if f["direction"] == "positive" else "-"
        name = f["label"][:26]
        val = f["shap_value"]
        print(f"  [{arrow}] {name:26s}  SHAP={val:+.5f}  val={f['display_value']}")
    print()
    print("  SHAP is working correctly!")

except Exception as e:
    print(f"ERROR: {e}")
    print("Make sure: 1) python app.py is running  2) pip install shap is done")
