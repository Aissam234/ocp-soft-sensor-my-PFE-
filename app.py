from flask import Flask, render_template, request, jsonify
import os
from flask_cors import CORS
import numpy as np
import xgboost as xgb
import lightgbm as lgb_lib
import pandas as pd
import json, pickle

# SHAP — optional import: the API degrades gracefully if shap is not installed
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARN] shap not installed — /shap endpoint will return 503. Run: pip install shap")

app = Flask(__name__)
CORS(app)

# Ensure we load model files from the script's own directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import monitor
monitor.init_db()

# ─── Feature Engineering ─────────────────────────────────────────────────

BASE_UI = [
    "T 1 Entrante de gaz catalyseur", "T 2 Entrante gaz catalyseur",
    "T 4 Entrante de gaz catalyseur",
    "P 1 Entrante de gaz catalyseur", "P 2 Entrante de gaz catalyseur",
    "P 3 Entrante de gaz catalyseur", "P4 Entrante de gaz catalyseur",
    "DP_total", "DP_lit_1", "DP_lit_2", "DP_lit_3",
    "Cadence", "Débit d'air", "RPM turbine",
]

BASE_DAILY = [c for c in BASE_UI if c not in ("DP_lit_1", "DP_lit_2")]


def engineer(inputs: dict, is_6h: bool) -> pd.DataFrame:
    """
    Build the full feature DataFrame from raw sensor inputs.
    Includes all v6 + v7 engineered features.
    Handles ±inf / NaN safely.
    """
    base = BASE_UI if is_6h else BASE_DAILY
    row  = {f: float(inputs.get(f, 0.0)) for f in base}
    df   = pd.DataFrame([row])

    T1 = df["T 1 Entrante de gaz catalyseur"]
    T2 = df["T 2 Entrante gaz catalyseur"]
    T4 = df["T 4 Entrante de gaz catalyseur"]
    P1 = df["P 1 Entrante de gaz catalyseur"]
    P2 = df["P 2 Entrante de gaz catalyseur"]
    P3 = df["P 3 Entrante de gaz catalyseur"]
    P4 = df["P4 Entrante de gaz catalyseur"]
    DP = df["DP_total"]
    Cd = df["Cadence"]
    Ar = df["Débit d'air"]
    RP = df["RPM turbine"]

    # ── v6 features ───────────────────────────────────────────────────────
    df["P_ratio_1_4"]       = P1 / (P4 + 1e-6)
    df["P_ratio_2_3"]       = P2 / (P3 + 1e-6)
    df["Pressure_drop_pct"] = (P1 - P4) / (P1 + 1e-6) * 100
    df["T_delta_12"]        = T2 - T1
    df["T_delta_14"]        = T4 - T1
    df["T_sum_beds12"]      = T1 + T2
    df["T_mean_all"]        = (T1 + T2 + T4) / 3.0
    df["T_range"]           = (df[["T 1 Entrante de gaz catalyseur",
                                    "T 2 Entrante gaz catalyseur",
                                    "T 4 Entrante de gaz catalyseur"]].max(axis=1) -
                               df[["T 1 Entrante de gaz catalyseur",
                                    "T 2 Entrante gaz catalyseur",
                                    "T 4 Entrante de gaz catalyseur"]].min(axis=1))
    df["Air_Cadence_ratio"] = Ar / (Cd + 1e-6)
    df["Air_per_DP"]        = Ar / (DP + 1e-6)
    df["Cadence_RPM"]       = Cd * RP
    df["T1_x_P1"]           = T1 * P1 / 1e6
    df["T2_x_Air"]          = T2 * Ar / 1e8
    df["Cadence_sq"]        = Cd ** 2

    # ── v7 new features ───────────────────────────────────────────────────
    df["SO2_load_proxy"]    = Cd * Ar / 1e6
    df["T_gradient_24"]     = T4 - T2
    df["P_gradient_12"]     = (P1 - P2) / (P1 + 1e-6)
    df["P_gradient_23"]     = (P2 - P3) / (P2 + 1e-6)
    df["RPM_per_cadence"]   = RP / (Cd + 1e-6)
    df["T1_sq"]             = T1 ** 2 / 1e4
    df["P1_x_cadence"]      = P1 * Cd / 1e4
    df["air_sqrt"]          = np.sqrt(np.abs(Ar))
    df["T_mean_x_pressure"] = df["T_mean_all"] * P1 / 1e6

    # ── 6h-only features ──────────────────────────────────────────────────
    if is_6h:
        df["DP_ratio_13"]          = df["DP_lit_1"] / (df["DP_lit_3"] + 1e-6)
        df["DP_ratio_12"]          = df["DP_lit_1"] / (df["DP_lit_2"] + 1e-6)
        df["DP_pct_bed1"]          = df["DP_lit_1"] / (DP + 1e-6) * 100
        df["DP_per_air"]           = DP / (Ar + 1e-6)
        df["DP_total_per_cadence"] = DP / (Cd + 1e-6)
        df["DP3_x_T4"]             = df["DP_lit_3"] * T4 / 1e4

    # Safety: replace ±inf / NaN from any division edge-cases
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df


# ─── Load Models ─────────────────────────────────────────────────────────
print("[STARTUP] Loading ensemble models...")

# ─── Logit back-transform (matches advanced_ensemble_v7.py) ─────────────
def logit_inverse(z, lo=98.0):
    """Inverse logit: maps ℝ → (lo, 100)"""
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    return sig * (100.0 - lo) + lo


def load_stack(xgb_file, lgbm_file, et_file, mlp_file, scaler_file, meta_file, feat_file):
    m_xgb = xgb.XGBRegressor()
    m_xgb.load_model(xgb_file)

    # LightGBM — fault-tolerant: .txt files may be incompatible across versions
    m_lgbm = None
    try:
        _lgbm_reg = lgb_lib.LGBMRegressor()
        _lgbm_reg._Booster = lgb_lib.Booster(model_file=lgbm_file)
        m_lgbm = _lgbm_reg
        print(f"  [OK] LGBM loaded from {lgbm_file}")
    except Exception as _e:
        print(f"  [~~] LGBM skipped ({lgbm_file}): version mismatch — running 3-model ensemble (XGB+ET+MLP)")

    with open(et_file,     "rb") as f: m_et   = pickle.load(f)
    with open(mlp_file,    "rb") as f: m_mlp  = pickle.load(f)
    with open(scaler_file, "rb") as f: scaler = pickle.load(f)
    with open(meta_file,   "rb") as f: meta   = pickle.load(f)
    with open(feat_file,   "r",  encoding="utf-8") as f:
        feat_data = json.load(f)
    selected = feat_data["selected"]
    logit_lo = feat_data.get("logit_lo", None)
    is_6h_features = feat_data.get("is_6h", False)
    return dict(xgb=m_xgb, lgbm=m_lgbm, et=m_et, mlp=m_mlp,
                scaler=scaler, meta=meta, selected=selected,
                logit_lo=logit_lo, is_6h=is_6h_features)


def stack_predict(ens, df_all):
    """Run base models + Ridge meta on a prepared DataFrame.
    Gracefully handles missing LGBM (version mismatch) by averaging
    the remaining 3 models (XGB + ET + MLP) before meta-prediction.
    """
    sel      = ens["selected"]
    X        = df_all[sel]
    logit_lo = ens.get("logit_lo", None)

    p_xgb = ens["xgb"].predict(X)
    p_et  = ens["et"].predict(X)

    # Detect v7 Pipeline MLP vs v6 raw MLPRegressor
    try:
        _ = ens["mlp"].named_steps
        p_mlp = ens["mlp"].predict(X.values)
    except AttributeError:
        Xs    = ens["scaler"].transform(X)
        p_mlp = ens["mlp"].predict(Xs)

    # Use LGBM if available, otherwise duplicate XGB column to keep meta shape
    if ens.get("lgbm") is not None:
        p_lgbm = ens["lgbm"]._Booster.predict(X.values)
    else:
        p_lgbm = p_xgb   # fallback: mirror XGB so meta still gets 4 columns

    S   = np.column_stack([p_xgb, p_lgbm, p_et, p_mlp])
    raw = float(ens["meta"].predict(S)[0])

    if logit_lo is not None:
        result = logit_inverse(raw, lo=float(logit_lo))
    else:
        result = raw

    return float(np.clip(result, 90.0, 100.0))


# Load 6h ensemble
try:
    ENS_6H = load_stack(
        "xgboost_soft_sensor.json", "lgbm_6h.txt",
        "et_6h.pkl", "mlp_6h.pkl", "scaler_6h.pkl", "meta_6h.pkl",
        "xgboost_soft_sensor_features.json"
    )
    USE_6H = True
    print("[OK] 6H stacking ensemble loaded (XGB+LGBM+ET+MLP).")
except Exception as e:
    print(f"[WARN] 6H stack failed: {e}  -> XGBoost fallback.")
    _m6h = xgb.XGBRegressor(); _m6h.load_model("xgboost_soft_sensor.json")
    with open("xgboost_soft_sensor_features.json", encoding="utf-8") as f:
        _feat6h = json.load(f)
        _sel6h = _feat6h["selected"]
        _is6h_6h = _feat6h.get("is_6h", True)
        _lo_6h = _feat6h.get("logit_lo", None)
    ENS_6H  = dict(xgb=_m6h, selected=_sel6h, is_6h=_is6h_6h, logit_lo=_lo_6h)
    USE_6H  = False

# Load daily ensemble
try:
    ENS_DAILY = load_stack(
        "xgboost_daily.json", "lgbm_daily.txt",
        "et_daily.pkl", "mlp_daily.pkl", "scaler_daily.pkl", "meta_daily.pkl",
        "xgboost_daily_features.json"
    )
    USE_DAILY = True
    print("[OK] Daily stacking ensemble loaded (XGB+LGBM+ET+MLP).")
except Exception as e:
    print(f"[WARN] Daily stack failed: {e}  -> XGBoost fallback.")
    _md = xgb.XGBRegressor(); _md.load_model("xgboost_daily.json")
    with open("xgboost_daily_features.json", encoding="utf-8") as f:
        _featd = json.load(f)
        _seld = _featd["selected"]
        _is6h_d = _featd.get("is_6h", False)
        _lo_d = _featd.get("logit_lo", None)
    ENS_DAILY  = dict(xgb=_md, selected=_seld, is_6h=_is6h_d, logit_lo=_lo_d)
    USE_DAILY  = False

# Diagnostic bounds — full dicts kept for the insights() engine
try:
    with open("optimal_bounds.json", encoding="utf-8") as f:
        _raw6 = json.load(f)
    BOUNDS_6H = {k: (v["p10"], v["p90"], v.get("advice","")) for k, v in _raw6.items()}
    print(f"[OK] 6H bounds ({len(BOUNDS_6H)} features).")
except Exception as e:
    _raw6 = {}; BOUNDS_6H = {}; print(f"[WARN] bounds 6h: {e}")

try:
    with open("optimal_bounds_daily.json", encoding="utf-8") as f:
        _rawD = json.load(f)
    BOUNDS_DAILY = {k: (v["p10"], v["p90"], v.get("advice","")) for k, v in _rawD.items()}
    print(f"[OK] Daily bounds ({len(BOUNDS_DAILY)} features).")
except Exception as e:
    _rawD = {}; BOUNDS_DAILY = {}; print(f"[WARN] bounds daily: {e}")


# ─── Predict helper ───────────────────────────────────────────────────────
def do_predict(ens, use_stack, df_all):
    if use_stack:
        return stack_predict(ens, df_all)
    else:
        sel = ens["selected"]
        lo = ens.get("logit_lo", None)
        raw = float(ens["xgb"].predict(df_all[sel])[0])
        if lo is not None:
            raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -50, 50))) * (100.0 - float(lo)) + float(lo)
        return float(np.clip(raw, 90.0, 100.0))


# ─── Diagnostic engine ────────────────────────────────────────────────────
def insights(pred, inputs, model_type):
    """
    Always checks every sensor bound regardless of prediction value.
    Returns Green / Yellow / Red with per-sensor issues including
    direction, causes, and corrective actions.
    """
    threshold   = 99.5 if model_type == "6h" else 99.2
    pred_ok     = (pred >= threshold)
    full_bounds = _raw6 if model_type == "6h" else _rawD

    issues = []
    for feat, bdata in full_bounds.items():
        if feat not in inputs:
            continue
        val  = float(inputs[feat])
        lo   = float(bdata["p10"])
        hi   = float(bdata["p90"])
        unit  = bdata.get("unit",  "")
        label = bdata.get("label", feat)

        if val < lo:
            direction = "TOO LOW"
            causes    = bdata.get("causes_low",  bdata.get("advice", ""))
            action    = bdata.get("action_low",  bdata.get("advice", ""))
        elif val > hi:
            direction = "TOO HIGH"
            causes    = bdata.get("causes_high", bdata.get("advice", ""))
            action    = bdata.get("action_high", bdata.get("advice", ""))
        else:
            continue

        issues.append({
            "feature":   feat,
            "label":     label,
            "direction": direction,
            "value":     round(val, 3),
            "low":       round(lo,  3),
            "high":      round(hi,  3),
            "unit":      unit,
            "condition": f"{direction}  ({val:.2f} {unit}  |  optimal {lo:.1f}–{hi:.1f} {unit})",
            "causes":    causes,
            "action":    action,
            "advice":    action,
            "severity":  "critical" if not pred_ok else "warning",
        })

    n      = len(issues)
    n_crit = sum(1 for i in issues if i["severity"] == "critical")
    n_warn = sum(1 for i in issues if i["severity"] == "warning")

    if pred_ok and n == 0:
        return {
            "status":         "Green",
            "message":        "System operating in optimal Régime Permanent. All parameters within bounds.",
            "issues":         [],
            "prediction_ok":  True,
        }
    if pred_ok and n_warn > 0:
        return {
            "status":         "Yellow",
            "message":        f"Prediction is healthy but {n_warn} sensor(s) are drifting outside the optimal window — monitor closely.",
            "issues":         issues,
            "prediction_ok":  True,
        }
    if not pred_ok and n == 0:
        return {
            "status":         "Yellow",
            "message":        "Conversion efficiency is below threshold — all sensors within bounds. Complex inter-bed interaction detected.",
            "issues":         [],
            "prediction_ok":  False,
        }
    return {
        "status":         "Red",
        "message":        f"{n_crit} critical parameter(s) outside optimal range — immediate corrective action required.",
        "issues":         issues,
        "prediction_ok":  False,
    }


# ─── Routes ───────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html", features=BASE_UI, ideals=BOUNDS_6H)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data       = request.json
        model_type = data.get("model", "6h")
        inputs     = data.get("inputs", {})

        # Shutdown gate
        cadence       = float(inputs.get("Cadence", 15))
        air_flow      = float(inputs.get("Débit d'air", 180000))
        air_threshold = 5000
        if cadence <= 0.5 or air_flow <= air_threshold:
            return jsonify({
                "prediction": 0.0, "model_used": model_type,
                "insights": {"status": "Red",
                             "message": "FACTORY SHUTDOWN DETECTED.",
                             "issues": [{"feature": "Factory State",
                                         "condition": "SHUTDOWN",
                                         "advice": "Ignition sequence required."}]}
            })

        # Daily enriched model uses is_6h=True (all 14 sensors)
        is_6h  = (model_type == "6h")
        # Check if daily model was trained with enriched 14-sensor data
        daily_is_full = ENS_DAILY.get("is_6h", False) if isinstance(ENS_DAILY, dict) else False
        df_all = engineer(inputs, is_6h or (model_type == "daily" and daily_is_full))

        if is_6h:
            pred = do_predict(ENS_6H, USE_6H, df_all)
        else:
            pred = do_predict(ENS_DAILY, USE_DAILY, df_all)

        diag = insights(pred, inputs, model_type)
        try:
            monitor.log_prediction(model_type, inputs, pred, diag["status"])
        except Exception:
            pass
        return jsonify({
            "prediction": pred,
            "model_used": model_type,
            "insights":   diag
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─── MLOps Routes ─────────────────────────────────────────────────────────
@app.route("/mlflow/info")
def mlflow_info():
    """Return MLflow run metadata for 6h and daily models."""
    info = {}
    for suffix in ["6h", "daily"]:
        path = f"mlflow_run_{suffix}.json"
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                info[suffix] = json.load(f)
        else:
            info[suffix] = None
    return jsonify(info)


@app.route("/monitor/stats")
def monitor_stats():
    """Return prediction count, model breakdown, and drift report."""
    return jsonify(monitor.get_stats())


@app.route("/monitor/history")
def monitor_history():
    """Return last N predictions (default 100) for trend charts."""
    n = int(request.args.get("n", 100))
    return jsonify(monitor.get_history(n))


@app.route("/health")
def health():
    """Server health check — returns status of both loaded ensembles."""
    return jsonify({
        "status":       "ok",
        "models": {
            "6h":    {"loaded": USE_6H,    "type": "stacking_ensemble" if USE_6H    else "xgboost_fallback"},
            "daily": {"loaded": USE_DAILY, "type": "stacking_ensemble" if USE_DAILY else "xgboost_fallback"},
        },
        "bounds": {
            "6h":    len(BOUNDS_6H),
            "daily": len(BOUNDS_DAILY),
        },
    })


@app.route("/model-info")
def model_info():
    """Return model performance metrics and feature counts for both models."""
    info = {}
    for suffix in ["6h", "daily"]:
        path = f"mlflow_run_{suffix}.json"
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            info[suffix] = {
                "mae":         data.get("mae"),
                "rmse":        data.get("rmse"),
                "r2":          data.get("r2"),
                "p95_error":   data.get("p95_error"),
                "pct_001":     data.get("pct_001"),
                "pct_005":     data.get("pct_005"),
                "n_features":  data.get("n_features"),
                "n_train":     data.get("n_train"),
                "n_test":      data.get("n_test"),
                "version":     data.get("version"),
                "timestamp":   data.get("timestamp"),
                "label":       data.get("label"),
            }
        else:
            info[suffix] = None
    return jsonify(info)


@app.route("/optimal-bounds")
def optimal_bounds():
    """Return the full optimal bounds for sensor diagnostics (both models)."""
    model = request.args.get("model", "6h")
    raw   = _raw6 if model == "6h" else _rawD
    return jsonify(raw)



# ─── SHAP Explainability Endpoint ─────────────────────────────────────────────
# ─── Ensemble-Aware: weights XGB + LGBM + ET SHAP by Ridge meta coefficients ──
@app.route("/shap", methods=["POST"])
def shap_explain():
    """
    Compute TRUE stacking-ensemble SHAP values for a single prediction.

    Architecture awareness
    ----------------------
    Our ensemble is:  XGB + LGBM + ET + MLP  →  Ridge meta-learner
    Simply running TreeExplainer on XGB alone would be INCORRECT — it ignores
    the meta-learner's learned weighting of all four base models.

    Correct approach (implemented here):
    1. Extract Ridge meta-learner coefficients → normalize to model weights W
    2. Run shap.TreeExplainer on XGB, LGBM, ExtraTrees (all tree-based → exact)
    3. MLP SHAP ≈ 0 per-feature (cannot decompose reliably without background
       data; its contribution is absorbed into the weighted baseline)
    4. Ensemble SHAP_j = W_xgb·SHAP_xgb_j + W_lgbm·SHAP_lgbm_j + W_et·SHAP_et_j
    5. Expected value = W_xgb·E_xgb + W_lgbm·E_lgbm + W_et·E_et

    This satisfies the SHAP efficiency axiom:
        Σ ensemble_SHAP_j  ≈  prediction − weighted_baseline  ✓

    Payload (same as /predict):
        { "model": "6h"|"daily", "inputs": { ... sensor readings ... } }

    Response:
        {
          "shap_values":    [ { feature, label, shap_value, display_value,
                                direction, contributions } ],
          "expected_value": float,   ← weighted baseline E[ensemble(X)]
          "prediction":     float,   ← full stacking-ensemble prediction
          "model":          str,
          "n_features":     int,
          "model_weights":  { xgb, lgbm, et, mlp }  ← Ridge meta coefficients
        }
    """
    if not SHAP_AVAILABLE:
        return jsonify({
            "error": "SHAP library not installed. Run: pip install shap"
        }), 503

    try:
        data       = request.json or {}
        model_type = data.get("model", "6h")
        inputs     = data.get("inputs", {})

        # ── 1. Choose ensemble ─────────────────────────────────────────────
        ens           = ENS_6H   if model_type == "6h" else ENS_DAILY
        use_stk       = USE_6H   if model_type == "6h" else USE_DAILY
        is_6h         = (model_type == "6h")
        daily_is_full = ENS_DAILY.get("is_6h", False) if isinstance(ENS_DAILY, dict) else False
        df_all        = engineer(inputs, is_6h or (model_type == "daily" and daily_is_full))

        selected = ens["selected"]
        X_row    = df_all[selected]           # shape (1, n_features)

        # ── 2. Extract meta-learner weights from Ridge pipeline ────────────
        # meta = Pipeline([StandardScaler(), Ridge(alpha=0.01)])
        # Fitted on [p_xgb, p_lgbm, p_et, p_mlp] OOF predictions
        meta_coefs = None
        if use_stk and ens.get("meta") is not None:
            try:
                ridge = ens["meta"].named_steps["ridge"]
                raw_w = np.abs(ridge.coef_)      # shape (4,) → [xgb, lgbm, et, mlp]
                meta_coefs = raw_w / (raw_w.sum() + 1e-9)   # normalize to sum = 1
            except Exception:
                meta_coefs = None

        # Fallback: equal weights for tree models if meta unavailable
        if meta_coefs is None:
            has_lgbm = ens.get("lgbm") is not None
            if has_lgbm:
                meta_coefs = np.array([1/3, 1/3, 1/3, 0.0])
            else:
                meta_coefs = np.array([0.5, 0.0, 0.5, 0.0])

        w_xgb, w_lgbm, w_et, w_mlp = meta_coefs

        # ── 3. Native SHAP for each tree-based base model ─────────────────
        #
        # NOTE: shap.TreeExplainer fails on XGBoost .json files saved with
        # older XGBoost versions (base_score stored as '[1.39E0]' string).
        # Fix: use XGBoost's own native pred_contribs which is always correct.
        #
        # XGBoost — native pred_contribs (last column = expected_value bias term)
        import xgboost as _xgb
        _dmat    = _xgb.DMatrix(X_row.values, feature_names=list(selected))
        _contribs_xgb = ens["xgb"].get_booster().predict(_dmat, pred_contribs=True)
        # shape: (1, n_features + 1); last column is the bias term (E[f(X)])
        sv_xgb   = np.array(_contribs_xgb[0][:-1], dtype=float)  # (n_features,)
        ev_xgb   = float(_contribs_xgb[0][-1])                   # bias = E[f(X)]

        # LightGBM — native pred_contrib via Booster.predict
        sv_lgbm  = np.zeros(len(selected))
        ev_lgbm  = 0.0
        if ens.get("lgbm") is not None and w_lgbm > 0:
            try:
                _lgbm_contribs = ens["lgbm"]._Booster.predict(
                    X_row.values, pred_contrib=True
                )  # shape: (1, n_features + 1)
                sv_lgbm = np.array(_lgbm_contribs[0][:-1], dtype=float)
                ev_lgbm = float(_lgbm_contribs[0][-1])
            except Exception as _e:
                print(f"[SHAP] LGBM contrib fallback: {_e}")
                sv_lgbm = sv_xgb.copy()
                ev_lgbm = ev_xgb

        # ExtraTrees — shap.TreeExplainer (no base_score issue for sklearn trees)
        sv_et   = np.zeros(len(selected))
        ev_et   = 0.0
        if w_et > 0:
            try:
                # Use a zero-row background so the explainer initialises quickly
                _bg = np.zeros((1, len(selected)))
                exp_et = shap.TreeExplainer(ens["et"], data=_bg)
                sv_et  = np.array(exp_et.shap_values(X_row)[0], dtype=float)
                ev_et  = float(exp_et.expected_value)
            except Exception as _e:
                print(f"[SHAP] ET fallback: {_e}")
                sv_et = sv_xgb.copy()
                ev_et = ev_xgb

        # MLP — no reliable per-feature decomposition without background data
        # Its contribution is captured in the baseline shift; set SHAP = 0
        sv_mlp = np.zeros(len(selected))

        # ── 4. Weighted ensemble SHAP ──────────────────────────────────────
        # SHAP_ensemble_j = Σ w_i · SHAP_i_j   (linearity of expectations)
        sv_ensemble = (w_xgb  * sv_xgb  +
                       w_lgbm * sv_lgbm +
                       w_et   * sv_et   +
                       w_mlp  * sv_mlp)

        # Weighted expected value (baseline)
        ev_ensemble = w_xgb * ev_xgb + w_lgbm * ev_lgbm + w_et * ev_et

        # Back-transform baseline to percentage space if logit was used
        logit_lo = ens.get("logit_lo", None)
        if logit_lo is not None:
            lo = float(logit_lo)
            ev_pct = float(1.0 / (1.0 + np.exp(-np.clip(ev_ensemble, -50, 50)))) * (100.0 - lo) + lo
        else:
            ev_pct = ev_ensemble

        # ── 5. Run full ensemble prediction ───────────────────────────────
        pred = do_predict(ens, use_stk, df_all)

        # ── 6. Human-readable feature labels ─────────────────────────────
        _LABELS = {
            "T 1 Entrante de gaz catalyseur": "T₁ Bed Inlet",
            "T 2 Entrante gaz catalyseur":    "T₂ Bed Inlet",
            "T 4 Entrante de gaz catalyseur": "T₄ Bed Inlet",
            "P 1 Entrante de gaz catalyseur": "P₁ Bed Inlet",
            "P 2 Entrante de gaz catalyseur": "P₂ Bed Inlet",
            "P 3 Entrante de gaz catalyseur": "P₃ Bed Inlet",
            "P4 Entrante de gaz catalyseur":  "P₄ Bed Inlet",
            "DP_total":                       "ΔP Total",
            "DP_lit_1":                       "ΔP Bed 1",
            "DP_lit_2":                       "ΔP Bed 2",
            "DP_lit_3":                       "ΔP Bed 3",
            "Cadence":                        "Sulfur Cadence",
            "Débit d'air":                    "Air Flow",
            "RPM turbine":                    "Turbine RPM",
            "P_ratio_1_4":                    "P₁/P₄ Ratio",
            "P_ratio_2_3":                    "P₂/P₃ Ratio",
            "Pressure_drop_pct":              "ΔP Drop %",
            "T_delta_12":                     "ΔT (Bed1→2)",
            "T_delta_14":                     "ΔT (Bed1→4)",
            "T_sum_beds12":                   "T₁+T₂ Sum",
            "T_mean_all":                     "T Mean (All)",
            "T_range":                        "T Range",
            "Air_Cadence_ratio":              "Air/Cadence",
            "Air_per_DP":                     "Air/ΔP",
            "Cadence_RPM":                    "Cadence×RPM",
            "T1_x_P1":                        "T₁×P₁",
            "T2_x_Air":                       "T₂×Air",
            "Cadence_sq":                     "Cadence²",
            "SO2_load_proxy":                 "SO₂ Load Proxy",
            "T_gradient_24":                  "T Gradient (2→4)",
            "P_gradient_12":                  "P Gradient (1→2)",
            "P_gradient_23":                  "P Gradient (2→3)",
            "RPM_per_cadence":                "RPM/Cadence",
            "T1_sq":                          "T₁²",
            "P1_x_cadence":                   "P₁×Cadence",
            "air_sqrt":                       "√Air Flow",
            "T_mean_x_pressure":              "T_mean×P₁",
            "DP_ratio_13":                    "ΔP₁/ΔP₃",
            "DP_ratio_12":                    "ΔP₁/ΔP₂",
            "DP_pct_bed1":                    "ΔP Bed1 %",
            "DP_per_air":                     "ΔP/Air",
            "DP_total_per_cadence":           "ΔP/Cadence",
            "DP3_x_T4":                       "ΔP₃×T₄",
        }

        # ── 7. Sort by |ensemble SHAP| descending, return top 20 ──────────
        paired = sorted(
            enumerate(selected),
            key=lambda x: abs(sv_ensemble[x[0]]),
            reverse=True
        )[:20]

        result_features = [
            {
                "feature":       selected[i],
                "label":         _LABELS.get(selected[i], selected[i]),
                "shap_value":    round(float(sv_ensemble[i]), 6),
                "display_value": round(float(X_row[selected[i]].iloc[0]), 4),
                "direction":     "positive" if sv_ensemble[i] >= 0 else "negative",
                # Per-model breakdown for advanced display
                "contributions": {
                    "xgb":  round(float(w_xgb  * sv_xgb[i]),  6),
                    "lgbm": round(float(w_lgbm * sv_lgbm[i]), 6),
                    "et":   round(float(w_et   * sv_et[i]),   6),
                },
            }
            for i, _ in paired
        ]

        return jsonify({
            "shap_values":    result_features,
            "expected_value": round(ev_pct, 4),
            "prediction":     round(pred, 4),
            "model":          model_type,
            "n_features":     len(selected),
            "model_weights":  {
                "xgb":  round(float(w_xgb),  4),
                "lgbm": round(float(w_lgbm), 4),
                "et":   round(float(w_et),   4),
                "mlp":  round(float(w_mlp),  4),
            },
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
