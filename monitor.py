"""
monitor.py — MLOps Prediction Logger & Drift Detector
══════════════════════════════════════════════════════
SQLite-backed module imported by app.py:
  - log_prediction()  → records every /predict call
  - get_stats()       → count, breakdown, last prediction, drift report
  - get_history()     → last N predictions for trend charts
"""
import sqlite3, json, os
from datetime import datetime
import numpy as np

_DIR              = os.path.dirname(os.path.abspath(__file__))
DB_PATH           = os.path.join(_DIR, "predictions.db")
BOUNDS_6H_PATH    = os.path.join(_DIR, "optimal_bounds.json")
BOUNDS_DAILY_PATH = os.path.join(_DIR, "optimal_bounds_daily.json")


# ─── Database Initialisation ──────────────────────────────────────────────
def init_db():
    """Create the predictions table if it does not already exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            model       TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            prediction  REAL NOT NULL,
            status      TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


# ─── Logging ──────────────────────────────────────────────────────────────
def log_prediction(model: str, inputs: dict, prediction: float, status: str):
    """Persist a single prediction event to SQLite."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO predictions "
        "(timestamp, model, inputs_json, prediction, status) VALUES (?,?,?,?,?)",
        (
            datetime.now().isoformat(),
            model,
            json.dumps(inputs, ensure_ascii=False),
            float(prediction),
            status,
        ),
    )
    conn.commit()
    conn.close()


# ─── History ──────────────────────────────────────────────────────────────
def get_history(n: int = 100):
    """Return the last *n* predictions in chronological order."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        "SELECT timestamp, model, prediction, status "
        "FROM predictions ORDER BY id DESC LIMIT ?",
        (n,),
    )
    rows = [
        {"timestamp": r[0], "model": r[1], "prediction": r[2], "status": r[3]}
        for r in cur.fetchall()
    ]
    conn.close()
    return list(reversed(rows))


# ─── Helper: load bounds JSON → {sensor: (p10, p90, advice)} ─────────────
def _load_bounds(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return {k: (v["p10"], v["p90"], v["advice"]) for k, v in raw.items()}
    except Exception:
        return {}


# ─── Drift Detection ──────────────────────────────────────────────────────
def _drift_check(recent_inputs: list, bounds: dict) -> dict:
    """
    Compare the mean of recent sensor readings against training P10/P90 bounds.
    Returns a per-sensor dict with {mean, p10, p90, status: OK|LOW|HIGH}.
    """
    result = {}
    for sensor, (lo, hi, _) in bounds.items():
        vals = [
            inp.get(sensor)
            for inp in recent_inputs
            if inp.get(sensor) is not None
        ]
        if not vals:
            continue
        mean_val = float(np.mean(vals))
        if mean_val < lo:
            st = "LOW"
        elif mean_val > hi:
            st = "HIGH"
        else:
            st = "OK"
        result[sensor] = {
            "mean": round(mean_val, 3),
            "p10":  round(lo, 3),
            "p90":  round(hi, 3),
            "status": st,
        }
    return result


# ─── Stats (used by /monitor/stats endpoint) ──────────────────────────────
def get_stats() -> dict:
    """
    Return a combined stats object consumed by the React MLOps panel:
      total, by_model, last_timestamp, last_prediction, last_status,
      drift_detected, sensors{6h, daily}
    """
    conn = sqlite3.connect(DB_PATH)

    total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    by_model = {
        r[0]: r[1]
        for r in conn.execute(
            "SELECT model, COUNT(*) FROM predictions GROUP BY model"
        ).fetchall()
    }

    last = conn.execute(
        "SELECT timestamp, prediction, status FROM predictions ORDER BY id DESC LIMIT 1"
    ).fetchone()
    last_timestamp  = last[0] if last else None
    last_prediction = last[1] if last else None
    last_status     = last[2] if last else None

    # Drift: sample last 50 predictions
    recent = conn.execute(
        "SELECT model, inputs_json FROM predictions ORDER BY id DESC LIMIT 50"
    ).fetchall()
    conn.close()

    bounds_6h    = _load_bounds(BOUNDS_6H_PATH)
    bounds_daily = _load_bounds(BOUNDS_DAILY_PATH)

    inputs_6h    = [json.loads(r[1]) for r in recent if r[0] == "6h"]
    inputs_daily = [json.loads(r[1]) for r in recent if r[0] == "daily"]

    drift_6h    = _drift_check(inputs_6h,    bounds_6h)    if inputs_6h    else {}
    drift_daily = _drift_check(inputs_daily, bounds_daily) if inputs_daily else {}

    any_drift = any(
        s["status"] != "OK"
        for d in (drift_6h, drift_daily)
        for s in d.values()
    )

    return {
        "total":           total,
        "by_model":        by_model,
        "last_timestamp":  last_timestamp,
        "last_prediction": last_prediction,
        "last_status":     last_status,
        "drift_detected":  any_drift,
        "sensors": {
            "6h":    drift_6h,
            "daily": drift_daily,
        },
    }
