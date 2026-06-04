"""
=============================================================================
  DAILY MODEL RETRAIN — v6 STYLE
  Uses v6 settings that gave R²=0.747 for the Daily model:
    - Raw % target (no logit transform)
    - 3-fold CV
    - 50 Optuna trials per model
    - Ridge meta-learner
    - v7 feature engineering (same features, just no logit)
  Only overwrites daily model artifacts, leaves 6h model (v7) untouched.
=============================================================================
"""
import sys, os, json, warnings, pickle
from datetime import datetime
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import mlflow

from xgboost import XGBRegressor
import lightgbm as lgb_lib
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import nnls

SEED     = 42
N_OPT    = 50     # ← v6 setting
N_SPLITS = 3      # ← v6 setting
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

MLFLOW_EXPERIMENT = "SulfuricAcid_SoftSensor_v6daily"
mlflow.set_tracking_uri("mlruns")
np.random.seed(SEED)

# ─── Import v7 feature engineering (same features, no logit) ──────────────
from advanced_ensemble_v7 import (
    engineer, feat_names, BASE_UI, BASE_DAILY, prune
)

TARGET = "Taux_conv_global"

# ─── Optuna tuners (v6-style: 50 trials, 3-fold) ─────────────────────────
def tune_xgb(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    def obj(trial):
        p = dict(
            n_estimators     = trial.suggest_int("n",   200, 2000),
            max_depth        = trial.suggest_int("d",     3,    8),
            learning_rate    = trial.suggest_float("lr", 0.003, 0.12, log=True),
            subsample        = trial.suggest_float("ss", 0.5,  1.0),
            colsample_bytree = trial.suggest_float("cs", 0.4,  1.0),
            min_child_weight = trial.suggest_int("mcw",  1,   30),
            reg_alpha        = trial.suggest_float("ra", 1e-6, 5.0, log=True),
            reg_lambda       = trial.suggest_float("rl", 0.3,  8.0),
        )
        m = XGBRegressor(**p, tree_method="hist", random_state=SEED, verbosity=0)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT)
    print(f"    XGB  CV MAE: {st.best_value:.6f}%")
    return st.best_params


def tune_lgbm(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    def obj(trial):
        p = dict(
            n_estimators      = trial.suggest_int("lgn",   200,  2000),
            max_depth         = trial.suggest_int("lgd",     3,     9),
            learning_rate     = trial.suggest_float("lglr", 0.003, 0.12, log=True),
            num_leaves        = trial.suggest_int("lgnl",   15,   200),
            subsample         = trial.suggest_float("lgss", 0.5,   1.0),
            colsample_bytree  = trial.suggest_float("lgcs", 0.4,   1.0),
            min_child_samples = trial.suggest_int("lgmcs",  2,    50),
            reg_alpha         = trial.suggest_float("lgra", 1e-6,  2.0, log=True),
            reg_lambda        = trial.suggest_float("lgrl", 0.3,   6.0),
            boosting_type     = "gbdt",
        )
        m = lgb_lib.LGBMRegressor(**p, random_state=SEED, verbosity=-1)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT)
    print(f"    LGBM CV MAE: {st.best_value:.6f}%")
    return st.best_params


def tune_et(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    def obj(trial):
        p = dict(
            n_estimators      = trial.suggest_int("etn",    200, 1000),
            max_depth         = trial.suggest_int("etd",      4,   25),
            min_samples_split = trial.suggest_int("etmss",   2,   20),
            min_samples_leaf  = trial.suggest_int("etmls",   1,   10),
            max_features      = trial.suggest_float("etmf",  0.2,  1.0),
        )
        m = ExtraTreesRegressor(**p, random_state=SEED, n_jobs=-1)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2)
    print(f"    ET   CV MAE: {st.best_value:.6f}%")
    return st.best_params


def tune_mlp(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    def obj(trial):
        nl   = trial.suggest_int("nl", 1, 4)
        hdim = tuple(trial.suggest_int(f"h{i}", 32, 256) for i in range(nl))
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("mlp",     MLPRegressor(
                hidden_layer_sizes=hdim,
                activation=trial.suggest_categorical("act", ["relu", "tanh"]),
                alpha=trial.suggest_float("a", 1e-6, 0.1, log=True),
                learning_rate_init=trial.suggest_float("lr", 5e-5, 5e-3, log=True),
                max_iter=600, early_stopping=True, validation_fraction=0.1,
                random_state=SEED,
            ))
        ])
        s = cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2)
    print(f"    MLP  CV MAE: {st.best_value:.6f}%")
    return st.best_params


# ─── OOF stacking with Ridge meta (v6 style — raw % space) ───────────────
def build_stack(X_tr, y_tr, xgb_p, lgbm_p, et_p, mlp_p):
    kf  = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n   = len(X_tr)
    oof = np.zeros((n, 4))
    sc  = StandardScaler().fit(X_tr)

    for fi, (tr_i, va_i) in enumerate(kf.split(X_tr)):
        Xf, Xv = X_tr.iloc[tr_i], X_tr.iloc[va_i]
        yf     = y_tr.values[tr_i]

        m1 = XGBRegressor(**xgb_p, tree_method="hist", random_state=SEED, verbosity=0)
        m1.fit(Xf, yf); oof[va_i, 0] = m1.predict(Xv)

        m2 = lgb_lib.LGBMRegressor(**lgbm_p, random_state=SEED, verbosity=-1)
        m2.fit(Xf, yf); oof[va_i, 1] = m2.predict(Xv)

        m3 = ExtraTreesRegressor(
            n_estimators      = et_p["etn"],
            max_depth         = et_p["etd"],
            min_samples_split = et_p["etmss"],
            min_samples_leaf  = et_p["etmls"],
            max_features      = et_p["etmf"],
            random_state=SEED, n_jobs=-1)
        m3.fit(Xf, yf); oof[va_i, 2] = m3.predict(Xv)

        nl  = mlp_p["nl"]; hdim = tuple(mlp_p[f"h{i}"] for i in range(nl))
        m4  = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("mlp",     MLPRegressor(hidden_layer_sizes=hdim, activation=mlp_p["act"],
                                     alpha=mlp_p["a"], learning_rate_init=mlp_p["lr"],
                                     max_iter=600, early_stopping=True, random_state=SEED))
        ])
        m4.fit(Xf, yf); oof[va_i, 3] = m4.predict(Xv)

        fold_mae = mean_absolute_error(y_tr.values[va_i], oof[va_i].mean(axis=1))
        print(f"   Fold {fi+1}: avg-4 MAE = {fold_mae:.6f}%  (raw % space)")

    # Ridge meta-learner (v6 style)
    meta = make_pipeline(StandardScaler(), Ridge(alpha=0.01))
    meta.fit(oof, y_tr.values)
    oof_pred = meta.predict(oof)
    print(f"  [META-Ridge] OOF MAE: {mean_absolute_error(y_tr.values, oof_pred):.6f}%")

    print("  [FINAL] Retraining on full training set...")
    f1 = XGBRegressor(**xgb_p, tree_method="hist", random_state=SEED, verbosity=0)
    f1.fit(X_tr, y_tr)
    f2 = lgb_lib.LGBMRegressor(**lgbm_p, random_state=SEED, verbosity=-1)
    f2.fit(X_tr, y_tr)
    f3 = ExtraTreesRegressor(n_estimators=et_p["etn"], max_depth=et_p["etd"],
                             min_samples_split=et_p["etmss"], min_samples_leaf=et_p["etmls"],
                             max_features=et_p["etmf"], random_state=SEED, n_jobs=-1)
    f3.fit(X_tr, y_tr)
    nl = mlp_p["nl"]; hdim = tuple(mlp_p[f"h{i}"] for i in range(nl))
    f4 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("mlp",     MLPRegressor(hidden_layer_sizes=hdim, activation=mlp_p["act"],
                                 alpha=mlp_p["a"], learning_rate_init=mlp_p["lr"],
                                 max_iter=600, early_stopping=True, random_state=SEED))
    ])
    f4.fit(X_tr, y_tr)

    return f1, f2, f3, f4, sc, meta


def stack_pred(f1, f2, f3, f4, sc, meta, X):
    p1 = f1.predict(X)
    p2 = f2.booster_.predict(X.values)
    p3 = f3.predict(X)
    p4 = f4.predict(X.values)    # Pipeline handles scaling internally
    S  = np.column_stack([p1, p2, p3, p4])
    return meta.predict(S)


# ─── MAIN ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time
    t0 = time.time()

    print("=" * 65)
    print("  DAILY MODEL RETRAIN  — v6 Style (Raw %, Ridge meta)")
    print(f"  {N_OPT} Optuna trials / model  |  {N_SPLITS}-fold CV  |  NO logit transform")
    print("=" * 65)

    # ── Load & prepare data ───────────────────────────────────────────────
    raw  = pd.read_excel("xgboost_training_data.xlsx")
    raw  = raw[raw[TARGET] >= 99.0].dropna(subset=BASE_DAILY).copy()
    raw  = engineer(raw, is_6h=False)
    ALL  = feat_names(is_6h=False)
    print(f"[DATA] {len(raw)} rows  "
          f"{raw[TARGET].min():.4f}–{raw[TARGET].max():.4f}%  "
          f"std={raw[TARGET].std():.4f}%  features={len(ALL)}")

    X, y = raw[ALL], raw[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    y_tr = pd.Series(y_tr.values, index=X_tr.index)

    selected, imp = prune(X_tr, y_tr, ALL, thr=0.0001)
    X_tr_s, X_te_s = X_tr[selected], X_te[selected]

    print(f"\n[OPTUNA] Tuning 4 models in raw % space — {N_OPT} trials each...")
    xgb_p  = tune_xgb(X_tr_s,  y_tr)
    lgbm_p = tune_lgbm(X_tr_s, y_tr)
    et_p   = tune_et(X_tr_s,   y_tr)
    mlp_p  = tune_mlp(X_tr_s,  y_tr)

    print("\n[STACK] OOF stacking (Ridge meta, raw % space)...")
    f1, f2, f3, f4, sc, meta = build_stack(X_tr_s, y_tr, xgb_p, lgbm_p, et_p, mlp_p)

    p_te = stack_pred(f1, f2, f3, f4, sc, meta, X_te_s)
    # Hard clamp
    p_te = np.clip(p_te, 90.0, 100.0)

    mae  = mean_absolute_error(y_te, p_te)
    rmse = np.sqrt(mean_squared_error(y_te, p_te))
    r2   = r2_score(y_te, p_te)
    res  = np.abs(y_te.values - p_te)

    print(f"\n  {'─'*55}")
    print(f"  RESULTS — Daily v6-style  (raw % targets)")
    print(f"  {'─'*55}")
    print(f"  Test MAE  : {mae:.6f}%   (v6 ref: 0.042400%  |  v7: 0.056505%)")
    print(f"  Test RMSE : {rmse:.6f}%   (v6 ref: 0.058500%  |  v7: 0.081838%)")
    print(f"  Test R²   : {r2:.4f}       (v6 ref: 0.7472    |  v7: 0.5052)")
    print(f"  95th pct  : {np.percentile(res,95):.6f}%")
    print(f"  < 0.01%   : {(res<0.01).mean()*100:.1f}%  |  < 0.05%: {(res<0.05).mean()*100:.1f}%")

    print(f"\n  Spot check (15 random rows):")
    idx = np.random.choice(len(y_te), min(15, len(y_te)), replace=False)
    for ai, pi in zip(y_te.values[idx], p_te[idx]):
        flag = " ⚠" if abs(ai-pi) > 0.10 else ""
        print(f"    {ai:.4f}% → {pi:.4f}%  err={abs(ai-pi):.5f}%{flag}")

    # ── Save models (overwrite daily artifacts) ───────────────────────────
    f1.save_model("xgboost_daily.json")
    f2.booster_.save_model("lgbm_daily.txt")
    with open("et_daily.pkl",     "wb") as fp: pickle.dump(f3, fp)
    with open("mlp_daily.pkl",    "wb") as fp: pickle.dump(f4, fp)
    with open("scaler_daily.pkl", "wb") as fp: pickle.dump(sc, fp)
    with open("meta_daily.pkl",   "wb") as fp: pickle.dump(meta, fp)

    # Features file — mark as v6 so app.py knows NOT to apply logit_inverse
    with open("xgboost_daily_features.json", "w", encoding="utf-8") as fp:
        json.dump({
            "selected": selected, "all": ALL, "is_6h": False,
            "logit_lo": None,     # ← explicit None = raw % space
            "version": "v6daily"
        }, fp, indent=2, ensure_ascii=False)

    # ── Diagnostic bounds ─────────────────────────────────────────────────
    opt_rows = raw[raw[TARGET] >= raw[TARGET].quantile(0.60)]
    bounds   = {}
    for feat in BASE_DAILY:
        if feat in opt_rows.columns:
            bounds[feat] = {
                "p10":  round(float(opt_rows[feat].quantile(0.10)), 3),
                "p90":  round(float(opt_rows[feat].quantile(0.90)), 3),
                "advice": f"Optimal range for {feat}"
            }
    # Merge with existing rich bounds (preserve causes/actions already written)
    try:
        with open("optimal_bounds_daily.json", encoding="utf-8") as fp:
            existing = json.load(fp)
        for k, v in bounds.items():
            if k in existing:
                existing[k]["p10"] = v["p10"]
                existing[k]["p90"] = v["p90"]
            else:
                existing[k] = v
        bounds = existing
    except Exception:
        pass
    with open("optimal_bounds_daily.json", "w", encoding="utf-8") as fp:
        json.dump(bounds, fp, indent=2, ensure_ascii=False)

    # ── Error plot ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(res, bins=40, color="#00bfa5", alpha=0.85)
    axes[0].axvline(0.01, color="gold",   ls="--", lw=2, label="0.01%")
    axes[0].axvline(0.05, color="tomato", ls=":",  lw=2, label="0.05%")
    axes[0].set_title(f"Daily v6-style — MAE={mae:.5f}%"); axes[0].legend()
    axes[1].scatter(y_te, p_te, alpha=0.5, s=20, color="#ffab00")
    lim = [min(y_te.min(), p_te.min())-0.05, max(y_te.max(), p_te.max())+0.05]
    axes[1].plot(lim, lim, "r--"); axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].set_title(f"Actual vs Predicted  R²={r2:.4f}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "xgb_residuals_daily_v6style.png"), dpi=150)
    plt.close()

    # ── MLflow ────────────────────────────────────────────────────────────
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    try:
        _ts = datetime.now().strftime("%Y%m%d_%H%M")
        with mlflow.start_run(run_name=f"daily_v6style_{_ts}") as _run:
            mlflow.set_tags({"version": "v6daily", "model_type": "daily"})
            mlflow.log_param("n_opt_trials", N_OPT)
            mlflow.log_param("n_cv_folds",   N_SPLITS)
            mlflow.log_param("logit_transform", "None (raw %)")
            mlflow.log_metric("test_mae",  round(mae,  8))
            mlflow.log_metric("test_rmse", round(rmse, 8))
            mlflow.log_metric("test_r2",   round(r2,   6))
            mlflow.log_metric("p95_error", round(float(np.percentile(res, 95)), 8))
            mlflow.log_metric("pct_within_0_05pct", round(float((res < 0.05).mean() * 100), 2))
            run_id = _run.info.run_id
            print(f"  [MLFLOW] ✓ Run logged  id={run_id[:12]}")
    except Exception as _e:
        run_id = None; print(f"  [MLFLOW] ⚠  {_e}")

    _meta = {
        "run_id": run_id, "label": "Daily v6-style Ensemble", "is_6h": False,
        "mae":  round(mae, 6), "rmse": round(rmse, 6), "r2": round(r2, 4),
        "p95_error": round(float(np.percentile(res, 95)), 6),
        "pct_001": round(float((res < 0.01).mean() * 100), 1),
        "pct_005": round(float((res < 0.05).mean() * 100), 1),
        "n_features": len(selected), "n_train": len(X_tr_s), "n_test": len(X_te_s),
        "dataset_file": "xgboost_training_data.xlsx", "filter": "Taux >= 99.0%",
        "timestamp": datetime.now().isoformat(), "features": selected,
        "experiment": MLFLOW_EXPERIMENT, "version": "v6daily",
    }
    with open("mlflow_run_daily.json", "w", encoding="utf-8") as fp:
        json.dump(_meta, fp, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  DONE  (elapsed: {elapsed/60:.1f} min)")
    print(f"  Daily model saved  →  xgboost_daily.json + lgbm/et/mlp/scaler/meta")
    print(f"  Restart app.py to activate the restored daily model.")
    print("=" * 65)
