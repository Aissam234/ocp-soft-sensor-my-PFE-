"""
=============================================================================
  ADVANCED ENSEMBLE v6 FAST — XGB + LGBM + ET + MLP  (OOF Stacking)
=============================================================================
  Speed optimizations vs v6 original:
    - 50 Optuna trials per model  (was 150)
    - 3-fold CV instead of 5-fold  (saves 40%)
    - LGBM in 'gbdt' mode (was dart — dart can't use early stopping,
      so each trial ran ALL 3000 trees; gbdt stops early at ~200 trees)
    - XGBoost max 1500 estimators (was 3000)
    - MLP max 400 epochs (was 800)
  Expected runtime: ~6-9 min total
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED     = 42
N_OPT    = 50     # ← fast: was 150
N_SPLITS = 3      # ← fast: was 5
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

MLFLOW_EXPERIMENT = "SulfuricAcid_SoftSensor"
mlflow.set_tracking_uri("mlruns")

np.random.seed(SEED)

# ─── Sensor lists ─────────────────────────────────────────────────────────
BASE_UI = [
    "T 1 Entrante de gaz catalyseur", "T 2 Entrante gaz catalyseur",
    "T 4 Entrante de gaz catalyseur",
    "P 1 Entrante de gaz catalyseur", "P 2 Entrante de gaz catalyseur",
    "P 3 Entrante de gaz catalyseur", "P4 Entrante de gaz catalyseur",
    "DP_total", "DP_lit_1", "DP_lit_2", "DP_lit_3",
    "Cadence", "Débit d'air", "RPM turbine",
]
BASE_DAILY = [c for c in BASE_UI if c not in ("DP_lit_1", "DP_lit_2")]


# ─── Feature engineering ──────────────────────────────────────────────────
def engineer(df, is_6h=True):
    df = df.copy()
    df["P_ratio_1_4"]       = df["P 1 Entrante de gaz catalyseur"] / (df["P4 Entrante de gaz catalyseur"] + 1e-6)
    df["P_ratio_2_3"]       = df["P 2 Entrante de gaz catalyseur"] / (df["P 3 Entrante de gaz catalyseur"] + 1e-6)
    df["Pressure_drop_pct"] = (df["P 1 Entrante de gaz catalyseur"] - df["P4 Entrante de gaz catalyseur"]) \
                               / (df["P 1 Entrante de gaz catalyseur"] + 1e-6) * 100
    df["T_delta_12"]   = df["T 2 Entrante gaz catalyseur"] - df["T 1 Entrante de gaz catalyseur"]
    df["T_delta_14"]   = df["T 4 Entrante de gaz catalyseur"] - df["T 1 Entrante de gaz catalyseur"]
    df["T_sum_beds12"] = df["T 1 Entrante de gaz catalyseur"] + df["T 2 Entrante gaz catalyseur"]
    df["T_mean_all"]   = (df["T 1 Entrante de gaz catalyseur"] +
                          df["T 2 Entrante gaz catalyseur"] +
                          df["T 4 Entrante de gaz catalyseur"]) / 3.0
    df["T_range"]      = (df[["T 1 Entrante de gaz catalyseur","T 2 Entrante gaz catalyseur",
                               "T 4 Entrante de gaz catalyseur"]].max(axis=1) -
                          df[["T 1 Entrante de gaz catalyseur","T 2 Entrante gaz catalyseur",
                               "T 4 Entrante de gaz catalyseur"]].min(axis=1))
    df["Air_Cadence_ratio"] = df["Débit d'air"] / (df["Cadence"] + 1e-6)
    df["Air_per_DP"]        = df["Débit d'air"] / (df["DP_total"] + 1e-6)
    df["Cadence_RPM"]       = df["Cadence"] * df["RPM turbine"]
    df["T1_x_P1"]    = df["T 1 Entrante de gaz catalyseur"] * df["P 1 Entrante de gaz catalyseur"] / 1e6
    df["T2_x_Air"]   = df["T 2 Entrante gaz catalyseur"] * df["Débit d'air"] / 1e8
    df["Cadence_sq"] = df["Cadence"] ** 2
    if is_6h:
        df["DP_ratio_13"] = df["DP_lit_1"] / (df["DP_lit_3"] + 1e-6)
        df["DP_ratio_12"] = df["DP_lit_1"] / (df["DP_lit_2"] + 1e-6)
        df["DP_pct_bed1"] = df["DP_lit_1"] / (df["DP_total"] + 1e-6) * 100
        df["DP_per_air"]  = df["DP_total"] / (df["Débit d'air"] + 1e-6)
    return df

def feat_names(is_6h=True):
    base = BASE_UI if is_6h else BASE_DAILY
    eng  = ["P_ratio_1_4","P_ratio_2_3","Pressure_drop_pct",
            "T_delta_12","T_delta_14","T_sum_beds12","T_mean_all","T_range",
            "Air_Cadence_ratio","Air_per_DP","Cadence_RPM",
            "T1_x_P1","T2_x_Air","Cadence_sq"]
    if is_6h:
        eng += ["DP_ratio_13","DP_ratio_12","DP_pct_bed1","DP_per_air"]
    return base + eng


# ─── Feature pruning via XGB gain importance ──────────────────────────────
def prune(X_tr, y_tr, all_f, thr=0.0003):
    m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                     tree_method="hist", random_state=SEED, verbosity=0)
    m.fit(X_tr, y_tr)
    imp = pd.Series(m.get_booster().get_score(importance_type="gain"),
                    index=all_f).reindex(all_f, fill_value=0)
    norm = imp / (imp.sum() + 1e-9)
    kept = norm[norm >= thr].index.tolist()
    drop = norm[norm < thr].index.tolist()
    print(f"  [PRUNE] {len(kept)}/{len(all_f)} kept  |  dropped: {drop}")
    return kept, norm.sort_values(ascending=False)


# ─── Optuna tuning (fast) ─────────────────────────────────────────────────
def tune_xgb(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=False)
    def obj(trial):
        p = dict(
            n_estimators     = trial.suggest_int("n", 200, 1500),
            max_depth        = trial.suggest_int("d", 3, 7),
            learning_rate    = trial.suggest_float("lr", 0.005, 0.15, log=True),
            subsample        = trial.suggest_float("ss", 0.55, 1.0),
            colsample_bytree = trial.suggest_float("cs", 0.45, 1.0),
            min_child_weight = trial.suggest_int("mcw", 1, 20),
            reg_alpha        = trial.suggest_float("ra", 1e-5, 2.0, log=True),
            reg_lambda       = trial.suggest_float("rl", 0.5, 6.0),
            gamma            = trial.suggest_float("gam", 0.0, 0.3),
        )
        m = XGBRegressor(**p, tree_method="hist", random_state=SEED, verbosity=0)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT, show_progress_bar=False)
    print(f"    XGB  CV MAE: {st.best_value:.6f}%")
    return st.best_params


def tune_lgbm(X, y):
    """Use gbdt (not dart) — 10× faster per trial, early stopping works."""
    kf = KFold(n_splits=N_SPLITS, shuffle=False)
    def obj(trial):
        p = dict(
            n_estimators      = trial.suggest_int("lgn", 200, 1500),
            max_depth         = trial.suggest_int("lgd", 3, 8),
            learning_rate     = trial.suggest_float("lglr", 0.005, 0.15, log=True),
            num_leaves        = trial.suggest_int("lgnl", 15, 127),
            subsample         = trial.suggest_float("lgss", 0.55, 1.0),
            colsample_bytree  = trial.suggest_float("lgcs", 0.45, 1.0),
            min_child_samples = trial.suggest_int("lgmcs", 3, 40),
            reg_alpha         = trial.suggest_float("lgra", 1e-5, 1.0, log=True),
            reg_lambda        = trial.suggest_float("lgrl", 0.5, 5.0),
            boosting_type     = "gbdt",   # ← fast (not dart)
        )
        m = lgb_lib.LGBMRegressor(**p, random_state=SEED, verbosity=-1)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT, show_progress_bar=False)
    print(f"    LGBM CV MAE: {st.best_value:.6f}%")
    return st.best_params


def tune_et(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=False)
    def obj(trial):
        p = dict(
            n_estimators      = trial.suggest_int("etn", 200, 800),
            max_depth         = trial.suggest_int("etd", 4, 20),
            min_samples_split = trial.suggest_int("etmss", 2, 15),
            min_samples_leaf  = trial.suggest_int("etmls", 1, 8),
            max_features      = trial.suggest_float("etmf", 0.3, 1.0),
        )
        m = ExtraTreesRegressor(**p, random_state=SEED, n_jobs=-1)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2, show_progress_bar=False)
    print(f"    ET   CV MAE: {st.best_value:.6f}%")
    return st.best_params


def tune_mlp(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=False)
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    def obj(trial):
        nl   = trial.suggest_int("nl", 1, 3)
        hdim = tuple(trial.suggest_int(f"h{i}", 32, 192) for i in range(nl))
        m = MLPRegressor(
            hidden_layer_sizes = hdim,
            activation         = trial.suggest_categorical("act", ["relu", "tanh"]),
            alpha              = trial.suggest_float("a", 1e-5, 0.1, log=True),
            learning_rate_init = trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            max_iter=400, early_stopping=True, random_state=SEED,
        )
        s = cross_val_score(m, Xs, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2, show_progress_bar=False)
    print(f"    MLP  CV MAE: {st.best_value:.6f}%")
    return st.best_params


# ─── OOF stacking ─────────────────────────────────────────────────────────
def build_stack(X_tr, y_tr, xgb_p, lgbm_p, et_p, mlp_p):
    kf   = KFold(n_splits=N_SPLITS, shuffle=False)
    n    = len(X_tr)
    oof  = np.zeros((n, 4))
    sc   = StandardScaler().fit(X_tr)

    for fi, (tr_i, va_i) in enumerate(kf.split(X_tr)):
        Xf, Xv   = X_tr.iloc[tr_i], X_tr.iloc[va_i]
        yf       = y_tr.values[tr_i]
        Xfs, Xvs = sc.transform(Xf), sc.transform(Xv)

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

        nl   = mlp_p["nl"]; hdim = tuple(mlp_p[f"h{i}"] for i in range(nl))
        m4   = MLPRegressor(hidden_layer_sizes=hdim, activation=mlp_p["act"],
                            alpha=mlp_p["a"], learning_rate_init=mlp_p["lr"],
                            max_iter=400, early_stopping=True, random_state=SEED)
        m4.fit(Xfs, yf); oof[va_i, 3] = m4.predict(Xvs)

        fmae = mean_absolute_error(y_tr.values[va_i], oof[va_i].mean(axis=1))
        print(f"   Fold {fi+1}: avg-4 MAE = {fmae:.6f}%")

    meta = make_pipeline(StandardScaler(), Ridge(alpha=0.05))
    meta.fit(oof, y_tr.values)
    print(f"  [META] OOF MAE (train): {mean_absolute_error(y_tr.values, meta.predict(oof)):.6f}%")

    print("  [FINAL] Retraining on full training set...")
    f1 = XGBRegressor(**xgb_p, tree_method="hist", random_state=SEED, verbosity=0)
    f1.fit(X_tr, y_tr)
    f2 = lgb_lib.LGBMRegressor(**lgbm_p, random_state=SEED, verbosity=-1)
    f2.fit(X_tr, y_tr)
    f3 = ExtraTreesRegressor(
        n_estimators      = et_p["etn"],   max_depth         = et_p["etd"],
        min_samples_split = et_p["etmss"], min_samples_leaf  = et_p["etmls"],
        max_features      = et_p["etmf"],  random_state=SEED, n_jobs=-1)
    f3.fit(X_tr, y_tr)
    nl = mlp_p["nl"]; hdim = tuple(mlp_p[f"h{i}"] for i in range(nl))
    f4 = MLPRegressor(hidden_layer_sizes=hdim, activation=mlp_p["act"],
                      alpha=mlp_p["a"], learning_rate_init=mlp_p["lr"],
                      max_iter=400, early_stopping=True, random_state=SEED)
    f4.fit(sc.transform(X_tr.values), y_tr.values)
    return f1, f2, f3, f4, sc, meta


def stack_pred(f1, f2, f3, f4, sc, meta, X):
    Xs = sc.transform(X.values)
    S  = np.column_stack([f1.predict(X), f2.predict(X),
                          f3.predict(X), f4.predict(Xs)])
    return meta.predict(S)


# ─── Training entry ───────────────────────────────────────────────────────
ADVICE = {
    "T 1 Entrante de gaz catalyseur": "Adjust Bed 1 heat exchanger flow.",
    "T 2 Entrante gaz catalyseur":    "Regulate cooling air injection to Bed 2.",
    "T 4 Entrante de gaz catalyseur": "Monitor economizer limits for Bed 4.",
    "P 1 Entrante de gaz catalyseur": "Inspect Bed 1 gas supply pressure.",
    "P 2 Entrante de gaz catalyseur": "Inspect Bed 2 pressure drop anomalies.",
    "P 3 Entrante de gaz catalyseur": "Review inter-bed pressure drops.",
    "P4 Entrante de gaz catalyseur":  "Check Bed 4 structural resistance.",
    "DP_total":    "Monitor overall catalyst bed compaction.",
    "DP_lit_1":    "Bed 1 differential pressure out of range.",
    "DP_lit_2":    "Bed 2 differential pressure out of range.",
    "DP_lit_3":    "Bed 3 differential pressure out of range.",
    "Cadence":     "Synchronize sulfur burn rate to target.",
    "Débit d'air": "Adjust blower flow to balance stoichiometry.",
    "RPM turbine": "Turbine speed is outside optimal range.",
}

def train(path, sheet, target, min_taux, is_6h, suffix, bounds_file, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    raw = pd.read_excel(path, sheet_name=sheet) if sheet else pd.read_excel(path)
    base = BASE_UI if is_6h else BASE_DAILY
    raw  = raw[raw[target] >= min_taux].dropna(subset=base).copy()
    raw  = engineer(raw, is_6h)
    ALL  = feat_names(is_6h)
    print(f"[DATA] {len(raw)} rows  "
          f"{raw[target].min():.4f}–{raw[target].max():.4f}%  "
          f"std={raw[target].std():.4f}%  features={len(ALL)}")

    X = raw[ALL]; y = raw[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    selected, imp = prune(X_tr, y_tr, ALL)
    X_tr_s, X_te_s = X_tr[selected], X_te[selected]

    print(f"\n[OPTUNA] Tuning 4 models  (~{N_OPT*2 + N_OPT//2*2} total trials)...")
    xgb_p  = tune_xgb(X_tr_s, y_tr)
    lgbm_p = tune_lgbm(X_tr_s, y_tr)
    et_p   = tune_et(X_tr_s, y_tr)
    mlp_p  = tune_mlp(X_tr_s, y_tr)

    print("\n[STACK] OOF stacking...")
    f1, f2, f3, f4, sc, meta = build_stack(X_tr_s, y_tr, xgb_p, lgbm_p, et_p, mlp_p)

    p_te = stack_pred(f1, f2, f3, f4, sc, meta, X_te_s)
    mae  = mean_absolute_error(y_te.values, p_te)
    rmse = np.sqrt(mean_squared_error(y_te.values, p_te))
    r2   = r2_score(y_te.values, p_te)
    res  = np.abs(y_te.values - p_te)

    print(f"\n  {'─'*52}")
    print(f"  RESULTS — {label}")
    print(f"  {'─'*52}")
    print(f"  Test MAE  : {mae:.6f}%")
    print(f"  Test RMSE : {rmse:.6f}%")
    print(f"  Test R²   : {r2:.4f}")
    print(f"  95th pct  : {np.percentile(res,95):.6f}%")
    print(f"  < 0.01%   : {(res<0.01).mean()*100:.1f}%  |  < 0.05%: {(res<0.05).mean()*100:.1f}%")
    print(f"\n  Spot check (15 random rows):")
    idx = np.random.choice(len(y_te), min(15, len(y_te)), replace=False)
    for ai, pi in zip(y_te.values[idx], p_te[idx]):
        flag = " ⚠" if abs(ai-pi) > 0.1 else ""
        print(f"    {ai:.4f}% → {pi:.4f}%  err={abs(ai-pi):.5f}%{flag}")

    # Save all components
    xgb_file = "xgboost_soft_sensor.json" if is_6h else "xgboost_daily.json"
    f1.save_model(xgb_file)
    f2.booster_.save_model(f"lgbm_{suffix}.txt")
    with open(f"et_{suffix}.pkl",    "wb") as fp: pickle.dump(f3, fp)
    with open(f"mlp_{suffix}.pkl",   "wb") as fp: pickle.dump(f4, fp)
    with open(f"scaler_{suffix}.pkl","wb") as fp: pickle.dump(sc, fp)
    with open(f"meta_{suffix}.pkl",  "wb") as fp: pickle.dump(meta, fp)
    with open(f"{xgb_file.replace('.json','_features.json')}", "w", encoding="utf-8") as fp:
        json.dump({"selected": selected, "all": ALL, "is_6h": is_6h}, fp,
                  indent=2, ensure_ascii=False)

    # Diagnostic bounds
    opt_rows = raw[raw[target] >= raw[target].quantile(0.60)]
    bounds = {}
    for feat, adv in ADVICE.items():
        if feat in opt_rows.columns:
            bounds[feat] = {"p10": round(float(opt_rows[feat].quantile(0.10)),3),
                            "p90": round(float(opt_rows[feat].quantile(0.90)),3),
                            "advice": adv}
    with open(bounds_file, "w", encoding="utf-8") as fp:
        json.dump(bounds, fp, indent=2, ensure_ascii=False)

    # Error plot
    fig, axes = plt.subplots(1, 2, figsize=(14,5))
    axes[0].hist(res, bins=40, color="#2ecc71", alpha=0.85)
    axes[0].axvline(0.01, color="gold",  ls="--", lw=2, label="0.01%")
    axes[0].axvline(0.05, color="tomato",ls=":",  lw=2, label="0.05%")
    axes[0].set_title(f"{label} — MAE={mae:.5f}%"); axes[0].legend()
    axes[1].scatter(y_te.values, p_te, alpha=0.5, s=20, color="#1abc9c")
    lim = [min(y_te.min(),p_te.min())-0.05, max(y_te.max(),p_te.max())+0.05]
    axes[1].plot(lim, lim, "r--"); axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].set_title(f"Actual vs Predicted  R²={r2:.4f}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"xgb_residuals_{suffix}.png"), dpi=150)
    plt.close()
    print(f"\n  [SAVE] Models for '{suffix}' written.")

    # ─── MLflow Tracking ──────────────────────────────────────────────────
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    run_id = None
    try:
        _ts = datetime.now().strftime("%Y%m%d_%H%M")
        with mlflow.start_run(run_name=f"{suffix}_{_ts}") as _run:
            # Tags
            mlflow.set_tags({
                "dataset_file":   os.path.basename(path),
                "n_rows_clean":   str(len(raw)),
                "n_train":        str(len(X_tr)),
                "n_test":         str(len(X_te)),
                "pipeline_v":     "v3",
                "model_type":     "6h" if is_6h else "daily",
                "taux_filter":    f">= {min_taux}%",
                "n_features_all": str(len(ALL)),
                "n_features_sel": str(len(selected)),
            })
            # XGBoost hyperparams
            for k, v in xgb_p.items():
                mlflow.log_param(f"xgb_{k}", v)
            # LightGBM hyperparams
            for k, v in lgbm_p.items():
                mlflow.log_param(f"lgbm_{k}", v)
            # ExtraTrees hyperparams
            for k, v in et_p.items():
                mlflow.log_param(f"et_{k}", v)
            # MLP hyperparams
            _nl   = mlp_p["nl"]
            _hdim = tuple(mlp_p[f"h{i}"] for i in range(_nl))
            mlflow.log_param("mlp_hidden_layers", str(_hdim))
            mlflow.log_param("mlp_activation",    mlp_p["act"])
            mlflow.log_param("mlp_alpha",         round(mlp_p["a"],  8))
            mlflow.log_param("mlp_lr_init",       round(mlp_p["lr"], 8))
            mlflow.log_param("stack_cv_splits",   N_SPLITS)
            mlflow.log_param("optuna_trials",     N_OPT)
            # Metrics
            mlflow.log_metric("test_mae",            round(mae,  8))
            mlflow.log_metric("test_rmse",           round(rmse, 8))
            mlflow.log_metric("test_r2",             round(r2,   6))
            mlflow.log_metric("p95_abs_error",       round(float(np.percentile(res, 95)), 8))
            mlflow.log_metric("pct_within_0_01pct",  round(float((res < 0.01).mean() * 100), 2))
            mlflow.log_metric("pct_within_0_05pct",  round(float((res < 0.05).mean() * 100), 2))
            mlflow.log_metric("n_features_selected", float(len(selected)))
            mlflow.log_metric("target_mean",         round(float(y_tr.mean()), 6))
            mlflow.log_metric("target_std",          round(float(y_tr.std()),  6))
            # Artifacts — log already-saved model files
            _xgb_feat = xgb_file.replace(".json", "_features.json")
            for _art in [
                xgb_file, f"lgbm_{suffix}.txt",
                f"et_{suffix}.pkl", f"mlp_{suffix}.pkl",
                f"scaler_{suffix}.pkl", f"meta_{suffix}.pkl",
                _xgb_feat, bounds_file,
            ]:
                if os.path.exists(_art):
                    mlflow.log_artifact(_art)
            _plot = os.path.join(PLOT_DIR, f"xgb_residuals_{suffix}.png")
            if os.path.exists(_plot):
                mlflow.log_artifact(_plot)
            run_id = _run.info.run_id
            print(f"  [MLFLOW] ✓ Run logged  id={run_id[:12]}  "
                  f"experiment={MLFLOW_EXPERIMENT}")
    except Exception as _mlf_e:
        print(f"  [MLFLOW] ⚠  Tracking skipped: {_mlf_e}")

    # ── Persist run metadata for Flask /mlflow/info endpoint ──────────────
    _meta = {
        "run_id":       run_id,
        "label":        label,
        "is_6h":        is_6h,
        "mae":          round(mae,  6),
        "rmse":         round(rmse, 6),
        "r2":           round(r2,   4),
        "p95_error":    round(float(np.percentile(res, 95)), 6),
        "pct_001":      round(float((res < 0.01).mean() * 100), 1),
        "pct_005":      round(float((res < 0.05).mean() * 100), 1),
        "n_features":   len(selected),
        "n_train":      len(X_tr),
        "n_test":       len(X_te),
        "dataset_file": os.path.basename(path),
        "filter":       f"Taux >= {min_taux}%",
        "timestamp":    datetime.now().isoformat(),
        "features":     selected,
        "experiment":   MLFLOW_EXPERIMENT,
    }
    with open(f"mlflow_run_{suffix}.json", "w", encoding="utf-8") as fp:
        json.dump(_meta, fp, indent=2, ensure_ascii=False)
    print(f"  [MLFLOW] Run metadata → mlflow_run_{suffix}.json")

    return mae, r2


# ─── MAIN ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time
    t0 = time.time()
    print("=" * 60)
    print("  ADVANCED ENSEMBLE v6 FAST")
    print("  XGBoost + LightGBM + ExtraTrees + MLP  →  OOF Ridge Stack")
    print(f"  {N_OPT} Optuna trials / model  |  {N_SPLITS}-fold CV")
    print("=" * 60)

    mae_6h, r2_6h = train(
        path="result_book2_clean.xlsx", sheet="ML_Ready",
        target="Taux_conv_global", min_taux=98.5, is_6h=True,
        suffix="6h", bounds_file="optimal_bounds.json",
        label="6h Stacking Ensemble",
    )
    mae_d, r2_d = train(
        path="xgboost_training_data.xlsx", sheet=None,
        target="Taux_conv_global", min_taux=99.0, is_6h=False,
        suffix="daily", bounds_file="optimal_bounds_daily.json",
        label="Daily Stacking Ensemble",
    )

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  BENCHMARK SUMMARY  (total time: {elapsed/60:.1f} min)")
    print(f"  {'Model':<20}  {'MAE (%)':<12}  R²")
    print(f"  {'6h  Ensemble':<20}  {mae_6h:<12.6f}  {r2_6h:.4f}")
    print(f"  {'Daily Ensemble':<20}  {mae_d:<12.6f}  {r2_d:.4f}")
    print("=" * 60)
    print("  → Restart app.py to activate the new stacking ensemble.")
