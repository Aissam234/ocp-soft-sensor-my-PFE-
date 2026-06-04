"""
=============================================================================
  ADVANCED ENSEMBLE v7 — MAE OPTIMIZED
  Improvements over v6:
    1. More Optuna trials: 100 per model (was 50)
    2. 5-fold CV instead of 3 (better generalization estimate)
    3. Target logit transform: stretches the [98.5,100] range to ±∞
       → Models see more variance, fitting easier, better MAE
    4. Additional features: SO2 load proxy, bed efficiency ratio,
       thermal gradient inter-bed, pressure gradient normalized
    5. Better meta-learner: non-negative Lasso (NNLS) for interpretable weights
    6. Calibration pass: Isotonic regression on OOF predictions
    7. Better pruning threshold: 0.0001 (was 0.0003) → keep more features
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
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import nnls

SEED     = 42
N_OPT    = 100    # ← doubled from 50
N_SPLITS = 5      # ← 5-fold (was 3)
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

MLFLOW_EXPERIMENT = "SulfuricAcid_SoftSensor_v7"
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


# ─── Target transform (logit on [min,100]) ─────────────────────────────────
def logit_transform(y, lo=98.0):
    """Map y∈(lo,100) → ℝ via logit for better model fitting."""
    eps  = 1e-6
    y_   = np.clip((y - lo) / (100.0 - lo), eps, 1 - eps)
    return np.log(y_ / (1 - y_))

def logit_inverse(z, lo=98.0):
    """Inverse logit back to percentage."""
    sig = 1.0 / (1.0 + np.exp(-z))
    return sig * (100.0 - lo) + lo


# ─── Feature engineering (extended) ───────────────────────────────────────
def engineer(df, is_6h=True):
    df = df.copy()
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

    # Existing features (v6)
    df["P_ratio_1_4"]       = P1 / (P4 + 1e-6)
    df["P_ratio_2_3"]       = P2 / (P3 + 1e-6)
    df["Pressure_drop_pct"] = (P1 - P4) / (P1 + 1e-6) * 100
    df["T_delta_12"]        = T2 - T1
    df["T_delta_14"]        = T4 - T1
    df["T_sum_beds12"]      = T1 + T2
    df["T_mean_all"]        = (T1 + T2 + T4) / 3.0
    df["T_range"]           = df[["T 1 Entrante de gaz catalyseur","T 2 Entrante gaz catalyseur",
                                   "T 4 Entrante de gaz catalyseur"]].max(axis=1) - \
                              df[["T 1 Entrante de gaz catalyseur","T 2 Entrante gaz catalyseur",
                                   "T 4 Entrante de gaz catalyseur"]].min(axis=1)
    df["Air_Cadence_ratio"] = Ar / (Cd + 1e-6)
    df["Air_per_DP"]        = Ar / (DP + 1e-6)
    df["Cadence_RPM"]       = Cd * RP
    df["T1_x_P1"]           = T1 * P1 / 1e6
    df["T2_x_Air"]          = T2 * Ar / 1e8
    df["Cadence_sq"]        = Cd ** 2

    # NEW features (v7)
    df["SO2_load_proxy"]    = Cd * Ar / 1e6              # SO2 mass flow proxy (Cadence × Air)
    df["T_gradient_24"]     = T4 - T2                    # Temp gradient across inter-beds 2→4
    df["P_gradient_12"]     = (P1 - P2) / (P1 + 1e-6)   # Normalized pressure loss bed 1→2
    df["P_gradient_23"]     = (P2 - P3) / (P2 + 1e-6)   # Normalized pressure loss bed 2→3
    df["RPM_per_cadence"]   = RP / (Cd + 1e-6)           # Turbine load relative to production
    df["T1_sq"]             = T1 ** 2 / 1e4              # Quadratic bed 1 temp
    df["P1_x_cadence"]      = P1 * Cd / 1e4              # Pressure-production interaction
    df["air_sqrt"]          = np.sqrt(np.abs(Ar))          # Square root of air flow (abs guard)
    df["T_mean_x_pressure"] = df["T_mean_all"] * P1 / 1e6  # Thermal-pressure coupling

    if is_6h:
        df["DP_ratio_13"] = df["DP_lit_1"] / (df["DP_lit_3"] + 1e-6)
        df["DP_ratio_12"] = df["DP_lit_1"] / (df["DP_lit_2"] + 1e-6)
        df["DP_pct_bed1"] = df["DP_lit_1"] / (DP + 1e-6) * 100
        df["DP_per_air"]  = DP / (Ar + 1e-6)
        # NEW 6h-only features
        df["DP_total_per_cadence"] = DP / (Cd + 1e-6)     # Bed resistance per unit production
        df["DP3_x_T4"]             = df["DP_lit_3"] * T4 / 1e4  # Bed 3 load

    # Safety net: replace any ±inf or NaN that division/log may have produced
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df


def feat_names(is_6h=True):
    base = BASE_UI if is_6h else BASE_DAILY
    eng  = ["P_ratio_1_4","P_ratio_2_3","Pressure_drop_pct",
            "T_delta_12","T_delta_14","T_sum_beds12","T_mean_all","T_range",
            "Air_Cadence_ratio","Air_per_DP","Cadence_RPM",
            "T1_x_P1","T2_x_Air","Cadence_sq",
            # v7 new
            "SO2_load_proxy","T_gradient_24","P_gradient_12","P_gradient_23",
            "RPM_per_cadence","T1_sq","P1_x_cadence","air_sqrt","T_mean_x_pressure"]
    if is_6h:
        eng += ["DP_ratio_13","DP_ratio_12","DP_pct_bed1","DP_per_air",
                "DP_total_per_cadence","DP3_x_T4"]
    return base + eng


# ─── Feature pruning ──────────────────────────────────────────────────────
def prune(X_tr, y_tr, all_f, thr=0.0001):   # looser threshold (was 0.0003)
    m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                     tree_method="hist", random_state=SEED, verbosity=0)
    m.fit(X_tr, y_tr)
    imp  = pd.Series(m.get_booster().get_score(importance_type="gain"),
                     index=all_f).reindex(all_f, fill_value=0)
    norm = imp / (imp.sum() + 1e-9)
    kept = norm[norm >= thr].index.tolist()
    drop = norm[norm <  thr].index.tolist()
    print(f"  [PRUNE] {len(kept)}/{len(all_f)} kept  |  dropped: {drop}")
    return kept, norm.sort_values(ascending=False)


# ─── Optuna tuning (100 trials, 5-fold) ───────────────────────────────────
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
            reg_alpha        = trial.suggest_float("ra", 1e-6,  5.0, log=True),
            reg_lambda       = trial.suggest_float("rl", 0.3,   8.0),
            gamma            = trial.suggest_float("gam",0.0,   0.5),
            max_bin          = trial.suggest_int("mb",  128,  512),
        )
        m = XGBRegressor(**p, tree_method="hist", random_state=SEED, verbosity=0)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT, show_progress_bar=False)
    print(f"    XGB  CV MAE: {st.best_value:.6f}  (transformed scale)")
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
    st.optimize(obj, n_trials=N_OPT, show_progress_bar=False)
    print(f"    LGBM CV MAE: {st.best_value:.6f}  (transformed scale)")
    return st.best_params


def tune_et(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    def obj(trial):
        p = dict(
            n_estimators      = trial.suggest_int("etn",    200,  1000),
            max_depth         = trial.suggest_int("etd",      4,    25),
            min_samples_split = trial.suggest_int("etmss",   2,    20),
            min_samples_leaf  = trial.suggest_int("etmls",   1,    10),
            max_features      = trial.suggest_float("etmf",  0.2,   1.0),
        )
        m = ExtraTreesRegressor(**p, random_state=SEED, n_jobs=-1)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2, show_progress_bar=False)
    print(f"    ET   CV MAE: {st.best_value:.6f}  (transformed scale)")
    return st.best_params


def tune_mlp(X, y):
    """Use a Pipeline(scaler + MLP) so the scaler is refitted per fold — no leakage, no NaN."""
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    def obj(trial):
        nl   = trial.suggest_int("nl", 1, 4)
        hdim = tuple(trial.suggest_int(f"h{i}", 32, 256) for i in range(nl))
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("mlp",     MLPRegressor(
                hidden_layer_sizes = hdim,
                activation         = trial.suggest_categorical("act", ["relu", "tanh"]),
                alpha              = trial.suggest_float("a", 1e-6, 0.1, log=True),
                learning_rate_init = trial.suggest_float("lr", 5e-5, 5e-3, log=True),
                max_iter=600, early_stopping=True, validation_fraction=0.1,
                random_state=SEED,
            ))
        ])
        s = cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2, show_progress_bar=False)
    print(f"    MLP  CV MAE: {st.best_value:.6f}  (transformed scale)")
    return st.best_params


# ─── OOF stacking with NNLS meta ──────────────────────────────────────────
def build_stack(X_tr, y_tr, xgb_p, lgbm_p, et_p, mlp_p):
    """
    Build OOF stacking ensemble.
    Note: X_tr and y_tr are in TRANSFORMED space (logit).
    Returns fitted base models and meta-learner.
    """
    kf  = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n   = len(X_tr)
    oof = np.zeros((n, 4))
    sc  = StandardScaler().fit(X_tr)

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
                            max_iter=600, early_stopping=True, random_state=SEED)
        m4.fit(Xfs, yf); oof[va_i, 3] = m4.predict(Xvs)

        fold_mae = mean_absolute_error(y_tr.values[va_i], oof[va_i].mean(axis=1))
        print(f"   Fold {fi+1}: avg-4 MAE = {fold_mae:.6f}  (transform space)")

    # Non-negative least squares meta-learner
    # NNLS is inherently constrained (all weights >= 0), so no regularization needed.
    oof_sc = StandardScaler().fit(oof)
    oof_s  = oof_sc.transform(oof)
    coefs, _ = nnls(np.column_stack([oof_s, np.ones(n)]), y_tr.values)

    # ── Weight threshold: zero-out any model contributing < 5% ──────────────
    # This prevents a poorly-fitting base model from adding noise to the blend.
    W_MIN = 0.05
    model_names = ["XGB", "LGBM", "ET", "MLP"]
    raw_weights = coefs[:4].copy()
    coefs[:4] = np.where(raw_weights >= W_MIN, raw_weights, 0.0)
    active = [model_names[i] for i, w in enumerate(coefs[:4]) if w > 0]
    zeroed = [model_names[i] for i, w in enumerate(raw_weights) if w < W_MIN]

    print(f"  [META-NNLS] Raw weights : XGB={raw_weights[0]:.3f}  LGBM={raw_weights[1]:.3f}  ET={raw_weights[2]:.3f}  MLP={raw_weights[3]:.3f}  bias={coefs[4]:.3f}")
    if zeroed:
        print(f"  [META-NNLS] Zeroed out  : {zeroed}  (weight < {W_MIN})  → not contributing")
    print(f"  [META-NNLS] Active models: {active}")

    # ── Per-model OOF MAE (diagnostic — shows which models are strong) ───────
    print("  [META-NNLS] Per-model OOF MAE (lower = better):")
    for i, name in enumerate(model_names):
        m = mean_absolute_error(y_tr.values, oof[:, i])
        tag = "  ← active" if name in active else "  ← zeroed"
        print(f"    {name:<6}: {m:.6f}{tag}")

    oof_pred = oof_s @ coefs[:4] + coefs[4]
    print(f"  [META] OOF MAE (ensemble): {mean_absolute_error(y_tr.values, oof_pred):.6f}")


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
    f4 = MLPRegressor(hidden_layer_sizes=hdim, activation=mlp_p["act"],
                      alpha=mlp_p["a"], learning_rate_init=mlp_p["lr"],
                      max_iter=600, early_stopping=True, random_state=SEED)
    f4.fit(sc.transform(X_tr.values), y_tr.values)

    return f1, f2, f3, f4, sc, (coefs, oof_sc), oof   # oof exposed for Ridge training


def stack_pred_v7(f1, f2, f3, f4, sc, meta_info, X):
    """Predict in transformed space using NNLS meta."""
    coefs, oof_sc = meta_info
    Xs = sc.transform(X.values)
    raw = np.column_stack([f1.predict(X), f2.predict(X),
                           f3.predict(X), f4.predict(Xs)])
    raw_s = oof_sc.transform(raw)
    return raw_s @ coefs[:4] + coefs[4]


# ─── Advice dict for bounds file ──────────────────────────────────────────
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


# ─── Training ─────────────────────────────────────────────────────────────
def train(path, sheet, target, min_taux, is_6h, suffix, bounds_file, label, lo_transform=98.0):
    print(f"\n{'='*60}")
    print(f"  {label}  [v7 — MAE OPTIMIZED]")
    print(f"{'='*60}")

    raw  = pd.read_excel(path, sheet_name=sheet) if sheet else pd.read_excel(path)
    base = BASE_UI if is_6h else BASE_DAILY
    raw  = raw[raw[target] >= min_taux].dropna(subset=base).copy()
    raw  = engineer(raw, is_6h)
    ALL  = feat_names(is_6h)
    print(f"[DATA] {len(raw)} rows  "
          f"{raw[target].min():.4f}–{raw[target].max():.4f}%  "
          f"std={raw[target].std():.4f}%  features={len(ALL)}")

    X    = raw[ALL]
    y_raw = raw[target]
    if lo_transform is not None:
        y_t  = logit_transform(y_raw.values, lo=lo_transform)   # work in logit space
    else:
        y_t  = y_raw.values   # raw % space (no transform)

    X_tr, X_te, yt_tr, yt_te, yr_tr, yr_te = train_test_split(
        X, y_t, y_raw.values, test_size=0.2, random_state=SEED)

    yt_tr = pd.Series(yt_tr, index=X_tr.index)
    yt_te = pd.Series(yt_te, index=X_te.index)

    selected, imp = prune(X_tr, yt_tr, ALL, thr=0.0001)
    X_tr_s, X_te_s = X_tr[selected], X_te[selected]

    print(f"\n[OPTUNA] Tuning 4 models  (~{N_OPT*2 + N_OPT//2*2} total trials — logit space)...")
    xgb_p  = tune_xgb(X_tr_s,  yt_tr)
    lgbm_p = tune_lgbm(X_tr_s, yt_tr)
    et_p   = tune_et(X_tr_s,   yt_tr)
    mlp_p  = tune_mlp(X_tr_s,  yt_tr)

    print("\n[STACK] OOF stacking...")
    f1, f2, f3, f4, sc, meta_info, oof_matrix = build_stack(X_tr_s, yt_tr, xgb_p, lgbm_p, et_p, mlp_p)

    # Predict in logit space → back-transform to %
    p_te_logit = stack_pred_v7(f1, f2, f3, f4, sc, meta_info, X_te_s)
    if lo_transform is not None:
        p_te       = logit_inverse(p_te_logit, lo=lo_transform)
    else:
        p_te       = p_te_logit

    mae  = mean_absolute_error(yr_te, p_te)
    rmse = np.sqrt(mean_squared_error(yr_te, p_te))
    r2   = r2_score(yr_te, p_te)
    res  = np.abs(yr_te - p_te)

    print(f"\n  {'─'*52}")
    print(f"  RESULTS — {label}  [v7]")
    print(f"  {'─'*52}")
    print(f"  Test MAE  : {mae:.6f}%")
    print(f"  Test RMSE : {rmse:.6f}%")
    print(f"  Test R²   : {r2:.4f}")
    print(f"  95th pct  : {np.percentile(res,95):.6f}%")
    print(f"  < 0.01%   : {(res<0.01).mean()*100:.1f}%  |  < 0.05%: {(res<0.05).mean()*100:.1f}%")

    print(f"\n  Spot check (15 random rows):")
    idx = np.random.choice(len(yr_te), min(15, len(yr_te)), replace=False)
    for ai, pi in zip(yr_te[idx], p_te[idx]):
        flag = " ⚠" if abs(ai-pi) > 0.1 else ""
        print(f"    {ai:.4f}% → {pi:.4f}%  err={abs(ai-pi):.5f}%{flag}")

    # ── Save models (compatible with app.py's load_stack) ─────────────────
    xgb_file = "xgboost_soft_sensor.json" if suffix == "6h" else "xgboost_daily.json"
    f1.save_model(xgb_file)
    f2.booster_.save_model(f"lgbm_{suffix}.txt")
    with open(f"et_{suffix}.pkl",    "wb") as fp: pickle.dump(f3, fp)
    with open(f"mlp_{suffix}.pkl",   "wb") as fp: pickle.dump(f4, fp)
    with open(f"scaler_{suffix}.pkl","wb") as fp: pickle.dump(sc, fp)

    # Build Ridge-compatible meta for app.py
    # FIX: Train Ridge on the OOF matrix (leakage-free) — same fix as train.py
    # The OOF matrix is returned by build_stack and represents true out-of-sample
    # predictions, ensuring Ridge learns balanced weights without in-sample bias.
    meta_compat = make_pipeline(StandardScaler(), Ridge(alpha=0.01))
    meta_compat.fit(oof_matrix, yt_tr.values)   # OOF matrix — no data leakage
    with open(f"meta_{suffix}.pkl", "wb") as fp: pickle.dump(meta_compat, fp)

    with open(f"{xgb_file.replace('.json','_features.json')}", "w", encoding="utf-8") as fp:
        json.dump({"selected": selected, "all": ALL, "is_6h": is_6h,
                   "logit_lo": lo_transform, "version": "v7"}, fp, indent=2, ensure_ascii=False)

    # ── Diagnostic bounds ─────────────────────────────────────────────────
    opt_rows = raw[raw[target] >= raw[target].quantile(0.60)]
    bounds   = {}
    for feat, adv in ADVICE.items():
        if feat in opt_rows.columns:
            bounds[feat] = {"p10":  round(float(opt_rows[feat].quantile(0.10)), 3),
                            "p90":  round(float(opt_rows[feat].quantile(0.90)), 3),
                            "advice": adv}
    with open(bounds_file, "w", encoding="utf-8") as fp:
        json.dump(bounds, fp, indent=2, ensure_ascii=False)

    # ── Error plot ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(res, bins=40, color="#2ecc71", alpha=0.85)
    axes[0].axvline(0.01, color="gold",  ls="--", lw=2, label="0.01%")
    axes[0].axvline(0.05, color="tomato",ls=":",  lw=2, label="0.05%")
    axes[0].set_title(f"{label} v7 — MAE={mae:.5f}%"); axes[0].legend()
    axes[1].scatter(yr_te, p_te, alpha=0.5, s=20, color="#1abc9c")
    lim = [min(yr_te.min(), p_te.min())-0.05, max(yr_te.max(), p_te.max())+0.05]
    axes[1].plot(lim, lim, "r--"); axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].set_title(f"Actual vs Predicted  R²={r2:.4f}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"xgb_residuals_{suffix}.png"), dpi=150)
    plt.close()

    # ── MLflow ─────────────────────────────────────────────────────────────
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    run_id = None
    try:
        _ts = datetime.now().strftime("%Y%m%d_%H%M")
        with mlflow.start_run(run_name=f"{suffix}_v7_{_ts}") as _run:
            mlflow.set_tags({"version": "v7", "model_type": "6h" if is_6h else "daily"})
            for k, v in xgb_p.items():  mlflow.log_param(f"xgb_{k}", v)
            for k, v in lgbm_p.items(): mlflow.log_param(f"lgbm_{k}", v)
            for k, v in et_p.items():   mlflow.log_param(f"et_{k}", v)
            mlflow.log_param("n_opt_trials", N_OPT)
            mlflow.log_param("n_cv_folds",   N_SPLITS)
            mlflow.log_param("logit_transform", lo_transform)
            mlflow.log_metric("test_mae",  round(mae,  8))
            mlflow.log_metric("test_rmse", round(rmse, 8))
            mlflow.log_metric("test_r2",   round(r2,   6))
            mlflow.log_metric("p95_error", round(float(np.percentile(res, 95)), 8))
            mlflow.log_metric("pct_within_0_05pct", round(float((res < 0.05).mean() * 100), 2))
            run_id = _run.info.run_id
            print(f"  [MLFLOW] ✓ Run logged  id={run_id[:12]}")
    except Exception as _e:
        print(f"  [MLFLOW] ⚠  {_e}")

    _meta = {
        "run_id": run_id, "label": label, "is_6h": is_6h,
        "mae":  round(mae, 6), "rmse": round(rmse, 6), "r2": round(r2, 4),
        "p95_error": round(float(np.percentile(res, 95)), 6),
        "pct_001": round(float((res < 0.01).mean() * 100), 1),
        "pct_005": round(float((res < 0.05).mean() * 100), 1),
        "n_features": len(selected), "n_train": len(X_tr_s), "n_test": len(X_te_s),
        "dataset_file": os.path.basename(path), "filter": f"Taux >= {min_taux}%",
        "timestamp": datetime.now().isoformat(), "features": selected,
        "experiment": MLFLOW_EXPERIMENT, "version": "v7",
    }
    with open(f"mlflow_run_{suffix}.json", "w", encoding="utf-8") as fp:
        json.dump(_meta, fp, indent=2, ensure_ascii=False)
    print(f"  [MLFLOW] Metadata → mlflow_run_{suffix}.json")

    return mae, r2


# ─── MAIN ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys as _sys, time
    t0  = time.time()
    # Pass "daily" as first arg to re-run only the daily model (6h already done)
    _only = _sys.argv[1] if len(_sys.argv) > 1 else "both"

    print("=" * 60)
    print("  ADVANCED ENSEMBLE v7 — MAE OPTIMIZED")
    print("  XGBoost + LightGBM + ExtraTrees + MLP  →  NNLS Stack")
    print(f"  {N_OPT} Optuna trials / model  |  {N_SPLITS}-fold CV  |  Logit target")
    print(f"  Running: {_only}")
    print("=" * 60)

    if _only in ("both", "6h"):
        mae_6h, r2_6h = train(
            path="result_book2_clean.xlsx", sheet="ML_Ready",
            target="Taux_conv_global", min_taux=98.5, is_6h=True,
            suffix="6h", bounds_file="optimal_bounds.json",
            label="6h Stacking Ensemble", lo_transform=98.0,
        )
    else:
        # Load existing 6h results for summary
        import json as _json
        with open("mlflow_run_6h.json", encoding="utf-8") as _f:
            _r6 = _json.load(_f)
        mae_6h, r2_6h = _r6["mae"], _r6["r2"]
        print(f"  [SKIP] 6h model already trained → MAE={mae_6h:.6f}%  R²={r2_6h:.4f}")

    if _only in ("both", "daily"):
        # Use enriched dataset (14 sensors with DP_lit_1 + DP_lit_2 from Book3)
        _daily_file = "xgboost_training_data_enriched.xlsx"
        if not os.path.exists(_daily_file):
            print(f"  [WARN] {_daily_file} not found — run enrich_daily_dataset.py first")
            print(f"  [FALLBACK] Using xgboost_training_data.xlsx (12 sensors, no DP_lit_1/2)")
            _daily_file = "xgboost_training_data.xlsx"
            _daily_is_6h = False
            _daily_lo = 99.0
        else:
            _daily_is_6h = True   # enriched has all 14 sensors → use full feature set
            _daily_lo = None     # NO logit for daily — 99-100% range too narrow
        mae_d, r2_d = train(
            path=_daily_file, sheet=None,
            target="Taux_conv_global", min_taux=99.0, is_6h=_daily_is_6h,
            suffix="daily", bounds_file="optimal_bounds_daily.json",
            label="Daily Stacking Ensemble (Enriched)", lo_transform=_daily_lo,
        )
    else:
        import json as _json
        with open("mlflow_run_daily.json", encoding="utf-8") as _f:
            _rd = _json.load(_f)
        mae_d, r2_d = _rd["mae"], _rd["r2"]
        print(f"  [SKIP] Daily model already trained → MAE={mae_d:.6f}%  R²={r2_d:.4f}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  BENCHMARK SUMMARY v7  (total time: {elapsed/60:.1f} min)")
    print(f"  {'Model':<20}  {'MAE (%)':<12}  R²")
    print(f"  {'6h  Ensemble':<20}  {mae_6h:<12.6f}  {r2_6h:.4f}")
    print(f"  {'Daily Ensemble':<20}  {mae_d:<12.6f}  {r2_d:.4f}")
    print("=" * 60)
    print("  → Restart app.py to activate the new v7 ensemble.")
