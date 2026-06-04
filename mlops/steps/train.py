"""
=============================================================================
  mlops/steps/train.py  —  ZenML Step: Optuna-tuned Stacking Ensemble
=============================================================================
Tunes XGBoost, LightGBM, ExtraTrees and MLP independently with Optuna,
then stacks them with a Non-Negative Least Squares (NNLS) meta-learner.

All MLflow logging happens here so that every trained ensemble is tracked
as a self-contained MLflow Run that ZenML's MLflow integration links back
to the pipeline run.
"""
from typing import Annotated, Any, Dict, Tuple

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb_lib
from xgboost import XGBRegressor
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED     = 42
N_OPT    = 100   # Optuna trials per model
N_SPLITS = 5     # CV folds
np.random.seed(SEED)


# ─── Individual Optuna tuners ─────────────────────────────────────────────

def _tune_xgb(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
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
            gamma            = trial.suggest_float("gam", 0.0,  0.5),
            max_bin          = trial.suggest_int("mb",  128,  512),
        )
        m = XGBRegressor(**p, tree_method="hist", random_state=SEED, verbosity=0)
        s = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT, show_progress_bar=False)
    logger.info(f"[train] XGB best CV MAE (logit space): {st.best_value:.6f}")
    return st.best_params


def _tune_lgbm(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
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
    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT, show_progress_bar=False)
    logger.info(f"[train] LGBM best CV MAE (logit space): {st.best_value:.6f}")
    return st.best_params


def _tune_et(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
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
    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2, show_progress_bar=False)
    logger.info(f"[train] ET best CV MAE (logit space): {st.best_value:.6f}")
    return st.best_params


def _tune_mlp(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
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
            )),
        ])
        s = cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        return -s.mean()
    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_OPT // 2, show_progress_bar=False)
    logger.info(f"[train] MLP best CV MAE (logit space): {st.best_value:.6f}")
    return st.best_params


# ─── NNLS Stacking builder ────────────────────────────────────────────────

def _build_stack(X_tr, y_tr, xgb_p, lgbm_p, et_p, mlp_p):
    """OOF stacking with NNLS meta-learner (mirrors advanced_ensemble_v7.py)."""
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
            n_estimators=et_p["etn"], max_depth=et_p["etd"],
            min_samples_split=et_p["etmss"], min_samples_leaf=et_p["etmls"],
            max_features=et_p["etmf"], random_state=SEED, n_jobs=-1)
        m3.fit(Xf, yf); oof[va_i, 2] = m3.predict(Xv)

        nl   = mlp_p["nl"]
        hdim = tuple(mlp_p[f"h{i}"] for i in range(nl))
        m4   = MLPRegressor(hidden_layer_sizes=hdim, activation=mlp_p["act"],
                            alpha=mlp_p["a"], learning_rate_init=mlp_p["lr"],
                            max_iter=600, early_stopping=True, random_state=SEED)
        m4.fit(Xfs, yf); oof[va_i, 3] = m4.predict(Xvs)

        fold_mae = mean_absolute_error(y_tr.values[va_i], oof[va_i].mean(axis=1))
        logger.info(f"[train] Fold {fi+1} avg-4 OOF MAE (logit): {fold_mae:.6f}")

    # NNLS meta — non-negative weights, no regularization needed
    oof_sc         = StandardScaler().fit(oof)
    oof_s          = oof_sc.transform(oof)
    coefs, _       = nnls(np.column_stack([oof_s, np.ones(n)]), y_tr.values)

    # Zero-out models contributing < 5%
    W_MIN = 0.05
    coefs[:4] = np.where(coefs[:4] >= W_MIN, coefs[:4], 0.0)

    # Retrain on full training set
    f1 = XGBRegressor(**xgb_p, tree_method="hist", random_state=SEED, verbosity=0)
    f1.fit(X_tr, y_tr)
    f2 = lgb_lib.LGBMRegressor(**lgbm_p, random_state=SEED, verbosity=-1)
    f2.fit(X_tr, y_tr)
    f3 = ExtraTreesRegressor(
        n_estimators=et_p["etn"], max_depth=et_p["etd"],
        min_samples_split=et_p["etmss"], min_samples_leaf=et_p["etmls"],
        max_features=et_p["etmf"], random_state=SEED, n_jobs=-1)
    f3.fit(X_tr, y_tr)
    nl   = mlp_p["nl"]; hdim = tuple(mlp_p[f"h{i}"] for i in range(nl))
    f4   = MLPRegressor(hidden_layer_sizes=hdim, activation=mlp_p["act"],
                        alpha=mlp_p["a"], learning_rate_init=mlp_p["lr"],
                        max_iter=600, early_stopping=True, random_state=SEED)
    f4.fit(sc.transform(X_tr.values), y_tr.values)

    # Ridge-compatible meta for app.py
    # FIX: Train Ridge on the OOF matrix (leakage-free) instead of S_tr.
    # This ensures Ridge learns to blend models based on their true
    # out-of-sample behaviour — matching the stacking diagram exactly.
    # S_tr is retained for diagnostics only (not used for Ridge training).
    Xs_tr   = sc.transform(X_tr.values)
    p1_tr   = f1.predict(X_tr)
    p2_tr   = f2.booster_.predict(X_tr.values)
    p3_tr   = f3.predict(X_tr)
    p4_tr   = f4.predict(Xs_tr)
    S_tr    = np.column_stack([p1_tr, p2_tr, p3_tr, p4_tr])  # diagnostic only
    meta_compat = make_pipeline(StandardScaler(), Ridge(alpha=0.01))
    meta_compat.fit(oof, y_tr.values)  # OOF matrix — no data leakage

    return f1, f2, f3, f4, sc, (coefs, oof_sc), meta_compat


# ─── ZenML Step ──────────────────────────────────────────────────────────

@step(experiment_tracker="mlflow_tracker")
def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_suffix: str,
    mlflow_experiment: str,
) -> Tuple[
    Annotated[Any, "base_xgb"],
    Annotated[Any, "base_lgbm"],
    Annotated[Any, "base_et"],
    Annotated[Any, "base_mlp"],
    Annotated[Any, "scaler"],
    Annotated[Any, "meta_nnls_info"],
    Annotated[Any, "meta_ridge"],
    Annotated[dict, "hyperparams"],
]:
    """
    Tune four base estimators with Optuna and build an NNLS stacking ensemble.
    All parameters and CV metrics are logged to the active MLflow run that
    ZenML creates automatically via the 'mlflow_tracker' experiment tracker.

    Args:
        X_train:           Preprocessed, pruned feature matrix.
        y_train:           (Possibly logit-transformed) target vector.
        model_suffix:      '6h' or 'daily' — used for MLflow tags.
        mlflow_experiment: MLflow experiment name.

    Returns:
        All fitted model objects, the scaler, NNLS meta info, and a Ridge
        meta pipeline for app.py compatibility.
    """
    mlflow.set_experiment(mlflow_experiment)

    logger.info(f"[train] Tuning XGBoost ({N_OPT} trials)...")
    xgb_p = _tune_xgb(X_train, y_train)

    logger.info(f"[train] Tuning LightGBM ({N_OPT} trials)...")
    lgbm_p = _tune_lgbm(X_train, y_train)

    logger.info(f"[train] Tuning ExtraTrees ({N_OPT//2} trials)...")
    et_p = _tune_et(X_train, y_train)

    logger.info(f"[train] Tuning MLP ({N_OPT//2} trials)...")
    mlp_p = _tune_mlp(X_train, y_train)

    logger.info("[train] Building OOF stacking ensemble...")
    f1, f2, f3, f4, sc, meta_info, meta_ridge = _build_stack(
        X_train, y_train, xgb_p, lgbm_p, et_p, mlp_p
    )

    # ── Log all hyperparameters to the active MLflow run ─────────────────
    for k, v in xgb_p.items():  mlflow.log_param(f"xgb_{k}", v)
    for k, v in lgbm_p.items(): mlflow.log_param(f"lgbm_{k}", v)
    for k, v in et_p.items():   mlflow.log_param(f"et_{k}", v)
    mlflow.log_param("n_opt_trials", N_OPT)
    mlflow.log_param("n_cv_folds",   N_SPLITS)
    mlflow.log_param("model_suffix", model_suffix)
    mlflow.set_tag("version", "v7")
    mlflow.set_tag("model_type", model_suffix)

    logger.info("[train] All base models trained and hyperparams logged to MLflow.")

    hyperparams = {"xgb": xgb_p, "lgbm": lgbm_p, "et": et_p, "mlp": mlp_p}
    return f1, f2, f3, f4, sc, meta_info, meta_ridge, hyperparams
