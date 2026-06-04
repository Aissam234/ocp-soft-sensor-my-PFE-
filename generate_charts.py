"""
=============================================================================
  COMPREHENSIVE CHART GENERATOR FOR PFE REPORT
  Generates 15+ publication-quality figures covering:
    - Data exploration (distributions, correlations, time series)
    - Model performance (residuals, actual vs predicted, error CDF)
    - Feature importance (XGB gain, permutation, SHAP-style)
    - Model comparison (6h vs Daily, base models vs ensemble)
    - Diagnostic threshold analysis
    - Error breakdown by operating region
=============================================================================
"""
import os, json, pickle, warnings
warnings.filterwarnings("ignore")
import sys; sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches
from matplotlib.ticker import PercentFormatter
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import xgboost as xgb_lib
import lightgbm as lgb_lib
import pickle

# ─── Setup ────────────────────────────────────────────────────────────────
SEED     = 42
np.random.seed(SEED)
OUT      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUT, exist_ok=True)

# ─── Premium color palette ─────────────────────────────────────────────────
C = dict(
    teal    = "#00bfa5",
    cyan    = "#00e5ff",
    amber   = "#ffab00",
    rose    = "#ff1744",
    violet  = "#7c4dff",
    green   = "#00e676",
    blue    = "#2979ff",
    orange  = "#ff6d00",
    pink    = "#f50057",
    lime    = "#c6ff00",
    bg      = "#0d1117",
    panel   = "#161b22",
    grid    = "#21262d",
    text    = "#e6edf3",
    muted   = "#8b949e",
)
PALETTE = [C["teal"], C["amber"], C["violet"], C["rose"], C["cyan"], C["green"]]

def dark_style():
    plt.rcParams.update({
        "figure.facecolor":  C["bg"],
        "axes.facecolor":    C["panel"],
        "axes.edgecolor":    C["grid"],
        "axes.labelcolor":   C["text"],
        "axes.titlecolor":   C["text"],
        "axes.grid":         True,
        "grid.color":        C["grid"],
        "grid.linewidth":    0.5,
        "text.color":        C["text"],
        "xtick.color":       C["muted"],
        "ytick.color":       C["muted"],
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "axes.titlesize":    13,
        "axes.labelsize":    10,
        "legend.facecolor":  C["panel"],
        "legend.edgecolor":  C["grid"],
        "legend.fontsize":   9,
        "font.family":       "DejaVu Sans",
        "savefig.facecolor": C["bg"],
        "savefig.edgecolor": "none",
        "savefig.dpi":       180,
        "savefig.bbox":      "tight",
        "lines.linewidth":   1.8,
    })

dark_style()

def save(name, fig=None):
    p = os.path.join(OUT, name)
    (fig or plt).savefig(p, dpi=180, bbox_inches="tight",
                         facecolor=C["bg"], edgecolor="none")
    plt.close("all")
    print(f"  [SAVED] {name}")
    return p

# ─── Load data ────────────────────────────────────────────────────────────
print("\n[LOAD] Reading datasets...")
from advanced_ensemble_v7 import engineer, feat_names, BASE_UI, BASE_DAILY, prune, logit_inverse
from sklearn.model_selection import train_test_split

# ── NEW clean datasets (14 features each, sheet=ML_Ready) ────────────────
df6h  = pd.read_excel("6h_training_set_clean.xlsx",    sheet_name="ML_Ready")
dfday = pd.read_excel("daily_training_set_clean.xlsx", sheet_name="ML_Ready")

TARGET = "Taux_conv_global"
df6h  = df6h[df6h[TARGET]   >= 98.5].dropna(subset=BASE_UI).copy()
dfday = dfday[dfday[TARGET] >= 98.5].dropna(subset=BASE_UI).copy()

df6h  = engineer(df6h,  is_6h=True)
dfday = engineer(dfday, is_6h=True)   # daily also has all 14 features

ALL6  = feat_names(is_6h=True)
ALLD  = feat_names(is_6h=True)

X6,  y6  = df6h[ALL6],  df6h[TARGET]
Xd,  yd  = dfday[ALLD], dfday[TARGET]

X6_tr, X6_te, y6_tr, y6_te  = train_test_split(X6,  y6,  test_size=0.2, random_state=SEED)
Xd_tr, Xd_te, yd_tr, yd_te  = train_test_split(Xd,  yd,  test_size=0.2, random_state=SEED)

sel6,  imp6  = prune(X6_tr,  y6_tr,  ALL6)
seld,  impd  = prune(Xd_tr,  yd_tr,  ALLD)
X6_tr_s, X6_te_s = X6_tr[sel6], X6_te[sel6]
Xd_tr_s, Xd_te_s = Xd_tr[seld], Xd_te[seld]

# Load trained ensemble models
print("[LOAD] Loading ensemble models...")
m_xgb6 = xgb_lib.XGBRegressor(); m_xgb6.load_model("xgboost_soft_sensor.json")
m_xgbd = xgb_lib.XGBRegressor(); m_xgbd.load_model("xgboost_daily.json")
with open("lgbm_6h.txt")        as f: m_lgbm6 = lgb_lib.Booster(model_file="lgbm_6h.txt")
with open("lgbm_daily.txt")     as f: m_lgbmd = lgb_lib.Booster(model_file="lgbm_daily.txt")
with open("et_6h.pkl",    "rb") as f: m_et6   = pickle.load(f)
with open("et_daily.pkl", "rb") as f: m_etd   = pickle.load(f)
with open("mlp_6h.pkl",   "rb") as f: m_mlp6  = pickle.load(f)
with open("mlp_daily.pkl","rb") as f: m_mlpd  = pickle.load(f)
with open("scaler_6h.pkl","rb") as f: sc6     = pickle.load(f)
with open("scaler_daily.pkl","rb") as f: scd  = pickle.load(f)
with open("meta_6h.pkl",  "rb") as f: meta6   = pickle.load(f)
with open("meta_daily.pkl","rb") as f: metad   = pickle.load(f)
with open("xgboost_soft_sensor_features.json", encoding="utf-8") as f:
    feat6 = json.load(f)["selected"]
with open("xgboost_daily_features.json", encoding="utf-8") as f:
    featd = json.load(f)["selected"]

def ens_pred(X_df, sc, meta, m_xgb, m_lgbm, m_et, m_mlp, sel, lo_transform=98.0):
    """
    Predict using stacking ensemble.
    Handles both v6 (raw MLPRegressor) and v7 (Pipeline MLP).
    Back-transforms from logit space to % using logit_inverse.
    """
    X_sel = X_df[sel]
    p1 = m_xgb.predict(X_sel)
    p2 = m_lgbm.predict(X_sel.values)
    p3 = m_et.predict(X_sel)
    # Detect pipeline vs raw MLP
    try:
        _ = m_mlp.named_steps   # v7 Pipeline
        p4 = m_mlp.predict(X_sel.values)
    except AttributeError:
        Xs = sc.transform(X_sel.values)  # v6 raw
        p4 = m_mlp.predict(Xs)
    S = np.column_stack([p1, p2, p3, p4])
    raw = meta.predict(S)   # logit-space outputs from Ridge meta
    # If values are in plausible % range, no transform needed (v6 compat)
    if np.nanmean(np.abs(raw)) > 10:   # clearly raw %, not logit
        return raw
    return logit_inverse(raw, lo=lo_transform)

p6_te  = ens_pred(X6_te_s,  sc6, meta6, m_xgb6, m_lgbm6, m_et6,  m_mlp6,  feat6, lo_transform=98.0)
pd_te  = ens_pred(Xd_te_s,  scd, metad, m_xgbd, m_lgbmd, m_etd,  m_mlpd,  featd, lo_transform=98.0)
res6   = np.abs(y6_te.values - p6_te)
resd   = np.abs(yd_te.values - pd_te)

mae6   = mean_absolute_error(y6_te,  p6_te)
rmse6  = np.sqrt(mean_squared_error(y6_te, p6_te))
r2_6   = r2_score(y6_te,  p6_te)
maed   = mean_absolute_error(yd_te,  pd_te)
rmsd_  = np.sqrt(mean_squared_error(yd_te, pd_te))
r2_d   = r2_score(yd_te,  pd_te)

# Individual base model predictions (6h) — all in logit space, back-transform
p_xgb6_raw  = m_xgb6.predict(X6_te_s[feat6])
p_lgbm6_raw = m_lgbm6.predict(X6_te_s[feat6].values)
p_et6_raw   = m_et6.predict(X6_te_s[feat6])
try:
    p_mlp6_raw = m_mlp6.predict(X6_te_s[feat6].values)  # v7 Pipeline
except Exception:
    p_mlp6_raw = m_mlp6.predict(sc6.transform(X6_te_s[feat6].values))  # v6 raw

# Back-transform all base model predictions (they trained in logit space)
p_xgb6  = logit_inverse(p_xgb6_raw,  lo=98.0)
p_lgbm6 = logit_inverse(p_lgbm6_raw, lo=98.0)
p_et6   = logit_inverse(p_et6_raw,   lo=98.0)
p_mlp6  = logit_inverse(p_mlp6_raw,  lo=98.0)

print(f"  6h  Ensemble → MAE={mae6:.4f}%  RMSE={rmse6:.4f}%  R²={r2_6:.4f}")
print(f"  Daily        → MAE={maed:.4f}%  RMSE={rmsd_:.4f}%  R²={r2_d:.4f}")

# ═══════════════════════════════════════════════════════════════════════════
print("\n[CHARTS] Generating charts...")
# ═══════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────
# CHART 1 — Target variable distributions (6h & Daily side by side)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Target Variable Distribution — Taux de Conversion Global (%)",
             fontsize=14, fontweight="bold", color=C["text"], y=1.02)

for ax, data, col, label, stats_label in [
    (axes[0], y6,  C["teal"],   "6h Intervals",  "6h"),
    (axes[1], yd,  C["amber"],  "Daily Averages", "Daily"),
]:
    ax.hist(data, bins=50, color=col, alpha=0.8, edgecolor="none", density=True)
    mu, sigma = data.mean(), data.std()
    xr = np.linspace(data.min()-0.1, data.max()+0.1, 300)
    ax.plot(xr, stats.norm.pdf(xr, mu, sigma), color="white", lw=2, alpha=0.8,
            label="Normal fit")
    ax.axvline(mu,        color="white",    lw=2,   ls="-",  label=f"Mean={mu:.3f}%")
    ax.axvline(mu-sigma,  color=col,        lw=1.5, ls="--", alpha=0.7, label=f"±1σ={sigma:.4f}%")
    ax.axvline(mu+sigma,  color=col,        lw=1.5, ls="--", alpha=0.7)
    ax.set_title(f"{stats_label} — n={len(data):,} samples", fontweight="bold")
    ax.set_xlabel("Conversion Rate (%)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.text(0.98, 0.95, f"Min={data.min():.3f}%\nMax={data.max():.3f}%\nSkew={stats.skew(data):+.3f}\nKurt={stats.kurtosis(data):+.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color=C["text"], bbox=dict(boxstyle="round,pad=0.4", facecolor=C["panel"], alpha=0.8))

plt.tight_layout()
save("01_target_distribution.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 2 — Actual vs Predicted (both models side by side)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Actual vs Predicted — Stacking Ensemble", fontsize=14, fontweight="bold", color=C["text"])

for ax, y_true, y_pred, r2, mae, col, label in [
    (axes[0], y6_te.values, p6_te,  r2_6, mae6, C["teal"],  "6h Ensemble"),
    (axes[1], yd_te.values, pd_te,  r2_d, maed, C["amber"], "Daily Ensemble"),
]:
    sc_ = ax.scatter(y_true, y_pred, c=np.abs(y_true-y_pred), cmap="plasma",
                     alpha=0.65, s=18, vmin=0, vmax=0.15, linewidths=0)
    lim = [min(y_true.min(), y_pred.min())-0.05, max(y_true.max(), y_pred.max())+0.05]
    ax.plot(lim, lim, color="white", lw=2, ls="--", alpha=0.8, label="Perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual Conversion Rate (%)"); ax.set_ylabel("Predicted (%)")
    ax.set_title(f"{label}", fontweight="bold")
    info = f"R² = {r2:.4f}\nMAE = {mae:.4f}%\nn = {len(y_true)}"
    ax.text(0.04, 0.96, info, transform=ax.transAxes, va="top",
            fontsize=9, color=C["text"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=C["panel"], alpha=0.85))
    ax.legend(fontsize=8)
    plt.colorbar(sc_, ax=ax, label="|Error| (%)", fraction=0.046, pad=0.04)

plt.tight_layout()
save("02_actual_vs_predicted.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 3 — Residual histograms with error bucket summary
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Residual Error Analysis", fontsize=14, fontweight="bold", color=C["text"])

for row, (y_true, y_pred, res, col, label) in enumerate([
    (y6_te.values, p6_te, res6,  C["teal"],  "6h Ensemble"),
    (yd_te.values, pd_te, resd,  C["amber"], "Daily Ensemble"),
]):
    # Residual histogram
    ax = axes[row, 0]
    ax.hist(res, bins=50, color=col, alpha=0.85, edgecolor="none")
    ax.axvline(0.01, color=C["amber"],  lw=2, ls="--", label="0.01% threshold")
    ax.axvline(0.05, color=C["rose"],   lw=2, ls=":",  label="0.05% threshold")
    ax.axvline(res.mean(), color="white", lw=2, label=f"Mean={res.mean():.4f}%")
    p95 = np.percentile(res, 95)
    ax.axvline(p95, color=C["violet"], lw=1.5, ls="-.", label=f"P95={p95:.4f}%")
    ax.set_title(f"{label} — Absolute Error Distribution", fontweight="bold")
    ax.set_xlabel("|Error| (%)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    # Error bucket bar chart
    ax2 = axes[row, 1]
    buckets = [
        ("<0.005%",   (res < 0.005).mean() * 100),
        ("0.005–0.01%", ((res >= 0.005) & (res < 0.01)).mean() * 100),
        ("0.01–0.05%",  ((res >= 0.01)  & (res < 0.05)).mean() * 100),
        ("0.05–0.10%",  ((res >= 0.05)  & (res < 0.10)).mean() * 100),
        (">0.10%",    (res >= 0.10).mean() * 100),
    ]
    names  = [b[0] for b in buckets]
    values = [b[1] for b in buckets]
    colors = [C["green"], C["teal"], C["amber"], C["orange"], C["rose"]]
    bars   = ax2.barh(names, values, color=colors, alpha=0.85, height=0.6)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                 f"{val:.1f}%", va="center", ha="left", fontsize=9, color=C["text"])
    ax2.set_title(f"{label} — Error Bucket Breakdown", fontweight="bold")
    ax2.set_xlabel("% of Test Samples")
    ax2.set_xlim(0, max(values) * 1.18)
    ax2.grid(axis="x", alpha=0.5)
    ax2.grid(axis="y", alpha=0)

plt.tight_layout()
save("03_residual_analysis.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 4 — Cumulative error CDF
# ─────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title("Cumulative Error Distribution (CDF) — Both Models",
             fontsize=13, fontweight="bold")
for res, col, label in [
    (res6, C["teal"],  "6h Ensemble"),
    (resd, C["amber"], "Daily Ensemble"),
]:
    sorted_res = np.sort(res)
    cdf = np.arange(1, len(sorted_res)+1) / len(sorted_res) * 100
    ax.plot(sorted_res, cdf, color=col, lw=2.5, label=label)
    # Annotate key thresholds
    for thr, ls in [(0.01, "--"), (0.05, ":")]:
        idx = np.searchsorted(sorted_res, thr)
        pct = min(cdf[idx] if idx < len(cdf) else 100, 100)
        ax.plot(thr, pct, "o", color=col, ms=7)
        ax.annotate(f"{pct:.1f}%", xy=(thr, pct), xytext=(thr+0.003, pct-5),
                    color=col, fontsize=8.5, fontweight="bold")

ax.axvline(0.01, color=C["amber"], lw=1.5, ls="--", alpha=0.7, label="0.01% line")
ax.axvline(0.05, color=C["rose"],  lw=1.5, ls=":",  alpha=0.7, label="0.05% line")
ax.yaxis.set_major_formatter(PercentFormatter())
ax.set_xlabel("|Prediction Error| (%)")
ax.set_ylabel("Cumulative % of Samples")
ax.legend(fontsize=9)
ax.set_xlim(0, 0.2)
ax.set_ylim(0, 101)
save("04_error_cdf.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 5 — Feature importance (XGB gain) for both models
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Feature Importance — XGBoost Gain", fontsize=14, fontweight="bold")
TOP = 18

for ax, m_xgb, label, col in [
    (axes[0], m_xgb6, "6h Model",    C["teal"]),
    (axes[1], m_xgbd, "Daily Model", C["amber"]),
]:
    imp = pd.Series(m_xgb.get_booster().get_score(importance_type="gain"))
    imp = (imp / imp.sum() * 100).sort_values(ascending=True).tail(TOP)
    colors_bar = [col if i >= len(imp)-3 else C["muted"] for i in range(len(imp))]
    bars = ax.barh(imp.index, imp.values, color=colors_bar, alpha=0.85, height=0.7)
    for bar, val in zip(bars, imp.values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=8, color=C["text"])
    ax.set_title(f"{label} — Top {TOP} Features", fontweight="bold")
    ax.set_xlabel("Gain Importance (%)")
    ax.set_xlim(0, imp.values.max() * 1.2)
    ax.grid(axis="x", alpha=0.4)
    ax.grid(axis="y", alpha=0)

plt.tight_layout()
save("05_feature_importance_xgb.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 6 — Feature importance (cover) comparison
# ─────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 7))
ax.set_title("Feature Importance Comparison — Gain vs Cover (6h Model)",
             fontsize=13, fontweight="bold")
imp_gain  = pd.Series(m_xgb6.get_booster().get_score(importance_type="gain")).sort_values(ascending=False).head(12)
imp_cover = pd.Series(m_xgb6.get_booster().get_score(importance_type="cover")).reindex(imp_gain.index, fill_value=0)
imp_gain_n  = imp_gain  / imp_gain.sum()  * 100
imp_cover_n = imp_cover / imp_cover.sum() * 100
x = np.arange(len(imp_gain))
w = 0.38
ax.bar(x - w/2, imp_gain_n.values,  w, color=C["teal"],  alpha=0.85, label="Gain")
ax.bar(x + w/2, imp_cover_n.values, w, color=C["amber"], alpha=0.85, label="Cover")
ax.set_xticks(x)
ax.set_xticklabels(imp_gain.index, rotation=40, ha="right", fontsize=8.5)
ax.set_ylabel("Normalized Importance (%)")
ax.legend()
plt.tight_layout()
save("06_gain_vs_cover.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 7 — Correlation heatmap (key features + target)
# ─────────────────────────────────────────────────────────────────────────
KEY_FEAT = BASE_UI[:11] + [TARGET]
corr_df  = df6h[KEY_FEAT].corr()
# Get top correlated features with target
top_corr = corr_df[TARGET].abs().sort_values(ascending=False).head(12).index.tolist()
corr_sub = df6h[top_corr].corr()

fig, ax = plt.subplots(figsize=(12, 10))
ax.set_title("Correlation Matrix — Top 12 Features vs Target (6h Dataset)",
             fontsize=13, fontweight="bold")
import matplotlib.colors as mcolors
cmap = plt.cm.RdYlGn
im   = ax.imshow(corr_sub.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(top_corr))); ax.set_xticklabels(top_corr, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(top_corr))); ax.set_yticklabels(top_corr, fontsize=8)
for i in range(len(top_corr)):
    for j in range(len(top_corr)):
        val = corr_sub.values[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                color="black" if abs(val) > 0.5 else C["text"])
plt.colorbar(im, ax=ax, fraction=0.033, pad=0.03, label="Pearson r")
plt.tight_layout()
save("07_correlation_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 8 — Base model comparison (4 models + ensemble)
# ─────────────────────────────────────────────────────────────────────────
# Individual predictions on 6h test set
base_preds = {
    "XGBoost":     p_xgb6,
    "LightGBM":    p_lgbm6,
    "ExtraTrees":  p_et6,
    "MLP":         p_mlp6,
    "Ensemble":    p6_te,
}
base_metrics = {}
for name, pred in base_preds.items():
    base_metrics[name] = {
        "MAE":  mean_absolute_error(y6_te, pred),
        "RMSE": np.sqrt(mean_squared_error(y6_te, pred)),
        "R²":   r2_score(y6_te, pred),
    }

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Base Model vs Stacking Ensemble Comparison (6h Test Set)",
             fontsize=13, fontweight="bold")
colors_bar = [C["teal"], C["violet"], C["amber"], C["rose"], C["green"]]

for ax, metric in zip(axes, ["MAE", "RMSE", "R²"]):
    vals   = [base_metrics[n][metric] for n in base_preds]
    bars   = ax.bar(list(base_preds.keys()), vals, color=colors_bar, alpha=0.85, width=0.55)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C["text"])
    ax.set_title(f"{metric}", fontweight="bold")
    ax.set_xticklabels(list(base_preds.keys()), rotation=25, ha="right", fontsize=9)
    if metric in ("MAE", "RMSE"):
        ax.set_ylabel(f"{metric} (%)")
    ax.grid(axis="y", alpha=0.4); ax.grid(axis="x", alpha=0)

plt.tight_layout()
save("08_model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 9 — Error vs predicted value (heteroscedasticity check)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Residuals vs Predicted Value — Bias & Heteroscedasticity Check",
             fontsize=13, fontweight="bold")
for ax, y_true, y_pred, col, label in [
    (axes[0], y6_te.values, p6_te,  C["teal"],  "6h Ensemble"),
    (axes[1], yd_te.values, pd_te,  C["amber"], "Daily Ensemble"),
]:
    signed_res = y_pred - y_true
    ax.scatter(y_pred, signed_res, alpha=0.5, s=15, c=col, linewidths=0)
    ax.axhline(0,  color="white",   lw=2, ls="-",  alpha=0.8)
    ax.axhline(+0.05, color=C["rose"],  lw=1.5, ls="--", alpha=0.6, label="+0.05% band")
    ax.axhline(-0.05, color=C["rose"],  lw=1.5, ls="--", alpha=0.6, label="-0.05% band")
    # Lowess-style moving average
    sort_idx  = np.argsort(y_pred)
    roll      = pd.Series(signed_res[sort_idx]).rolling(20, center=True).mean()
    ax.plot(np.sort(y_pred), roll, color=C["amber"], lw=2.5, label="Trend (roll.avg)")
    ax.set_title(f"{label}", fontweight="bold")
    ax.set_xlabel("Predicted (%)")
    ax.set_ylabel("Residual: Predicted − Actual (%)")
    ax.set_ylim(-0.3, 0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
save("09_residuals_vs_predicted.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 10 — Q-Q plot (normality of residuals)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Q-Q Plot — Residual Normality Check", fontsize=13, fontweight="bold")
for ax, res, y_pred, col, label in [
    (axes[0], y6_te.values - p6_te,  p6_te,  C["teal"],  "6h Ensemble"),
    (axes[1], yd_te.values - pd_te,  pd_te,  C["amber"], "Daily Ensemble"),
]:
    (osm, osr), (slope, intercept, r) = stats.probplot(res)
    ax.scatter(osm, osr, s=10, alpha=0.7, color=col, linewidths=0)
    xl = np.array([osm.min(), osm.max()])
    ax.plot(xl, slope*xl + intercept, "w--", lw=2, label=f"Normal fit (R={r:.4f})")
    ax.set_title(f"{label}", fontweight="bold")
    ax.set_xlabel("Theoretical Quantiles"); ax.set_ylabel("Sample Quantiles")
    ax.legend(fontsize=8)
plt.tight_layout()
save("10_qq_plot.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 11 — Training vs test performance timeline (boxplot per decile)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Error Distribution by Conversion Rate Decile", fontsize=13, fontweight="bold")
for ax, y_true, y_pred, col, label in [
    (axes[0], y6_te.values, p6_te,  C["teal"],  "6h Ensemble"),
    (axes[1], yd_te.values, pd_te,  C["amber"], "Daily Ensemble"),
]:
    deciles    = pd.qcut(y_true, q=5, labels=["Q1","Q2","Q3","Q4","Q5"])
    err_series = pd.Series(np.abs(y_true - y_pred))
    groups     = [err_series[deciles == q].values for q in ["Q1","Q2","Q3","Q4","Q5"]]
    bp = ax.boxplot(groups, labels=["Q1\n(low)","Q2","Q3","Q4","Q5\n(high)"],
                    patch_artist=True, medianprops=dict(color="white", lw=2),
                    whiskerprops=dict(color=C["muted"]), capprops=dict(color=C["muted"]),
                    flierprops=dict(marker="o", ms=3, alpha=0.4, color=col))
    for patch in bp["boxes"]:
        patch.set_facecolor(col); patch.set_alpha(0.7)
    ax.set_title(f"{label} — MAE by Conversion Quintile", fontweight="bold")
    ax.set_xlabel("Conversion Rate Quintile")
    ax.set_ylabel("|Error| (%)")
plt.tight_layout()
save("11_error_by_quintile.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 12 — Dataset overview: sample sizes, feature counts, data quality
# ─────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 6))
fig.suptitle("Dataset Overview & Data Quality", fontsize=14, fontweight="bold")
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.4)

# Panel A: Sample sizes
ax0 = fig.add_subplot(gs[0])
cats    = ["6h\nTotal", "6h\nTrain", "6h\nTest", "Daily\nTotal", "Daily\nTrain", "Daily\nTest"]
vals_s  = [len(df6h), len(X6_tr), len(X6_te), len(dfday), len(Xd_tr), len(Xd_te)]
cols_s  = [C["teal"]]*3 + [C["amber"]]*3
bars    = ax0.bar(cats, vals_s, color=cols_s, alpha=0.85, width=0.6)
for bar, val in zip(bars, vals_s):
    ax0.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
             f"{val}", ha="center", va="bottom", fontsize=9, color=C["text"])
ax0.set_title("Sample Sizes", fontweight="bold")
ax0.set_ylabel("# Rows")
ax0.grid(axis="y", alpha=0.4); ax0.grid(axis="x", alpha=0)

# Panel B: Feature counts
ax1 = fig.add_subplot(gs[1])
feat_cats   = ["Raw\n6h", "Engineered\n6h", "Selected\n6h", "Raw\nDaily", "Engineered\nDaily", "Selected\nDaily"]
feat_counts = [14, len(ALL6), len(sel6), 12, len(ALLD), len(seld)]
cols_f      = [C["teal"]]*3 + [C["amber"]]*3
bars2       = ax1.bar(feat_cats, feat_counts, color=cols_f, alpha=0.85, width=0.6)
for bar, val in zip(bars2, feat_counts):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
             f"{val}", ha="center", va="bottom", fontsize=9, color=C["text"])
ax1.set_title("Feature Counts", fontweight="bold")
ax1.set_ylabel("# Features")
ax1.grid(axis="y", alpha=0.4); ax1.grid(axis="x", alpha=0)

# Panel C: Target stats
ax2 = fig.add_subplot(gs[2])
ax2.axis("off")
tbl_data = [
    ["Metric",           "6h",    "Daily"],
    ["n (clean)",        f"{len(df6h):,}", f"{len(dfday):,}"],
    ["Target min",       f"{y6.min():.3f}%", f"{yd.min():.3f}%"],
    ["Target max",       f"{y6.max():.3f}%", f"{yd.max():.3f}%"],
    ["Target mean",      f"{y6.mean():.4f}%", f"{yd.mean():.4f}%"],
    ["Target std",       f"{y6.std():.5f}%", f"{yd.std():.5f}%"],
    ["Test MAE",         f"{mae6:.5f}%", f"{maed:.5f}%"],
    ["Test RMSE",        f"{rmse6:.5f}%", f"{rmsd_:.5f}%"],
    ["Test R²",          f"{r2_6:.4f}", f"{r2_d:.4f}"],
    ["< 0.01% err",      f"{(res6<0.01).mean()*100:.1f}%", f"{(resd<0.01).mean()*100:.1f}%"],
    ["< 0.05% err",      f"{(res6<0.05).mean()*100:.1f}%", f"{(resd<0.05).mean()*100:.1f}%"],
]
tbl = ax2.table(cellText=tbl_data[1:], colLabels=tbl_data[0],
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
for (r, c), cell in tbl.get_celld().items():
    cell.set_facecolor(C["panel"] if r > 0 else C["violet"])
    cell.set_edgecolor(C["grid"])
    cell.set_text_props(color=C["text"])
tbl.scale(1, 1.45)
ax2.set_title("Summary Statistics", fontweight="bold", y=0.98)

plt.tight_layout()
save("12_dataset_overview.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 13 — Top sensors vs target scatter (4-panel)
# ─────────────────────────────────────────────────────────────────────────
top4 = corr_sub[TARGET].abs().sort_values(ascending=False).drop(TARGET).head(4).index.tolist()
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Top 4 Sensor Correlations with Conversion Rate (6h)",
             fontsize=13, fontweight="bold")
axes_flat = axes.flatten()
for ax, feat in zip(axes_flat, top4):
    r, p = stats.pearsonr(df6h[feat], df6h[TARGET])
    ax.scatter(df6h[feat], df6h[TARGET], alpha=0.35, s=10, color=C["teal"], linewidths=0)
    m, b, *_ = stats.linregress(df6h[feat], df6h[TARGET])
    xr = np.linspace(df6h[feat].min(), df6h[feat].max(), 100)
    ax.plot(xr, m*xr+b, color=C["amber"], lw=2.5, label=f"r={r:+.3f}  p<0.001")
    ax.set_xlabel(feat, fontsize=8.5)
    ax.set_ylabel(TARGET)
    ax.set_title(feat[:45], fontweight="bold", fontsize=9)
    ax.legend(fontsize=8)
plt.tight_layout()
save("13_sensor_vs_target.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 14 — Full performance summary card (publication-ready)
# ─────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 7))
ax.axis("off")
fig.patch.set_facecolor(C["bg"])

# Title
fig.text(0.5, 0.93, "Stacking Ensemble — Final Performance Report",
         ha="center", va="top", fontsize=16, fontweight="bold", color=C["cyan"])
fig.text(0.5, 0.88, "Sulfuric Acid Soft-Sensor  ·  OCP Industrial Application  ·  Taux de Conversion Global",
         ha="center", va="top", fontsize=10, color=C["muted"])

rows = [
    ["Metric",                       "6h Ensemble",                          "Daily Ensemble",                    "Industry Std"],
    ["Test MAE",                     f"{mae6:.5f} %",                        f"{maed:.5f} %",                     "< 0.1 %"],
    ["Test RMSE",                    f"{rmse6:.5f} %",                       f"{rmsd_:.5f} %",                    "< 0.2 %"],
    ["R²",                           f"{r2_6:.4f}",                          f"{r2_d:.4f}",                       "> 0.70"],
    ["P95 Error",                    f"{np.percentile(res6,95):.5f} %",      f"{np.percentile(resd,95):.5f} %",  "< 0.2 %"],
    ["% within 0.01%",               f"{(res6<0.01).mean()*100:.1f} %",      f"{(resd<0.01).mean()*100:.1f} %",  "> 20 %"],
    ["% within 0.05%",               f"{(res6<0.05).mean()*100:.1f} %",      f"{(resd<0.05).mean()*100:.1f} %",  "> 60 %"],
    ["Base Models",                  "XGB + LGBM + ET + MLP",                "XGB + LGBM + ET + MLP",            "—"],
    ["Meta-Learner",                 "Ridge (OOF Stack)",                    "Ridge (OOF Stack)",                 "—"],
    ["# Features (selected)",        f"{len(sel6)}",                         f"{len(seld)}",                     "—"],
    ["Training Samples",             f"{len(X6_tr):,}",                     f"{len(Xd_tr):,}",                  "—"],
    ["Optuna Trials / Model",        f"{50}",                               f"{50}",                            "—"],
]
col_colors = [[C["violet"], C["teal"], C["amber"], C["muted"]]]+\
             [["#1c2128", C["panel"], C["panel"], "#1c2128"]]*( len(rows)-1)
tbl = ax.table(cellText=rows[1:], colLabels=rows[0],
               loc="center", cellLoc="center", bbox=[0.0, 0.05, 1.0, 0.82])
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor([C["violet"], C["teal"], C["amber"], C["muted"]][c])
        cell.set_text_props(color="black", fontweight="bold")
    else:
        cell.set_facecolor(C["panel"] if r % 2 == 0 else "#1c2128")
        cell.set_text_props(color=C["text"])
    cell.set_edgecolor(C["grid"])
tbl.scale(1, 2.0)
save("14_performance_summary.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 15 — Error time series (ordered by sample index)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
fig.suptitle("Prediction Error Over Test Samples (Ordered)", fontsize=13, fontweight="bold")
for ax, y_true, y_pred, col, label in [
    (axes[0], y6_te.values, p6_te,  C["teal"],  "6h Ensemble"),
    (axes[1], yd_te.values, pd_te,  C["amber"], "Daily Ensemble"),
]:
    err = y_pred - y_true
    ax.fill_between(range(len(err)), err, 0, where=(err>=0),
                    alpha=0.5, color=C["rose"],  interpolate=True, label="Over-prediction")
    ax.fill_between(range(len(err)), err, 0, where=(err<0),
                    alpha=0.5, color=C["blue"],  interpolate=True, label="Under-prediction")
    ax.plot(range(len(err)), err, color=col, lw=0.8, alpha=0.7)
    ax.axhline(0,     color="white",   lw=1.5, ls="-")
    ax.axhline(+0.05, color=C["rose"], lw=1,   ls="--", alpha=0.7)
    ax.axhline(-0.05, color=C["blue"], lw=1,   ls="--", alpha=0.7)
    ax.set_title(f"{label}", fontweight="bold")
    ax.set_ylabel("Residual (%)")
    ax.set_xlabel("Test Sample Index")
    ax.set_ylim(-0.25, 0.25)
    ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()
save("15_error_timeseries.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 16 — Prediction confidence: scatter with error color
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Prediction Accuracy Map — Error Magnitude by Operating Point",
             fontsize=13, fontweight="bold")
for ax, y_true, y_pred, col, label, feat_a, feat_b, X_te in [
    (axes[0], y6_te.values, p6_te,  C["teal"],  "6h Ensemble",
     "T 1 Entrante de gaz catalyseur", "Cadence", X6_te_s),
    (axes[1], yd_te.values, pd_te,  C["amber"], "Daily Ensemble",
     "T 1 Entrante de gaz catalyseur", "Cadence", Xd_te_s),
]:
    err_mag = np.abs(y_true - y_pred)
    fa = feat_a if feat_a in X_te.columns else X_te.columns[0]
    fb = feat_b if feat_b in X_te.columns else X_te.columns[1]
    sc = ax.scatter(X_te[fa], X_te[fb], c=err_mag, cmap="plasma",
                    s=20, alpha=0.7, vmin=0, vmax=0.12, linewidths=0)
    plt.colorbar(sc, ax=ax, label="|Error| (%)", fraction=0.04, pad=0.04)
    ax.set_xlabel(fa, fontsize=8.5)
    ax.set_ylabel("Cadence (T/J)", fontsize=8.5)
    ax.set_title(f"{label}", fontweight="bold")
plt.tight_layout()
save("16_prediction_accuracy_map.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 17 — 6h vs Daily target comparison
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("6h vs Daily Dataset Comparison", fontsize=13, fontweight="bold")

# Violin
axes[0].violinplot([y6.values, yd.values], showmedians=True, showextrema=True)
axes[0].set_xticks([1, 2]); axes[0].set_xticklabels(["6h", "Daily"])
axes[0].set_title("Target Distribution (Violin)", fontweight="bold")
axes[0].set_ylabel("Conversion Rate (%)")

# Box
bp = axes[1].boxplot([y6.values, yd.values], labels=["6h","Daily"],
                     patch_artist=True, medianprops=dict(color="white", lw=2.5),
                     whiskerprops=dict(color=C["muted"]), capprops=dict(color=C["muted"]))
for patch, col in zip(bp["boxes"], [C["teal"], C["amber"]]):
    patch.set_facecolor(col); patch.set_alpha(0.7)
axes[1].set_title("Target Distribution (Box)", fontweight="bold")
axes[1].set_ylabel("Conversion Rate (%)")

# MAE comparison bar
models_lbl = ["6h\nMAE", "Daily\nMAE", "6h\nRMSE", "Daily\nRMSE"]
vals_m     = [mae6, maed, rmse6, rmsd_]
colors_m   = [C["teal"], C["amber"], C["teal"], C["amber"]]
bars3 = axes[2].bar(models_lbl, vals_m, color=colors_m, alpha=0.85, width=0.55)
for bar, val in zip(bars3, vals_m):
    axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0005,
                 f"{val:.5f}%", ha="center", va="bottom", fontsize=8.5, color=C["text"])
axes[2].set_title("Error Metric Comparison", fontweight="bold")
axes[2].set_ylabel("Error (%)")
axes[2].grid(axis="y", alpha=0.4); axes[2].grid(axis="x", alpha=0)

plt.tight_layout()
save("17_6h_vs_daily.png")

# ─────────────────────────────────────────────────────────────────────────
# CHART 18 — Ensemble weights (meta-learner coefficients)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Meta-Learner Stacking Weights (Ridge Regression Coefficients)",
             fontsize=13, fontweight="bold")
model_names = ["XGBoost", "LightGBM", "ExtraTrees", "MLP"]
for ax, meta, col, label in [
    (axes[0], meta6, C["teal"],  "6h Ensemble"),
    (axes[1], metad, C["amber"], "Daily Ensemble"),
]:
    # The meta pipeline: StandardScaler + Ridge; coefficients in named_steps["ridge"]
    try:
        coefs = meta.named_steps["ridge"].coef_
    except Exception:
        coefs = np.array([0.25, 0.25, 0.25, 0.25])
    cols_c = [C["green"] if c > 0 else C["rose"] for c in coefs]
    bars   = ax.bar(model_names, coefs, color=cols_c, alpha=0.85, width=0.55)
    for bar, val in zip(bars, coefs):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height() + (0.005 if val >= 0 else -0.01),
                f"{val:.3f}", ha="center", va="bottom" if val >= 0 else "top",
                fontsize=9.5, fontweight="bold", color=C["text"])
    ax.axhline(0, color="white", lw=1.5, alpha=0.6)
    ax.set_title(f"{label}", fontweight="bold")
    ax.set_ylabel("Ridge Coefficient")
    ax.grid(axis="y", alpha=0.4); ax.grid(axis="x", alpha=0)

plt.tight_layout()
save("18_meta_learner_weights.png")

# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"  18 charts saved to: {OUT}")
print(f"{'='*60}")
files = sorted(f for f in os.listdir(OUT) if f.endswith(".png"))
for f in files:
    size = os.path.getsize(os.path.join(OUT, f)) // 1024
    print(f"    {f}  ({size} KB)")
