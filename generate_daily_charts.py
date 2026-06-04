"""
generate_daily_charts.py
════════════════════════
Generate all diagnostic charts for the enriched daily model.
Uses the saved models and features JSON — no re-training, no re-pruning.
"""
import os, json, pickle, warnings, sys
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb_lib
import lightgbm as lgb_lib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from scipy import stats

from advanced_ensemble_v7 import engineer, feat_names, BASE_UI, BASE_DAILY, logit_inverse

SEED = 42
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Colors ──
C = dict(teal="#00bfa5", cyan="#00e5ff", violet="#7c4dff", amber="#ffab00",
         rose="#ff1744", green="#00e676", muted="#8b949e",
         bg="#0d1117", panel="#161b22", grid="#21262d", text="#e6edf3")

plt.rcParams.update({
    "figure.facecolor": C["bg"], "axes.facecolor": C["panel"],
    "axes.edgecolor": C["grid"], "axes.labelcolor": C["text"],
    "axes.titlecolor": C["text"], "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.5,
    "text.color": C["text"], "xtick.color": C["muted"], "ytick.color": C["muted"],
    "legend.facecolor": C["panel"], "legend.edgecolor": C["grid"],
    "savefig.facecolor": C["bg"], "savefig.dpi": 180,
    "font.family": "DejaVu Sans",
})

print("=" * 60)
print("  GENERATING DAILY MODEL CHARTS (ENRICHED)")
print("=" * 60)

# ─── Load data & features ──────────────────────────────────────────────
print("\n[1/6] Loading enriched dataset ...")
df = pd.read_excel("xgboost_training_data_enriched.xlsx")
with open("xgboost_daily_features.json", "r", encoding="utf-8") as f:
    feat_data = json.load(f)
selected = feat_data["selected"]
is_6h = feat_data.get("is_6h", False)
logit_lo = feat_data.get("logit_lo", None)
base = BASE_UI if is_6h else BASE_DAILY

print(f"  Rows: {len(df)}  |  Features: {len(selected)}  |  is_6h: {is_6h}  |  logit: {logit_lo}")

df = df[df["Taux_conv_global"] >= 99.0].dropna(subset=base).copy()
df = engineer(df, is_6h=is_6h)
ALL = feat_names(is_6h=is_6h)

y = df["Taux_conv_global"]
X = df[selected]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
print(f"  Train: {len(X_tr)}  |  Test: {len(X_te)}")

# ─── Load models & predict ─────────────────────────────────────────────
print("\n[2/6] Loading models ...")
m_xgb = xgb_lib.XGBRegressor()
m_xgb.load_model("xgboost_daily.json")
m_lgbm = lgb_lib.Booster(model_file="lgbm_daily.txt")
with open("et_daily.pkl", "rb") as f: m_et = pickle.load(f)
with open("mlp_daily.pkl", "rb") as f: m_mlp = pickle.load(f)
with open("scaler_daily.pkl", "rb") as f: sc = pickle.load(f)
with open("meta_daily.pkl", "rb") as f: meta = pickle.load(f)

p1 = m_xgb.predict(X_te)
p2 = m_lgbm.predict(X_te.values)
p3 = m_et.predict(X_te)
try:
    _ = m_mlp.named_steps
    p4 = m_mlp.predict(X_te.values)
except AttributeError:
    p4 = m_mlp.predict(sc.transform(X_te))

S = np.column_stack([p1, p2, p3, p4])
pred = meta.predict(S).flatten()
if logit_lo is not None:
    pred = logit_inverse(pred, lo=logit_lo)
pred = np.clip(pred, 90, 100)

res = np.abs(y_te.values - pred)
mae = mean_absolute_error(y_te, pred)
rmse = np.sqrt(mean_squared_error(y_te, pred))
r2 = r2_score(y_te, pred)
p95 = np.percentile(res, 95)
pct01 = (res < 0.01).mean() * 100
pct05 = (res < 0.05).mean() * 100

print(f"  MAE={mae:.5f}%  RMSE={rmse:.5f}%  R²={r2:.4f}")
print(f"  P95={p95:.5f}%  <0.01%: {pct01:.1f}%  <0.05%: {pct05:.1f}%")

# ─── Chart 1: Actual vs Predicted ──────────────────────────────────────
print("\n[3/6] Chart 1: Actual vs Predicted ...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_te, pred, alpha=0.6, s=20, c=res, cmap="RdYlGn_r", edgecolors="none")
lim = [min(y_te.min(), pred.min()) - 0.1, max(y_te.max(), pred.max()) + 0.1]
axes[0].plot(lim, lim, "w--", lw=1.5, alpha=0.7)
axes[0].set_xlabel("Actual (%)"); axes[0].set_ylabel("Predicted (%)")
axes[0].set_title(f"Daily (Enriched) · R²={r2:.4f}")
axes[0].set_xlim(lim); axes[0].set_ylim(lim)

axes[1].hist(res, bins=35, color=C["teal"], alpha=0.85, edgecolor="none")
axes[1].axvline(0.01, color=C["amber"], ls="--", lw=2, label="0.01%")
axes[1].axvline(0.05, color=C["rose"], ls=":", lw=2, label="0.05%")
axes[1].set_title(f"Error Distribution · MAE={mae:.5f}%"); axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "daily_enriched_actual_vs_predicted.png"), dpi=180, bbox_inches="tight")
plt.close()

# ─── Chart 2: Residual Analysis ────────────────────────────────────────
print("[4/6] Chart 2: Residual Analysis ...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Residual vs Predicted
axes[0, 0].scatter(pred, pred - y_te.values, alpha=0.5, s=15, color=C["cyan"])
axes[0, 0].axhline(0, color="white", lw=1, alpha=0.5)
axes[0, 0].set_xlabel("Predicted (%)"); axes[0, 0].set_ylabel("Residual (%)")
axes[0, 0].set_title("Residuals vs Predicted")

# Error CDF
sr = np.sort(res); cdf = np.arange(1, len(sr)+1) / len(sr) * 100
axes[0, 1].plot(sr, cdf, color=C["teal"], lw=2.5)
axes[0, 1].axvline(0.01, color=C["amber"], ls="--", lw=1.5)
axes[0, 1].axvline(0.05, color=C["rose"], ls="--", lw=1.5)
axes[0, 1].set_xlabel("|Error| (%)"); axes[0, 1].set_ylabel("Cumulative %")
axes[0, 1].set_title(f"Error CDF · <0.05%: {pct05:.1f}%")

# Q-Q plot
sorted_res = np.sort(pred - y_te.values)
theoretical = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_res)))
axes[1, 0].scatter(theoretical, sorted_res, alpha=0.5, s=15, color=C["violet"])
axes[1, 0].plot(theoretical, theoretical, "w--", lw=1, alpha=0.5)
axes[1, 0].set_xlabel("Theoretical Quantiles"); axes[1, 0].set_ylabel("Sample Residuals")
axes[1, 0].set_title("Q-Q Plot (Normality Check)")

# Error by quintile
y_vals = y_te.values
quintiles = pd.qcut(y_vals, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
err_by_q = pd.DataFrame({"q": quintiles, "err": res}).groupby("q")["err"].agg(["mean", "std", "count"])
colors_q = [C["rose"], C["amber"], C["cyan"], C["teal"], C["green"]]
axes[1, 1].bar(range(5), err_by_q["mean"], color=colors_q, alpha=0.85, edgecolor="none")
axes[1, 1].set_xticks(range(5)); axes[1, 1].set_xticklabels(err_by_q.index)
axes[1, 1].set_ylabel("Mean MAE (%)"); axes[1, 1].set_title("Error by Target Quintile")
for i, (m, s) in enumerate(zip(err_by_q["mean"], err_by_q["std"])):
    axes[1, 1].text(i, m + 0.002, f"{m:.4f}", ha="center", va="bottom", fontsize=8, color=C["text"])

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "daily_enriched_residual_analysis.png"), dpi=180, bbox_inches="tight")
plt.close()

# ─── Chart 3: Feature Importance ───────────────────────────────────────
print("[5/6] Chart 3: Feature Importance ...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Gain importance
imp = pd.Series(
    m_xgb.get_booster().get_score(importance_type="gain"),
    index=selected
).sort_values(ascending=True).tail(20)

axes[0].barh(range(len(imp)), imp.values, color=C["teal"], alpha=0.85)
axes[0].set_yticks(range(len(imp)))
short_names = [n.replace("Entrante de gaz catalyseur", "").replace("Entrante gaz catalyseur", "").strip()
               .replace("  ", " ") for n in imp.index]
axes[0].set_yticklabels(short_names, fontsize=8)
axes[0].set_xlabel("Gain"); axes[0].set_title("Top 20 Features (XGBoost Gain)")

# Correlation heatmap for top 15 features
top15 = imp.index[-15:].tolist()
corr = X_tr[top15].corr()
im = axes[1].imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
axes[1].set_xticks(range(len(top15)))
axes[1].set_yticks(range(len(top15)))
short15 = [n.replace("Entrante de gaz catalyseur", "").replace("Entrante gaz catalyseur", "").strip()
            .replace("  ", " ")[:12] for n in top15]
axes[1].set_xticklabels(short15, rotation=45, ha="right", fontsize=7)
axes[1].set_yticklabels(short15, fontsize=7)
axes[1].set_title("Feature Correlation (Top 15)")
plt.colorbar(im, ax=axes[1], shrink=0.8)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "daily_enriched_feature_importance.png"), dpi=180, bbox_inches="tight")
plt.close()

# ─── Chart 4: Performance Summary Card ─────────────────────────────────
print("[6/6] Chart 4: Performance Summary ...")
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis("off")

# Load 6h metrics for comparison
with open("mlflow_run_6h.json", encoding="utf-8") as f:
    r6 = json.load(f)

lines = [
    [20, 0.5, 0.75, "DAILY MODEL PERFORMANCE SUMMARY", 16, C["cyan"], "bold"],
    [20, 0.68, 0.72, "Enriched Dataset · 14 Sensors · 39 Features · 547 Rows", 10, C["muted"], "normal"],
    [20, 0.82, 0.90, f"MAE: {mae:.5f}%        RMSE: {rmse:.5f}%        R²: {r2:.4f}        P95: {p95:.5f}%", 12, C["teal"], "bold"],
    [20, 0.88, 0.93, f"<0.01%: {pct01:.1f}%        <0.05%: {pct05:.1f}%        Test: {len(X_te)} rows        Features: {len(selected)}", 11, C["text"], "normal"],
    [55, 0.5, 0.55, "MODEL COMPARISON", 13, C["cyan"], "bold"],
    [55, 0.62, 0.67, "6h Ensemble", 11, C["cyan"], "bold"],
    [55, 0.68, 0.72, f"MAE: {r6['mae']:.5f}%   R²: {r6['r2']:.4f}   Features: {r6['n_features']}", 10, C["text"], "normal"],
    [55, 0.78, 0.83, "Daily Ensemble (Enriched)", 11, C["teal"], "bold"],
    [55, 0.84, 0.88, f"MAE: {mae:.5f}%   R²: {r2:.4f}   Features: {len(selected)}", 10, C["text"], "normal"],
    [55, 0.92, 0.97, "✅ Both models now use 14-sensor feature set", 10, C["green"], "bold"],
]

for x, y, yy, text, size, color, weight in lines:
    ax.text(x, yy, text, fontsize=size, fontweight=weight, color=color,
            fontfamily="DejaVu Sans", transform=ax.transAxes, va="center")

plt.savefig(os.path.join(PLOT_DIR, "daily_enriched_summary.png"), dpi=180, bbox_inches="tight", facecolor=C["bg"])
plt.close()

# ─── Also update xgb_residuals_daily.png (the main training chart) ────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(res, bins=40, color=C["teal"], alpha=0.85)
axes[0].axvline(0.01, color=C["amber"], ls="--", lw=2, label="0.01%")
axes[0].axvline(0.05, color=C["rose"], ls=":", lw=2, label="0.05%")
axes[0].set_title(f"Daily (Enriched) v7 — MAE={mae:.5f}%"); axes[0].legend()
axes[1].scatter(y_te, pred, alpha=0.5, s=20, color=C["cyan"])
lim = [min(y_te.min(), pred.min()) - 0.05, max(y_te.max(), pred.max()) + 0.05]
axes[1].plot(lim, lim, "r--"); axes[1].set_xlim(lim); axes[1].set_ylim(lim)
axes[1].set_title(f"Actual vs Predicted  R²={r2:.4f}")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "xgb_residuals_daily.png"), dpi=150)
plt.close()

print(f"\n{'='*60}")
print(f"  ✅ ALL DAILY CHARTS GENERATED")
print(f"  {PLOT_DIR}/daily_enriched_actual_vs_predicted.png")
print(f"  {PLOT_DIR}/daily_enriched_residual_analysis.png")
print(f"  {PLOT_DIR}/daily_enriched_feature_importance.png")
print(f"  {PLOT_DIR}/daily_enriched_summary.png")
print(f"  {PLOT_DIR}/xgb_residuals_daily.png  (updated)")
print(f"{'='*60}")
