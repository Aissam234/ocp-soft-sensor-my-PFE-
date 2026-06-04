"""
Regenerate Figure 4.2 (actual_vs_predicted) and Figure 4.3 (6h_vs_daily_comparison)
Mirrors generate_charts.py logic exactly — only fixes:
  - daily min_taux: 99.0% (was 98.5%)
  - daily lo_transform: None (was 98.0 — caused 100% prediction bug)
"""
import os, json, pickle, warnings
warnings.filterwarnings("ignore")
import sys; sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import xgboost as xgb_lib
import lightgbm as lgb_lib

from advanced_ensemble_v7 import engineer, feat_names, BASE_UI, prune, logit_inverse

SEED = 42
np.random.seed(SEED)
OUT  = os.path.join("Final_Report_English", "Chapters", "images")
os.makedirs(OUT, exist_ok=True)

# ── Color palette (same as generate_charts.py) ────────────────────────────────
C = dict(
    teal="#00bfa5", amber="#ffab00", rose="#ff1744", violet="#7c4dff",
    bg="#0d1117", panel="#161b22", grid="#21262d", text="#e6edf3", muted="#8b949e",
)
plt.rcParams.update({
    "figure.facecolor": C["bg"], "axes.facecolor": C["panel"],
    "axes.edgecolor": C["grid"], "axes.labelcolor": C["text"],
    "axes.titlecolor": C["text"], "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.5,
    "text.color": C["text"], "xtick.color": C["muted"],
    "ytick.color": C["muted"], "font.family": "DejaVu Sans",
    "savefig.facecolor": C["bg"], "savefig.dpi": 180, "savefig.bbox": "tight",
})

# ── Load data (mirrors generate_charts.py lines 101-124) ─────────────────────
print("[LOAD] Reading datasets...")
TARGET = "Taux_conv_global"
df6h  = pd.read_excel("6h_training_set_clean.xlsx",    sheet_name="ML_Ready")
dfday = pd.read_excel("daily_training_set_clean.xlsx", sheet_name="ML_Ready")

df6h  = df6h[df6h[TARGET]   >= 98.5].dropna(subset=BASE_UI).copy()
dfday = dfday[dfday[TARGET]  >= 99.0].dropna(subset=BASE_UI).copy()  # FIX: 99.0

df6h  = engineer(df6h,  is_6h=True)
dfday = engineer(dfday, is_6h=True)   # daily dataset has all 14 sensors

ALL6 = feat_names(is_6h=True)
ALLD = feat_names(is_6h=True)

X6, y6 = df6h[ALL6], df6h[TARGET]
Xd, yd = dfday[ALLD], dfday[TARGET]

X6_tr, X6_te, y6_tr, y6_te = train_test_split(X6, y6, test_size=0.2, random_state=SEED)
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.2, random_state=SEED)

sel6, _ = prune(X6_tr, y6_tr, ALL6)
seld, _ = prune(Xd_tr, yd_tr, ALLD)

X6_tr_s, X6_te_s = X6_tr[sel6], X6_te[sel6]
Xd_tr_s, Xd_te_s = Xd_tr[seld], Xd_te[seld]

# ── Load feature selection from saved JSONs ───────────────────────────────────
with open("xgboost_soft_sensor_features.json", encoding="utf-8") as f:
    feat6 = json.load(f)["selected"]
with open("xgboost_daily_features.json", encoding="utf-8") as f:
    featd = json.load(f)["selected"]

print(f"  6H  sel={len(sel6)} feat6={len(feat6)}")
print(f"  Daily sel={len(seld)} featd={len(featd)}")

# ── Load models (mirrors generate_charts.py lines 127-143) ───────────────────
print("[LOAD] Loading models...")
m_xgb6 = xgb_lib.XGBRegressor(); m_xgb6.load_model("xgboost_soft_sensor.json")
m_xgbd = xgb_lib.XGBRegressor(); m_xgbd.load_model("xgboost_daily.json")

m_lgbm6 = lgb_lib.Booster(model_file="lgbm_6h.txt")
m_lgbmd = lgb_lib.Booster(model_file="lgbm_daily.txt")

with open("et_6h.pkl",     "rb") as f: m_et6  = pickle.load(f)
with open("et_daily.pkl",  "rb") as f: m_etd  = pickle.load(f)
with open("mlp_6h.pkl",    "rb") as f: m_mlp6 = pickle.load(f)
with open("mlp_daily.pkl", "rb") as f: m_mlpd = pickle.load(f)
with open("scaler_6h.pkl", "rb") as f: sc6    = pickle.load(f)
with open("scaler_daily.pkl","rb") as f: scd   = pickle.load(f)
with open("meta_6h.pkl",   "rb") as f: meta6  = pickle.load(f)
with open("meta_daily.pkl","rb") as f: metad  = pickle.load(f)

# ── ens_pred: EXACT copy from generate_charts.py ─────────────────────────────
def ens_pred(X_df, sc, meta, m_xgb, m_lgbm, m_et, m_mlp, sel, lo_transform=98.0):
    X_sel = X_df[sel]
    p1 = m_xgb.predict(X_sel)
    p2 = m_lgbm.predict(X_sel.values)
    p3 = m_et.predict(X_sel)
    try:
        _ = m_mlp.named_steps    # v7 Pipeline
        p4 = m_mlp.predict(X_sel.values)
    except AttributeError:
        Xs = sc.transform(X_sel.values)
        p4 = m_mlp.predict(Xs)
    S   = np.column_stack([p1, p2, p3, p4])
    raw = meta.predict(S)
    if np.nanmean(np.abs(raw)) > 10:   # already in % space (v6 compat)
        return raw
    if lo_transform is None:           # FIX: daily has no logit transform
        return np.clip(raw, 90.0, 100.0)
    return logit_inverse(raw, lo=lo_transform)

p6_te = ens_pred(X6_te_s, sc6,  meta6,  m_xgb6, m_lgbm6, m_et6,  m_mlp6,  feat6, lo_transform=98.0)
pd_te = ens_pred(Xd_te_s, scd,  metad,  m_xgbd, m_lgbmd, m_etd,  m_mlpd,  featd, lo_transform=None)  # FIX

res6  = np.abs(y6_te.values - p6_te)
resd  = np.abs(yd_te.values - pd_te)
mae6  = mean_absolute_error(y6_te,  p6_te)
rmse6 = np.sqrt(mean_squared_error(y6_te, p6_te))
r2_6  = r2_score(y6_te,  p6_te)
maed  = mean_absolute_error(yd_te,  pd_te)
rmsd_ = np.sqrt(mean_squared_error(yd_te, pd_te))
r2_d  = r2_score(yd_te,  pd_te)

print(f"\n  6H  Ensemble → MAE={mae6:.4f}%  RMSE={rmse6:.4f}%  R²={r2_6:.4f}")
print(f"  Daily        → MAE={maed:.4f}%  RMSE={rmsd_:.4f}%  R²={r2_d:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.2 — Actual vs Predicted
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[CHART] Figure 4.2 — actual_vs_predicted.png ...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Actual vs Predicted — Stacking Ensemble",
             fontsize=14, fontweight="bold", color=C["text"])

for ax, y_true, y_pred, r2, mae, col, label in [
    (axes[0], y6_te.values, p6_te, r2_6, mae6, C["teal"],  "6h Ensemble"),
    (axes[1], yd_te.values, pd_te, r2_d, maed, C["amber"], "Daily Ensemble"),
]:
    sc_ = ax.scatter(y_true, y_pred, c=np.abs(y_true - y_pred), cmap="plasma",
                     alpha=0.65, s=18, vmin=0, vmax=0.15, linewidths=0)
    lim = [min(y_true.min(), y_pred.min()) - 0.05,
           max(y_true.max(), y_pred.max()) + 0.05]
    ax.plot(lim, lim, color="white", lw=2, ls="--", alpha=0.8, label="Perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual Conversion Rate (%)")
    ax.set_ylabel("Predicted (%)")
    ax.set_title(label, fontweight="bold")
    ax.text(0.04, 0.96,
            f"R² = {r2:.4f}\nMAE = {mae:.4f}%\nn = {len(y_true)}",
            transform=ax.transAxes, va="top", fontsize=9, color=C["text"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=C["panel"], alpha=0.85))
    ax.legend(fontsize=8)
    plt.colorbar(sc_, ax=ax, label="|Error| (%)", fraction=0.046, pad=0.04)

plt.tight_layout()
out1 = os.path.join(OUT, "actual_vs_predicted.png")
plt.savefig(out1, dpi=180, bbox_inches="tight", facecolor=C["bg"], edgecolor="none")
plt.close("all")
print(f"  [SAVED] {out1}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.3 — 6h vs Daily comparison
# ═══════════════════════════════════════════════════════════════════════════════
print("[CHART] Figure 4.3 — 6h_vs_daily_comparison.png ...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("6h vs Daily Dataset Comparison", fontsize=13, fontweight="bold")

# Violin
axes[0].violinplot([y6.values, yd.values], showmedians=True, showextrema=True)
axes[0].set_xticks([1, 2]); axes[0].set_xticklabels(["6h", "Daily"])
axes[0].set_title("Target Distribution (Violin)", fontweight="bold")
axes[0].set_ylabel("Conversion Rate (%)")

# Box
bp = axes[1].boxplot([y6.values, yd.values], labels=["6h", "Daily"],
                     patch_artist=True, medianprops=dict(color="white", lw=2.5),
                     whiskerprops=dict(color=C["muted"]), capprops=dict(color=C["muted"]))
for patch, col in zip(bp["boxes"], [C["teal"], C["amber"]]):
    patch.set_facecolor(col); patch.set_alpha(0.7)
axes[1].set_title("Target Distribution (Box)", fontweight="bold")
axes[1].set_ylabel("Conversion Rate (%)")

# Error bars
models_lbl = ["6h\nMAE", "Daily\nMAE", "6h\nRMSE", "Daily\nRMSE"]
vals_m     = [mae6, maed, rmse6, rmsd_]
colors_m   = [C["teal"], C["amber"], C["teal"], C["amber"]]
bars3 = axes[2].bar(models_lbl, vals_m, color=colors_m, alpha=0.85, width=0.55)
for bar, val in zip(bars3, vals_m):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                 f"{val:.5f}%", ha="center", va="bottom", fontsize=8.5, color=C["text"])
axes[2].set_title("Error Metric Comparison", fontweight="bold")
axes[2].set_ylabel("Error (%)")
axes[2].grid(axis="y", alpha=0.4); axes[2].grid(axis="x", alpha=0)

plt.tight_layout()
out2 = os.path.join(OUT, "6h_vs_daily_comparison.png")
plt.savefig(out2, dpi=180, bbox_inches="tight", facecolor=C["bg"], edgecolor="none")
plt.close("all")
print(f"  [SAVED] {out2}")

print("\n[DONE] Both report figures regenerated.")
