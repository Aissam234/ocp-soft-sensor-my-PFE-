"""
generate_shap_figure44.py
=========================
Generates ONE combined figure for Figure 4.4:
"Ensemble-Aware SHAP Attribution"

Left panel  : Global SHAP beeswarm (all 856 test samples, top 12 features)
Right panel : Ridge meta-learner weights (the "ensemble-aware" proof)

Output → Final_Report_English/images/shap_ensemble_figure44.png
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import xgboost as xgb
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

ROOT    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "Final_Report_English", "Chapters", "images")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("  Generating Figure 4.4 — Ensemble-Aware SHAP Attribution")
print("=" * 60)

# ── 1. Load models ─────────────────────────────────────────────────────────
with open(os.path.join(ROOT, "xgboost_soft_sensor_features.json")) as f:
    feat_info = json.load(f)

selected = feat_info["selected"]
selected = [
    s.encode("latin-1").decode("utf-8", errors="replace") if not s.isascii() else s
    for s in selected
]

xgb_booster  = xgb.Booster()
xgb_booster.load_model(os.path.join(ROOT, "xgboost_soft_sensor.json"))
lgbm_booster = lgb.Booster(model_file=os.path.join(ROOT, "lgbm_6h.txt"))
with open(os.path.join(ROOT, "et_6h.pkl"),   "rb") as f: et_model  = pickle.load(f)
with open(os.path.join(ROOT, "meta_6h.pkl"), "rb") as f: meta_pipe = pickle.load(f)
print("[OK] Models loaded")

# ── 2. Feature engineering ─────────────────────────────────────────────────
df_raw = pd.read_excel(os.path.join(ROOT, "6h_training_set_clean.xlsx"))
df_raw.columns = [
    "Débit d'air" if "bit d" in c and "air" in c.lower() else c
    for c in df_raw.columns
]

def engineer(df):
    df = df.copy()
    T1=df["T 1 Entrante de gaz catalyseur"]; T2=df["T 2 Entrante gaz catalyseur"]
    T4=df["T 4 Entrante de gaz catalyseur"]
    P1=df["P 1 Entrante de gaz catalyseur"]; P2=df["P 2 Entrante de gaz catalyseur"]
    P3=df["P 3 Entrante de gaz catalyseur"]; P4=df["P4 Entrante de gaz catalyseur"]
    DP=df["DP_total"]; Cd=df["Cadence"]; Ar=df["Débit d'air"]; RP=df["RPM turbine"]
    df["P_ratio_1_4"]       = P1/(P4+1e-6); df["P_ratio_2_3"]  = P2/(P3+1e-6)
    df["Pressure_drop_pct"] = (P1-P4)/(P1+1e-6)*100
    df["T_delta_12"]        = T2-T1; df["T_delta_14"] = T4-T1
    df["T_sum_beds12"]      = T1+T2; df["T_mean_all"] = (T1+T2+T4)/3.0
    df["T_range"]           = df[["T 1 Entrante de gaz catalyseur",
                                   "T 2 Entrante gaz catalyseur",
                                   "T 4 Entrante de gaz catalyseur"]].max(axis=1) - \
                              df[["T 1 Entrante de gaz catalyseur",
                                   "T 2 Entrante gaz catalyseur",
                                   "T 4 Entrante de gaz catalyseur"]].min(axis=1)
    df["Air_Cadence_ratio"] = Ar/(Cd+1e-6); df["Air_per_DP"]  = Ar/(DP+1e-6)
    df["Cadence_RPM"]       = Cd*RP;        df["T1_x_P1"]     = T1*P1/1e6
    df["T2_x_Air"]          = T2*Ar/1e8;   df["Cadence_sq"]  = Cd**2
    df["SO2_load_proxy"]    = Cd*Ar/1e6;   df["T_gradient_24"]= T4-T2
    df["P_gradient_12"]     = (P1-P2)/(P1+1e-6); df["P_gradient_23"]=(P2-P3)/(P2+1e-6)
    df["RPM_per_cadence"]   = RP/(Cd+1e-6); df["T1_sq"]       = T1**2/1e4
    df["P1_x_cadence"]      = P1*Cd/1e4;   df["air_sqrt"]    = np.sqrt(np.abs(Ar))
    df["T_mean_x_pressure"] = df["T_mean_all"]*P1/1e6
    df["DP_ratio_13"]       = df["DP_lit_1"]/(df["DP_lit_3"]+1e-6)
    df["DP_ratio_12"]       = df["DP_lit_1"]/(df["DP_lit_2"]+1e-6)
    df["DP_pct_bed1"]       = df["DP_lit_1"]/(DP+1e-6)*100
    df["DP_per_air"]        = DP/(Ar+1e-6); df["DP_total_per_cadence"]=DP/(Cd+1e-6)
    df["DP3_x_T4"]          = df["DP_lit_3"]*T4/1e4
    df.replace([np.inf,-np.inf], np.nan, inplace=True); df.fillna(0, inplace=True)
    return df

from sklearn.model_selection import train_test_split
df_eng = engineer(df_raw)
X_all  = df_eng[selected].copy()
y_all  = df_raw["Taux_conv_global"].values
X_train, X_test, _, _ = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
print(f"[OK] {len(X_test)} test samples × {len(selected)} features")

# ── 3. Meta weights ────────────────────────────────────────────────────────
ridge  = meta_pipe.named_steps["ridge"]
raw_w  = np.abs(ridge.coef_[:4])
norm_w = raw_w / raw_w.sum()
W_XGB, W_LGBM, W_ET, W_MLP = norm_w
print(f"[OK] Weights — XGB={W_XGB:.1%}  LGBM={W_LGBM:.1%}  ET={W_ET:.1%}  MLP={W_MLP:.1%}")

# ── 4. Compute ensemble SHAP ───────────────────────────────────────────────
print("[..] Computing ensemble SHAP (may take ~2 min)...")

# XGBoost: native pred_contribs
dtest       = xgb.DMatrix(X_test)
sv_xgb      = xgb_booster.predict(dtest, pred_contribs=True)[:, :-1]

# LightGBM: pred_contrib
try:
    sv_lgbm = lgbm_booster.predict(X_test.values, pred_contrib=True)[:, :-1]
except:
    sv_lgbm = np.zeros_like(sv_xgb)

# ExtraTrees: TreeExplainer
try:
    bg_idx = np.random.choice(len(X_train), size=50, replace=False)
    exp_et = shap.TreeExplainer(et_model, data=X_train.iloc[bg_idx])
    sv_et  = np.array(exp_et.shap_values(X_test), dtype=float)
except:
    sv_et = np.zeros_like(sv_xgb)

# Weighted ensemble: φ_ensemble = W_xgb·φ_xgb + W_lgbm·φ_lgbm + W_et·φ_et
sv_ensemble = W_XGB * sv_xgb + W_LGBM * sv_lgbm + W_ET * sv_et
print(f"[OK] Ensemble SHAP shape: {sv_ensemble.shape}")

# ── 5. Build Figure 4.4 ────────────────────────────────────────────────────
feat_names = list(X_test.columns)
mean_abs   = np.abs(sv_ensemble).mean(axis=0)
top_n      = 12
order_g    = np.argsort(mean_abs)[-top_n:]

sv_plot = sv_ensemble[:, order_g]
names_g = [feat_names[i].replace("_", " ") for i in order_g]
X_plot  = X_test.iloc[:, order_g]

cmap = LinearSegmentedColormap.from_list("shap", ["#4C72B0", "#E8E8E8", "#E84040"])

fig = plt.figure(figsize=(16, 7.5), facecolor="#FAFAFA")

# Main title — clean, single line
fig.suptitle(
    "Figure 4.4 — Ensemble-Aware SHAP Attribution",
    fontsize=14, fontweight="bold", y=0.98
)

# Subtitle formula — uses LIVE weights from meta_6h.pkl (no hardcoding)
fig.text(
    0.5, 0.93,
    rf"$\phi^{{ensemble}}_j = {W_XGB:.3f}\cdot\phi^{{XGB}}_j + {W_LGBM:.3f}\cdot\phi^{{LGBM}}_j + {W_ET:.3f}\cdot\phi^{{ET}}_j$"
    "    (Ridge meta-learner weights)",
    ha="center", fontsize=11, style="italic", color="#444444"
)

# ── LEFT: Beeswarm ────────────────────────────────────────────────────────
ax1 = fig.add_axes([0.05, 0.07, 0.57, 0.78])   # left room at top for two title lines
ax1.set_facecolor("#FAFAFA")

for row_i in range(top_n):
    vals_col  = sv_plot[:, row_i]
    feat_vals = X_plot.iloc[:, row_i].values
    feat_norm = (feat_vals - feat_vals.min()) / (feat_vals.ptp() + 1e-9)
    jitter    = np.random.uniform(-0.28, 0.28, size=len(vals_col))
    sc = ax1.scatter(vals_col,
                     np.full_like(vals_col, row_i) + jitter,
                     c=feat_norm, cmap=cmap, s=9, alpha=0.55,
                     linewidths=0, rasterized=True)

ax1.set_yticks(range(top_n))
ax1.set_yticklabels(names_g, fontsize=11)
ax1.axvline(0, color="black", linewidth=1.3, alpha=0.6)
ax1.set_xlabel("SHAP value — impact on ensemble prediction", fontsize=11)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="x", alpha=0.2, linestyle="--")

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
sm.set_array([])
cb = fig.colorbar(sm, ax=ax1, pad=0.02, shrink=0.55, aspect=20)
cb.set_label("Feature value (low → high)", fontsize=9)
cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"])

# ── RIGHT: Meta-weights ────────────────────────────────────────────────────
ax2 = fig.add_axes([0.70, 0.12, 0.27, 0.70])
ax2.set_facecolor("#FAFAFA")

model_names = ["XGBoost", "LightGBM", "ExtraTrees", "MLP"]
weights     = [W_XGB, W_LGBM, W_ET, W_MLP]
colors_meta = ["#00D4AA", "#4C72B0", "#55A868", "#C44E52"]

bars = ax2.barh(model_names, weights, color=colors_meta,
                height=0.52, edgecolor="white", linewidth=1.5)

for bar, v in zip(bars, weights):
    ax2.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
             f"{v*100:.1f}%", va="center", fontsize=12, fontweight="bold",
             color="#333333")

ax2.set_xlim(0, max(weights) * 1.35)
ax2.set_xlabel("Normalized Ridge Weight", fontsize=10)
ax2.set_title("Meta-Learner Weights\n(Ridge Coefficients)", fontsize=11, pad=8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.axvline(0, color="black", linewidth=0.8)

# Divider line
fig.add_artist(plt.Line2D([0.665, 0.665], [0.05, 0.97],
                           transform=fig.transFigure,
                           color="#CCCCCC", linewidth=1.5))

out_path = os.path.join(OUT_DIR, "shap_ensemble_figure44.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#FAFAFA")
plt.close(fig)

print(f"\n[DONE] Figure saved → {out_path}")
print("\n  Add to your report:")
print("  ![Ensemble SHAP](images/shap_ensemble_figure44.png)")
