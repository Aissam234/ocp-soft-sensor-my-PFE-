"""
generate_shap_plots.py
======================
Generates 4 publication-quality SHAP figures for Chapter 4.5.2
"Custom Meta-Weighted SHAP Algorithm" in the PFE report.

Figures produced:
  1. shap_waterfall_single.png   — Waterfall for one real prediction
  2. shap_beeswarm_global.png    — Global beeswarm (all test samples)
  3. shap_bar_global.png         — Mean |SHAP| bar chart (clean comparison)
  4. shap_model_weights.png      — Ridge meta weights pie/bar chart

Run with:
    python generate_shap_plots.py

Output → Final_Report_English/images/  (ready to embed in the report)
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import pickle

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

ROOT    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "Final_Report_English", "images")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       11,
    "axes.titlesize":  13,
    "axes.titleweight":"bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi":      150,
})

ACCENT   = "#00D4AA"
NEG_COL  = "#E84040"
POS_COL  = "#00D4AA"
GREY     = "#888888"
BG       = "#FAFAFA"

print("=" * 60)
print("  SHAP Plot Generator — SP3 Soft-Sensor v7")
print("=" * 60)

# ─── 1. Load models ────────────────────────────────────────────────────────
print("\n[1/5] Loading models...")

import shap
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

with open(os.path.join(ROOT, "xgboost_soft_sensor_features.json")) as f:
    feat_info = json.load(f)

selected = feat_info["selected"]
# Fix mojibake: JSON was saved with wrong encoding (latin-1 read as utf-8)
selected = [
    s.encode("latin-1").decode("utf-8", errors="replace") if not s.isascii() else s
    for s in selected
]
logit_lo = feat_info.get("logit_lo", 98.0)

xgb_model = xgb.XGBRegressor()
xgb_model.load_model(os.path.join(ROOT, "xgboost_soft_sensor.json"))

lgbm_booster = lgb.Booster(model_file=os.path.join(ROOT, "lgbm_6h.txt"))

with open(os.path.join(ROOT, "et_6h.pkl"),   "rb") as f: et_model   = pickle.load(f)
with open(os.path.join(ROOT, "meta_6h.pkl"), "rb") as f: meta_pipe  = pickle.load(f)
with open(os.path.join(ROOT, "scaler_6h.pkl"), "rb") as f: scaler   = pickle.load(f)

print("  [OK] XGBoost, LightGBM, ExtraTrees, Ridge meta loaded")

# ─── 2. Load real data ─────────────────────────────────────────────────────
print("\n[2/5] Loading & engineering features (full v7 pipeline)...")

df_raw = pd.read_excel(os.path.join(ROOT, "6h_training_set_clean.xlsx"))

# Normalise French column names that may have encoding issues
col_map = {c: c.encode("latin-1").decode("utf-8", errors="replace")
           for c in df_raw.columns if not c.isascii()}
# Simpler: just rename the air flow column to its canonical form
df_raw.columns = [
    "Débit d'air" if "bit d" in c and "air" in c.lower() else c
    for c in df_raw.columns
]

# ── Replicate _engineer() from preprocess.py ──────────────────────────────
def engineer(df):
    df = df.copy()
    T1 = df["T 1 Entrante de gaz catalyseur"]
    T2 = df["T 2 Entrante gaz catalyseur"]
    T4 = df["T 4 Entrante de gaz catalyseur"]
    P1 = df["P 1 Entrante de gaz catalyseur"]
    P2 = df["P 2 Entrante de gaz catalyseur"]
    P3 = df["P 3 Entrante de gaz catalyseur"]
    P4 = df["P4 Entrante de gaz catalyseur"]
    DP = df["DP_total"]; Cd = df["Cadence"]
    Ar = df["Débit d'air"]; RP = df["RPM turbine"]
    # v6
    df["P_ratio_1_4"]       = P1 / (P4 + 1e-6)
    df["P_ratio_2_3"]       = P2 / (P3 + 1e-6)
    df["Pressure_drop_pct"] = (P1 - P4) / (P1 + 1e-6) * 100
    df["T_delta_12"]        = T2 - T1
    df["T_delta_14"]        = T4 - T1
    df["T_sum_beds12"]      = T1 + T2
    df["T_mean_all"]        = (T1 + T2 + T4) / 3.0
    df["T_range"]           = df[["T 1 Entrante de gaz catalyseur",
                                  "T 2 Entrante gaz catalyseur",
                                  "T 4 Entrante de gaz catalyseur"]].max(axis=1) - \
                              df[["T 1 Entrante de gaz catalyseur",
                                  "T 2 Entrante gaz catalyseur",
                                  "T 4 Entrante de gaz catalyseur"]].min(axis=1)
    df["Air_Cadence_ratio"] = Ar / (Cd + 1e-6)
    df["Air_per_DP"]        = Ar / (DP + 1e-6)
    df["Cadence_RPM"]       = Cd * RP
    df["T1_x_P1"]           = T1 * P1 / 1e6
    df["T2_x_Air"]          = T2 * Ar / 1e8
    df["Cadence_sq"]        = Cd ** 2
    # v7
    df["SO2_load_proxy"]    = Cd * Ar / 1e6
    df["T_gradient_24"]     = T4 - T2
    df["P_gradient_12"]     = (P1 - P2) / (P1 + 1e-6)
    df["P_gradient_23"]     = (P2 - P3) / (P2 + 1e-6)
    df["RPM_per_cadence"]   = RP / (Cd + 1e-6)
    df["T1_sq"]             = T1 ** 2 / 1e4
    df["P1_x_cadence"]      = P1 * Cd / 1e4
    df["air_sqrt"]          = np.sqrt(np.abs(Ar))
    df["T_mean_x_pressure"] = df["T_mean_all"] * P1 / 1e6
    df["DP_ratio_13"]       = df["DP_lit_1"] / (df["DP_lit_3"] + 1e-6)
    df["DP_ratio_12"]       = df["DP_lit_1"] / (df["DP_lit_2"] + 1e-6)
    df["DP_pct_bed1"]       = df["DP_lit_1"] / (DP + 1e-6) * 100
    df["DP_per_air"]        = DP / (Ar + 1e-6)
    df["DP_total_per_cadence"] = DP / (Cd + 1e-6)
    df["DP3_x_T4"]          = df["DP_lit_3"] * T4 / 1e4
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df

df_eng = engineer(df_raw)

# Use only the features the model was trained on (from features JSON)
X_all = df_eng[selected].copy()
y_all = df_raw["Taux_conv_global"].values

print(f"  [OK] {len(X_all)} samples × {len(selected)} features (engineered)")

# Deterministic split matching training (random_state=42, test_size=0.2)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42
)
print(f"  [OK] Train={len(X_train)}  Test={len(X_test)}")


# ─── 3. Compute meta weights from Ridge ────────────────────────────────────
print("\n[3/5] Computing meta-learner weights...")

ridge     = meta_pipe.named_steps["ridge"]
raw_w     = np.abs(ridge.coef_[:4])    # [xgb, lgbm, et, mlp]
norm_w    = raw_w / raw_w.sum()
W_XGB, W_LGBM, W_ET, W_MLP = norm_w

print(f"  Ridge weights → XGB={W_XGB:.3f}  LGBM={W_LGBM:.3f}  ET={W_ET:.3f}  MLP={W_MLP:.3f}")

# ─── 4. Compute SHAP values for all test samples ───────────────────────────
print("\n[4/5] Computing ensemble SHAP values (this may take ~1 minute)...")

# Background = 100-sample summary for speed
bg_idx = np.random.choice(len(X_train), size=min(100, len(X_train)), replace=False)
X_bg   = X_train.iloc[bg_idx]

# XGBoost SHAP — use native Booster.predict(pred_contribs=True)
# This bypasses the base_score string bug in shap.TreeExplainer
print("  Computing XGBoost SHAP...")
xgb_booster = xgb.Booster()
xgb_booster.load_model(os.path.join(ROOT, "xgboost_soft_sensor.json"))
dtest   = xgb.DMatrix(X_test)
# pred_contribs returns shape (n_samples, n_features + 1); last col = bias
contrib_xgb = xgb_booster.predict(dtest, pred_contribs=True)
sv_xgb      = contrib_xgb[:, :-1]    # drop bias column → (n_test, n_feat)
print(f"  [OK] XGBoost SHAP shape: {sv_xgb.shape}")

# LightGBM SHAP via predict with pred_contrib
print("  Computing LightGBM SHAP...")
try:
    contrib_lgbm = lgbm_booster.predict(X_test.values, pred_contrib=True)
    sv_lgbm      = contrib_lgbm[:, :-1]           # drop bias column
except Exception as e:
    print(f"  [WARN] LGBM contrib fallback: {e}")
    sv_lgbm = np.zeros_like(sv_xgb)

# ExtraTrees SHAP
print("  Computing ExtraTrees SHAP...")
try:
    exp_et = shap.TreeExplainer(et_model, data=X_bg)
    sv_et  = np.array(exp_et.shap_values(X_test), dtype=float)
except Exception as e:
    print(f"  [WARN] ET fallback to zeros: {e}")
    sv_et = np.zeros_like(sv_xgb)

# Weighted ensemble SHAP
sv_ensemble = W_XGB * sv_xgb + W_LGBM * sv_lgbm + W_ET * sv_et
# MLP weight is near-zero (~2.3%), treated as zero (no reliable SHAP decomposition)

print(f"  [OK] Ensemble SHAP computed — shape: {sv_ensemble.shape}")

# ─── 5. Generate Figure 1: Waterfall for one sample ───────────────────────
print("\n[5/5] Generating plots...")

# Pick a representative sample (median prediction)
xgb_preds = xgb_model.predict(X_test)
median_idx = int(np.argsort(np.abs(xgb_preds - np.median(xgb_preds)))[0])
sv_single  = sv_ensemble[median_idx]
feat_names = list(X_test.columns)

# Sort by absolute value
order     = np.argsort(np.abs(sv_single))[::-1][:15]   # top 15
vals_top  = sv_single[order]
names_top = [feat_names[i] for i in order]

# --- Figure 1: Waterfall ---
fig1, ax1 = plt.subplots(figsize=(10, 6))
fig1.patch.set_facecolor(BG)
ax1.set_facecolor(BG)

colors = [POS_COL if v > 0 else NEG_COL for v in vals_top[::-1]]
bars   = ax1.barh(range(len(vals_top)), vals_top[::-1],
                  color=colors, height=0.6, edgecolor="white", linewidth=0.5)

for i, (bar, v) in enumerate(zip(bars, vals_top[::-1])):
    sign = "+" if v > 0 else ""
    ax1.text(v + (0.00005 if v >= 0 else -0.00005), i,
             f"{sign}{v:.5f}",
             va="center", ha="left" if v >= 0 else "right",
             fontsize=9, fontweight="bold",
             color=POS_COL if v > 0 else NEG_COL)

ax1.set_yticks(range(len(vals_top)))
ax1.set_yticklabels([n.replace("_", " ") for n in names_top[::-1]], fontsize=10)
ax1.axvline(0, color="black", linewidth=1.2, alpha=0.5)
ax1.set_xlabel("SHAP Value (impact on logit-transformed prediction)", fontsize=11)
ax1.set_title(
    "Figure 4.4 — Ensemble-Aware SHAP: Waterfall for a Single Prediction\n"
    f"Weights: XGB={W_XGB:.1%} · LGBM={W_LGBM:.1%} · ET={W_ET:.1%} · MLP={W_MLP:.1%}",
    fontsize=12, pad=12
)

pos_patch = mpatches.Patch(color=POS_COL, label="Positive contribution (↑ conversion rate)")
neg_patch = mpatches.Patch(color=NEG_COL, label="Negative contribution (↓ conversion rate)")
ax1.legend(handles=[pos_patch, neg_patch], loc="lower right", fontsize=9)

plt.tight_layout()
path1 = os.path.join(OUT_DIR, "shap_waterfall_single.png")
fig1.savefig(path1, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig1)
print(f"  [OK] Waterfall plot → {path1}")

# --- Figure 2: Beeswarm (global summary) ---
fig2, ax2 = plt.subplots(figsize=(11, 7))
fig2.patch.set_facecolor(BG)
ax2.set_facecolor(BG)

# Compute mean |SHAP| per feature for ordering
mean_abs  = np.abs(sv_ensemble).mean(axis=0)
order_g   = np.argsort(mean_abs)[-15:]              # top 15

sv_plot   = sv_ensemble[:, order_g]                 # (n_test, 15)
names_g   = [feat_names[i] for i in order_g]
X_plot    = X_test.iloc[:, order_g]

# Normalize feature values to [0, 1] for color
cmap = LinearSegmentedColormap.from_list("shap_cmap", ["#4C72B0", "#DDDDDD", "#E84040"])

for row_i in range(len(names_g)):
    feat_idx  = row_i
    vals_col  = sv_plot[:, feat_idx]
    feat_vals = X_plot.iloc[:, feat_idx].values
    feat_norm = (feat_vals - feat_vals.min()) / (feat_vals.ptp() + 1e-9)

    # Jitter on y axis for beeswarm effect
    jitter    = np.random.uniform(-0.25, 0.25, size=len(vals_col))
    ax2.scatter(vals_col, np.full_like(vals_col, row_i) + jitter,
                c=feat_norm, cmap=cmap, s=8, alpha=0.55,
                linewidths=0, rasterized=True)

ax2.set_yticks(range(len(names_g)))
ax2.set_yticklabels([n.replace("_", " ") for n in names_g], fontsize=10)
ax2.axvline(0, color="black", linewidth=1.2, alpha=0.5)
ax2.set_xlabel("SHAP Value (impact on model output)", fontsize=11)
ax2.set_title(
    "Figure 4.5 — Global Ensemble-Aware SHAP Summary (Beeswarm)\n"
    f"All {len(X_test)} test samples · Top 15 features by mean |SHAP|",
    fontsize=12, pad=12
)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
sm.set_array([])
cb = fig2.colorbar(sm, ax=ax2, pad=0.01, shrink=0.6)
cb.set_label("Feature value\n(low → high)", fontsize=9)
cb.set_ticks([0, 0.5, 1])
cb.set_ticklabels(["Low", "Medium", "High"])

plt.tight_layout()
path2 = os.path.join(OUT_DIR, "shap_beeswarm_global.png")
fig2.savefig(path2, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig2)
print(f"  [OK] Beeswarm plot → {path2}")

# --- Figure 3: Mean |SHAP| bar chart ---
fig3, ax3 = plt.subplots(figsize=(10, 6))
fig3.patch.set_facecolor(BG)
ax3.set_facecolor(BG)

mean_shap_top = mean_abs[order_g]
colors_bar    = plt.cm.RdYlGn(np.linspace(0.2, 0.85, len(names_g)))[::-1]

bars3 = ax3.barh(range(len(names_g)), mean_shap_top,
                 color=colors_bar, height=0.65, edgecolor="white")

for bar, v in zip(bars3, mean_shap_top):
    ax3.text(v + 0.000005, bar.get_y() + bar.get_height() / 2,
             f"{v:.5f}", va="center", fontsize=9, fontweight="bold")

ax3.set_yticks(range(len(names_g)))
ax3.set_yticklabels([n.replace("_", " ") for n in names_g], fontsize=10)
ax3.set_xlabel("Mean |SHAP| — Average impact on model output", fontsize=11)
ax3.set_title(
    "Figure 4.6 — Global Feature Importance via Ensemble SHAP\n"
    "Mean absolute SHAP value aggregated across all test samples",
    fontsize=12, pad=12
)

plt.tight_layout()
path3 = os.path.join(OUT_DIR, "shap_bar_global.png")
fig3.savefig(path3, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig3)
print(f"  [OK] Bar chart → {path3}")

# --- Figure 4: Ridge Meta-Weights visualization ---
fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(12, 5))
fig4.patch.set_facecolor(BG)

model_names  = ["XGBoost", "LightGBM", "ExtraTrees", "MLP"]
weights      = [W_XGB, W_LGBM, W_ET, W_MLP]
colors_meta  = ["#00D4AA", "#4C72B0", "#55A868", "#C44E52"]

# Left: horizontal bar
bars4 = ax4a.barh(model_names, weights, color=colors_meta,
                  height=0.55, edgecolor="white")
for bar, v, name in zip(bars4, weights, model_names):
    ax4a.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
              f"{v*100:.1f}%", va="center", fontsize=13, fontweight="bold")
ax4a.set_xlim(0, max(weights) * 1.3)
ax4a.set_xlabel("Normalized Ridge Coefficient Weight", fontsize=11)
ax4a.set_title("Meta-Learner Weights\n(Ridge Regression Coefficients)", fontsize=12)
ax4a.set_facecolor(BG)
ax4a.spines["top"].set_visible(False)
ax4a.spines["right"].set_visible(False)

# Right: pie chart
wedges, texts, autotexts = ax4b.pie(
    weights,
    labels=model_names,
    colors=colors_meta,
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 2},
    textprops={"fontsize": 12},
)
for at in autotexts:
    at.set_fontsize(11)
    at.set_fontweight("bold")
    at.set_color("white")
ax4b.set_title("Ensemble Contribution\nby Model", fontsize=12)
ax4b.set_facecolor(BG)

fig4.suptitle(
    "Figure 4.7 — Ridge Meta-Learner Weights: XGBoost Dominates the Ensemble\n"
    "Coefficients extracted from the trained Ridge(α=0.01) meta-pipeline",
    fontsize=12, y=1.02
)

plt.tight_layout()
path4 = os.path.join(OUT_DIR, "shap_model_weights.png")
fig4.savefig(path4, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig4)
print(f"  [OK] Model weights chart → {path4}")

# ─── Summary ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  ALL SHAP FIGURES GENERATED SUCCESSFULLY")
print("=" * 60)
print(f"\n  Output directory: {OUT_DIR}")
print("\n  Files created:")
print(f"    shap_waterfall_single.png  → Figure 4.4 (Waterfall single sample)")
print(f"    shap_beeswarm_global.png   → Figure 4.5 (Global beeswarm)")
print(f"    shap_bar_global.png        → Figure 4.6 (Mean |SHAP| bar)")
print(f"    shap_model_weights.png     → Figure 4.7 (Ridge weights pie+bar)")
print("\n  Add to your report (pfe_report_part4_en.md or equivalent):")
print("    ![SHAP Waterfall](images/shap_waterfall_single.png)")
print("    ![SHAP Beeswarm](images/shap_beeswarm_global.png)")
print("    ![SHAP Bar](images/shap_bar_global.png)")
print("    ![Meta Weights](images/shap_model_weights.png)")
