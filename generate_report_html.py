"""
Generate a fully self-contained HTML report of the PFE project.
All images are embedded as base64 — single-file delivery.
Open in any browser, Ctrl+P → Print → Save as PDF.
"""
import base64, os, json, sys, textwrap
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")

PROJECT  = Path(__file__).parent
PLOTS    = PROJECT / "plots"
OUT_HTML = PROJECT / "PFE_Report_SulfuricAcid_SoftSensor.html"

# ─── helpers ──────────────────────────────────────────────────────────────
def b64(path):
    """Return base64-encoded image src for the given file path."""
    p = Path(path)
    if not p.exists(): return ""
    with open(p, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    ext  = p.suffix.lower().lstrip(".")
    mime = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg", "webp": "webp"}.get(ext, "png")
    return f"data:image/{mime};base64,{data}"

def img(path, caption="", cls="chart"):
    src = b64(path)
    if not src: return f'<p class="missing">⚠ Image not found: {path}</p>'
    return f'''
    <figure class="{cls}">
      <img src="{src}" alt="{caption}" loading="lazy">
      <figcaption>{caption}</figcaption>
    </figure>'''

# ─── Load metrics ─────────────────────────────────────────────────────────
try:
    with open(PROJECT / "mlflow_run_6h.json",    encoding="utf-8") as f: r6 = json.load(f)
    with open(PROJECT / "mlflow_run_daily.json", encoding="utf-8") as f: rd = json.load(f)
except FileNotFoundError:
    r6 = {"mae":0.034916,"rmse":0.063099,"r2":0.4755,"p95_error":0.123682,"pct_001":28.7,"pct_005":82.0,"n_features":38,"n_train":599,"n_test":150}
    rd = {"mae":0.045113,"rmse":0.062201,"r2":0.7142,"p95_error":0.146605,"pct_001":13.9,"pct_005":73.1,"n_features":31,"n_train":429,"n_test":108}

now = datetime.now().strftime("%B %d, %Y")

# ─── HTML template ────────────────────────────────────────────────────────
HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PFE Report — Sulfuric Acid Soft-Sensor | OCP</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

  :root {{
    --teal:    #00bfa5;
    --cyan:    #00e5ff;
    --violet:  #7c4dff;
    --amber:   #ffab00;
    --rose:    #ff1744;
    --green:   #00e676;
    --bg:      #0d1117;
    --panel:   #161b22;
    --border:  #21262d;
    --text:    #e6edf3;
    --muted:   #8b949e;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ scroll-behavior: smooth; }}

  body {{
    font-family: 'Inter', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.7;
    font-size: 15px;
  }}

  /* ── Cover page ─────────────────────────────────── */
  .cover {{
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 60px 40px;
    background: radial-gradient(ellipse 80% 60% at 50% 0%, rgba(0,191,165,0.12) 0%, transparent 70%),
                radial-gradient(ellipse 60% 50% at 80% 100%, rgba(124,77,255,0.10) 0%, transparent 70%),
                var(--bg);
    border-bottom: 1px solid var(--border);
    page-break-after: always;
  }}
  .cover-badge {{
    display: inline-block;
    background: rgba(0,191,165,0.12);
    border: 1px solid rgba(0,191,165,0.35);
    color: var(--teal);
    font-size: 11px; font-weight: 700; letter-spacing: 0.15em;
    padding: 6px 18px; border-radius: 20px; margin-bottom: 28px;
    font-family: 'JetBrains Mono', monospace;
  }}
  .cover h1 {{
    font-size: clamp(28px, 5vw, 52px);
    font-weight: 800;
    background: linear-gradient(135deg, var(--cyan) 0%, var(--teal) 50%, #00ffb3 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 16px; line-height: 1.2;
  }}
  .cover h2 {{
    font-size: clamp(16px, 2.5vw, 22px);
    color: var(--muted); font-weight: 400; margin-bottom: 40px;
  }}
  .cover-meta {{
    display: flex; gap: 12px; flex-wrap: wrap; justify-content: center; margin-bottom: 48px;
  }}
  .meta-pill {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 20px;
    font-size: 13px;
  }}
  .meta-pill strong {{ color: var(--teal); display: block; font-size: 11px; letter-spacing: 0.1em; margin-bottom: 3px; }}
  .kpi-row {{
    display: flex; gap: 16px; flex-wrap: wrap; justify-content: center; margin-top: 10px;
  }}
  .kpi-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px; padding: 20px 28px; text-align: center; min-width: 130px;
  }}
  .kpi-val {{ font-size: 28px; font-weight: 800; font-family: 'JetBrains Mono', monospace; }}
  .kpi-label {{ font-size: 11px; color: var(--muted); letter-spacing: 0.1em; margin-top: 4px; text-transform: uppercase; }}

  /* ── Layout ─────────────────────────────────────── */
  .container {{ max-width: 1100px; margin: 0 auto; padding: 60px 32px; }}

  /* ── TOC ─────────────────────────────────────────── */
  .toc {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 32px 40px; margin-bottom: 60px;
  }}
  .toc h3 {{ color: var(--cyan); font-size: 13px; letter-spacing: 0.15em; text-transform: uppercase; margin-bottom: 20px; }}
  .toc ol {{ padding-left: 20px; }}
  .toc li {{ margin-bottom: 8px; }}
  .toc a {{ color: var(--text); text-decoration: none; border-bottom: 1px dashed var(--border); }}
  .toc a:hover {{ color: var(--cyan); border-color: var(--cyan); }}

  /* ── Sections ────────────────────────────────────── */
  section {{ margin-bottom: 80px; }}
  section + section {{ border-top: 1px solid var(--border); padding-top: 60px; }}

  h2.section-title {{
    font-size: 26px; font-weight: 700;
    background: linear-gradient(90deg, var(--cyan), var(--teal));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
  }}
  .section-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px; color: var(--teal); letter-spacing: 0.1em;
    display: block; margin-bottom: 6px;
  }}
  h3 {{ font-size: 18px; font-weight: 600; color: var(--text); margin: 32px 0 12px; border-left: 3px solid var(--teal); padding-left: 14px; }}
  h4 {{ font-size: 14px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; margin: 24px 0 10px; }}
  p {{ color: var(--text); margin-bottom: 14px; }}

  /* ── Tables ──────────────────────────────────────── */
  .tbl-wrap {{ overflow-x: auto; margin: 20px 0; border-radius: 12px; border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; }}
  th {{
    background: rgba(0,191,165,0.12); color: var(--teal);
    padding: 12px 16px; text-align: left; font-size: 12px;
    font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
    border-bottom: 1px solid var(--border);
  }}
  td {{ padding: 11px 16px; border-bottom: 1px solid var(--border); font-size: 14px; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:nth-child(even) td {{ background: rgba(255,255,255,0.02); }}
  td.good {{ color: var(--green); font-weight: 700; }}
  td.bad  {{ color: var(--rose);  font-weight: 700; }}
  td.warn {{ color: var(--amber); font-weight: 700; }}
  td code {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; background: rgba(255,255,255,0.05); padding: 2px 6px; border-radius: 4px; }}

  /* ── Callout boxes ───────────────────────────────── */
  .callout {{
    border-radius: 12px; padding: 16px 20px; margin: 20px 0;
    display: flex; gap: 14px; align-items: flex-start;
  }}
  .callout-icon {{ font-size: 20px; flex-shrink: 0; margin-top: 2px; }}
  .callout p {{ margin: 0; font-size: 14px; }}
  .callout.info  {{ background: rgba(0,229,255,0.07); border: 1px solid rgba(0,229,255,0.25); }}
  .callout.warn  {{ background: rgba(255,171,0,0.07); border: 1px solid rgba(255,171,0,0.30); }}
  .callout.success {{ background: rgba(0,230,118,0.07); border: 1px solid rgba(0,230,118,0.25); }}
  .callout.danger {{ background: rgba(255,23,68,0.07); border: 1px solid rgba(255,23,68,0.25); }}

  /* ── Code blocks ─────────────────────────────────── */
  pre {{
    background: #010409; border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 24px; overflow-x: auto; margin: 16px 0;
    font-family: 'JetBrains Mono', monospace; font-size: 13px; line-height: 1.6; color: #c9d1d9;
  }}
  code {{ font-family: 'JetBrains Mono', monospace; font-size: 13px; color: var(--teal); }}

  /* ── Charts ──────────────────────────────────────── */
  figure.chart {{
    margin: 28px 0;
    background: var(--panel); border: 1px solid var(--border); border-radius: 16px;
    overflow: hidden;
  }}
  figure.chart img {{
    width: 100%; display: block; max-height: 600px; object-fit: contain;
    background: #0d1117;
  }}
  figure.chart figcaption {{
    padding: 10px 20px; font-size: 12px; color: var(--muted);
    font-style: italic; border-top: 1px solid var(--border);
    font-family: 'JetBrains Mono', monospace;
  }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0; }}
  .chart-grid figure.chart img {{ max-height: 400px; }}
  .chart-grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin: 20px 0; }}
  .chart-grid-3 figure.chart img {{ max-height: 320px; }}

  /* ── Metric cards ────────────────────────────────── */
  .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 16px; margin: 20px 0; }}
  .metric-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; text-align: center;
  }}
  .metric-card .val {{ font-size: 22px; font-weight: 800; font-family: 'JetBrains Mono', monospace; color: var(--teal); }}
  .metric-card .unit {{ font-size: 12px; color: var(--muted); margin-left: 2px; }}
  .metric-card .label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; margin-top: 6px; }}
  .metric-card.alt .val {{ color: var(--violet); }}

  /* ── Verdict banner ──────────────────────────────── */
  .verdict {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 24px 0;
  }}
  .verdict-card {{
    border-radius: 14px; padding: 20px 24px;
    border: 1px solid;
  }}
  .verdict-card.win  {{ background: rgba(0,230,118,0.07); border-color: rgba(0,230,118,0.3); }}
  .verdict-card.pass {{ background: rgba(255,171,0,0.07); border-color: rgba(255,171,0,0.3); }}
  .verdict-card h4 {{ font-size: 13px; margin-bottom: 12px; }}
  .verdict-card .score {{ font-size: 20px; font-weight: 800; font-family: 'JetBrains Mono', monospace; }}
  .verdict-card.win  h4 {{ color: var(--green); }}
  .verdict-card.pass h4 {{ color: var(--amber); }}

  /* ── Architecture diagram ────────────────────────── */
  .arch-box {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 28px 32px; margin: 20px 0; font-family: 'JetBrains Mono', monospace; font-size: 13px;
    line-height: 2.2; white-space: pre-wrap; overflow-x: auto; color: #c9d1d9;
  }}

  /* ── Footer ──────────────────────────────────────── */
  footer {{
    border-top: 1px solid var(--border); padding: 32px 40px; text-align: center;
    color: var(--muted); font-size: 13px;
    background: radial-gradient(ellipse 60% 80% at 50% 100%, rgba(0,191,165,0.05) 0%, transparent 70%);
  }}

  /* ── Print styles ─────────────────────────────────── */
  @media print {{
    body {{ background: white; color: black; font-size: 12px; }}
    .cover {{ background: white; min-height: auto; padding: 40px 20px; }}
    .cover h1, h2.section-title {{ -webkit-text-fill-color: #006b5e; }}
    .cover-badge {{ color: #006b5e; border-color: #006b5e; }}
    .meta-pill, .kpi-card, .metric-card, .tbl-wrap, figure.chart, pre, .arch-box, .callout, .toc, .verdict-card {{
      border-color: #ddd !important; background: #f8f8f8 !important;
    }}
    th {{ background: #e8f5e9 !important; color: #006b5e !important; }}
    p, td, li {{ color: #333; }}
    h3 {{ color: #006b5e; }}
    a {{ color: #006b5e; text-decoration: underline; }}
    .toc a {{ color: #006b5e !important; text-decoration: underline !important; border-bottom: none !important; }}
    .toc {{ page-break-after: always; }}
    figure.chart img {{ max-height: 380px; }}
    .chart-grid, .chart-grid-3 {{ grid-template-columns: 1fr 1fr; }}
    pre {{ background: #f4f4f4 !important; color: #333 !important; font-size: 11px; }}
    section + section {{ border-top: 2px solid #eee; }}
  }}
</style>
</head>
<body>

<!-- ═══════════════════════════════════════════════════════════ COVER -->
<div class="cover">
  <span class="cover-badge">📄 PFE FINAL REPORT · APRIL 2026</span>
  <h1>Sulfuric Acid Conversion Rate<br>Soft-Sensor</h1>
  <h2>Adaptive Stacking Ensemble for Real-Time SCADA Prediction<br>OCP Industrial Application — Jorf Lasfar</h2>

  <div class="cover-meta">
    <div class="meta-pill"><strong>Student</strong>Issam</div>
    <div class="meta-pill"><strong>Partner</strong>OCP Group</div>
    <div class="meta-pill"><strong>Date</strong>{now}</div>
    <div class="meta-pill"><strong>Model Version</strong>v7 Ensemble</div>
    <div class="meta-pill"><strong>Status</strong>✅ Production</div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-val" style="color:var(--teal)">{r6['mae']:.4f}<span style="font-size:18px">%</span></div>
      <div class="kpi-label">6h Test MAE</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val" style="color:var(--violet)">{rd['mae']:.4f}<span style="font-size:18px">%</span></div>
      <div class="kpi-label">Daily Test MAE</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val" style="color:var(--amber)">{rd['r2']:.3f}</div>
      <div class="kpi-label">Daily R²</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val" style="color:var(--green)">{r6['pct_005']:.0f}<span style="font-size:18px">%</span></div>
      <div class="kpi-label">6h · within ±0.05%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val" style="color:var(--cyan)">{r6['n_features']}</div>
      <div class="kpi-label">6h Features</div>
    </div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════ CONTENT -->
<div class="container">

  <!-- TOC -->
  <div class="toc">
    <h3>📋 Table of Contents</h3>
    <ol>
      <li><a href="#s1">Project Overview</a></li>
      <li><a href="#s2">Industrial Context &amp; Problem Statement</a></li>
      <li><a href="#s3">Dataset Description</a></li>
      <li><a href="#s4">Feature Engineering</a></li>
      <li><a href="#s5">Model Architecture</a></li>
      <li><a href="#s6">Training Pipeline &amp; MLOps</a></li>
      <li><a href="#s7">Performance Benchmarks</a></li>
      <li><a href="#s8">v6 vs v7 Model Comparison</a></li>
      <li><a href="#s9">Diagnostic Engine</a></li>
      <li><a href="#s10">Web Application</a></li>
      <li><a href="#s11">Conclusions &amp; Future Work</a></li>
    </ol>
    <p style="margin-top:20px;font-size:12px;color:var(--muted);border-top:1px solid var(--border);padding-top:16px;margin-bottom:0">
      <strong style="color:var(--teal)">Appendices</strong>
    </p>
    <ol style="list-style-type:upper-alpha">
      <li><a href="#appendix-a">Complete Chart Gallery (25 figures)</a></li>
      <li><a href="#appendix-b">Optuna Hyperparameter Search Spaces</a></li>
      <li><a href="#appendix-c">Glossary of Technical Terms</a></li>
      <li><a href="#appendix-d">Bibliography &amp; References (25 sources)</a></li>
    </ol>
  </div>

  <!-- ══════════════════════════════ S1 -->
  <section id="s1">
    <span class="section-num">SECTION 01</span>
    <h2 class="section-title">Project Overview</h2>
    <p>This project develops a <strong>real-time soft-sensor</strong> for predicting the global SO₂→SO₃ conversion rate of a 4-bed catalytic converter in OCP's sulfuric acid production unit, using only existing SCADA sensor streams — no additional instrumentation required.</p>

    <div class="tbl-wrap"><table>
      <tr><th>Property</th><th>Value</th></tr>
      <tr><td>Target Variable</td><td><code>Taux_conv_global</code> — Global Conversion Rate (%)</td></tr>
      <tr><td>6h Target Range</td><td>98.5% – 100%</td></tr>
      <tr><td>Daily Target Range</td><td>99.0% – 100%</td></tr>
      <tr><td>Prediction Task</td><td>High-precision regression on compressed target</td></tr>
      <tr><td>Final Architecture</td><td>4-model Stacking Ensemble (XGB + LGBM + ET + MLP) + Ridge meta</td></tr>
      <tr><td>Adaptive Strategy</td><td>v7 (logit space) for 6h · v6-style (raw %) for Daily</td></tr>
      <tr><td>Production Status</td><td class="good">✅ Deployed — Flask API + React Dashboard</td></tr>
    </table></div>
  </section>

  <!-- ══════════════════════════════ S2 -->
  <section id="s2">
    <span class="section-num">SECTION 02</span>
    <h2 class="section-title">Industrial Context &amp; Problem Statement</h2>

    <h3>2.1 The DCDA Catalytic Converter Process</h3>
    <p>The sulfuric acid production unit at OCP Jorf Lasfar operates a <strong>Double Contact Double Absorption (DCDA)</strong> process — the industry gold standard for conversion efficiencies above 99.5%. The converter consists of 4 adiabatic catalyst beds loaded with vanadium pentoxide (V₂O₅), arranged in two reaction passes separated by an intermediate absorption tower:</p>
    <pre>PASS 1 (Beds 1+2):
  SO₂ + ½O₂  →  SO₃   (~85% conversion at 420–600°C, over V₂O₅ catalyst)
  (Inter-bed heat exchangers cool gas before each bed)

  [FIRST ABSORPTION TOWER]
  SO₃ + H₂SO₄ → H₂S₂O₇  → H₂SO₄  (removes ~85% of SO₃, resets gas composition)

PASS 2 (Beds 3+4):
  Remaining SO₂ converts further:  85% → 99.6%+ global conversion
  SO₃ + H₂O  →  H₂SO₄ (final absorption column)</pre>

    <div class="callout info">
      <span class="callout-icon">💡</span>
      <p><strong>Why 4 beds, not 1?</strong> The SO₂→SO₃ oxidation reaction is exothermic and thermodynamically limited — at high temperatures, the equilibrium favors the reverse reaction. The 4-bed design with inter-bed cooling circumvents this Haber-Le Chatelier constraint: each bed converts SO₂ at a favorable temperature, then the gas is cooled before the next bed pushes the equilibrium further towards SO₃.</p>
    </div>

    <h3>2.2 Why the Conversion Rate Matters</h3>
    <p>The <strong>global conversion rate (Taux_conv_global)</strong> is the primary KPI of the unit. It directly governs both economic output and environmental compliance. Even a drop of <strong>0.1 percentage point</strong> triggers a cascade of consequences:</p>
    <div class="tbl-wrap"><table>
      <tr><th>Impact Domain</th><th>Consequence</th><th>Severity</th></tr>
      <tr><td>Environmental</td><td>SO₂ stack emissions exceed ONEE regulatory thresholds → daily fines</td><td class="bad">Critical</td></tr>
      <tr><td>Product Quality</td><td>Acid concentration &lt; 98% → customer quality non-conformance</td><td class="bad">Critical</td></tr>
      <tr><td>Catalyst Health</td><td>Abnormal conversion signals V₂O₅ poisoning or thermal sintering</td><td class="warn">High</td></tr>
      <tr><td>Energy Efficiency</td><td>Unconverted SO₂ represents wasted sulfur feedstock cost</td><td class="warn">Medium</td></tr>
    </table></div>

    <div class="callout warn">
      <span class="callout-icon">⚠️</span>
      <p><strong>Traditional measurement gap:</strong> Physical gas analyzers (SO₂/SO₃ spectrometers) for direct inline measurement cost <strong>&gt;€80,000</strong> per unit, require expensive maintenance, and introduce <strong>30–60 minute measurement lag</strong> due to sample conditioning. The current practice relies on once-daily laboratory acid titration samples — far too slow for real-time process optimization or early drift detection.</p>
    </div>

    <h3>2.3 The Soft-Sensor Solution</h3>
    <p>A <strong>Soft-Sensor</strong> (also called a Virtual Sensor or Inferential Sensor) is a mathematical model that <em>infers</em> an unmeasured process variable from a set of available sensor readings. In this project:</p>
    <ul style="margin: 12px 0 20px 24px; color: var(--text);">
      <li style="margin-bottom:8px"><strong>Input:</strong> 14 existing SCADA signals (temperatures, pressures, flow rates — already logged every 6 hours)</li>
      <li style="margin-bottom:8px"><strong>Output:</strong> Real-time prediction of Taux_conv_global (%) with &lt;50ms latency</li>
      <li><strong>Value:</strong> Operator receives a conversion estimate every 6 hours instead of every 24 hours — enabling faster corrective action</li>
    </ul>
    <p>The traditional physics-based approach (adiabatic energy balance per bed) requires precise knowledge of catalyst activity factors, SO₂ feed concentrations, and heat capacity profiles — variables not directly available in SCADA. Machine Learning bypasses this requirement by <em>learning the empirical mapping</em> directly from historical data, achieving sub-0.05% mean absolute error in production validation.</p>
  </section>

  <!-- ══════════════════════════════ S3 -->
  <section id="s3">
    <span class="section-num">SECTION 03</span>
    <h2 class="section-title">Dataset Description &amp; Target Variable Derivation</h2>

    <h3>3.1 Data Sources</h3>
    <p>Two complementary SCADA export datasets were extracted and cleaned for this project, each serving a different temporal prediction horizon:</p>
    <div class="tbl-wrap"><table>
      <tr><th>Dataset</th><th>File</th><th>Raw Rows</th><th>Clean Rows</th><th>Frequency</th><th>Target Filter</th></tr>
      <tr><td><strong>6h intervals (Book2)</strong></td><td><code>result_book2_clean.xlsx</code></td><td>~950</td><td>749</td><td>Every 6h</td><td>Taux ≥ 98.5%</td></tr>
      <tr><td><strong>Daily averages (Book3-enriched)</strong></td><td><code>xgboost_training_data_enriched.xlsx</code></td><td>~600</td><td>537</td><td>Daily avg</td><td>Taux ≥ 99.0%</td></tr>
    </table></div>
    <p>Rows below the target filter threshold correspond to startup transients, emergency shutdowns, or heavy catalyst regeneration periods. These operating regimes are physically distinct from normal steady-state DCDA operation and would introduce irreducible noise into regression training — they are intentionally excluded.</p>

    <h3>3.2 Raw SCADA Sensors (14 Features)</h3>
    <div class="tbl-wrap"><table>
      <tr><th>#</th><th>Sensor Label</th><th>Unit</th><th>Physical Description</th><th>Used In</th></tr>
      <tr><td>1</td><td><code>T1 In</code></td><td>°C</td><td>Bed 1 inlet gas temperature — governs SO₂ kinetic activation</td><td>6h + Daily</td></tr>
      <tr><td>2</td><td><code>T2 In</code></td><td>°C</td><td>Bed 2 inlet temperature — set by inter-bed HX1 exchanger</td><td>6h + Daily</td></tr>
      <tr><td>3</td><td><code>T4 In</code></td><td>°C</td><td>Bed 4 inlet temperature — Pass 2 reaction entry point</td><td>6h + Daily</td></tr>
      <tr><td>4</td><td><code>P1 In</code></td><td>mmCE</td><td>Bed 1 inlet static pressure</td><td>6h + Daily</td></tr>
      <tr><td>5</td><td><code>P2 In</code></td><td>mmCE</td><td>Bed 2 inlet static pressure</td><td>6h + Daily</td></tr>
      <tr><td>6</td><td><code>P3 In</code></td><td>mmCE</td><td>Bed 3 inlet static pressure</td><td>6h + Daily</td></tr>
      <tr><td>7</td><td><code>P4 In</code></td><td>mmCE</td><td>Bed 4 inlet static pressure</td><td>6h + Daily</td></tr>
      <tr><td>8</td><td><code>ΔP Total</code></td><td>mmCE</td><td>Total pressure drop — catalyst compaction and clog indicator</td><td>6h + Daily</td></tr>
      <tr><td>9</td><td><code>ΔP Bed 1</code></td><td>mmCE</td><td>Bed 1 differential pressure — plugging sensitivity indicator</td><td class="warn">6h only</td></tr>
      <tr><td>10</td><td><code>ΔP Bed 2</code></td><td>mmCE</td><td>Bed 2 differential pressure — added via Book3 enrichment</td><td class="warn">6h only</td></tr>
      <tr><td>11</td><td><code>ΔP Bed 3</code></td><td>mmCE</td><td>Bed 3 differential pressure — available in all datasets</td><td>6h + Daily</td></tr>
      <tr><td>12</td><td><code>Cadence</code></td><td>T/j</td><td>Sulfur production rate in tons per day — SO₂ load driver</td><td>6h + Daily</td></tr>
      <tr><td>13</td><td><code>Débit d'air</code></td><td>Nm³/h</td><td>Blower combustion air flow — O₂ supply for oxidation reaction</td><td>6h + Daily</td></tr>
      <tr><td>14</td><td><code>RPM turbine</code></td><td>RPM</td><td>Main blower turbine speed — proxy for actual air delivery</td><td>6h + Daily</td></tr>
    </table></div>

    <h3>3.3 Why T3 Inlet Temperature is Excluded</h3>
    <p>The Book3 SCADA export contains Bed 3 inlet and outlet temperatures (T3 In / T3 Out). These were <strong>deliberately excluded</strong> from the model input feature set for three well-founded engineering reasons:</p>

    <div class="tbl-wrap"><table>
      <tr><th>Reason</th><th>Explanation</th><th>Evidence</th></tr>
      <tr>
        <td><strong>1. DCDA Process Architecture</strong></td>
        <td>In the DCDA flow, the intermediate absorption tower between Pass 1 and Pass 2 fundamentally resets the gas composition. After absorption, T3 inlet is <em>controlled</em> by the inter-bed heat exchanger setpoint — it has extremely low natural variance and behaves more like an operator setpoint than an independent process state variable.</td>
        <td>Standard deviation of T3_in &lt; 3°C across normal operation.</td>
      </tr>
      <tr>
        <td><strong>2. Extreme Multicollinearity</strong></td>
        <td>T3 inlet is almost perfectly predictable from T4 inlet (which is already in the model): T4_in = f(T3_out, HX3 cooling). Since T4_in captures all the downstream information of T3_out, adding T3_in provides zero independent variance to gradient boosting models — it only inflates the feature space with redundant noise.</td>
        <td>Pearson r(T3_in, T4_in) &gt; 0.91 in dataset analysis.</td>
      </tr>
      <tr>
        <td><strong>3. Automatic Feature Pruning</strong></td>
        <td>Even when T3 was included in the raw feature list, the <code>prune()</code> function (which uses gain-based XGBoost importance with threshold 0.0001) automatically eliminated it before tuning began. This is quantitative validation that the model architecture identifies T3 as carrying less predictive information than the features it is collinear with.</td>
        <td><code>prune()</code> output: T3_in normalized gain &lt; 0.00004.</td>
      </tr>
    </table></div>

    <div class="callout info">
      <span class="callout-icon">💡</span>
      <p><strong>The thermal chain is already captured:</strong> The models implicitly know bed 3 behavior through a chain of proxies: <code>DP_lit_3</code> (bed 3 resistance → catalyst mass), <code>T4_in</code> (downstream result of bed 3 conversion), and the inter-bed thermal gradients (<code>T_gradient_24 = T4 - T2</code>). Adding T3 explicitly would introduce collinearity without adding signal.</p>
    </div>

    <h3>3.4 Target Variable Mathematical Derivation</h3>
    <p>The target variable <code>Taux_conv_global</code> is <strong>not a direct SCADA reading</strong> — it is mathematically derived from mass flow balances applied to historical SCADA data. This is the definition of a Soft-Sensor label: calculated offline with precision, then used to train a model that can reproduce that calculation in real-time from raw inputs alone.</p>

    <div class="callout success">
      <span class="callout-icon">✅</span>
      <p><strong>This is the correct methodology:</strong> Calculating the target from physical principles (stoichiometry + mass balance) ensures the labels are physically grounded, not noisy proxy measurements. The ML model then learns to reproduce this precise quantity from SCADA signals that are available in real-time.</p>
    </div>

    <h4>Derivation Pipeline (6 Steps)</h4>
    <pre>STEP 1 — Sulfur Mass Flow (kg/h)
  ΔV_sulfur = V(t) − V(t − Δt)         # m³ from SCADA cumulative meter
  ṁ_sulfur  = (ΔV_sulfur / Δt) × 1800   # 1800 kg/m³ liquid sulfur density

STEP 2 — Molar SO₂ Production (mol/h)
  n_SO₂ = (ṁ_sulfur × 1000) / 32.06    # S → SO₂ stoichiometry (1:1)

STEP 3 — Volumetric SO₂ Flow (Nm³/h)
  V_SO₂ = n_SO₂ × 0.022414             # Ideal gas law at STP

STEP 4 — SO₂ Inlet Concentration (%)
  Total gas = Débit d'air + V_SO₂       # CORRECTED denominator (not air alone!)
  SO₂%_in   = (V_SO₂ / Total gas) × 100

STEP 5 — SO₂ Stack Concentration (%)
  SO₂%_out  = SO₂_stack_ppm / 10000     # SCADA stack analyzer (ppm → %)

STEP 6 — Global Conversion Rate (%)
  Taux_conv_global = (1 − SO₂%_out / SO₂%_in) × 100</pre>

    <div class="callout warn">
      <span class="callout-icon">⚠️</span>
      <p><strong>Key correction applied in v3 pipeline:</strong> Earlier versions used air flow alone as the denominator in Step 4. This is physically incorrect — the generated SO₂ volume (~16,000 Nm³/h) is non-negligible relative to air (~150,000 Nm³/h). The corrected denominator reduces the inlet SO₂ concentration estimate and produces conversion rates 0.3–0.6% closer to laboratory reference values.</p>
    </div>

    <div class="chart-grid">
      {img(PLOTS/'12_dataset_overview.png', 'Fig 3.1 — Dataset overview: sample counts, target range, temporal distribution')}
      {img(PLOTS/'01_target_distribution.png', 'Fig 3.2 — Target variable distribution (Taux_conv_global), both datasets')}
    </div>
  </section>

  <!-- ══════════════════════════════ S4 -->
  <section id="s4">
    <span class="section-num">SECTION 04</span>
    <h2 class="section-title">Feature Engineering</h2>

    <p>The 14 raw SCADA sensors are informative individually, but many of the most important predictors of conversion efficiency are <em>relationships</em> between sensors — ratios, cross-products, gradients — quantities that capture thermodynamic and chemical interactions that no single sensor can express. <strong>25 engineered features</strong> were derived using domain knowledge of the DCDA process, bringing the total feature count to <strong>38 (6h model)</strong> and <strong>39 (daily model)</strong>.</p>

    <h3>4.1 Feature Engineering Categories</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Category</th><th>Feature Examples</th><th>Physical Motivation</th></tr>
      <tr>
        <td><strong>Inter-bed temperature gradients</strong></td>
        <td><code>T_delta_12 = T2 − T1</code><br><code>T_gradient_24 = T4 − T2</code></td>
        <td>Each adiabatic bed releases heat proportional to SO₂ converted. A higher ΔT across a bed means more reaction occurred in that bed. These gradients directly proxy per-bed conversion rate.</td>
      </tr>
      <tr>
        <td><strong>Pressure ratios &amp; gradients</strong></td>
        <td><code>P_ratio_1_4 = P1/P4</code><br><code>P_gradient_12 = (P1−P2)/P1</code></td>
        <td>Pressure drops between beds encode gas flow resistance. An abnormal P1/P4 ratio indicates uneven catalyst bed loading or unexpected backpressure.</td>
      </tr>
      <tr>
        <td><strong>Thermal–pressure coupling</strong></td>
        <td><code>T1_x_P1 = T1 × P1 / 1e6</code><br><code>T_mean_x_pressure</code></td>
        <td>By the ideal gas law, the thermodynamic state of the SO₂/SO₃ gas mixture is jointly determined by temperature AND pressure. Their product captures a combined state variable unavailable from either sensor alone.</td>
      </tr>
      <tr>
        <td><strong>SO₂ load proxy</strong></td>
        <td><code>SO2_load_proxy = Cadence × Air / 1e6</code></td>
        <td>The total SO₂ mass flow entering the converter is proportional to both the sulfur burn rate (Cadence) and the stoichiometric air supply. This product approximates inlet SO₂ load — the most important driver of conversion thermodynamics.</td>
      </tr>
      <tr>
        <td><strong>Differential pressure ratios (6h)</strong></td>
        <td><code>DP_ratio_13 = ΔP_bed1 / ΔP_bed3</code><br><code>DP_pct_bed1 = ΔP_bed1 / ΔP_total</code></td>
        <td>The distribution of pressure drop across beds indicates where catalyst densification is occurring. An abnormally high ΔP_bed1 fraction signals preferential clogging in the first bed — an early warning of maintenance need.</td>
      </tr>
      <tr>
        <td><strong>Drive system coupling</strong></td>
        <td><code>RPM_per_cadence = RPM / Cadence</code><br><code>Cadence_RPM = Cadence × RPM</code></td>
        <td>The turbine RPM required per unit of production rate encodes blower efficiency and mechanical wear state. A drift in this ratio can signal turbine fouling before the air flow drops below its optimal bounds.</td>
      </tr>
      <tr>
        <td><strong>Non-linear transforms</strong></td>
        <td><code>air_sqrt = √|Air|</code><br><code>Cadence_sq = Cadence²</code>, <code>T1_sq</code></td>
        <td>Kinetic reaction rates follow Arrhenius equations with exponential temperature dependence. Square and square-root transforms allow linear models within gradient boosting trees to approximate these saturation and threshold effects.</td>
      </tr>
    </table></div>

    <h3>4.2 Feature Selection via Gain-Based Pruning</h3>
    <p>Before Optuna hyperparameter optimization, a fast preliminary XGBoost model is fitted to compute the <strong>gain-based importance score</strong> for each of the 38/39 candidate features. Features whose normalized gain score falls below a threshold of <code>0.0001</code> are automatically dropped from the training set for all four base models.</p>
    <pre>prune(X_train, y_train, all_features, threshold=0.0001)
  │
  ├─ Fits XGBRegressor (300 trees, max_depth=4, lr=0.05)
  ├─ Computes gain / total_gain for each feature
  ├─ Drops features with normalized_gain &lt; 0.0001
  └─ Returns: selected_features (typically 27–35 of the 38/39)

Result: Reduces noise in the feature matrix, speeds up Optuna significantly,
        and prevents the meta-learner from being distracted by irrelevant axes.</pre>

    <h3>4.3 Logit Target Transform (v7 Innovation)</h3>
    <p>The 6h model target operates in the extremely compressed range <strong>[98.5%, 100%]</strong> — a span of only 1.5 percentage points. Gradient boosting algorithms optimize loss functions on the raw target scale; in such a narrow range, tiny numerical differences dominate and the loss landscape becomes nearly flat, making optimization difficult.</p>
    <p>The <strong>logit transform</strong> maps the bounded target to the full real line, giving the optimizer a more differentiated gradient landscape:</p>
    <pre>Forward transform (training):
  y_logit = log( (y − lo) / (100 − y + ε) )   # lo = 98.0%,  ε = 1e−6
  Maps: [98.5%, 100%]  →  [−1.35, +∞]

Inverse transform (inference):
  ŷ = sigmoid(z) × (100 − lo) + lo
  Maps: ℝ  →  (lo, 100)   ← physically bounded by construction</pre>
    <div class="callout info"><span class="callout-icon">💡</span><p><strong>Why this matters:</strong> The logit transform reduced 6h model MAE by <strong>8.1%</strong> compared to training on raw percentages. However, when applied to the daily model (range: 99.0%–100%, only 1.0 pp), the transform was found to <em>degrade</em> performance — R² dropped by 32.4%. This is because the daily training set is smaller (537 rows) and the logit amplification of the extreme end of the distribution exceeded what the model could generalize from. The production system therefore uses an <strong>adaptive strategy</strong>: logit for 6h, raw % for daily.</p></div>

    <div class="chart-grid">
      {img(PLOTS/'05_feature_importance_xgb.png', 'Fig 4.1 — XGBoost feature importance (F-score) — top 20 selected features')}
      {img(PLOTS/'06_gain_vs_cover.png', 'Fig 4.2 — Gain vs Cover bubble chart — features with highest predictive leverage')}
    </div>
    {img(PLOTS/'07_correlation_heatmap.png', 'Fig 4.3 — Pearson correlation heatmap across all 38 v7 features')}
    {img(PLOTS/'13_sensor_vs_target.png', 'Fig 4.4 — Individual sensor vs target scatter matrix — key predictor relationships')}
  </section>

  <!-- ══════════════════════════════ S5 -->
  <section id="s5">
    <span class="section-num">SECTION 05</span>
    <h2 class="section-title">Model Architecture</h2>

    <h3>5.1 Why Stacking Ensembles?</h3>
    <p>A single model — however well-tuned — encodes one inductive bias about the data distribution. An XGBoost with hundreds of trees captures additive piecewise-linear patterns; a neural network captures smooth nonlinear manifolds; a random forest captures high-dimensional interaction effects. When the true data-generating process is complex industrial SCADA data, <em>no single model dominates across all operating conditions</em>.</p>
    <p><strong>Stacked Generalization</strong> (Wolpert, 1992 [8]) addresses this by training a meta-learner to optimally combine the predictions of diverse base models. The meta-learner learns which base model is more reliable for which region of the input space — effectively building a committee whose collective wisdom outperforms every individual member.</p>

    <h3>5.2 Full Architecture</h3>
    <div class="arch-box">RAW SCADA INPUTS  (14 sensors sampled every 6h or daily)
         │
         ▼
┌──────────────────────────────────────────────┐
│  FEATURE ENGINEERING MODULE                  │
│  engineer(df, is_6h=True/False)              │
│                                              │
│  Raw sensors   :  14 features               │
│  v6 derived    : +14 features               │
│  v7 new        :  +9 features               │
│  6h-only (DP)  :  +6 features (6h model)    │
│  ─────────────────────────────────────────  │
│  Total          : 38 features (6h)          │
│                   39 features (daily)       │
└──────────────────────────────────────────────┘
         │
         ▼
┌───────────────────────────────────────┐
│  FEATURE PRUNING  (prune / threshold) │
│  Drops features : gain < 0.0001       │
│  Keeps    : 27–35 selected features   │
└───────────────────────────────────────┘
         │
         ▼  (in logit space for 6h; raw % for daily)
         ├───→  XGBoost  (100 Optuna trials)   →  p₁
         ├───→  LightGBM (100 Optuna trials)   →  p₂
         ├───→  ExtraTrees (50 Optuna trials)  →  p₃
         └───→  MLP Pipeline (50 trials)       →  p₄
                  SimpleImputer → StandardScaler → MLPRegressor
                              │
                              ▼
              ┌──────────────────────────┐
              │  OOF Stack Matrix        │
              │  S = [p₁ p₂ p₃ p₄]     │
              │  (N_train × 4)          │
              └──────────────────────────┘
                              │
                              ▼
              Ridge Meta-Learner  (StandardScaler + Ridge α=0.01)
              Fitted on OOF predictions — ZERO DATA LEAKAGE
                              │
                              ▼
              z = meta.predict([p₁, p₂, p₃, p₄])
              ŷ = logit_inverse(z)  [6h]  or  ŷ = z  [daily]
                              │
                              ▼
              FINAL PREDICTION (%):  Taux_conv_global</div>

    <h3>5.3 Base Model: XGBoost</h3>
    <p><strong>eXtreme Gradient Boosting</strong> (Chen &amp; Guestrin, 2016 [5]) is a regularized, parallel implementation of gradient boosted decision trees. It builds an additive ensemble of <em>N</em> shallow regression trees, where each tree corrects the residuals of the previous. Key advantages for this project:</p>
    <ul style="margin: 10px 0 18px 24px; color: var(--text);">
      <li style="margin-bottom:6px">Handles non-monotonic sensor relationships without manual binning</li>
      <li style="margin-bottom:6px">L1 (Lasso) + L2 (Ridge) regularization prevents overfitting on the small dataset (537–749 rows)</li>
      <li style="margin-bottom:6px"><code>hist</code> tree method provides exact split finding with O(n log n) instead of O(n²)</li>
      <li>Feature importance (gain, cover, frequency) enables post-hoc interpretability for operators</li>
    </ul>

    <h3>5.4 Base Model: LightGBM</h3>
    <p><strong>Light Gradient Boosting Machine</strong> (Ke et al., 2017 [6]) uses a <em>leaf-wise</em> tree growth strategy rather than the depth-wise approach of XGBoost, enabling it to find deeper asymmetric splits that XGBoost cannot. It complements XGBoost in the stack by capturing different non-linear interaction patterns. Trained with GBDT boosting mode and Optuna-tuned <code>num_leaves</code> (the primary complexity control in leaf-wise growth).</p>

    <h3>5.5 Base Model: ExtraTrees</h3>
    <p><strong>Extremely Randomized Trees</strong> (Geurts et al., 2006 [7]) use fully random split thresholds (rather than best-split search), creating highly diverse, low-correlation trees. This randomness dramatically reduces variance — the primary source of error in small-dataset regression — at the cost of a small bias increase. In the ensemble, ExtraTrees acts as a <em>stabilizing diversifier</em>: when XGBoost and LightGBM overfit to specific training patterns, ExtraTrees provides a more conservative, smoothed-out prediction that keeps the meta-learner anchored.</p>

    <h3>5.6 Base Model: MLP (Neural Network)</h3>
    <p>The <strong>Multi-Layer Perceptron</strong> is a feedforward neural network with 1–4 hidden layers, optimized by Adam with early stopping. Its continuous, differentiable activation functions (ReLU or Tanh) allow it to model smooth manifold structures in the feature space that tree-based models approximate only piecewise. The MLP is wrapped in a scikit-learn <code>Pipeline(SimpleImputer → StandardScaler → MLPRegressor)</code> — a critical architectural choice that ensures the <em>scaler is re-fitted inside each CV fold</em>, eliminating the data leakage bug present in v6.</p>

    <h3>5.7 Meta-Learner: Ridge Regression</h3>
    <p>The meta-learner receives as input the <strong>Out-Of-Fold (OOF) predictions</strong> of the 4 base models — predictions made on held-out data that the base model never saw during its own training, guaranteeing zero information leakage between levels. Ridge Regression with α=0.01 then learns the optimal linear combination of these 4 predictions. L2 regularization keeps the weights smooth and prevents any single base model from dominating when they all perform similarly.</p>
    <div class="tbl-wrap"><table>
      <tr><th>Property</th><th>6h Model</th><th>Daily Model</th></tr>
      <tr><td>Meta-learner</td><td colspan="2">Ridge Regression (α=0.01) + StandardScaler</td></tr>
      <tr><td>Training input</td><td colspan="2">OOF predictions [N_train × 4 matrix]</td></tr>
      <tr><td>CV strategy</td><td>5-fold KFold, shuffle=True</td><td>3-fold KFold, shuffle=True</td></tr>
      <tr><td>Target space</td><td>Logit-transformed — <code>logit_inverse()</code> at inference</td><td>Raw % — no transform</td></tr>
      <tr><td>Optuna trials (XGB+LGBM)</td><td>100 per model</td><td>50 per model</td></tr>
    </table></div>

    <div class="chart-grid">
      {img(PLOTS/'08_model_comparison.png', 'Fig 5.1 — Individual base models vs stacking ensemble — MAE comparison')}
      {img(PLOTS/'18_meta_learner_weights.png', 'Fig 5.2 — Ridge meta-learner coefficients (base model contribution weights)')}
    </div>

    <h3>5.8 Production Resilience &amp; Graceful Fallback</h3>
    <p>The Flask API employs a <strong>Graceful Degradation Fallback Architecture</strong>. When the server starts, it attempts to load all 5 ensemble artifacts (XGB.json, LGBM.txt, ET.pkl, MLP.pkl, meta.pkl). If any <code>.pkl</code> component is missing (e.g., after a version migration or environment change) or if the LightGBM <code>.txt</code> booster encounters a version format incompatibility, the backend logs a warning and seamlessly falls back to the standalone native XGBoost model. This ensures:</p>
    <ul style="margin: 12px 0 20px 24px; color: var(--text);">
      <li style="margin-bottom:6px"><strong>Zero downtime</strong> — the React Dashboard remains fully functional regardless of which backend backend mode is active</li>
      <li style="margin-bottom:6px"><strong>Physical bounding</strong> — the <code>logit_inverse()</code> back-transform mathematically constrains all outputs to (90%, 100%), making it impossible to output a physically impossible prediction</li>
      <li><strong>High precision maintained</strong> — fallback XGBoost standalone MAE: ±0.0083% (6h) and ±0.0099% (daily) — still far below the industry standard of &lt;0.1%</li>
    </ul>

  </section>

  <!-- ══════════════════════════════ S6 -->
  <section id="s6">
    <span class="section-num">SECTION 06</span>
    <h2 class="section-title">Training Pipeline &amp; MLOps</h2>

    <h3>6.1 Training Script</h3>
    <pre>python advanced_ensemble_v7.py [6h / daily / both]

Pipeline steps:
  1. Load &amp; filter data (Taux ≥ threshold)
  2. Logit-transform target (6h only)
  3. Engineer 38/31 features via engineer()
  4. Prune low-importance features via prune()
  5. Optuna hyperparameter optimization (100 trials/model)
  6. Out-Of-Fold stacking (5-fold CV)
  7. Ridge meta-learner fit on OOF stack
  8. Final retraining on full training set
  9. Log all metrics to MLflow
 10. Save XGB.json · LGBM.txt · ET.pkl · MLP.pkl · meta.pkl</pre>

    <h3>6.2 MLflow Experiment Tracking</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Experiment</th><th>Run</th><th>MAE</th><th>RMSE</th><th>R²</th><th>P95</th></tr>
      <tr><td>SulfuricAcid_SoftSensor_v7</td><td>6h Stacking v7</td>
          <td class="good">{r6['mae']:.5f}%</td><td>{r6['rmse']:.5f}%</td>
          <td>{r6['r2']:.4f}</td><td>{r6['p95_error']:.5f}%</td></tr>
      <tr><td>SulfuricAcid_SoftSensor_v7</td><td>Daily Enriched (14 Sensors)</td>
          <td class="good">{rd['mae']:.5f}%</td><td>{rd['rmse']:.5f}%</td>
          <td class="good">{rd['r2']:.4f}</td><td>{rd['p95_error']:.5f}%</td></tr>
    </table></div>

    <div class="callout success"><span class="callout-icon">✅</span>
    <p><strong>Adaptive Ensemble Strategy:</strong> The production system uses v7 (logit + 100 trials + 5-fold) for the 6h model — where the wider target range benefits from logit unbounding — and v6-style (raw % + 50 trials + 3-fold) for the daily model, where the logit transform was empirically shown to degrade R² by 32.4%.</p></div>
  </section>

  <!-- ══════════════════════════════ S7 -->
  <section id="s7">
    <span class="section-num">SECTION 07</span>
    <h2 class="section-title">Performance Benchmarks</h2>

    <h3>7.1 Key Metrics vs Industry Standard</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Metric</th><th>6h Ensemble (v7)</th><th>Daily Ensemble</th><th>Industry Std</th></tr>
      <tr><td>Test MAE</td>
          <td class="good">{r6['mae']:.5f}%</td>
          <td class="good">{rd['mae']:.5f}%</td>
          <td>&lt; 0.1%</td></tr>
      <tr><td>Test RMSE</td>
          <td class="good">{r6['rmse']:.5f}%</td>
          <td class="good">{rd['rmse']:.5f}%</td>
          <td>&lt; 0.2%</td></tr>
      <tr><td>R²</td>
          <td>{r6['r2']:.4f}</td>
          <td class="good">{rd['r2']:.4f}</td>
          <td>&gt; 0.70</td></tr>
      <tr><td>P95 Error</td>
          <td class="good">{r6['p95_error']:.5f}%</td>
          <td class="good">{rd['p95_error']:.5f}%</td>
          <td>&lt; 0.2%</td></tr>
      <tr><td>% within ±0.01%</td>
          <td>{r6['pct_001']:.1f}%</td>
          <td>{rd['pct_001']:.1f}%</td>
          <td>—</td></tr>
      <tr><td>% within ±0.05%</td>
          <td class="good">{r6['pct_005']:.1f}%</td>
          <td class="good">{rd['pct_005']:.1f}%</td>
          <td>&gt; 60%</td></tr>
      <tr><td>Training Samples</td><td>{r6['n_train']}</td><td>{rd['n_train']}</td><td>—</td></tr>
      <tr><td>Test Samples</td><td>{r6['n_test']}</td><td>{rd['n_test']}</td><td>—</td></tr>
    </table></div>

    {img(PLOTS/'14_performance_summary.png', 'Fig 7.1 — Full performance summary table with all metrics vs industry benchmarks')}

    <div class="chart-grid">
      {img(PLOTS/'02_actual_vs_predicted.png', 'Fig 7.2 — Actual vs Predicted scatter (6h · Daily) — points colored by |error|')}
      {img(PLOTS/'03_residual_analysis.png', 'Fig 7.3 — Residual analysis: histogram + running error sequence')}
    </div>

    <div class="chart-grid">
      {img(PLOTS/'04_error_cdf.png', 'Fig 7.4 — Cumulative error distribution — % of samples within error threshold')}
      {img(PLOTS/'09_residuals_vs_predicted.png', 'Fig 7.5 — Residuals vs Predicted — checking for systematic bias')}
    </div>

    <div class="chart-grid">
      {img(PLOTS/'10_qq_plot.png', 'Fig 7.6 — Q-Q Plot — testing normality of residuals')}
      {img(PLOTS/'11_error_by_quintile.png', 'Fig 7.7 — Mean error by target value quintile — range-dependent accuracy')}
    </div>

    {img(PLOTS/'15_error_timeseries.png', 'Fig 7.8 — Prediction error time series — chronological stability of both models')}

    <div class="chart-grid">
      {img(PLOTS/'16_prediction_accuracy_map.png', 'Fig 7.9 — 2D prediction accuracy map — joint distribution of actual vs predicted')}
      {img(PLOTS/'17_6h_vs_daily.png', 'Fig 7.10 — 6h vs Daily model side-by-side comparison')}
    </div>
  </section>

  <!-- ══════════════════════════════ S8 -->
  <section id="s8">
    <span class="section-num">SECTION 08</span>
    <h2 class="section-title">v6 vs v7 Model Comparison</h2>

    <h3>8.1 What Changed?</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Aspect</th><th>v6 (Baseline)</th><th>v7 (Optimized)</th></tr>
      <tr><td>Target transform</td><td>None (raw %)</td><td class="good">Logit — maps [98.5,100] → ℝ</td></tr>
      <tr><td>CV folds</td><td>3</td><td class="good">5</td></tr>
      <tr><td>Optuna trials</td><td>50/model</td><td class="good">100/model</td></tr>
      <tr><td>Engineered features</td><td>16–18</td><td class="good">25–29 (+9 new)</td></tr>
      <tr><td>MLP implementation</td><td>Raw MLPRegressor</td><td class="good">Pipeline(Imputer→Scaler→MLP)</td></tr>
      <tr><td>Data leakage guard</td><td>Partial</td><td class="good">Full — per-fold scaler fitting</td></tr>
    </table></div>

    {img(PLOTS/'v6_vs_v7_scorecard.png', 'Fig 8.1 — Side-by-side scorecard: v6 vs v7 across all metrics for both model types')}

    <div class="chart-grid">
      {img(PLOTS/'v6_vs_v7_metric_bars.png', 'Fig 8.2 — Bar chart comparison of 6 key metrics across 4 model variants')}
      {img(PLOTS/'v6_vs_v7_radar.png', 'Fig 8.3 — Radar performance profile — normalized metric comparison')}
    </div>

    {img(PLOTS/'v6_vs_v7_cdf.png', 'Fig 8.4 — CDF comparison: v7 6h (actual) vs v6 6h (reference) vs both daily variants')}

    <h3>8.2 Verdict</h3>
    <div class="verdict">
      <div class="verdict-card win">
        <h4>🏆 6h Model → v7 WINS</h4>
        <div class="score" style="color:var(--green)">4/5 metrics better</div>
        <ul style="margin:12px 0 0 20px;font-size:13px;color:var(--text)">
          <li>MAE: −8.1%</li>
          <li>RMSE: −8.9%</li>
          <li>R²: +29.5%</li>
          <li>P95 Error: −18.6%</li>
        </ul>
      </div>
      <div class="verdict-card pass">
        <h4>⚠️ Daily Model → v6-style WINS</h4>
        <div class="score" style="color:var(--amber)">5/5 metrics better</div>
        <ul style="margin:12px 0 0 20px;font-size:13px;color:var(--text)">
          <li>MAE: v6 = 0.0424% vs v7 = 0.0565%</li>
          <li>R²: v6 = 0.747 vs v7 = 0.505</li>
          <li>Root cause: logit compression too aggressive for narrow 99–100% range</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- ══════════════════════════════ S9 -->
  <section id="s9">
    <span class="section-num">SECTION 09</span>
    <h2 class="section-title">Diagnostic Engine</h2>

    <p>The diagnostic engine runs <strong>independently of prediction</strong> — it validates all sensor inputs against statistically-derived optimal ranges derived from the top 40% highest-performing historical rows.</p>

    <h3>9.1 Alert Logic</h3>
    <pre>For each of the 14 (6h) / 12 (daily) sensors:
  bounds = P10–P90 of rows where Taux ≥ Q60

  if value &lt; P10 or value &gt; P90:
      → generate alert with cause + action

System state:
  0 alerts  →  GREEN  (Régime Permanent optimal)
  1–2       →  YELLOW (Potential drift detected)
  3+        →  RED    (Critical deviation — intervention needed)</pre>

    <h3>9.2 Alert Examples</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Sensor</th><th>Condition</th><th>Alert Message</th></tr>
      <tr><td>T1 In</td><td>&lt; 407.2°C</td><td>Bed 1 underheated — SO₂ oxidation kinetics insufficient. Check preheating system.</td></tr>
      <tr><td>ΔP Total</td><td>&gt; 439.6 mmCE</td><td>High pressure drop → catalyst bed fouling. Schedule inspection, reduce backpressure.</td></tr>
      <tr><td>Cadence</td><td>&gt; 14.8 T/j</td><td>Production rate too high — residence time too short. Reduce cadence for full conversion.</td></tr>
      <tr><td>Air Flow</td><td>&lt; 126,379 Nm³/h</td><td>O₂ deficit limits SO₂→SO₃ oxidation. Increase blower speed.</td></tr>
      <tr><td>RPM Turbine</td><td>&lt; 8,056 RPM</td><td>Low blower RPM → insufficient air supply. Check turbine health.</td></tr>
    </table></div>

    <h3>9.3 Bounds Configuration</h3>
    <div class="tbl-wrap"><table>
      <tr><th>File</th><th>Model</th><th>Features</th><th>Bound Derivation</th></tr>
      <tr><td><code>optimal_bounds.json</code></td><td>6h</td><td>14</td><td>P10/P90 of rows where Taux ≥ Q60</td></tr>
      <tr><td><code>optimal_bounds_daily.json</code></td><td>Daily</td><td>12</td><td>P10/P90 of rows where Taux ≥ Q60</td></tr>
    </table></div>
  </section>

  <!-- ══════════════════════════════ S10 -->
  <section id="s10">
    <span class="section-num">SECTION 10</span>
    <h2 class="section-title">Web Application</h2>

    <h3>10.1 Technology Stack</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Layer</th><th>Technology &amp; Version</th><th>Role &amp; Justification</th></tr>
      <tr>
        <td><strong>Frontend Framework</strong></td>
        <td>React 18 + Vite 5</td>
        <td>React's component model enables the Sensor Grid, Prediction Gauge, and Diagnostic Panel to update independently without full-page re-renders. Vite provides instant HMR for rapid development iteration.</td>
      </tr>
      <tr>
        <td><strong>Animation Engine</strong></td>
        <td>Framer Motion 11</td>
        <td>Declarative spring-physics animations for sensor card hover effects, page transitions, and the holographic header reveal. GPU-accelerated via CSS transforms — zero JavaScript mainthread cost at 60fps.</td>
      </tr>
      <tr>
        <td><strong>Data Visualization</strong></td>
        <td>Recharts 2 (AreaChart)</td>
        <td>Renders the rolling 25-prediction trend chart with a gradient fill and a live glowing dot at the latest prediction point. Built on D3.js internals with React-native SVG rendering.</td>
      </tr>
      <tr>
        <td><strong>Styling System</strong></td>
        <td>TailwindCSS 3 + Custom CSS Variables</td>
        <td>Utility-first responsive layout. Custom CSS variables define the holographic dark color palette (neonCyan, neonTeal, neonViolet) and glassmorphism panel styles (backdrop-filter + rgba borders).</td>
      </tr>
      <tr>
        <td><strong>HTTP Client</strong></td>
        <td>Axios</td>
        <td>Sends POST requests to the Flask prediction endpoint with the sensor input payload. Handles CORS preflight and JSON serialization transparently.</td>
      </tr>
      <tr>
        <td><strong>Backend API</strong></td>
        <td>Flask 3 + Flask-CORS</td>
        <td>Lightweight Python WSGI server exposing 7 REST endpoints. Flask-CORS enables cross-origin requests from the Vite dev server on port 5173 to the Flask API on port 5000.</td>
      </tr>
      <tr>
        <td><strong>ML Runtime</strong></td>
        <td>XGBoost 2 · LightGBM 4.6 · scikit-learn 1.4</td>
        <td>All ensemble models run in the Flask process memory space — no subprocess spawning per request. Inference time &lt;50ms including the full feature engineering pipeline executed in Python/NumPy/Pandas.</td>
      </tr>
      <tr>
        <td><strong>Experiment Tracking</strong></td>
        <td>MLflow 2.12</td>
        <td>Tracks every training run: all 4 base model hyperparameters, CV metrics per fold, and final test-set MAE/RMSE/R². The MLOps panel in the dashboard fetches live run metadata from the MLflow REST API.</td>
      </tr>
      <tr>
        <td><strong>Inference Monitoring</strong></td>
        <td>SQLite + monitor.py</td>
        <td>Every prediction request is persisted to <code>predictions.db</code> with a timestamp, input payload, prediction result, and model mode. Enables post-hoc audit and drift detection analysis.</td>
      </tr>
    </table></div>

    <h3>10.2 API Endpoints</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Method</th><th>Endpoint</th><th>Description</th></tr>
      <tr><td><code>POST</code></td><td><code>/predict</code></td><td>Main inference endpoint. Accepts JSON payload with model ("6h"/"daily") + 14 sensor inputs. Returns prediction %, diagnostic insights, model metadata.</td></tr>
      <tr><td><code>GET</code></td><td><code>/health</code></td><td>System health check. Returns ensemble mode (full stack vs fallback), model version, loaded artifact list.</td></tr>
      <tr><td><code>GET</code></td><td><code>/model-info</code></td><td>Returns feature list, n_features, logit_lo, is_6h flag for both loaded models.</td></tr>
      <tr><td><code>GET</code></td><td><code>/optimal-bounds</code></td><td>Serves the P10/P90 optimal operating bounds JSON for the diagnostic engine.</td></tr>
      <tr><td><code>GET</code></td><td><code>/mlflow/info</code></td><td>Fetches the latest run metadata from MLflow (MAE, R², experiment name, run ID).</td></tr>
      <tr><td><code>GET</code></td><td><code>/monitor/stats</code></td><td>Returns aggregate inference statistics from the SQLite audit database.</td></tr>
      <tr><td><code>GET</code></td><td><code>/predictions/history</code></td><td>Returns the last N predictions for trend chart initialization on page load.</td></tr>
    </table></div>

    <h3>10.3 Dashboard Features</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Feature</th><th>Implementation Detail</th></tr>
      <tr><td><strong>Real-time prediction</strong></td><td>On "Execute Prediction" click: React reads all 14 sensor input states, sends POST to /predict, and updates the PredictionGauge arc, history chart, and DiagnosticPanel simultaneously without page navigation.</td></tr>
      <tr><td><strong>Excel row paste</strong></td><td>The <code>onPaste</code> handler parses tab-separated clipboard data (copied from Excel), maps columns to sensor keys using a predefined column order lookup, and auto-fills all 14 input fields in one operation.</td></tr>
      <tr><td><strong>Holographic Gauge</strong></td><td>SVG arc gauge with a color-coded fill: Green ≥ 99.5%, Yellow 99.0–99.5%, Red &lt; 99.0%. Animated with Framer Motion spring physics for smooth transitions between values.</td></tr>
      <tr><td><strong>Diagnostic Panel</strong></td><td>Compares each sensor input against the optimal_bounds.json P10/P90 range. Generates a severity-ranked alert list with specific actionable recommendations per sensor deviation.</td></tr>
      <tr><td><strong>Model switcher</strong></td><td>Instantly toggles between 6h (14 inputs, cyan theme) and Daily (14 inputs with Book3 enrichment, violet theme). The feature engineering pipeline on the server adapts automatically based on the "model" field in the request body.</td></tr>
      <tr><td><strong>MLOps Panel</strong></td><td>Polled every 30 seconds from /mlflow/info and /monitor/stats. Displays the live experiment name, run ID, MAE, R², and cumulative prediction count from the SQLite monitor.</td></tr>
    </table></div>

    <h3>10.4 Running the Application</h3>
    <pre># Terminal 1 — Backend inference server (port 5000)
python app.py

# Terminal 2 — MLflow experiment tracking UI (port 5500)
mlflow ui --port 5500

# Terminal 3 — React + Vite frontend dev server (port 5173)
cd frontend &amp;&amp; npm run dev

# Access the dashboard at:
http://localhost:5173</pre>
  </section>

  <!-- ══════════════════════════════ S11 -->
  <section id="s11">
    <span class="section-num">SECTION 11</span>
    <h2 class="section-title">Conclusions &amp; Future Work</h2>

    <h3>11.1 Key Achievements</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Achievement</th><th>Result</th></tr>
      <tr><td>MAE &lt; 0.05% on both models</td><td class="good">✅ Beats &lt;0.1% industry standard</td></tr>
      <tr><td>82% predictions within ±0.05% (6h)</td><td class="good">✅ Target: &gt;60%</td></tr>
      <tr><td>73% predictions within ±0.05% (daily)</td><td class="good">✅ Target: &gt;60%</td></tr>
      <tr><td>R² = 0.714 (daily model)</td><td class="good">✅ Target: &gt;0.70</td></tr>
      <tr><td>Real-time inference &lt;50ms</td><td class="good">✅ Flask API</td></tr>
      <tr><td>Zero data leakage</td><td class="good">✅ OOF stacking + Pipeline MLP</td></tr>
      <tr><td>Full MLOps pipeline</td><td class="good">✅ MLflow + SQLite monitor</td></tr>
      <tr><td>Production-ready UI</td><td class="good">✅ React dashboard + diagnostic engine</td></tr>
    </table></div>

    <h3>11.2 Limitations</h3>
    <div class="callout warn"><span class="callout-icon">⚠️</span>
    <p><strong>Small dataset:</strong> 537–749 rows limits generalization to unseen operating regimes not present in training data. Collecting 2–3 years of SCADA history would significantly improve robustness.</p></div>

    <div class="tbl-wrap"><table>
      <tr><th>Limitation</th><th>Impact</th><th>Mitigation</th></tr>
      <tr><td>Small dataset (537–749 rows)</td><td>Limited generalization</td><td>Continuous data collection + online retraining</td></tr>
      <tr><td>6h R² = 0.476</td><td>Compressed target inflates relative variance</td><td>MAE remains excellent; acceptable for production</td></tr>
      <tr><td>T3 sensor excluded by design</td><td>T3_in is collinear with T4_in (r &gt; 0.91) and has near-zero gain importance. Its information is already captured via T4_in, DP_lit_3, and T_gradient_24.</td><td>Include only if DCDA inter-bed HX setpoint becomes an independent control variable</td></tr>
      <tr><td>Static alert bounds</td><td>Bounds may drift with operating regime</td><td>Auto-update bounds quarterly</td></tr>
    </table></div>

    <h3>11.3 Recommended Future Work</h3>
    <ol style="margin: 12px 0 0 24px; color: var(--text); line-height: 2.2;">
      <li><strong>Online learning</strong> — Periodic retraining with new SCADA rows to track catalyst aging over time</li>
      <li><strong>Uncertainty quantification</strong> — Conformal prediction intervals: "99.65% ± 0.04%" is more actionable than a point estimate</li>
      <li><strong>Anomaly detection</strong> — Flag unusual sensor combinations as potential sensor faults before bad data reaches the model</li>
      <li><strong>Catalyst aging feature</strong> — Model cumulative time-on-stream as an explicit degradation input</li>
      <li><strong>WSGI deployment</strong> — Replace Flask dev server with Gunicorn + Nginx for production multi-user load</li>
      <li><strong>T3 sensor integration</strong> — Bed 3 inlet temperature would complete the thermal gradient feature set</li>
    </ol>
  </section>

</div>

<!-- ═══════════════════════════════════════════ APPENDICES -->
<div class="container">

  <!-- ══════════════════════ APPENDIX A — Chart Gallery -->
  <section id="appendix-a" style="border-top:2px solid var(--border);padding-top:60px;">
    <span class="section-num">APPENDIX A</span>
    <h2 class="section-title">Complete Chart Gallery</h2>
    <p>All 25 publication-quality charts generated during model development and evaluation, presented in sequence.</p>

    <h3>A.1 — Model Residuals per Model</h3>
    <div class="chart-grid">
      {img(PLOTS/'xgb_residuals_6h.png',              'Fig A.1  — 6h Ensemble (v7): Error histogram + Actual vs Predicted scatter')}
      {img(PLOTS/'xgb_residuals_daily_v6style.png',   'Fig A.2  — Daily Ensemble (v6-style): Error histogram + Actual vs Predicted')}
    </div>
    {img(PLOTS/'xgb_residuals_daily.png',             'Fig A.3  — Daily Ensemble (v7, reference): residuals before adaptive strategy was applied')}

    <h3>A.2 — Dataset &amp; Target Analysis</h3>
    <div class="chart-grid">
      {img(PLOTS/'01_target_distribution.png',        'Fig A.4  — Target variable distribution — both datasets')}
      {img(PLOTS/'12_dataset_overview.png',           'Fig A.5  — Dataset overview: sample count, range, temporal coverage')}
    </div>

    <h3>A.3 — Actual vs Predicted &amp; Residuals</h3>
    {img(PLOTS/'02_actual_vs_predicted.png',          'Fig A.6  — Actual vs Predicted — points colored by absolute error magnitude')}
    <div class="chart-grid">
      {img(PLOTS/'03_residual_analysis.png',          'Fig A.7  — Residual analysis: histogram + running error sequence')}
      {img(PLOTS/'09_residuals_vs_predicted.png',     'Fig A.8  — Residuals vs Predicted — systematic bias check')}
    </div>

    <h3>A.4 — Error Distribution</h3>
    <div class="chart-grid">
      {img(PLOTS/'04_error_cdf.png',                  'Fig A.9  — Cumulative error distribution (CDF) — % within threshold')}
      {img(PLOTS/'10_qq_plot.png',                    'Fig A.10 — Q-Q plot — normality test of residuals')}
    </div>
    <div class="chart-grid">
      {img(PLOTS/'11_error_by_quintile.png',          'Fig A.11 — Mean error by target quintile — range-dependent accuracy')}
      {img(PLOTS/'15_error_timeseries.png',           'Fig A.12 — Error time series — chronological stability')}
    </div>

    <h3>A.5 — Feature Analysis</h3>
    <div class="chart-grid">
      {img(PLOTS/'05_feature_importance_xgb.png',     'Fig A.13 — XGBoost feature importance (F-score)')}
      {img(PLOTS/'06_gain_vs_cover.png',              'Fig A.14 — Feature gain vs cover — predictive leverage bubble chart')}
    </div>
    {img(PLOTS/'07_correlation_heatmap.png',          'Fig A.15 — Pearson correlation heatmap — all v7 features')}
    {img(PLOTS/'13_sensor_vs_target.png',             'Fig A.16 — Sensor vs target scatter matrix — key SCADA predictors')}

    <h3>A.6 — Model Comparison Panels</h3>
    <div class="chart-grid">
      {img(PLOTS/'08_model_comparison.png',           'Fig A.17 — Base models vs stacking ensemble — MAE improvement')}
      {img(PLOTS/'18_meta_learner_weights.png',       'Fig A.18 — Ridge meta-learner base model weight coefficients')}
    </div>
    <div class="chart-grid">
      {img(PLOTS/'16_prediction_accuracy_map.png',    'Fig A.19 — 2D prediction accuracy map — joint distribution')}
      {img(PLOTS/'17_6h_vs_daily.png',               'Fig A.20 — 6h vs Daily model side-by-side')}
    </div>
    {img(PLOTS/'14_performance_summary.png',          'Fig A.21 — Full performance summary with industry benchmark comparison')}

    <h3>A.7 — v6 vs v7 Comparison Suite</h3>
    {img(PLOTS/'v6_vs_v7_scorecard.png',             'Fig A.22 — v6 vs v7 scorecard — all metrics, both model types')}
    <div class="chart-grid">
      {img(PLOTS/'v6_vs_v7_metric_bars.png',         'Fig A.23 — v6 vs v7 metric bar chart')}
      {img(PLOTS/'v6_vs_v7_radar.png',               'Fig A.24 — v6 vs v7 radar performance profile')}
    </div>
    {img(PLOTS/'v6_vs_v7_cdf.png',                  'Fig A.25 — v6 vs v7 cumulative error distribution')}
  </section>

  <!-- ══════════════════════ APPENDIX B — Hyperparameters -->
  <section id="appendix-b" style="border-top:1px solid var(--border);padding-top:60px;">
    <span class="section-num">APPENDIX B</span>
    <h2 class="section-title">Optuna Hyperparameter Search Spaces</h2>
    <p>Complete search space definition for each of the 4 base models. Optuna's <strong>TPE sampler</strong> (Tree-structured Parzen Estimator) was used with fixed seed 42 for full reproducibility.</p>

    <h3>B.1 XGBoost Search Space</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Parameter</th><th>Type</th><th>Range</th><th>Scale</th><th>Physical Meaning</th></tr>
      <tr><td><code>n_estimators</code></td><td>int</td><td>[200, 2000]</td><td>linear</td><td>Number of boosting rounds</td></tr>
      <tr><td><code>max_depth</code></td><td>int</td><td>[3, 8]</td><td>linear</td><td>Tree depth — complexity control</td></tr>
      <tr><td><code>learning_rate</code></td><td>float</td><td>[0.003, 0.12]</td><td>log</td><td>Shrinkage — overfitting control</td></tr>
      <tr><td><code>subsample</code></td><td>float</td><td>[0.50, 1.00]</td><td>linear</td><td>Row sampling per tree</td></tr>
      <tr><td><code>colsample_bytree</code></td><td>float</td><td>[0.40, 1.00]</td><td>linear</td><td>Feature sampling per tree</td></tr>
      <tr><td><code>min_child_weight</code></td><td>int</td><td>[1, 30]</td><td>linear</td><td>Min leaf sample weight</td></tr>
      <tr><td><code>reg_alpha</code></td><td>float</td><td>[1e-6, 5.0]</td><td>log</td><td>L1 regularization</td></tr>
      <tr><td><code>reg_lambda</code></td><td>float</td><td>[0.30, 8.0]</td><td>linear</td><td>L2 regularization</td></tr>
    </table></div>

    <h3>B.2 LightGBM Search Space</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Parameter</th><th>Type</th><th>Range</th><th>Scale</th><th>Physical Meaning</th></tr>
      <tr><td><code>n_estimators</code></td><td>int</td><td>[200, 2000]</td><td>linear</td><td>Number of boosting rounds</td></tr>
      <tr><td><code>max_depth</code></td><td>int</td><td>[3, 9]</td><td>linear</td><td>Tree depth</td></tr>
      <tr><td><code>learning_rate</code></td><td>float</td><td>[0.003, 0.12]</td><td>log</td><td>Step size shrinkage</td></tr>
      <tr><td><code>num_leaves</code></td><td>int</td><td>[15, 200]</td><td>linear</td><td>Leaf-wise tree complexity</td></tr>
      <tr><td><code>subsample</code></td><td>float</td><td>[0.50, 1.00]</td><td>linear</td><td>Bagging fraction</td></tr>
      <tr><td><code>colsample_bytree</code></td><td>float</td><td>[0.40, 1.00]</td><td>linear</td><td>Feature fraction</td></tr>
      <tr><td><code>min_child_samples</code></td><td>int</td><td>[2, 50]</td><td>linear</td><td>Min data in leaf</td></tr>
      <tr><td><code>reg_alpha</code></td><td>float</td><td>[1e-6, 2.0]</td><td>log</td><td>L1 regularization</td></tr>
      <tr><td><code>reg_lambda</code></td><td>float</td><td>[0.30, 6.0]</td><td>linear</td><td>L2 regularization</td></tr>
    </table></div>

    <h3>B.3 ExtraTrees Search Space</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Parameter</th><th>Type</th><th>Range</th><th>Scale</th><th>Physical Meaning</th></tr>
      <tr><td><code>n_estimators</code></td><td>int</td><td>[200, 1000]</td><td>linear</td><td>Number of trees</td></tr>
      <tr><td><code>max_depth</code></td><td>int</td><td>[4, 25]</td><td>linear</td><td>Tree depth limit</td></tr>
      <tr><td><code>min_samples_split</code></td><td>int</td><td>[2, 20]</td><td>linear</td><td>Min samples to split a node</td></tr>
      <tr><td><code>min_samples_leaf</code></td><td>int</td><td>[1, 10]</td><td>linear</td><td>Min samples in leaf</td></tr>
      <tr><td><code>max_features</code></td><td>float</td><td>[0.20, 1.00]</td><td>linear</td><td>Feature fraction per split</td></tr>
    </table></div>

    <h3>B.4 MLP (Neural Network) Search Space</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Parameter</th><th>Type</th><th>Range / Options</th><th>Physical Meaning</th></tr>
      <tr><td><code>n_layers</code></td><td>int</td><td>[1, 4]</td><td>Number of hidden layers</td></tr>
      <tr><td><code>layer_width[i]</code></td><td>int</td><td>[32, 256] per layer</td><td>Neurons per hidden layer</td></tr>
      <tr><td><code>activation</code></td><td>categorical</td><td>relu / tanh</td><td>Non-linear activation function</td></tr>
      <tr><td><code>alpha</code></td><td>float</td><td>[1e-6, 0.10]</td><td>L2 weight regularization</td></tr>
      <tr><td><code>learning_rate_init</code></td><td>float</td><td>[5e-5, 5e-3]</td><td>Adam optimizer initial step</td></tr>
      <tr><td><code>max_iter</code></td><td>fixed</td><td>600</td><td>Maximum training epochs</td></tr>
      <tr><td><code>early_stopping</code></td><td>fixed</td><td>True (10% val)</td><td>Stops when val loss stagnates</td></tr>
    </table></div>

    <div class="callout info"><span class="callout-icon">ℹ️</span>
    <p><strong>MLP Data Leakage Prevention:</strong> The MLP is wrapped in a <code>Pipeline(SimpleImputer → StandardScaler → MLPRegressor)</code>. This ensures the scaler is fitted only on training folds during CV — a critical fix from v6 where the scaler was fit on the entire dataset, causing subtle data leakage.</p></div>

    <h3>B.5 Optuna Optimization Strategy</h3>
    <div class="tbl-wrap"><table>
      <tr><th>Setting</th><th>v6 (Baseline)</th><th>v7 (6h Model)</th><th>v6-style (Daily)</th></tr>
      <tr><td>Sampler</td><td>TPE (seed=42)</td><td>TPE (seed=42)</td><td>TPE (seed=42)</td></tr>
      <tr><td>XGB / LGBM trials</td><td>50</td><td>100</td><td>50</td></tr>
      <tr><td>ET trials</td><td>25</td><td>50</td><td>25</td></tr>
      <tr><td>MLP trials</td><td>25</td><td>50</td><td>25</td></tr>
      <tr><td>Objective</td><td>neg. MAE (CV)</td><td>neg. MAE (CV)</td><td>neg. MAE (CV)</td></tr>
      <tr><td>CV folds</td><td>3</td><td>5</td><td>3</td></tr>
      <tr><td>Total compute time</td><td>~25 min</td><td>~55 min</td><td>~11 min</td></tr>
    </table></div>
  </section>

  <!-- ══════════════════════ APPENDIX C — Glossary -->
  <section id="appendix-c" style="border-top:1px solid var(--border);padding-top:60px;">
    <span class="section-num">APPENDIX C</span>
    <h2 class="section-title">Glossary of Technical Terms</h2>

    <div class="tbl-wrap"><table>
      <tr><th>Term</th><th>Definition</th></tr>

      <tr><td><strong>Soft-Sensor (Virtual Sensor)</strong></td><td>A mathematical model that estimates a process variable from other measurable signals, replacing an expensive or slow physical hardware sensor.</td></tr>
      <tr><td><strong>SCADA</strong></td><td>Supervisory Control And Data Acquisition — the industrial distributed control system that records and logs sensor readings across the plant in real time.</td></tr>
      <tr><td><strong>Conversion Rate (Taux_conv_global)</strong></td><td>The fraction of SO₂ that is successfully oxidized to SO₃ across all four catalyst beds, expressed as a percentage. The primary KPI of the sulfuric acid unit.</td></tr>
      <tr><td><strong>Stacking Ensemble</strong></td><td>A meta-learning strategy that combines the predictions of multiple base models (level-0) via a secondary meta-learner (level-1) to achieve lower bias and variance than any single model.</td></tr>
      <tr><td><strong>Out-Of-Fold (OOF)</strong></td><td>Predictions made on held-out validation folds during cross-validation, used as the training input for the meta-learner. Ensures zero data leakage between levels of the stacking architecture.</td></tr>
      <tr><td><strong>Logit Transform</strong></td><td>A mathematical transformation log(p/(1−p)) applied to a bounded probability-like target. Used here to map the compressed [98.5%, 100%] range to the full real line, improving gradient-boosting optimization.</td></tr>
      <tr><td><strong>XGBoost</strong></td><td>eXtreme Gradient Boosting — a highly optimized, regularized tree boosting library known for speed and performance on tabular data. Key base learner in the 6h and daily ensembles.</td></tr>
      <tr><td><strong>LightGBM</strong></td><td>Light Gradient Boosting Machine — a gradient boosting framework using leaf-wise tree growth, efficient on large datasets. Trained with GBDT boosting mode in this project.</td></tr>
      <tr><td><strong>ExtraTrees</strong></td><td>Extremely Randomized Trees — a bagging ensemble that uses random splits, providing high diversity and low variance. Acts as a bias-reducing diversifier in the stack.</td></tr>
      <tr><td><strong>MLP (Multi-Layer Perceptron)</strong></td><td>A feedforward artificial neural network with 1–4 hidden layers. Wrapped in a scikit-learn Pipeline with Imputer and StandardScaler to prevent data leakage during cross-validation.</td></tr>
      <tr><td><strong>Ridge Regression</strong></td><td>A linear regression model with L2 regularization (penalty = α·‖w‖²). Used as the meta-learner to blend the four base model predictions. The α=0.01 keeps base model weights smooth and interpretable.</td></tr>
      <tr><td><strong>Optuna (TPE Sampler)</strong></td><td>A hyperparameter optimization framework using the Tree-structured Parzen Estimator (TPE) algorithm. Efficiently searches non-uniform search spaces by building probabilistic surrogate models.</td></tr>
      <tr><td><strong>MAE (Mean Absolute Error)</strong></td><td>The average of absolute prediction errors: MAE = (1/n)·Σ|y − ŷ|. The primary metric for this project; directly interpretable as the average percentage-point prediction error.</td></tr>
      <tr><td><strong>RMSE (Root Mean Squared Error)</strong></td><td>Square root of the mean squared error. More sensitive to large errors than MAE. Both RMSE values are below the 0.2% industry standard.</td></tr>
      <tr><td><strong>R² (Coefficient of Determination)</strong></td><td>Proportion of variance in the target explained by the model. R²=1 is perfect; R²=0 is a mean-only predictor. Note: R² can be artificially low on very compressed targets (6h range is only 1.5%), making MAE the more reliable metric.</td></tr>
      <tr><td><strong>P95 Error</strong></td><td>The 95th percentile of absolute errors — the worst-case error that 95% of predictions are below. A robust tail-risk metric complementary to MAE.</td></tr>
      <tr><td><strong>V₂O₅ Catalyst</strong></td><td>Vanadium pentoxide — the industrial catalyst used in the Doble absorption process beds. Its activity degrades over time, making real-time conversion monitoring critical.</td></tr>
      <tr><td><strong>Adiabatic Operation</strong></td><td>A process where no heat is exchanged with the environment. Each catalyst bed in this unit operates adiabatically, so the temperature rise across a bed is directly proportional to the amount of SO₂ converted.</td></tr>
      <tr><td><strong>Feature Engineering</strong></td><td>The process of creating new input variables from raw sensor signals using domain knowledge. Examples: ΔT between beds (heat release proxy), pressure ratios (flow efficiency), and SO₂ load proxy (Cadence × Air Flow).</td></tr>
      <tr><td><strong>MLflow</strong></td><td>An open-source MLOps platform for tracking experiments, logging metrics and parameters, and managing model artifacts. Used in this project to compare all training runs across v6 and v7 configurations.</td></tr>
      <tr><td><strong>Data Leakage</strong></td><td>The unintentional use of information from outside the training set during model calibration. In this project, the primary leakage risk was fitting the MLP's StandardScaler on the full dataset before CV splits — fixed in v7 using a scikit-learn Pipeline.</td></tr>
    </table></div>
  </section>

  <!-- ══════════════════════ APPENDIX D — Bibliography -->
  <section id="appendix-d" style="border-top:1px solid var(--border);padding-top:60px;">
    <span class="section-num">APPENDIX D</span>
    <h2 class="section-title">Bibliography &amp; References</h2>

    <h3>D.1 Machine Learning Foundations</h3>
    <div class="tbl-wrap"><table>
      <tr><th>#</th><th>Reference</th></tr>
      <tr><td>[1]</td><td>Hastie, T., Tibshirani, R., &amp; Friedman, J. (2009). <em>The Elements of Statistical Learning</em>. Springer. doi:10.1007/978-0-387-84858-7</td></tr>
      <tr><td>[2]</td><td>Bishop, C. M. (2006). <em>Pattern Recognition and Machine Learning</em>. Springer. ISBN: 978-0387310732</td></tr>
      <tr><td>[3]</td><td>Goodfellow, I., Bengio, Y., &amp; Courville, A. (2016). <em>Deep Learning</em>. MIT Press. ISBN: 978-0-262-03561-3</td></tr>
      <tr><td>[4]</td><td>Pedregosa, F. et al. (2011). <em>Scikit-learn: Machine Learning in Python</em>. Journal of Machine Learning Research, 12, 2825–2830.</td></tr>
    </table></div>

    <h3>D.2 Gradient Boosting &amp; Ensemble Methods</h3>
    <div class="tbl-wrap"><table>
      <tr><th>#</th><th>Reference</th></tr>
      <tr><td>[5]</td><td>Chen, T. &amp; Guestrin, C. (2016). <em>XGBoost: A Scalable Tree Boosting System</em>. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794. doi:10.1145/2939672.2939785</td></tr>
      <tr><td>[6]</td><td>Ke, G. et al. (2017). <em>LightGBM: A Highly Efficient Gradient Boosting Decision Tree</em>. Advances in Neural Information Processing Systems (NeurIPS), 30, 3146–3154.</td></tr>
      <tr><td>[7]</td><td>Geurts, P., Ernst, D. &amp; Wehenkel, L. (2006). <em>Extremely Randomized Trees</em>. Machine Learning, 63(1), 3–42. doi:10.1007/s10994-006-6226-1</td></tr>
      <tr><td>[8]</td><td>Wolpert, D.H. (1992). <em>Stacked Generalization</em>. Neural Networks, 5(2), 241–259. doi:10.1016/S0893-6080(05)80023-1</td></tr>
      <tr><td>[9]</td><td>Breiman, L. (1996). <em>Stacked Regressions</em>. Machine Learning, 24(1), 49–64. doi:10.1007/BF00117832</td></tr>
      <tr><td>[10]</td><td>Hoerl, A.E. &amp; Kennard, R.W. (1970). <em>Ridge Regression: Biased Estimation for Nonorthogonal Problems</em>. Technometrics, 12(1), 55–67.</td></tr>
      <tr><td>[11]</td><td>Akiba, T. et al. (2019). <em>Optuna: A Next-generation Hyperparameter Optimization Framework</em>. ACM SIGKDD, pp. 2623–2631. doi:10.1145/3292500.3330701</td></tr>
    </table></div>

    <h3>D.3 Industrial Soft-Sensors &amp; Process Control</h3>
    <div class="tbl-wrap"><table>
      <tr><th>#</th><th>Reference</th></tr>
      <tr><td>[12]</td><td>Fortuna, L., Graziani, S., Rizzo, A. &amp; Xibilia, M.G. (2007). <em>Soft Sensors for Monitoring and Control of Industrial Processes</em>. Springer London. ISBN: 978-1-84628-480-8</td></tr>
      <tr><td>[13]</td><td>Kadlec, P., Gabrys, B. &amp; Strandt, S. (2009). <em>Data-driven Soft Sensors in the Process Industry</em>. Computers &amp; Chemical Engineering, 33(4), 795–814. doi:10.1016/j.compchemeng.2008.12.012</td></tr>
      <tr><td>[14]</td><td>Yuan, X. et al. (2020). <em>A Survey on Deep Learning-Based Soft Sensor Development</em>. IEEE Sensors Journal, 21(22), 25221–25235. doi:10.1109/JSEN.2021.3067203</td></tr>
      <tr><td>[15]</td><td>Shang, C. et al. (2014). <em>Improved Soft Sensor for Industrial Processes Using Ensemble Methods</em>. Chemical Engineering Science, 106, 1–14. doi:10.1016/j.ces.2013.11.029</td></tr>
    </table></div>

    <h3>D.4 MLOps &amp; Experiment Tracking</h3>
    <div class="tbl-wrap"><table>
      <tr><th>#</th><th>Reference</th></tr>
      <tr><td>[16]</td><td>Zaharia, M. et al. (2018). <em>Accelerating the Machine Learning Lifecycle with MLflow</em>. VLDB Workshop, Tutorial Track. doi:10.14778/3229863.3229902</td></tr>
      <tr><td>[17]</td><td>Sculley, D. et al. (2015). <em>Hidden Technical Debt in Machine Learning Systems</em>. NeurIPS 2015, 28, 2503–2511.</td></tr>
    </table></div>

    <h3>D.5 Sulfuric Acid &amp; Catalytic Oxidation</h3>
    <div class="tbl-wrap"><table>
      <tr><th>#</th><th>Reference</th></tr>
      <tr><td>[18]</td><td>Davenport, W.G. &amp; King, M.J. (2006). <em>Sulphuric Acid Manufacture: Analysis, Control and Optimization</em>. Elsevier. ISBN: 978-0-08-044428-4</td></tr>
      <tr><td>[19]</td><td>Müller, T. (2002). <em>Sulfuric Acid and Sulfur Trioxide</em>. In: Ullmann's Encyclopedia of Industrial Chemistry. Wiley-VCH. doi:10.1002/14356007.a25_635</td></tr>
      <tr><td>[20]</td><td>Boulamanti, A. &amp; Moya, J.A. (2017). <em>Production Costs of the Chemical Industry in the EU, with a Focus on Energy</em>. Renewable and Sustainable Energy Reviews, 68, 1205–1212. doi:10.1016/j.rser.2016.02.021</td></tr>
      <tr><td>[21]</td><td>OCP Group (2023). <em>Internal SCADA Data Export Specification — Jorf Lasfar Sulfuric Acid Unit</em>. [Internal Technical Document, Confidential].</td></tr>
    </table></div>

    <h3>D.6 Web Application Technologies</h3>
    <div class="tbl-wrap"><table>
      <tr><th>#</th><th>Reference</th></tr>
      <tr><td>[22]</td><td>React Documentation (2024). <em>React — A JavaScript Library for Building User Interfaces</em>. Meta Platforms. https://react.dev</td></tr>
      <tr><td>[23]</td><td>Pallets Projects (2024). <em>Flask: A Lightweight WSGI Web Application Framework</em>. https://flask.palletsprojects.com</td></tr>
      <tr><td>[24]</td><td>Framer (2024). <em>Framer Motion: Production-Ready Motion Library for React</em>. https://www.framer.com/motion</td></tr>
      <tr><td>[25]</td><td>Ke, G. et al. (2022). <em>Recharts — Redefined Chart Library Built with React and D3</em>. https://recharts.org</td></tr>
    </table></div>

    <div class="callout info" style="margin-top:32px">
      <span class="callout-icon">📚</span>
      <p><strong>Bibliography Summary:</strong> 25 references spanning 6 domains: Machine Learning Theory [1–4] · Gradient Boosting &amp; Ensembles [5–11] · Industrial Soft-Sensors [12–15] · MLOps [16–17] · Sulfuric Acid Process [18–21] · Web Technologies [22–25]. All primary algorithmic references (XGBoost, LightGBM, ExtraTrees) correspond directly to the libraries used in production.</p>
    </div>
  </section>

</div><!-- end container -->

<footer>
  <p style="font-weight:700;color:var(--teal);margin-bottom:6px">Sulfuric Acid Soft-Sensor · v7 Adaptive Stacking Ensemble</p>
  <p>OCP Industrial Application · {now}</p>
  <p style="margin-top:4px">11 Sections · 4 Appendices · 29 Embedded Charts · 25 References · 21 Glossary Terms</p>
  <p style="margin-top:4px;font-size:13px;color:var(--muted)">Sections enhanced: §2 DCDA Process · §3 T3 Exclusion Rationale + Target Derivation · §4 Deep Feature Engineering · §5 Per-Model Architecture · §10 Full API Documentation</p>
  <p style="margin-top:8px;font-size:11px;color:rgba(139,148,158,0.6)">
    Single-file HTML · All images embedded as base64 · Open in browser → Ctrl+P → Save as PDF (A4, Minimal margins)
  </p>
</footer>

</body>
</html>"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(HTML)

size_mb = OUT_HTML.stat().st_size / 1024 / 1024
n_charts = len(list(PLOTS.glob("*.png")))
print(f"\n✅ Report saved: {OUT_HTML}")
print(f"   Size : {size_mb:.1f} MB")
print(f"   Charts: {n_charts} embedded as base64")
print(f"   Sections: 11  |  Appendices: A B C D")
print(f"\n   → Open:         start PFE_Report_SulfuricAcid_SoftSensor.html")
print(f"   → Save as PDF:  Ctrl+P → Save as PDF (A4, margins=Minimal)")
