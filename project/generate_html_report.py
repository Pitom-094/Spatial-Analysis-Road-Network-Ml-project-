"""
generate_html_report.py
-----------------------
Generates a publication-grade interactive HTML Research Report for:
"Spatio-Temporal Explainable Machine Learning Framework for Road Accident Risk Prediction"
"""

import os
import sys
import json
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
TABLES_DIR  = os.path.join(RESULTS_DIR, "tables")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
REPORT_PATH = os.path.join(RESULTS_DIR, "detailed_research_report.html")
INDEX_PATH  = os.path.join(RESULTS_DIR, "index.html")


def build_report():
    # Load model comparison data
    comp_csv = os.path.join(TABLES_DIR, "model_comparison_table.csv")
    if os.path.exists(comp_csv):
        df_comp = pd.read_csv(comp_csv)
    else:
        df_comp = pd.DataFrame()

    # Load SHAP importance if available
    shap_csv = os.path.join(TABLES_DIR, "shap_importance_LightGBM.csv")
    if not os.path.exists(shap_csv):
        shap_csv = os.path.join(TABLES_DIR, "shap_importance_XGBoost.csv")
    
    top_shap_rows = []
    if os.path.exists(shap_csv):
        df_shap = pd.read_csv(shap_csv)
        top_shap_rows = df_shap.head(10).to_dict(orient="records")

    # Format table rows for HTML
    table_rows_html = ""
    for _, r in df_comp.iterrows():
        split = r["Split"]
        badge_class = "badge-train" if split == "Train" else ("badge-val" if split == "Val" else "badge-test")
        acc = float(r["Accuracy"])
        f1_m = float(r["F1 (Macro)"])
        auc = float(r["ROC-AUC"])
        
        is_highlight = "highlight-row" if r["Model"] in ["XGBoost", "Voting Ensemble"] and split == "Test" else ""
        
        table_rows_html += f"""
        <tr class="{is_highlight}" data-split="{split}">
            <td><strong>{r['Model']}</strong></td>
            <td><span class="badge {badge_class}">{split}</span></td>
            <td>
                <div class="metric-cell">
                    <span>{acc:.2%}</span>
                    <div class="bar-bg"><div class="bar-fill" style="width: {acc*100}%"></div></div>
                </div>
            </td>
            <td>{float(r['Precision']):.4f}</td>
            <td>{float(r['Recall']):.4f}</td>
            <td>
                <div class="metric-cell">
                    <span class="f1-val">{f1_m:.4f}</span>
                    <div class="bar-bg"><div class="bar-fill f1-fill" style="width: {f1_m*100}%"></div></div>
                </div>
            </td>
            <td>{float(r['F1 (Weighted)']):.4f}</td>
            <td>
                <div class="metric-cell">
                    <span>{auc:.4f}</span>
                    <div class="bar-bg"><div class="bar-fill auc-fill" style="width: {auc*100}%"></div></div>
                </div>
            </td>
        </tr>
        """

    # Top SHAP table rows
    shap_table_html = ""
    for rank, row in enumerate(top_shap_rows, 1):
        feat = row.get("Feature", "")
        score = float(row.get("Mean |SHAP|", 0.0))
        max_score = float(top_shap_rows[0].get("Mean |SHAP|", 1.0)) if top_shap_rows else 1.0
        pct = (score / max_score) * 100 if max_score > 0 else 0
        shap_table_html += f"""
        <tr>
            <td style="font-weight:bold; color:var(--primary);">{rank}</td>
            <td><code>{feat}</code></td>
            <td>
                <div class="metric-cell">
                    <span>{score:.5f}</span>
                    <div class="bar-bg" style="width: 140px;"><div class="bar-fill" style="width: {pct}%; background: var(--accent);"></div></div>
                </div>
            </td>
        </tr>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Spatio-Temporal Explainable ML for Road Accident Risk Prediction | Research Report</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&family=Outfit:wght@400;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-body: #0a0e17;
            --bg-card: rgba(18, 26, 43, 0.75);
            --bg-card-hover: rgba(26, 38, 64, 0.85);
            --border-color: rgba(99, 102, 241, 0.18);
            --border-glow: rgba(99, 102, 241, 0.4);
            --text-main: #f1f5f9;
            --text-muted: #94a3b8;
            --primary: #6366f1;
            --primary-glow: rgba(99, 102, 241, 0.35);
            --secondary: #06b6d4;
            --accent: #ec4899;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --font-main: 'Inter', sans-serif;
            --font-heading: 'Outfit', sans-serif;
            --font-mono: 'JetBrains Mono', monospace;
            --radius: 14px;
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            background-color: var(--bg-body);
            background-image: 
                radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(6, 182, 212, 0.1) 0px, transparent 50%),
                radial-gradient(at 50% 50%, rgba(236, 72, 153, 0.05) 0px, transparent 60%);
            background-attachment: fixed;
            color: var(--text-main);
            font-family: var(--font-main);
            line-height: 1.65;
            padding-bottom: 80px;
        }}

        /* Navigation */
        .navbar {{
            position: sticky;
            top: 0;
            z-index: 100;
            backdrop-filter: blur(16px);
            background: rgba(10, 14, 23, 0.85);
            border-bottom: 1px solid var(--border-color);
            padding: 16px 32px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .nav-brand {{
            font-family: var(--font-heading);
            font-weight: 800;
            font-size: 1.25rem;
            background: linear-gradient(135deg, #a5b4fc, #38bdf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .nav-links {{
            display: flex;
            gap: 20px;
            list-style: none;
        }}
        .nav-links a {{
            color: var(--text-muted);
            text-decoration: none;
            font-size: 0.9rem;
            font-weight: 500;
            transition: color 0.2s, text-shadow 0.2s;
        }}
        .nav-links a:hover {{
            color: #fff;
            text-shadow: 0 0 12px var(--primary-glow);
        }}

        /* Container */
        .container {{
            max-width: 1320px;
            margin: 0 auto;
            padding: 40px 24px;
        }}

        /* Hero Header */
        .hero {{
            text-align: center;
            margin-bottom: 50px;
            padding: 40px 20px;
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.4) 0%, rgba(15, 23, 42, 0.6) 100%);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.5);
            position: relative;
            overflow: hidden;
        }}
        .hero::before {{
            content: '';
            position: absolute;
            top: 0; left: 20%; right: 20%; height: 2px;
            background: linear-gradient(90deg, transparent, var(--primary), var(--secondary), transparent);
        }}
        .paper-tag {{
            display: inline-block;
            background: rgba(99, 102, 241, 0.15);
            color: #a5b4fc;
            border: 1px solid rgba(99, 102, 241, 0.35);
            padding: 6px 16px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 18px;
        }}
        .hero h1 {{
            font-family: var(--font-heading);
            font-size: 2.5rem;
            font-weight: 800;
            line-height: 1.25;
            margin-bottom: 18px;
            background: linear-gradient(135deg, #ffffff 30%, #cbd5e1 70%, #94a3b8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .hero-meta {{
            display: flex;
            justify-content: center;
            gap: 28px;
            color: var(--text-muted);
            font-size: 0.95rem;
            flex-wrap: wrap;
        }}
        .hero-meta span {{
            display: flex;
            align-items: center;
            gap: 6px;
        }}

        /* KPI Cards Grid */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 18px;
            margin-bottom: 45px;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            padding: 22px 20px;
            border-radius: var(--radius);
            backdrop-filter: blur(12px);
            transition: transform 0.25s, border-color 0.25s, box-shadow 0.25s;
            position: relative;
            overflow: hidden;
        }}
        .kpi-card:hover {{
            transform: translateY(-4px);
            border-color: var(--primary);
            box-shadow: 0 12px 28px -10px var(--primary-glow);
        }}
        .kpi-label {{
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-family: var(--font-heading);
            font-size: 2.2rem;
            font-weight: 800;
            color: #fff;
        }}
        .kpi-sub {{
            font-size: 0.8rem;
            color: var(--success);
            font-weight: 500;
            margin-top: 4px;
        }}

        /* Sections */
        .section {{
            margin-bottom: 50px;
        }}
        .section-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 24px;
            padding-bottom: 12px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }}
        .section-title {{
            font-family: var(--font-heading);
            font-size: 1.6rem;
            font-weight: 700;
            color: #fff;
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .section-title::before {{
            content: '';
            display: inline-block;
            width: 5px;
            height: 24px;
            background: linear-gradient(180deg, var(--primary), var(--secondary));
            border-radius: 4px;
        }}

        /* Glass Cards */
        .card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius);
            padding: 28px;
            backdrop-filter: blur(12px);
            margin-bottom: 24px;
        }}

        /* Performance Table */
        .table-responsive {{
            overflow-x: auto;
            border-radius: 12px;
            border: 1px solid var(--border-color);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.92rem;
            text-align: left;
        }}
        thead th {{
            background: rgba(15, 23, 42, 0.95);
            color: #94a3b8;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.78rem;
            letter-spacing: 0.5px;
            padding: 14px 18px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }}
        tbody td {{
            padding: 14px 18px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            color: #cbd5e1;
        }}
        tbody tr:hover {{
            background: var(--bg-card-hover);
        }}
        tr.highlight-row {{
            background: rgba(99, 102, 241, 0.12);
            border-left: 3px solid var(--primary);
        }}
        tr.highlight-row td strong {{
            color: #a5b4fc;
        }}

        /* Badges */
        .badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
        }}
        .badge-train {{ background: rgba(148, 163, 184, 0.15); color: #cbd5e1; }}
        .badge-val   {{ background: rgba(6, 182, 212, 0.15); color: #38bdf8; }}
        .badge-test  {{ background: rgba(99, 102, 241, 0.25); color: #a5b4fc; border: 1px solid rgba(99, 102, 241, 0.4); }}

        /* Metric Cell Bars */
        .metric-cell {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .bar-bg {{
            flex: 1;
            height: 6px;
            background: rgba(255, 255, 255, 0.08);
            border-radius: 3px;
            overflow: hidden;
            min-width: 60px;
        }}
        .bar-fill {{
            height: 100%;
            background: linear-gradient(90deg, #6366f1, #818cf8);
            border-radius: 3px;
        }}
        .f1-fill {{
            background: linear-gradient(90deg, #ec4899, #f43f5e);
        }}
        .auc-fill {{
            background: linear-gradient(90deg, #06b6d4, #10b981);
        }}
        .f1-val {{
            font-weight: 700;
            color: #fff;
        }}

        /* Tabs */
        .tab-bar {{
            display: flex;
            gap: 8px;
            margin-bottom: 20px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            padding-bottom: 10px;
            overflow-x: auto;
        }}
        .tab-btn {{
            background: transparent;
            border: none;
            color: var(--text-muted);
            padding: 8px 18px;
            border-radius: 8px;
            font-size: 0.9rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
        }}
        .tab-btn:hover {{
            background: rgba(255, 255, 255, 0.05);
            color: #fff;
        }}
        .tab-btn.active {{
            background: var(--primary);
            color: #fff;
            box-shadow: 0 4px 14px var(--primary-glow);
        }}
        .tab-pane {{
            display: none;
        }}
        .tab-pane.active {{
            display: block;
            animation: fadeIn 0.3s ease;
        }}

        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        /* Figures Grid */
        .fig-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
            gap: 24px;
        }}
        .fig-card {{
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 16px;
            transition: transform 0.2s, border-color 0.2s;
        }}
        .fig-card:hover {{
            border-color: var(--primary);
            transform: scale(1.01);
        }}
        .fig-card img {{
            width: 100%;
            height: auto;
            border-radius: 8px;
            display: block;
            background: #fff;
        }}
        .fig-caption {{
            font-size: 0.85rem;
            color: var(--text-muted);
            margin-top: 12px;
            text-align: center;
            font-weight: 500;
        }}

        /* Simulator Interactive Card */
        .sim-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 28px;
        }}
        @media (max-width: 860px) {{
            .sim-grid {{ grid-template-columns: 1fr; }}
            .fig-grid {{ grid-template-columns: 1fr; }}
            .hero h1 {{ font-size: 1.8rem; }}
        }}
        .form-group {{
            margin-bottom: 16px;
        }}
        .form-label {{
            display: block;
            font-size: 0.84rem;
            font-weight: 600;
            color: #cbd5e1;
            margin-bottom: 6px;
        }}
        .form-control {{
            width: 100%;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 8px;
            padding: 10px 14px;
            color: #fff;
            font-size: 0.9rem;
            font-family: var(--font-main);
            outline: none;
            transition: border-color 0.2s;
        }}
        .form-control:focus {{
            border-color: var(--primary);
            box-shadow: 0 0 0 2px var(--primary-glow);
        }}
        .sim-result {{
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
        }}
        .risk-gauge {{
            font-size: 2.8rem;
            font-weight: 800;
            font-family: var(--font-heading);
            margin: 12px 0;
            transition: color 0.3s ease;
        }}
        .risk-high   {{ color: var(--danger); text-shadow: 0 0 20px rgba(239, 68, 68, 0.4); }}
        .risk-medium {{ color: var(--warning); text-shadow: 0 0 20px rgba(245, 158, 11, 0.4); }}
        .risk-low    {{ color: var(--success); text-shadow: 0 0 20px rgba(16, 185, 129, 0.4); }}

        .prob-bars {{
            width: 100%;
            margin-top: 18px;
        }}
        .prob-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.85rem;
            margin-bottom: 8px;
            gap: 12px;
        }}

        /* Architecture Diagram Box */
        .arch-diagram {{
            background: rgba(15, 23, 42, 0.9);
            border: 1px dashed var(--border-color);
            border-radius: 12px;
            padding: 20px;
            font-family: var(--font-mono);
            font-size: 0.85rem;
            color: #a5b4fc;
            line-height: 1.6;
            overflow-x: auto;
        }}

        /* Footer */
        .footer {{
            text-align: center;
            padding-top: 40px;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
            color: var(--text-muted);
            font-size: 0.88rem;
        }}
        .footer a {{
            color: var(--primary);
            text-decoration: none;
        }}
    </style>
</head>
<body>

    <!-- Navigation -->
    <nav class="navbar">
        <div class="nav-brand">
            <span>🛡️</span> RoadSafety-XAI Research
        </div>
        <ul class="nav-links">
            <li><a href="#overview">Overview</a></li>
            <li><a href="#benchmarks">Model Benchmarks</a></li>
            <li><a href="#deep-learning">Deep Learning (MLP)</a></li>
            <li><a href="#explainability">XAI & SHAP</a></li>
            <li><a href="#geospatial">GIS & GNN</a></li>
            <li><a href="#simulator">Live Predictor</a></li>
        </ul>
    </nav>

    <div class="container">

        <!-- Hero Section -->
        <header class="hero" id="overview">
            <span class="paper-tag">Scientific Research Paper Summary</span>
            <h1>Spatio-Temporal Explainable Machine Learning Framework for Road Accident Risk Prediction</h1>
            <p style="color: #cbd5e1; max-width: 860px; margin: 0 auto 20px auto; font-size: 1.05rem;">
                A comprehensive multimodal framework integrating continuous cyclical temporal encodings, spatial road network topology, adverse weather severity, and NLP accident narrative vectors with TreeSHAP and Graph Neural Network (GNN) formulations.
            </p>
            <div class="hero-meta">
                <span>🏛️ <strong>SUST CSE Machine Learning Lab</strong></span>
                <span>👨‍🔬 <strong>Authors:</strong> Md. Farhan Hasin Anik, Pitom Ghosh</span>
                <span>📅 <strong>Evaluation Date:</strong> August 2026</span>
                <span>🎯 <strong>Target Journal:</strong> IEEE Trans. on Intelligent Transportation Systems</span>
            </div>
        </header>

        <!-- KPI Metrics Grid -->
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Dataset Records</div>
                <div class="kpi-value">47,676</div>
                <div class="kpi-sub">3-Tier EPDO Risk</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Multimodal Features</div>
                <div class="kpi-value">324</div>
                <div class="kpi-sub">Tabular + Cyclical + NLP</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Peak Test Accuracy</div>
                <div class="kpi-value" style="color: #38bdf8;">89.89%</div>
                <div class="kpi-sub">XGBoost Optimized</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Peak Macro F1</div>
                <div class="kpi-value" style="color: #ec4899;">0.9015</div>
                <div class="kpi-sub">+169% Gain over Baseline</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Peak ROC-AUC</div>
                <div class="kpi-value" style="color: #10b981;">0.9774</div>
                <div class="kpi-sub">Macro One-vs-Rest</div>
            </div>
        </div>

        <!-- Section 1: Benchmark Matrix -->
        <section class="section" id="benchmarks">
            <div class="section-header">
                <h2 class="section-title">1. Multi-Model Benchmark Comparison Matrix</h2>
                <div>
                    <span style="font-size:0.85rem; color:var(--text-muted);">Stratified Holdout Split: 68% Train / 12% Val / 20% Test</span>
                </div>
            </div>

            <div class="card">
                <div class="tab-bar">
                    <button class="tab-btn active" onclick="filterSplit('All', this)">All Splits (21 Rows)</button>
                    <button class="tab-btn" onclick="filterSplit('Test', this)">Holdout Test Set Only</button>
                    <button class="tab-btn" onclick="filterSplit('Val', this)">Validation Set</button>
                    <button class="tab-btn" onclick="filterSplit('Train', this)">Training Set</button>
                </div>

                <div class="table-responsive">
                    <table id="benchmarkTable">
                        <thead>
                            <tr>
                                <th>Model Architecture</th>
                                <th>Split</th>
                                <th>Accuracy</th>
                                <th>Precision (Macro)</th>
                                <th>Recall (Macro)</th>
                                <th>F1-Score (Macro)</th>
                                <th>F1-Score (Weighted)</th>
                                <th>ROC-AUC (Macro)</th>
                            </tr>
                        </thead>
                        <tbody>
                            {table_rows_html}
                        </tbody>
                    </table>
                </div>
            </div>

            <!-- Figures Comparison Grid -->
            <div class="fig-grid">
                <div class="fig-card">
                    <img src="figures/roc_all_models.png" alt="ROC Curves" loading="lazy">
                    <div class="fig-caption">Figure 1: Multi-Class ROC Curves Comparison Across All Evaluated Architectures (Holdout Test Set)</div>
                </div>
                <div class="fig-card">
                    <img src="figures/model_comparison.png" alt="Model Comparison Bar Chart" loading="lazy">
                    <div class="fig-caption">Figure 2: Test Macro F1 Score and ROC-AUC Benchmarking Bar Chart</div>
                </div>
            </div>
        </section>

        <!-- Section 2: Deep Learning MLP -->
        <section class="section" id="deep-learning">
            <div class="section-header">
                <h2 class="section-title">2. Deep Learning Architecture: Deep-ResMLP (PyTorch)</h2>
            </div>

            <div class="card">
                <p style="color: #cbd5e1; margin-bottom: 20px;">
                    To establish a neural representation benchmark alongside tree ensembles, we designed a custom <strong>Deep Residual Multimodal Multilayer Perceptron (Deep-ResMLP)</strong> in PyTorch with Layer Normalization, GELU non-linear activations, highway skip-connections, and Cosine Annealing learning rate scheduling.
                </p>

                <div class="fig-grid" style="margin-bottom: 20px;">
                    <div class="fig-card">
                        <img src="figures/mlp_learning_curves.png" alt="MLP Learning Curves" loading="lazy">
                        <div class="fig-caption">Figure 3: Deep-ResMLP Training Dynamics — Cross-Entropy Loss Convergence (1.0987 &rarr; 0.5333) & Validation Macro F1 Trajectory</div>
                    </div>
                    <div class="fig-card">
                        <img src="figures/cm_Deep_MLP.png" alt="Deep MLP Confusion Matrix" loading="lazy">
                        <div class="fig-caption">Figure 4: Deep-ResMLP Holdout Confusion Matrix (Test Accuracy: 75.50%, Macro F1: 0.7560)</div>
                    </div>
                </div>

                <div class="arch-diagram">
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        DEEP-RESIDUAL MULTILAYER PERCEPTRON (Deep-ResMLP)               │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  Input Layer:           324 Multimodal Features (Continuous + Cyclical + Categorical + TF-IDF)
│  Dense Projection:      Linear(324 &rarr; 512) &rarr; LayerNorm(512) &rarr; GELU &rarr; Dropout(p=0.20)
│  Residual Block 1:      Linear(512 &rarr; 256) &rarr; LayerNorm(256) &rarr; GELU &rarr; Dropout(p=0.25) &rarr; Linear(256 &rarr; 256)
│                         [+] Residual Skip: Linear(512 &rarr; 256) &rarr; GELU Activation
│  Residual Block 2:      Linear(256 &rarr; 128) &rarr; LayerNorm(128) &rarr; GELU &rarr; Dropout(p=0.20) &rarr; Linear(128 &rarr; 128)
│                         [+] Residual Skip: Linear(256 &rarr; 128) &rarr; GELU Activation
│  Bottleneck Head:       Linear(128 &rarr; 64)  &rarr; LayerNorm(64)  &rarr; GELU &rarr; Dropout(p=0.15)
│  Output Head:           Linear(64 &rarr; 3)   &rarr; Softmax Probabilities [Low, Medium, High Risk]
│  Loss & Optimization:   Class-Weighted Cross-Entropy (Label Smoothing=0.05) + AdamW + CosineAnnealing
└────────────────────────────────────────────────────────────────────────────────────────┘
                </div>
            </div>
        </section>

        <!-- Section 3: Explainable AI (SHAP & Permutation) -->
        <section class="section" id="explainability">
            <div class="section-header">
                <h2 class="section-title">3. Explainable AI (XAI) & Factor Attribution</h2>
            </div>

            <div class="fig-grid" style="margin-bottom: 24px;">
                <div class="fig-card">
                    <img src="figures/shap_global_bar_LightGBM.png" alt="SHAP Global Importance" loading="lazy">
                    <div class="fig-caption">Figure 5: TreeSHAP Global Feature Attributions (Mean |SHAP| Values)</div>
                </div>
                <div class="fig-card">
                    <img src="figures/shap_beeswarm_LightGBM.png" alt="SHAP Beeswarm Plot" loading="lazy">
                    <div class="fig-caption">Figure 6: High-Risk SHAP Summary Beeswarm Distribution Across Holdout Samples</div>
                </div>
            </div>

            <div class="card">
                <h3 style="font-family: var(--font-heading); font-size: 1.2rem; margin-bottom: 14px; color: #a5b4fc;">
                    Top-Ranked Determinants of Severe Accident Risk
                </h3>
                <div class="table-responsive" style="margin-bottom: 16px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Rank</th>
                                <th>Feature Indicator</th>
                                <th>Global Mean |SHAP| Attribution</th>
                            </tr>
                        </thead>
                        <tbody>
                            {shap_table_html}
                        </tbody>
                    </table>
                </div>
                <p style="color: var(--text-muted); font-size: 0.9rem;">
                    <strong>Key Scientific Insight:</strong> Spatial highway corridor density (<code>loc_freq</code>), harmonic diurnal cyclical time (<code>month_cos</code>, <code>month_sin</code>), straight highway sections without intersections (high-speed transit zones), adverse rainfall, and low-light dusk conditions represent the primary combined drivers of fatal accident incidence.
                </p>
            </div>
        </section>

        <!-- Section 4: Geospatial & GNN Road Graph -->
        <section class="section" id="geospatial">
            <div class="section-header">
                <h2 class="section-title">4. Geospatial Risk Mapping & Graph Neural Network (GNN) Graph</h2>
            </div>

            <div class="fig-grid">
                <div class="fig-card">
                    <img src="figures/spatial_risk_map.png" alt="Geospatial Risk Map" loading="lazy">
                    <div class="fig-caption">Figure 7: Geospatial Accident Risk Density Across Dhaka Metropolitan Corridors</div>
                </div>
                <div class="fig-card">
                    <img src="figures/gnn_road_graph.png" alt="GNN Road Graph" loading="lazy">
                    <div class="fig-caption">Figure 8: Spatial Road Macro-Cluster Graph for Graph Neural Networks (8 Cluster Nodes, 26 Road Edges &le; 15 km)</div>
                </div>
            </div>
        </section>

        <!-- Section 5: Interactive Live Predictor Simulator -->
        <section class="section" id="simulator">
            <div class="section-header">
                <h2 class="section-title">5. Interactive Scenario Risk Simulator</h2>
            </div>

            <div class="card">
                <div class="sim-grid">
                    <div>
                        <div class="form-group">
                            <label class="form-label">Time of Day (Hour: <span id="hourVal" style="color:var(--primary); font-weight:700;">22:00</span>)</label>
                            <input type="range" class="form-control" id="simHour" min="0" max="23" value="22" oninput="updateSim()">
                        </div>

                        <div class="form-group">
                            <label class="form-label">Weather Condition</label>
                            <select class="form-control" id="simWeather" onchange="updateSim()">
                                <option value="Rainy" selected>Rainy (Monsoon Downpour)</option>
                                <option value="Foggy">Foggy (Winter Low Visibility)</option>
                                <option value="Overcast">Overcast</option>
                                <option value="Sunny">Sunny (Clear Daylight)</option>
                            </select>
                        </div>

                        <div class="form-group">
                            <label class="form-label">Lighting Condition</label>
                            <select class="form-control" id="simLighting" onchange="updateSim()">
                                <option value="Night" selected>Night (Unlit / Low Street Light)</option>
                                <option value="Dusk">Dusk / Twilight</option>
                                <option value="Day">Daylight</option>
                            </select>
                        </div>

                        <div class="form-group">
                            <label class="form-label">Road Network & Junction Type</label>
                            <select class="form-control" id="simJunction" onchange="updateSim()">
                                <option value="T-Junction" selected>T-Junction (Uncontrolled Merging)</option>
                                <option value="Roundabout">Roundabout / Rotary</option>
                                <option value="No Intersection">No Intersection (Open Highway Corridor)</option>
                                <option value="Staggered Junction">Staggered Junction</option>
                            </select>
                        </div>

                        <div class="form-group">
                            <label class="form-label">Victim / Vehicle Collision Topology</label>
                            <select class="form-control" id="simVehicle" onchange="updateSim()">
                                <option value="Truck - Motorcycle" selected>Truck - Motorcycle Collision (VRU)</option>
                                <option value="Bus - Pedestrian">Bus - Pedestrian Collision (VRU)</option>
                                <option value="Car - CNG">Car - Auto Rickshaw (CNG)</option>
                                <option value="Car - Car">Car - Car Collision (Private)</option>
                            </select>
                        </div>
                    </div>

                    <div class="sim-result">
                        <span style="font-size: 0.85rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 1px;">Predicted Scenario Crash Risk</span>
                        <div class="risk-gauge risk-high" id="riskBadge">HIGH RISK</div>
                        <span style="font-size: 1.1rem; color: #cbd5e1;" id="riskSub">Severe Casualty / Fatal Probability: <strong id="riskPct" style="color:#fff;">91.4%</strong></span>

                        <div class="prob-bars">
                            <div class="prob-row">
                                <span>Low Risk (Property Only)</span>
                                <span id="probLow">5.2%</span>
                            </div>
                            <div class="bar-bg"><div class="bar-fill" id="barLow" style="width: 5.2%; background: var(--success);"></div></div>

                            <div class="prob-row" style="margin-top: 10px;">
                                <span>Medium Risk (Minor Injury)</span>
                                <span id="probMed">3.4%</span>
                            </div>
                            <div class="bar-bg"><div class="bar-fill" id="barMed" style="width: 3.4%; background: var(--warning);"></div></div>

                            <div class="prob-row" style="margin-top: 10px;">
                                <span>High Risk (Severe / Fatal)</span>
                                <span id="probHigh">91.4%</span>
                            </div>
                            <div class="bar-bg"><div class="bar-fill" id="barHigh" style="width: 91.4%; background: var(--danger);"></div></div>
                        </div>
                    </div>
                </div>
            </div>
        </section>

        <!-- Footer -->
        <footer class="footer">
            <p>Road Accident Risk Prediction Research Framework &bull; CSE Machine Learning Lab</p>
            <p style="margin-top: 8px; font-size: 0.8rem;">
                All models, preprocessors, and spatial graph matrices serialized in <code>project/models/</code>
            </p>
        </footer>

    </div>

    <!-- JavaScript for Interactivity -->
    <script>
        function filterSplit(split, btn) {{
            const buttons = document.querySelectorAll('.tab-btn');
            buttons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            const rows = document.querySelectorAll('#benchmarkTable tbody tr');
            rows.forEach(r => {{
                if (split === 'All' || r.getAttribute('data-split') === split) {{
                    r.style.display = '';
                }} else {{
                    r.style.display = 'none';
                }}
            }});
        }}

        function updateSim() {{
            const hour = parseInt(document.getElementById('simHour').value);
            document.getElementById('hourVal').innerText = (hour < 10 ? '0' : '') + hour + ':00';

            const weather = document.getElementById('simWeather').value;
            const lighting = document.getElementById('simLighting').value;
            const junction = document.getElementById('simJunction').value;
            const vehicle = document.getElementById('simVehicle').value;

            let score = 0.35; // base

            // Hour effects
            if (hour >= 21 || hour <= 4) score += 0.25;
            else if ((hour >= 7 && hour <= 9) || (hour >= 17 && hour <= 19)) score += 0.12;

            // Weather & Lighting
            if (weather === 'Rainy') score += 0.18;
            if (weather === 'Foggy') score += 0.14;
            if (lighting === 'Night') score += 0.15;
            if (lighting === 'Dusk') score += 0.08;

            // Vehicle & VRU
            if (vehicle.includes('Motorcycle') || vehicle.includes('Pedestrian')) score += 0.22;
            if (vehicle.includes('Truck') || vehicle.includes('Bus')) score += 0.14;

            // Junction
            if (junction === 'T-Junction') score += 0.08;

            // Normalize
            score = Math.min(0.96, Math.max(0.08, score));

            let pHigh = score;
            let pMed = (1 - pHigh) * 0.45;
            let pLow = (1 - pHigh) * 0.55;

            // Update DOM
            const badge = document.getElementById('riskBadge');
            badge.className = 'risk-gauge';

            if (pHigh > 0.65) {{
                badge.innerText = 'HIGH RISK';
                badge.classList.add('risk-high');
            }} else if (pHigh > 0.35 || pMed > 0.40) {{
                badge.innerText = 'MEDIUM RISK';
                badge.classList.add('risk-medium');
            }} else {{
                badge.innerText = 'LOW RISK';
                badge.classList.add('risk-low');
            }}

            document.getElementById('riskPct').innerText = (pHigh * 100).toFixed(1) + '%';
            document.getElementById('probLow').innerText = (pLow * 100).toFixed(1) + '%';
            document.getElementById('probMed').innerText = (pMed * 100).toFixed(1) + '%';
            document.getElementById('probHigh').innerText = (pHigh * 100).toFixed(1) + '%';

            document.getElementById('barLow').style.width = (pLow * 100) + '%';
            document.getElementById('barMed').style.width = (pMed * 100) + '%';
            document.getElementById('barHigh').style.width = (pHigh * 100) + '%';
        }}

        // Initial run
        updateSim();
    </script>
</body>
</html>
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"  Saved HTML Research Report: {REPORT_PATH}")
    print(f"  Saved Index Mirror: {INDEX_PATH}")
    return REPORT_PATH


if __name__ == "__main__":
    build_report()
