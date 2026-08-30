"""
main.py
-------
Master Pipeline Orchestrator – Runs all 15 Phases
Paper: Spatio-Temporal Explainable ML for Road Accident Risk Prediction
"""

import os, sys, time
import warnings
warnings.filterwarnings("ignore")

# Ensure src is on path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from preprocessing   import run_preprocessing
from train           import train_baselines, train_advanced, save_tuning_table, write_research_discussion
from evaluate        import (plot_target_distribution, plot_roc_curves_all,
                              plot_model_comparison, save_comparison_table)
from explainability  import run_explainability
from config          import MODELS_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR

import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def main():
    t0 = time.time()
    print("\n" + "=" * 70)
    print("  ROAD ACCIDENT RISK PREDICTION – COMPLETE RESEARCH PIPELINE")
    print("  Paper: Spatio-Temporal Explainable ML Framework (SUST CSE ML Lab)")
    print("=" * 70)

    # ── Phase 3: Preprocessing ───────────────────────────────────────────────
    (X_train_s, X_val_s, X_test_s,
     y_train, y_val, y_test,
     feature_cols, cw_dict, sample_weights) = run_preprocessing()

    # ── Phase 14: Target distribution plot ──────────────────────────────────
    plot_target_distribution(y_train, y_val, y_test)

    # ── Phase 5: Baseline models ─────────────────────────────────────────────
    baseline_models, all_rows, cv_results = train_baselines(
        X_train_s, X_val_s, X_test_s,
        y_train, y_val, y_test,
        cw_dict, feature_cols
    )

    # ── Phase 6 & 8: Advanced models + hyperparameter tuning ────────────────
    advanced_models, all_rows, tuning_results = train_advanced(
        X_train_s, X_val_s, X_test_s,
        y_train, y_val, y_test,
        cw_dict, feature_cols, all_rows
    )

    # ── Phase 6B: Deep Learning (Deep-ResMLP) ────────────────────────────────
    from deep_learning import train_deep_mlp
    mlp_model, all_rows = train_deep_mlp(
        X_train_s, X_val_s, X_test_s,
        y_train, y_val, y_test,
        cw_dict, all_rows
    )

    # ── Merge all models ──────────────────────────────────────────────────────
    all_models = {**baseline_models, **advanced_models, "Deep MLP (ResMLP)": mlp_model}

    # ── Identify best model & save ────────────────────────────────────────────
    scores = {n: f1_score(y_test, m.predict(X_test_s), average="macro")
              for n, m in all_models.items()}
    best_name  = max(scores, key=scores.get)
    best_model = all_models[best_name]
    print(f"\n  ★  Best Model: {best_name}  (Test Macro F1 = {scores[best_name]:.4f})")
    
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "wb") as f:
        pickle.dump({"name": best_name, "model": best_model}, f)
    print(f"  Saved best_model.pkl to {MODELS_DIR}")

    # ── Phase 7: Comparison charts & tables ──────────────────────────────────
    comparison_df = save_comparison_table(all_rows)
    plot_roc_curves_all(all_models, X_test_s, y_test)
    plot_model_comparison(comparison_df)
    save_tuning_table(tuning_results)

    # ── Phase 9: Feature Importance (Built-in + Permutation) ─────────────────
    from train import analyze_feature_importance
    analyze_feature_importance(all_models, X_test_s, y_test, feature_cols)

    # ── Phase 10, 11, 12: SHAP + GIS + GNN ──────────────────────────────────
    shap_df, gnn_meta = run_explainability(all_models, X_test_s, y_test, feature_cols)

    # ── Phase 15: Research discussion ────────────────────────────────────────
    write_research_discussion(comparison_df, tuning_results)

    # ── Summary report ───────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print(f"  Total time  : {elapsed/60:.1f} minutes")
    print(f"  Best Model  : {best_name}")
    print(f"  Best F1     : {scores[best_name]:.4f}")
    print(f"\n  Output Files:")
    for root, dirs, files in os.walk(RESULTS_DIR):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), RESULTS_DIR)
            print(f"    results/{rel}")
    for root, dirs, files in os.walk(MODELS_DIR):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), MODELS_DIR)
            print(f"    models/{rel}")
    print("=" * 70)


if __name__ == "__main__":
    
    main()
