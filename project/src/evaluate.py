"""
evaluate.py
-----------
Phase 7 – Model Evaluation with Publication-Grade Metrics & Plots
Paper: Spatio-Temporal Explainable ML for Road Accident Risk Prediction
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.preprocessing import label_binarize
from itertools import cycle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TARGET_NAMES, FIGURES_DIR, TABLES_DIR, DPI, FIG_FORMAT

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR,  exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_prob=None, label=""):
    """Compute comprehensive classification metrics for one model/split."""
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    wf1  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc  = None
    if y_prob is not None and y_prob.shape[1] == len(TARGET_NAMES):
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    return {
        "Label":     label,
        "Accuracy":  round(acc, 4),
        "Precision": round(prec, 4),
        "Recall":    round(rec, 4),
        "F1 (Macro)":round(f1, 4),
        "F1 (Weighted)": round(wf1, 4),
        "ROC-AUC":   round(auc, 4) if auc is not None else "N/A",
    }


# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(model, X_train, X_val, X_test,
                   y_train, y_val, y_test, model_name="Model"):
    """Full evaluation for train / val / test splits. Returns metrics dict."""
    results = {}
    for split, X, y in [("Train", X_train, y_train),
                         ("Val",   X_val,   y_val),
                         ("Test",  X_test,  y_test)]:
        y_pred = model.predict(X)
        try:
            y_prob = model.predict_proba(X)
        except Exception:
            y_prob = None
        m = compute_metrics(y, y_pred, y_prob, label=f"{model_name}-{split}")
        results[split] = m
    return results


# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(model, X_test, y_test, model_name):
    """Save a polished confusion matrix figure."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=TARGET_NAMES
    )
    disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, f"cm_{model_name.replace(' ', '_')}.{FIG_FORMAT}")
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)
    print(f"    Saved: {fname}")
    return fname


# ─────────────────────────────────────────────────────────────────────────────
def plot_roc_curves_all(models_dict, X_test, y_test):
    """
    Macro-average OvR ROC curves for all models on the test set.
    models_dict = {"Model Name": fitted_model, ...}
    """
    n_classes = len(TARGET_NAMES)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict)))

    for (name, model), color in zip(models_dict.items(), colors):
        try:
            y_prob = model.predict_proba(X_test)
        except Exception:
            continue
        auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
        # Plot macro mean ROC by averaging across classes
        from sklearn.metrics import roc_curve, auc as sk_auc
        mean_tpr = np.zeros(200)
        mean_fpr = np.linspace(0, 1, 200)
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            mean_tpr += np.interp(mean_fpr, fpr, tpr)
        mean_tpr /= n_classes
        auc_val = sk_auc(mean_fpr, mean_tpr)
        ax.plot(mean_fpr, mean_tpr, color=color, lw=2.0,
                label=f"{name} (AUC={auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Macro-Average OvR ROC Curves – All Models (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, f"roc_all_models.{FIG_FORMAT}")
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)
    print(f"  Saved ROC curves: {fname}")


# ─────────────────────────────────────────────────────────────────────────────
def plot_model_comparison(comparison_df):
    """Bar-chart comparison of macro F1 and ROC-AUC across all models."""
    df = comparison_df.copy()
    df["F1 (Macro)"] = pd.to_numeric(df["F1 (Macro)"], errors="coerce")
    # Only test rows
    df = df[df["Split"] == "Test"].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = sns.color_palette("husl", len(df))

    for ax, metric in zip(axes, ["F1 (Macro)", "ROC-AUC"]):
        vals = pd.to_numeric(df[metric], errors="coerce")
        bars = ax.bar(df["Model"], vals, color=palette, edgecolor="black", alpha=0.88)
        ax.set_title(f"Test-Set {metric} Across Models", fontsize=12, fontweight="bold")
        ax.set_ylabel(metric, fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=35)
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.012,
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=9, fontweight="bold")
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, f"model_comparison.{FIG_FORMAT}")
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)
    print(f"  Saved model comparison: {fname}")


# ─────────────────────────────────────────────────────────────────────────────
def plot_target_distribution(y_train, y_val, y_test):
    """Stacked bar showing class distribution across temporal splits."""
    splits  = ["Train", "Validation", "Test"]
    arrays  = [y_train, y_val, y_test]
    n_cls   = len(TARGET_NAMES)
    counts  = np.array([[np.sum(a == c) for c in range(n_cls)] for a in arrays])
    totals  = counts.sum(axis=1, keepdims=True)
    pcts    = counts / totals * 100

    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = ["#4ade80", "#facc15", "#f87171"]
    bottoms = np.zeros(len(splits))
    for i, (cls, color) in enumerate(zip(TARGET_NAMES, colors)):
        pct_vals = pcts[:, i]
        cnt_vals = counts[:, i]
        ax.bar(splits, pct_vals, bottom=bottoms,
               label=cls, color=color, edgecolor="black", alpha=0.88)
        for j, (pct, cnt) in enumerate(zip(pct_vals, cnt_vals)):
            if pct > 4:
                ax.text(j, bottoms[j] + pct / 2,
                        f"{cnt:,}\n({pct:.1f}%)",
                        ha="center", va="center", fontsize=8.5, fontweight="bold")
        bottoms += pct_vals

    ax.set_title("Target Class Distribution Across Temporal Splits",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Proportion (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.legend(title="Severity", loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, f"target_distribution.{FIG_FORMAT}")
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)
    print(f"  Saved target distribution: {fname}")


# ─────────────────────────────────────────────────────────────────────────────
def save_comparison_table(rows, filename="model_comparison_table.csv"):
    """Save consolidated metrics table to CSV."""
    df = pd.DataFrame(rows)
    path = os.path.join(TABLES_DIR, filename)
    df.to_csv(path, index=False)
    print(f"\n  Saved comparison table: {path}")
    return df
