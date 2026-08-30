"""
deep_learning.py
----------------
Deep Learning Multilayer Perceptron (Deep-ResMLP) for Road Accident Risk Prediction
Paper: Spatio-Temporal Explainable Machine Learning Framework for Road Accident Risk Prediction
Authors: Md. Farhan Hasin Anik, Pitom Ghosh | SUST CSE ML Lab
"""

import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    RANDOM_STATE, MODELS_DIR, FIGURES_DIR, TABLES_DIR,
    TARGET_NAMES, DPI, FIG_FORMAT
)

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR,  exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# 1. PYTORCH DEEP RESIDUAL MULTILAYER PERCEPTRON (Deep-ResMLP)
# ═════════════════════════════════════════════════════════════════════════════
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader

    HAS_TORCH = True

    class DeepResMLP(nn.Module):
        """
        Deep Multimodal Residual MLP (Deep-ResMLP) with GELU activations,
        Layer Normalization, Residual Highway Skips, and Adaptive Dropout.
        Architecture:
          Dense Projection: Linear(in_features, 512) -> LayerNorm -> GELU -> Dropout(0.2)
          Residual Block 1: Linear(512, 256) -> LayerNorm -> GELU -> Dropout(0.25)
                            + Linear(512, 256) residual shortcut
          Residual Block 2: Linear(256, 128) -> LayerNorm -> GELU -> Dropout(0.2)
                            + Linear(256, 128) residual shortcut
          Bottleneck Head : Linear(128, 64) -> LayerNorm -> GELU -> Dropout(0.15)
          Classification  : Linear(64, n_classes)
        """
        def __init__(self, in_features=324, n_classes=3, dropout_rate=0.2):
            super().__init__()
            # Initial projection
            self.input_proj = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(dropout_rate)
            )
            # Residual Block 1
            self.res1_main = nn.Sequential(
                nn.Linear(512, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(256, 256),
                nn.LayerNorm(256)
            )
            self.res1_skip = nn.Linear(512, 256)
            self.res1_act  = nn.GELU()

            # Residual Block 2
            self.res2_main = nn.Sequential(
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 128),
                nn.LayerNorm(128)
            )
            self.res2_skip = nn.Linear(256, 128)
            self.res2_act  = nn.GELU()

            # Classifier Head
            self.head = nn.Sequential(
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, n_classes)
            )

        def forward(self, x):
            h = self.input_proj(x)
            h = self.res1_act(self.res1_main(h) + self.res1_skip(h))
            h = self.res2_act(self.res2_main(h) + self.res2_skip(h))
            out = self.head(h)
            return out


    class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
        """
        Scikit-learn compatible wrapper for Deep-ResMLP with AdamW, Cosine Annealing,
        Balanced Focal/CrossEntropy Loss, and Model Checkpointing.
        """
        def __init__(self, in_features=324, n_classes=3, epochs=65,
                     batch_size=256, lr=1.5e-3, weight_decay=1e-4,
                     patience=12, random_state=42):
            self.in_features  = in_features
            self.n_classes    = n_classes
            self.epochs       = epochs
            self.batch_size   = batch_size
            self.lr           = lr
            self.weight_decay = weight_decay
            self.patience     = patience
            self.random_state = random_state
            self.device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model        = None
            self.history      = {"train_loss": [], "val_loss": [], "val_f1": []}

        def fit(self, X, y, X_val=None, y_val=None, sample_weights=None):
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)

            self.in_features = X.shape[1]
            self.model = DeepResMLP(in_features=self.in_features, n_classes=self.n_classes).to(self.device)

            classes = np.unique(y)
            class_counts = np.bincount(y, minlength=self.n_classes)
            total = len(y)
            weights = total / (len(classes) * (class_counts + 1e-6))
            weight_tensor = torch.tensor(weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)

            optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=1e-5)

            tensor_x = torch.tensor(X, dtype=torch.float32)
            tensor_y = torch.tensor(y, dtype=torch.long)
            dataset  = TensorDataset(tensor_x, tensor_y)
            loader   = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

            best_val_f1  = 0.0
            best_weights = None
            patience_cnt = 0

            print(f"\n  Training Deep-ResMLP on {self.device} (Input Dim={self.in_features}, Max Epochs={self.epochs})...")

            for epoch in range(1, self.epochs + 1):
                self.model.train()
                epoch_loss = 0.0
                for bx, by in loader:
                    bx, by = bx.to(self.device), by.to(self.device)
                    optimizer.zero_grad()
                    outputs = self.model(bx)
                    loss = criterion(outputs, by)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                    optimizer.step()
                    epoch_loss += loss.item() * len(by)

                scheduler.step()
                train_loss = epoch_loss / len(X)
                self.history["train_loss"].append(train_loss)

                # Validation step
                if X_val is not None and y_val is not None:
                    self.model.eval()
                    with torch.no_grad():
                        vx = torch.tensor(X_val, dtype=torch.float32).to(self.device)
                        vy = torch.tensor(y_val, dtype=torch.long).to(self.device)
                        v_out = self.model(vx)
                        v_loss = criterion(v_out, vy).item()
                        v_preds = torch.argmax(v_out, dim=1).cpu().numpy()
                        v_f1 = f1_score(y_val, v_preds, average="macro")

                    self.history["val_loss"].append(v_loss)
                    self.history["val_f1"].append(v_f1)

                    if epoch % 5 == 0 or epoch == 1:
                        print(f"    Epoch {epoch:2d}/{self.epochs:2d} │ Train Loss: {train_loss:.4f} │ Val Loss: {v_loss:.4f} │ Val F1: {v_f1:.4f}")

                    if v_f1 > best_val_f1:
                        best_val_f1  = v_f1
                        best_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                        patience_cnt = 0
                    else:
                        patience_cnt += 1
                        if patience_cnt >= self.patience and epoch >= 25:
                            print(f"    Early stopping triggered at Epoch {epoch} (Best Val F1: {best_val_f1:.4f})")
                            break
                else:
                    if epoch % 5 == 0 or epoch == 1:
                        print(f"    Epoch {epoch:2d}/{self.epochs:2d} │ Train Loss: {train_loss:.4f}")

            if best_weights is not None:
                self.model.load_state_dict(best_weights)

            return self

        def predict(self, X):
            self.model.eval()
            with torch.no_grad():
                tx = torch.tensor(X, dtype=torch.float32).to(self.device)
                logits = self.model(tx)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
            return preds

        def predict_proba(self, X):
            self.model.eval()
            with torch.no_grad():
                tx = torch.tensor(X, dtype=torch.float32).to(self.device)
                logits = self.model(tx)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            return probs

except ImportError:
    HAS_TORCH = False
    from sklearn.neural_network import MLPClassifier

    class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
        def __init__(self, in_features=324, n_classes=3, epochs=50, random_state=42):
            self.epochs = epochs
            self.random_state = random_state
            self.model = MLPClassifier(
                hidden_layer_sizes=(512, 256, 128),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=256,
                learning_rate="adaptive",
                learning_rate_init=1e-3,
                max_iter=epochs,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=10,
                random_state=random_state,
                verbose=False
            )
            self.history = {"train_loss": []}

        def fit(self, X, y, X_val=None, y_val=None, sample_weights=None):
            print("\n  Training Scikit-Learn Multilayer Perceptron (MLP)...")
            self.model.fit(X, y)
            self.history["train_loss"] = self.model.loss_curve_
            return self

        def predict(self, X):
            return self.model.predict(X)

        def predict_proba(self, X):
            return self.model.predict_proba(X)


# ═════════════════════════════════════════════════════════════════════════════
# 2. LEARNING CURVES PLOTTER
# ═════════════════════════════════════════════════════════════════════════════
def plot_mlp_learning_curves(history, model_name="Deep_ResMLP"):
    """Plot training vs validation loss and Macro F1 score across epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    epochs_range = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs_range, history["train_loss"], "b-o", markersize=3, label="Train Cross-Entropy Loss", lw=1.8)
    if "val_loss" in history and len(history["val_loss"]) > 0:
        axes[0].plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], "r--s", markersize=3, label="Val Cross-Entropy Loss", lw=1.8)
    axes[0].set_title("A. Cross-Entropy Loss vs Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss", fontsize=11)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=10)

    if "val_f1" in history and len(history["val_f1"]) > 0:
        axes[1].plot(range(1, len(history["val_f1"]) + 1), history["val_f1"], "g-^", markersize=3, label="Validation Macro F1", lw=2.0)
        axes[1].set_title("B. Validation Macro F1 Score vs Epochs", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Epoch", fontsize=11)
        axes[1].set_ylabel("F1 (Macro)", fontsize=11)
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=10)
    else:
        axes[1].axis("off")

    plt.suptitle("Deep Learning MLP Training Dynamics (Deep-ResMLP)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    curve_path = os.path.join(FIGURES_DIR, f"mlp_learning_curves.{FIG_FORMAT}")
    fig.savefig(curve_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Deep Learning MLP learning curves: {curve_path}")
    return curve_path


# ═════════════════════════════════════════════════════════════════════════════
# 3. TRAIN & EVALUATE DEEP LEARNING MLP
# ═════════════════════════════════════════════════════════════════════════════
def train_deep_mlp(X_train, X_val, X_test, y_train, y_val, y_test, cw_dict, all_rows):
    """Train Deep-ResMLP, evaluate across splits, and generate artifacts."""
    print("\n" + "=" * 65)
    print("PHASE 6B – DEEP LEARNING (MULTILAYER PERCEPTRON) TRAINING")
    print("=" * 65)

    from evaluate import evaluate_model, plot_confusion_matrix

    mlp_clf = PyTorchMLPClassifier(
        in_features=X_train.shape[1],
        n_classes=len(TARGET_NAMES),
        epochs=60,
        batch_size=256,
        lr=1.5e-3,
        weight_decay=1e-4,
        patience=10,
        random_state=RANDOM_STATE
    )

    mlp_clf.fit(X_train, y_train, X_val=X_val, y_val=y_val)

    if hasattr(mlp_clf, "history") and len(mlp_clf.history.get("train_loss", [])) > 0:
        plot_mlp_learning_curves(mlp_clf.history)

    res = evaluate_model(mlp_clf, X_train, X_val, X_test, y_train, y_val, y_test, "Deep MLP (ResMLP)")
    for split, metrics in res.items():
        row = {"Model": "Deep MLP (ResMLP)", "Split": split}
        row.update(metrics)
        all_rows.append(row)
        print(f"    {split:5s} → Acc={metrics['Accuracy']:.4f}  "
              f"F1={metrics['F1 (Macro)']:.4f}  AUC={metrics['ROC-AUC']}")

    plot_confusion_matrix(mlp_clf, X_test, y_test, "Deep_MLP")

    path = os.path.join(MODELS_DIR, "Deep_MLP.pkl")
    with open(path, "wb") as f:
        pickle.dump(mlp_clf, f)
    print(f"  Saved Deep MLP artifact: {path}")

    return mlp_clf, all_rows
