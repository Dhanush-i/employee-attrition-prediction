"""
Phase 3 -- Evaluation
Prints classification report, confusion matrix, and AUC-ROC for all models.
Saves confusion_matrix.png and roc_curve.png to outputs/.
Prints a final comparison table.
"""

# Force UTF-8 output on Windows
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
    f1_score,
)

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
MODEL_DIR  = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Load data + results
# ──────────────────────────────────────────────
splits    = joblib.load(MODEL_DIR / "data_splits.pkl")
X_test    = splits["X_test"]
y_test    = splits["y_test"]

all_data  = joblib.load(MODEL_DIR / "all_results.pkl")
results   = all_data["results"]
best_name = all_data["best_name"]

# ──────────────────────────────────────────────
# Collect metrics for all models
# ──────────────────────────────────────────────
comparison = []

print("\n" + "="*60)
print("EVALUATION RESULTS")
print("="*60)

for name, info in results.items():
    pipeline = info["pipeline"]
    y_pred   = info["y_pred"]

    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_prob = pipeline.decision_function(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    comparison.append({
        "Model":          name,
        "Accuracy":       acc,
        "F1 (Attrition)": f1,
        "AUC-ROC":        auc,
        "y_prob":         y_prob,
        "y_pred":         y_pred,
    })

    print(f"\n-- {name} --")
    print(classification_report(y_test, y_pred, target_names=["No Attrition", "Attrition"]))
    print(f"AUC-ROC: {auc:.4f}")

# ──────────────────────────────────────────────
# Confusion Matrix -- best model
# ──────────────────────────────────────────────
best_row = next(r for r in comparison if r["Model"] == best_name)
cm       = confusion_matrix(y_test, best_row["y_pred"])

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["No Attrition", "Attrition"],
    yticklabels=["No Attrition", "Attrition"],
    ax=ax,
)
ax.set_title(f"Confusion Matrix -- {best_name}", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Predicted", fontsize=11)
ax.set_ylabel("Actual",    fontsize=11)
plt.tight_layout()

cm_path = OUTPUT_DIR / "confusion_matrix.png"
fig.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n[OK] Confusion matrix saved to {cm_path}")

# ──────────────────────────────────────────────
# ROC Curve -- all models
# ──────────────────────────────────────────────
PALETTE = {
    "Logistic Regression": "#4f8ef7",
    "Random Forest":       "#f7a84f",
    "XGBoost":             "#4ff7a1",
}

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")

for row in comparison:
    fpr, tpr, _ = roc_curve(y_test, row["y_prob"])
    ax.plot(
        fpr, tpr,
        lw=2,
        color=PALETTE.get(row["Model"], None),
        label=f"{row['Model']} (AUC = {row['AUC-ROC']:.3f})",
    )

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate",  fontsize=11)
ax.set_title("ROC Curves -- All Models", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()

roc_path = OUTPUT_DIR / "roc_curve.png"
fig.savefig(roc_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"[OK] ROC curve saved to {roc_path}")

# ──────────────────────────────────────────────
# Final comparison table
# ──────────────────────────────────────────────
print("\n" + "="*60)
print("FINAL MODEL COMPARISON")
print("="*60)
header = f"{'Model':<25} {'Accuracy':>10} {'F1 (Attr)':>12} {'AUC-ROC':>10}"
print(header)
print("-" * len(header))
for row in sorted(comparison, key=lambda r: -r["AUC-ROC"]):
    print(
        f"{row['Model']:<25} "
        f"{row['Accuracy']:>10.4f} "
        f"{row['F1 (Attrition)']:>12.4f} "
        f"{row['AUC-ROC']:>10.4f}"
    )
print("="*60)
print(f"\n[BEST] Best model: {best_name}")
print("\n[SUCCESS] Evaluation complete. Saved plots to outputs/")
