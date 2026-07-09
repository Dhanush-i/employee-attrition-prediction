"""
Phase 4 -- Explainability
Uses SHAP TreeExplainer on the best model (extracts raw estimator from the
imblearn pipeline to avoid the SHAP introspection issue).
Saves shap_summary.png to outputs/.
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
import joblib
import shap
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
MODEL_DIR  = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Load data + best pipeline
# ──────────────────────────────────────────────
splits        = joblib.load(MODEL_DIR / "data_splits.pkl")
X_test        = splits["X_test"]
feature_names = splits["feature_names"]

all_data      = joblib.load(MODEL_DIR / "all_results.pkl")
best_name     = all_data["best_name"]

best_pipeline = joblib.load(MODEL_DIR / "best_model.pkl")

print(f"[INFO] Loaded best model: {best_name}")
print(f"[INFO] X_test shape: {X_test.shape}")
print(f"[INFO] Feature count: {len(feature_names)}")

# ──────────────────────────────────────────────
# Extract raw classifier from imblearn Pipeline
# (SHAP cannot introspect the pipeline wrapper directly)
# ──────────────────────────────────────────────
raw_model = best_pipeline.named_steps["model"]
print(f"\n[INFO] Raw model type: {type(raw_model).__name__}")

# ──────────────────────────────────────────────
# SHAP computation
# ──────────────────────────────────────────────
n_explain = min(300, X_test.shape[0])
X_explain = X_test[:n_explain]

print(f"\n[INFO] Computing SHAP values on {n_explain} test samples ...")

try:
    explainer   = shap.TreeExplainer(raw_model)
    shap_values = explainer.shap_values(X_explain)
    # XGBoost binary: shap_values is 2D (n_samples, n_features)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]   # class 1 = Attrition
    else:
        shap_vals = shap_values
    print("[OK] TreeExplainer succeeded.")
except Exception as e:
    print(f"[WARN] TreeExplainer failed ({e}). Falling back to shap.Explainer ...")
    explainer   = shap.Explainer(raw_model, X_explain)
    shap_values = explainer(X_explain)
    shap_vals   = shap_values.values

# ──────────────────────────────────────────────
# SHAP Summary Plot
# ──────────────────────────────────────────────
print("\n[INFO] Generating SHAP summary plot ...")

# Use only as many feature names as we have SHAP columns
n_shap_features = shap_vals.shape[1]
fn_trimmed = feature_names[:n_shap_features]

fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(
    shap_vals,
    X_explain,
    feature_names=fn_trimmed,
    plot_type="dot",
    show=False,
    max_display=20,
    plot_size=None,
)
plt.title(
    f"SHAP Feature Importance -- {best_name}",
    fontsize=13, fontweight="bold", pad=12,
)
plt.tight_layout()

shap_path = OUTPUT_DIR / "shap_summary.png"
fig.savefig(shap_path, dpi=150, bbox_inches="tight")
plt.close("all")
print(f"[OK] SHAP summary plot saved to {shap_path}")

# ──────────────────────────────────────────────
# Top-10 features by mean |SHAP|
# ──────────────────────────────────────────────
mean_abs_shap = np.abs(shap_vals).mean(axis=0)
top_idx       = np.argsort(mean_abs_shap)[::-1][:10]

print("\n" + "="*55)
print("TOP 10 FEATURES DRIVING ATTRITION (mean |SHAP|)")
print("="*55)
print(f"{'Rank':<6} {'Feature':<35} {'Mean |SHAP|':>12}")
print("-" * 55)
for rank, idx in enumerate(top_idx, 1):
    fname = fn_trimmed[idx] if idx < len(fn_trimmed) else f"feature_{idx}"
    print(f"{rank:<6} {fname:<35} {mean_abs_shap[idx]:>12.5f}")
print("="*55)

# Save top features for dashboard
top_features = [
    {
        "feature":    (fn_trimmed[i] if i < len(fn_trimmed) else f"feature_{i}"),
        "importance": float(mean_abs_shap[i]),
    }
    for i in top_idx
]
joblib.dump({
    "shap_explainer": explainer,
    "top_features":   top_features,
    "feature_names":  fn_trimmed,
}, MODEL_DIR / "shap_data.pkl")

print(f"\n[OK] SHAP data saved to models/shap_data.pkl")
print("\n[SUCCESS] Explainability complete. Saved SHAP summary to outputs/")
