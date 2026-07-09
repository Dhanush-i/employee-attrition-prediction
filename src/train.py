"""
Phase 2 -- Model Training
Trains Logistic Regression, Random Forest, and XGBoost inside an
imbalanced-learn Pipeline (SMOTE applied only on training data).
Saves the best model (by F1 on attrition class) to models/best_model.pkl.
"""

# Force UTF-8 output on Windows
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
from pathlib import Path

from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier
from sklearn.metrics        import f1_score, classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline      import Pipeline as ImbPipeline
import xgboost as xgb

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# ──────────────────────────────────────────────
# Load preprocessed splits
# ──────────────────────────────────────────────
print("[INFO] Loading preprocessed data splits...")
splits = joblib.load(MODEL_DIR / "data_splits.pkl")
X_train       = splits["X_train"]
X_test        = splits["X_test"]
y_train       = splits["y_train"]
y_test        = splits["y_test"]
feature_names = splits["feature_names"]

print(f"[INFO] X_train: {X_train.shape} | X_test: {X_test.shape}")
print(f"[INFO] Positive class (attrition) in train: {y_train.sum()} / {len(y_train)}")

# ──────────────────────────────────────────────
# Define models
# ──────────────────────────────────────────────
MODELS = {
    "Logistic Regression": ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs")),
    ]),
    "Random Forest": ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ]),
    "XGBoost": ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            eval_metric="logloss",
        )),
    ]),
}

# ──────────────────────────────────────────────
# Train + evaluate
# ──────────────────────────────────────────────
results       = {}
best_name     = None
best_f1       = -1
best_pipeline = None

print("\n" + "="*60)
print("TRAINING MODELS")
print("="*60)

for name, pipeline in MODELS.items():
    print(f"\n[TRAIN] {name} ...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    f1     = f1_score(y_test, y_pred)

    results[name] = {
        "pipeline": pipeline,
        "y_pred":   y_pred,
        "f1":       f1,
    }

    print(classification_report(y_test, y_pred, target_names=["No Attrition", "Attrition"]))

    if f1 > best_f1:
        best_f1       = f1
        best_name     = name
        best_pipeline = pipeline

print("\n" + "="*60)
print(f"[BEST] Best model: {best_name}  (F1 on Attrition class = {best_f1:.4f})")
print("="*60)

# ──────────────────────────────────────────────
# Save best model + all results
# ──────────────────────────────────────────────
best_model_path   = MODEL_DIR / "best_model.pkl"
all_results_path  = MODEL_DIR / "all_results.pkl"

joblib.dump(best_pipeline, best_model_path)
joblib.dump({
    "results":       results,
    "best_name":     best_name,
    "feature_names": feature_names,
}, all_results_path)

print(f"\n[OK] Best model ({best_name}) saved to {best_model_path}")
print("[OK] All model results saved to models/all_results.pkl")
print("\n[SUCCESS] Training complete. Saved best model to models/")
