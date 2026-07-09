"""
Phase 1 — Preprocessing
Loads HR Attrition dataset, builds a sklearn Pipeline+ColumnTransformer,
fits on train split, and saves the preprocessor to models/preprocessor.pkl
"""

# Force UTF-8 output on Windows
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import os
import urllib.request
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_PATH  = BASE_DIR / "data" / "hr_attrition.csv"
MODEL_DIR  = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Helper: generate synthetic fallback dataset
# ──────────────────────────────────────────────
def generate_synthetic_data(n=1470, random_state=42):
    """Generate a realistic synthetic IBM HR attrition dataset."""
    rng = np.random.default_rng(random_state)

    departments      = ["Research & Development", "Sales", "Human Resources"]
    education_fields = ["Life Sciences", "Medical", "Marketing",
                        "Technical Degree", "Human Resources", "Other"]
    job_roles        = ["Sales Executive", "Research Scientist", "Laboratory Technician",
                        "Manufacturing Director", "Healthcare Representative",
                        "Manager", "Sales Representative", "Research Director",
                        "Human Resources"]
    marital_statuses = ["Single", "Married", "Divorced"]
    business_travel  = ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
    genders          = ["Male", "Female"]
    overtime         = ["Yes", "No"]

    n_yes = int(n * 0.16)   # ~16 % attrition
    n_no  = n - n_yes
    attrition = ["Yes"] * n_yes + ["No"] * n_no
    rng.shuffle(attrition)

    data = {
        "Age":                     rng.integers(18, 61, n),
        "Attrition":               attrition,
        "BusinessTravel":          rng.choice(business_travel, n, p=[0.71, 0.19, 0.10]),
        "DailyRate":               rng.integers(102, 1500, n),
        "Department":              rng.choice(departments, n, p=[0.65, 0.30, 0.05]),
        "DistanceFromHome":        rng.integers(1, 30, n),
        "Education":               rng.integers(1, 6, n),
        "EducationField":          rng.choice(education_fields, n),
        "EmployeeCount":           np.ones(n, dtype=int),
        "EmployeeNumber":          np.arange(1, n + 1),
        "EnvironmentSatisfaction": rng.integers(1, 5, n),
        "Gender":                  rng.choice(genders, n),
        "HourlyRate":              rng.integers(30, 101, n),
        "JobInvolvement":          rng.integers(1, 5, n),
        "JobLevel":                rng.integers(1, 6, n),
        "JobRole":                 rng.choice(job_roles, n),
        "JobSatisfaction":         rng.integers(1, 5, n),
        "MaritalStatus":           rng.choice(marital_statuses, n, p=[0.32, 0.46, 0.22]),
        "MonthlyIncome":           rng.integers(1009, 20000, n),
        "MonthlyRate":             rng.integers(2094, 27000, n),
        "NumCompaniesWorked":      rng.integers(0, 10, n),
        "Over18":                  ["Y"] * n,
        "OverTime":                rng.choice(overtime, n, p=[0.28, 0.72]),
        "PercentSalaryHike":       rng.integers(11, 26, n),
        "PerformanceRating":       rng.integers(3, 5, n),
        "RelationshipSatisfaction":rng.integers(1, 5, n),
        "StandardHours":           np.full(n, 80, dtype=int),
        "StockOptionLevel":        rng.integers(0, 4, n),
        "TotalWorkingYears":       rng.integers(0, 41, n),
        "TrainingTimesLastYear":   rng.integers(0, 7, n),
        "WorkLifeBalance":         rng.integers(1, 5, n),
        "YearsAtCompany":          rng.integers(0, 41, n),
        "YearsInCurrentRole":      rng.integers(0, 19, n),
        "YearsSinceLastPromotion": rng.integers(0, 16, n),
        "YearsWithCurrManager":    rng.integers(0, 18, n),
    }
    return pd.DataFrame(data)


# ──────────────────────────────────────────────
# Load or download dataset
# ──────────────────────────────────────────────
def load_data():
    if DATA_PATH.exists():
        print(f"[INFO] Loading dataset from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
    else:
        url = ("https://raw.githubusercontent.com/dsrscientist/dataset1/"
               "master/HR-Employee-Attrition.csv")
        print(f"[INFO] Attempting to download dataset from:\n   {url}")
        try:
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, DATA_PATH)
            df = pd.read_csv(DATA_PATH)
            print(f"[OK] Download successful. Shape: {df.shape}")
        except Exception as e:
            print(f"[WARN] Download failed ({e}). Falling back to synthetic data.")
            df = generate_synthetic_data()
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
            print(f"[OK] Synthetic dataset saved to {DATA_PATH}. Shape: {df.shape}")
    return df


# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────
def preprocess(df):
    print(f"\n[INFO] Raw data shape: {df.shape}")

    # Drop zero-variance / leakage columns
    drop_cols = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    print(f"[INFO] After dropping low-info cols: {df.shape}")

    # Encode target
    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
    if df["Attrition"].isnull().any():
        df["Attrition"] = pd.to_numeric(df["Attrition"], errors="coerce").fillna(0).astype(int)

    X = df.drop(columns=["Attrition"])
    y = df["Attrition"]

    print(f"[INFO] Features shape: {X.shape} | Target distribution:\n{y.value_counts().to_string()}")

    # Identify categorical vs numeric columns
    cat_cols = ["BusinessTravel", "Department", "EducationField",
                "Gender", "JobRole", "MaritalStatus", "OverTime"]
    cat_cols = [c for c in cat_cols if c in X.columns]

    num_cols = [c for c in X.columns if c not in cat_cols]

    print(f"\n[INFO] Numeric features  ({len(num_cols)}): {num_cols}")
    print(f"[INFO] Categorical features ({len(cat_cols)}): {cat_cols}")

    # Build preprocessing pipeline
    num_pipeline = Pipeline([("scaler", StandardScaler())])
    cat_pipeline = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop"
    )

    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n[INFO] Train size: {X_train.shape} | Test size: {X_test.shape}")
    print(f"[INFO] Train attrition rate: {y_train.mean():.2%} | Test: {y_test.mean():.2%}")

    # Fit on train only
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)

    # Persist feature names for dashboard reconstruction
    ohe_feature_names = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["ohe"]
        .get_feature_names_out(cat_cols)
        .tolist()
    )
    feature_names = num_cols + ohe_feature_names

    print(f"\n[INFO] Processed feature count: {len(feature_names)}")

    # Save preprocessor + metadata
    artefact = {
        "preprocessor":  preprocessor,
        "feature_names": feature_names,
        "num_cols":      num_cols,
        "cat_cols":      cat_cols,
    }
    save_path = MODEL_DIR / "preprocessor.pkl"
    joblib.dump(artefact, save_path)
    print(f"\n[OK] Preprocessor saved to {save_path}")

    return X_train_proc, X_test_proc, y_train.values, y_test.values, feature_names


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test, feature_names = preprocess(df)

    # Persist splits for downstream scripts
    splits = {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "feature_names": feature_names,
    }
    joblib.dump(splits, MODEL_DIR / "data_splits.pkl")
    print(f"[OK] Data splits saved to {MODEL_DIR / 'data_splits.pkl'}")
    print("\n[SUCCESS] Preprocessing complete. Saved preprocessor to models/")
