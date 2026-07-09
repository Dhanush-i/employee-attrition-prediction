# Employee Attrition Prediction System

This project is an end-to-end Machine Learning and Explainable AI (XAI) application built to predict employee attrition risk and explain model decisions. Powered by **scikit-learn**, **XGBoost**, **SMOTE** (for handling class imbalance), and **SHAP** (for model interpretability), this repository also includes an interactive **Streamlit** dashboard designed for HR teams to evaluate attrition risks.

---

## 📸 Visualization Outputs

### 1. Model Performance (ROC Curves)
We trained and evaluated three classification models (Logistic Regression, Random Forest, and XGBoost). Below is the ROC Curve comparison on the test set:

![ROC Curves](outputs/roc_curve.png)

### 2. Attrition Drivers (SHAP Feature Importance)
The SHAP summary plot explains the top global drivers of employee attrition across the dataset:

![SHAP Summary Plot](outputs/shap_summary.png)

### 3. Winning Model Confusion Matrix
Below is the evaluation heatmap showing true positives, false positives, true negatives, and false negatives for our selected model (Logistic Regression by F1-score on the Attrition class):

![Confusion Matrix](outputs/confusion_matrix.png)

---

## 📁 Repository Structure

```
employee-attrition-prediction/
├── data/
│   └── hr_attrition.csv       # Dataset (IBM HR Analytics Attrition Dataset)
├── src/
│   ├── preprocess.py          # Data preprocessing pipeline (scaling & encoding)
│   ├── train.py               # Model training with SMOTE oversampling
│   ├── evaluate.py            # Generates metrics, confusion matrix & ROC curves
│   └── explain.py             # Generates SHAP explanation summary plot
├── models/
│   ├── preprocessor.pkl       # Fitted preprocessing transformer pipeline
│   ├── best_model.pkl         # Best trained classifier
│   ├── all_results.pkl        # Evaluation scores & metrics for all models
│   └── shap_data.pkl          # Cached SHAP explainer objects
├── app/
│   └── dashboard.py           # Streamlit Web App Interface
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── shap_summary.png
├── requirements.txt
└── README.md
```

---

## 🛠️ Step-by-Step Implementation Pipeline

### Phase 1: Preprocessing (`src/preprocess.py`)
- Standardizes numerical variables and one-hot encodes categorical values using scikit-learn's `ColumnTransformer` & `Pipeline`.
- Discards zero-variance columns (`EmployeeCount`, `StandardHours`) and leakage inputs (`EmployeeNumber`, `Over18`).
- Saves the fitted preprocessor configuration to `models/preprocessor.pkl`.

### Phase 2: Training & Imbalance Management (`src/train.py`)
- Class imbalance is managed using Synthetic Minority Over-sampling Technique (**SMOTE**).
- Oversampling is encapsulated inside an `imblearn.pipeline.Pipeline` to guarantee no data leakage occurs from the training set to validation folds.
- Compares Logistic Regression, Random Forest, and XGBoost. The classifier showing the best F1-score on the attrition minority class is selected and saved to `models/best_model.pkl`.

### Phase 3: Evaluation (`src/evaluate.py`)
- Evaluates out-of-fold metrics including precision, recall, accuracy, F1-score, and AUC-ROC.
- Outputs evaluation plots to `outputs/`.

### Phase 4: Model Explainability (`src/explain.py`)
- Extracts the underlying model from the pipeline wrapper and fits a **SHAP Explainer**.
- Computes SHAP values on test instances and builds a feature importance plot saved to `outputs/shap_summary.png`.

---

## 🚀 How to Run the App

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Dhanush-i/employee-attrition-prediction.git
   cd employee-attrition-prediction
   ```

2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Re-run the pipeline (Optional):**
   ```bash
   python src/preprocess.py
   python src/train.py
   python src/evaluate.py
   python src/explain.py
   ```

4. **Launch the Dashboard:**
   ```bash
   streamlit run app/dashboard.py
   ```

---

## 🔮 Interactive Dashboard Interface

The Streamlit app is organized into two primary tabs:

- **🧑 Single Employee Prediction:** Displays input widgets (sliders for numerical features and selectboxes for categories) preloaded with realistic default values. On execution, it displays the attrition risk (color-coded as low, medium, or high risk) alongside a custom **SHAP Waterfall Plot** to explain exactly why that individual's risk score was generated.
- **📁 Batch Prediction:** Allows users to upload a CSV file with multiple employee records. The app returns a tabular view showing risk scores, predictions, a summary breakdown of risk categories (Low, Medium, High), and supports exporting predictions directly back to a downloadable CSV.
