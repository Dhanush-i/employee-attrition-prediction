"""
Phase 5 — Streamlit Dashboard
Two tabs:
  Tab 1: Single-employee attrition risk predictor with SHAP waterfall
  Tab 2: Batch CSV upload predictor with downloadable results
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Add project root to path so we can find the models directory
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap
import streamlit as st

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Global ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark background */
  .stApp { background: #0f1117; }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1d2e 0%, #12151f 100%);
    border-right: 1px solid #2a2d3e;
  }
  section[data-testid="stSidebar"] .stMarkdown h1,
  section[data-testid="stSidebar"] .stMarkdown h2,
  section[data-testid="stSidebar"] .stMarkdown h3 { color: #a78bfa; }

  /* ── Metric cards ── */
  .metric-card {
    background: linear-gradient(135deg, #1e2130 0%, #252840 100%);
    border: 1px solid #2e3150;
    border-radius: 16px;
    padding: 24px 28px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,.4);
  }
  .metric-label { font-size: 0.8rem; color: #8892b0; letter-spacing: .08em; text-transform: uppercase; margin-bottom: 6px; }
  .metric-value { font-size: 2.4rem; font-weight: 700; }
  .metric-sub   { font-size: 0.75rem; color: #8892b0; margin-top: 4px; }

  /* ── Risk colours ── */
  .risk-low    { color: #4ade80; }
  .risk-medium { color: #fb923c; }
  .risk-high   { color: #f87171; }

  /* ── Section header ── */
  .section-header {
    font-size: 1.05rem;
    font-weight: 600;
    color: #c3c9e0;
    border-bottom: 1px solid #2e3150;
    padding-bottom: 6px;
    margin: 18px 0 10px;
  }

  /* ── Predict button ── */
  .stButton > button {
    background: linear-gradient(90deg, #6d28d9, #4f46e5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 36px;
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: .05em;
    transition: opacity .2s;
    width: 100%;
  }
  .stButton > button:hover { opacity: .85; }

  /* ── Table ── */
  .dataframe thead th { background: #1e2130 !important; color: #a78bfa !important; }
  .dataframe tbody tr:nth-child(odd)  { background: #16192b !important; }
  .dataframe tbody tr:nth-child(even) { background: #1a1d2e !important; }

  /* ── Progress bar colours ── */
  .stProgress > div > div > div > div { background: linear-gradient(90deg,#6d28d9,#06b6d4); }

  /* ── Tab style ── */
  .stTabs [data-baseweb="tab-list"] { background: #1a1d2e; border-radius: 10px; padding: 4px; }
  .stTabs [data-baseweb="tab"] {
    color: #8892b0;
    border-radius: 8px;
    font-weight: 500;
    padding: 8px 24px;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #6d28d9, #4f46e5) !important;
    color: white !important;
  }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Load artefacts (cached)
# ──────────────────────────────────────────────
MODEL_DIR = BASE_DIR / "models"

@st.cache_resource(show_spinner="Loading models…")
def load_artefacts():
    prep_data     = joblib.load(MODEL_DIR / "preprocessor.pkl")
    best_pipeline = joblib.load(MODEL_DIR / "best_model.pkl")
    all_data      = joblib.load(MODEL_DIR / "all_results.pkl")

    shap_data_path = MODEL_DIR / "shap_data.pkl"
    shap_data      = joblib.load(shap_data_path) if shap_data_path.exists() else {}

    return prep_data, best_pipeline, all_data, shap_data

prep_data, best_pipeline, all_data, shap_data = load_artefacts()

preprocessor  = prep_data["preprocessor"]
feature_names = prep_data["feature_names"]
num_cols      = prep_data["num_cols"]
cat_cols      = prep_data["cat_cols"]
best_name     = all_data["best_name"]
raw_model     = best_pipeline.named_steps["model"]

# ──────────────────────────────────────────────
# Helper: predict single row
# ──────────────────────────────────────────────
def predict_employee(input_dict: dict):
    """Run a single employee dict through the full pipeline."""
    df_row = pd.DataFrame([input_dict])
    X_proc = preprocessor.transform(df_row)
    prob   = best_pipeline.named_steps["model"].predict_proba(X_proc)[0, 1]
    label  = "High" if prob >= 0.6 else ("Medium" if prob >= 0.3 else "Low")
    return prob, label, X_proc

# ──────────────────────────────────────────────
# Helper: SHAP waterfall for one employee
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_explainer():
    """Return a SHAP explainer that works for any model type."""
    # Use a small background dataset for sampling-based methods
    splits_cache = joblib.load(MODEL_DIR / "data_splits.pkl")
    X_bg = splits_cache["X_test"][:100]
    try:
        return shap.TreeExplainer(raw_model)
    except Exception:
        try:
            return shap.LinearExplainer(raw_model, X_bg)
        except Exception:
            return shap.KernelExplainer(raw_model.predict_proba, X_bg[:50])

def shap_waterfall_figure(X_proc_row: np.ndarray):
    explainer   = get_explainer()

    try:
        shap_values = explainer.shap_values(X_proc_row)
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
            ev = float(explainer.expected_value[1])
        else:
            if shap_values.ndim == 2:
                sv = shap_values[0]
            else:
                sv = shap_values
            ev = float(explainer.expected_value) if hasattr(explainer, "expected_value") else 0.0
    except Exception:
        expl_obj = explainer(X_proc_row)
        sv = expl_obj.values[0] if expl_obj.values.ndim == 2 else expl_obj.values
        ev = float(expl_obj.base_values[0]) if hasattr(expl_obj, "base_values") else 0.0

    n_feat = len(sv)
    fn     = feature_names[:n_feat]

    explanation = shap.Explanation(
        values        = sv,
        base_values   = ev,
        data          = X_proc_row[0],
        feature_names = fn,
    )

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#1a1d2e")
    ax.set_facecolor("#1a1d2e")
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.tight_layout()
    return fig

# ──────────────────────────────────────────────
# SIDEBAR — model info
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔮 Attrition AI")
    st.markdown("---")
    st.markdown(f"**Active Model**  \n`{best_name}`")

    if shap_data.get("top_features"):
        st.markdown("---")
        st.markdown("### 🏆 Top Attrition Drivers")
        for i, feat in enumerate(shap_data["top_features"][:5], 1):
            pct = feat["importance"] / shap_data["top_features"][0]["importance"]
            st.markdown(f"**{i}. {feat['feature']}**")
            st.progress(float(pct))

    st.markdown("---")
    st.markdown(
        "<small style='color:#8892b0;'>IBM HR Analytics Dataset<br>"
        "SMOTE · SHAP · XGBoost</small>",
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 2rem 0 1rem;'>
  <h1 style='font-size:2.4rem; font-weight:800;
             background: linear-gradient(90deg,#a78bfa,#38bdf8);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;
             margin:0;'>
    Employee Attrition Predictor
  </h1>
  <p style='color:#8892b0; margin-top:.5rem; font-size:1rem;'>
    Identify at-risk employees early — powered by ML &amp; SHAP explainability
  </p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────
tab1, tab2 = st.tabs(["🧑 Predict Single Employee", "📁 Batch Prediction"])

# ══════════════════════════════════════════════
# TAB 1 — Single prediction
# ══════════════════════════════════════════════
with tab1:

    st.markdown(
        "<p style='color:#8892b0;'>Fill in the employee details below "
        "and click <strong>Predict</strong> to get the attrition risk score.</p>",
        unsafe_allow_html=True,
    )

    # ── Input form ──────────────────────────────
    with st.form("employee_form"):

        # ── Categorical inputs ──
        st.markdown('<div class="section-header">📋 Employee Profile</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            department        = st.selectbox("Department", ["Research & Development", "Sales", "Human Resources"], index=0)
            job_role          = st.selectbox("Job Role", [
                "Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative",
                "Manager", "Sales Representative", "Research Director", "Human Resources"
            ], index=1)
            marital_status    = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], index=1)
        with c2:
            business_travel   = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"], index=0)
            education_field   = st.selectbox("Education Field", [
                "Life Sciences", "Medical", "Marketing",
                "Technical Degree", "Human Resources", "Other"
            ], index=0)
            gender            = st.selectbox("Gender", ["Male", "Female"], index=0)
        with c3:
            overtime          = st.selectbox("OverTime", ["Yes", "No"], index=1)

        # ── Numeric inputs ──
        st.markdown('<div class="section-header">📊 Work & Compensation</div>', unsafe_allow_html=True)
        n1, n2, n3 = st.columns(3)
        with n1:
            age                      = st.slider("Age",                         18, 60,  35)
            monthly_income           = st.slider("Monthly Income ($)",         1009, 20000, 5000, step=100)
            daily_rate               = st.slider("Daily Rate",                  102, 1499, 800)
            hourly_rate              = st.slider("Hourly Rate",                  30,  100,  65)
            monthly_rate             = st.slider("Monthly Rate",               2094, 26999, 14000, step=100)
        with n2:
            distance_from_home       = st.slider("Distance From Home (km)",      1,   29,   9)
            num_companies_worked     = st.slider("Num Companies Worked",         0,    9,   2)
            percent_salary_hike      = st.slider("Percent Salary Hike (%)",     11,   25,  15)
            stock_option_level       = st.slider("Stock Option Level",           0,    3,   1)
            total_working_years      = st.slider("Total Working Years",          0,   40,  10)
        with n3:
            training_times           = st.slider("Training Times Last Year",     0,    6,   3)
            years_at_company         = st.slider("Years At Company",             0,   40,   5)
            years_in_current_role    = st.slider("Years In Current Role",        0,   18,   4)
            years_since_promotion    = st.slider("Years Since Last Promotion",   0,   15,   1)
            years_with_manager       = st.slider("Years With Curr Manager",      0,   17,   3)

        st.markdown('<div class="section-header">⭐ Satisfaction & Performance</div>', unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            education                = st.slider("Education (1-5)",             1,  5, 3)
            environment_satisfaction = st.slider("Environment Satisfaction",    1,  4, 3)
        with s2:
            job_involvement          = st.slider("Job Involvement",             1,  4, 3)
            job_level                = st.slider("Job Level",                   1,  5, 2)
        with s3:
            job_satisfaction         = st.slider("Job Satisfaction",            1,  4, 3)
            performance_rating       = st.slider("Performance Rating",          3,  4, 3)
        with s4:
            relationship_satisfaction= st.slider("Relationship Satisfaction",   1,  4, 3)
            work_life_balance        = st.slider("Work-Life Balance",           1,  4, 3)

        submitted = st.form_submit_button("🔮 Predict Attrition Risk")

    # ── Prediction output ──
    if submitted:
        input_dict = {
            "Age":                     age,
            "BusinessTravel":          business_travel,
            "DailyRate":               daily_rate,
            "Department":              department,
            "DistanceFromHome":        distance_from_home,
            "Education":               education,
            "EducationField":          education_field,
            "EnvironmentSatisfaction": environment_satisfaction,
            "Gender":                  gender,
            "HourlyRate":              hourly_rate,
            "JobInvolvement":          job_involvement,
            "JobLevel":                job_level,
            "JobRole":                 job_role,
            "JobSatisfaction":         job_satisfaction,
            "MaritalStatus":           marital_status,
            "MonthlyIncome":           monthly_income,
            "MonthlyRate":             monthly_rate,
            "NumCompaniesWorked":      num_companies_worked,
            "OverTime":                overtime,
            "PercentSalaryHike":       percent_salary_hike,
            "PerformanceRating":       performance_rating,
            "RelationshipSatisfaction":relationship_satisfaction,
            "StockOptionLevel":        stock_option_level,
            "TotalWorkingYears":       total_working_years,
            "TrainingTimesLastYear":   training_times,
            "WorkLifeBalance":         work_life_balance,
            "YearsAtCompany":          years_at_company,
            "YearsInCurrentRole":      years_in_current_role,
            "YearsSinceLastPromotion": years_since_promotion,
            "YearsWithCurrManager":    years_with_manager,
        }

        prob, label, X_proc = predict_employee(input_dict)
        pct  = prob * 100

        risk_class = "risk-low" if label == "Low" else ("risk-medium" if label == "Medium" else "risk-high")
        risk_emoji = "✅" if label == "Low" else ("⚠️" if label == "Medium" else "🚨")

        st.markdown("---")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Attrition Probability</div>
              <div class="metric-value {risk_class}">{pct:.1f}%</div>
              <div class="metric-sub">Model: {best_name}</div>
            </div>""", unsafe_allow_html=True)
        with r2:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Risk Level</div>
              <div class="metric-value {risk_class}">{risk_emoji} {label}</div>
              <div class="metric-sub">&lt;30% Low · 30-60% Medium · &gt;60% High</div>
            </div>""", unsafe_allow_html=True)
        with r3:
            stay_pct = 100 - pct
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Retention Probability</div>
              <div class="metric-value" style="color:#38bdf8;">{stay_pct:.1f}%</div>
              <div class="metric-sub">Chance employee stays</div>
            </div>""", unsafe_allow_html=True)

        # SHAP waterfall
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🔍 Why this prediction? (SHAP Explanation)")
        with st.spinner("Computing SHAP values…"):
            try:
                fig = shap_waterfall_figure(X_proc)
                st.pyplot(fig)
                plt.close("all")
            except Exception as e:
                st.warning(f"SHAP waterfall unavailable: {e}")

# ══════════════════════════════════════════════
# TAB 2 — Batch prediction
# ══════════════════════════════════════════════
with tab2:
    st.markdown(
        "<p style='color:#8892b0;'>Upload a CSV with the same columns as the "
        "training data (Attrition column optional). "
        "The app will score each employee and flag risk level.</p>",
        unsafe_allow_html=True,
    )

    sample_cols = num_cols + cat_cols
    st.markdown(f"**Required columns:** `{'`, `'.join(sample_cols)}`")

    uploaded_file = st.file_uploader("Upload employee CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df_batch)} employee records.")

            # Drop target if present
            if "Attrition" in df_batch.columns:
                df_batch = df_batch.drop(columns=["Attrition"])

            # Drop known-useless cols
            for c in ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]:
                if c in df_batch.columns:
                    df_batch = df_batch.drop(columns=[c])

            # Align columns
            missing = [c for c in (num_cols + cat_cols) if c not in df_batch.columns]
            if missing:
                st.error(f"❌ Missing columns: {missing}")
            else:
                with st.spinner("Running predictions…"):
                    X_batch = preprocessor.transform(df_batch[num_cols + cat_cols])
                    probs   = raw_model.predict_proba(X_batch)[:, 1]
                    labels  = pd.cut(
                        probs,
                        bins=[0, 0.30, 0.60, 1.0],
                        labels=["Low 🟢", "Medium 🟡", "High 🔴"],
                    )

                result_df = df_batch.copy().reset_index(drop=True)
                result_df.insert(0, "Employee_ID", result_df.index + 1)
                result_df["Risk_Score (%)"] = (probs * 100).round(2)
                result_df["Risk_Level"]     = labels.astype(str)

                # Summary metrics
                overall_rate = (probs >= 0.5).mean() * 100
                high_risk    = (probs >= 0.6).sum()
                medium_risk  = ((probs >= 0.3) & (probs < 0.6)).sum()
                low_risk     = (probs < 0.3).sum()

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f"""<div class="metric-card">
                      <div class="metric-label">Total Employees</div>
                      <div class="metric-value" style="color:#38bdf8;">{len(df_batch)}</div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""<div class="metric-card">
                      <div class="metric-label">Predicted Attrition Rate</div>
                      <div class="metric-value risk-high">{overall_rate:.1f}%</div>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""<div class="metric-card">
                      <div class="metric-label">High Risk 🔴</div>
                      <div class="metric-value risk-high">{high_risk}</div>
                    </div>""", unsafe_allow_html=True)
                with m4:
                    st.markdown(f"""<div class="metric-card">
                      <div class="metric-label">Low Risk 🟢</div>
                      <div class="metric-value risk-low">{low_risk}</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Results table (show key columns)
                display_cols = ["Employee_ID", "Risk_Score (%)", "Risk_Level"] + [
                    c for c in ["Age", "Department", "JobRole", "MonthlyIncome", "OverTime"]
                    if c in result_df.columns
                ]
                st.dataframe(
                    result_df[display_cols].sort_values("Risk_Score (%)", ascending=False),
                    use_container_width=True,
                    height=400,
                )

                # Download
                csv_out = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Results as CSV",
                    data=csv_out,
                    file_name="attrition_predictions.csv",
                    mime="text/csv",
                )

                # Risk distribution bar
                st.markdown("### Risk Distribution")
                risk_counts = pd.Series({"Low 🟢": low_risk, "Medium 🟡": medium_risk, "High 🔴": high_risk})
                st.bar_chart(risk_counts)

        except Exception as e:
            st.error(f"❌ Error processing file: {e}")
