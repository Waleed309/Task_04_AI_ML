import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="LoanLens AI | Loan Approval Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Force pure Emerald & White Light Theme across all Streamlit widgets
st.markdown(
    """
    <style>
        /* App background & base text */
        .stApp {
            background-color: #F3FAF6 !important;
            color: #064E3B !important;
        }
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
            max-width: 1200px !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #D1FAE5 !important;
        }
        section[data-testid="stSidebar"] * {
            color: #064E3B !important;
        }

        /* All widget labels (Age, Gender, Income, etc.) */
        label, label p, label span, .stSelectbox label, .stNumberInput label {
            color: #065F46 !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }

        /* Force light Emerald inputs (remove black boxes) */
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: #FFFFFF !important;
            border: 1.5px solid #A7F3D0 !important;
            border-radius: 10px !important;
            color: #064E3B !important;
        }
        div[data-baseweb="input"] input {
            background-color: #FFFFFF !important;
            color: #064E3B !important;
            -webkit-text-fill-color: #064E3B !important;
            font-weight: 500 !important;
        }
        button[data-testid="stNumberInputStepDown"],
        button[data-testid="stNumberInputStepUp"] {
            background-color: #ECFDF5 !important;
            color: #065F46 !important;
            border: none !important;
        }

        /* Force light Emerald selectboxes & dropdowns */
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1.5px solid #A7F3D0 !important;
            border-radius: 10px !important;
            color: #064E3B !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div {
            color: #064E3B !important;
        }
        ul[role="listbox"] {
            background-color: #FFFFFF !important;
        }
        ul[role="listbox"] li {
            color: #064E3B !important;
            background-color: #FFFFFF !important;
        }
        ul[role="listbox"] li:hover {
            background-color: #ECFDF5 !important;
        }

        /* Hero Banner */
        .hero-card {
            background: linear-gradient(135deg, #065F46 0%, #059669 100%);
            padding: 1.8rem 2.2rem;
            border-radius: 16px;
            color: #FFFFFF !important;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px rgba(5, 150, 105, 0.18);
        }
        .hero-card h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
            color: #FFFFFF !important;
        }
        .hero-card p {
            margin: 0.4rem 0 0 0;
            font-size: 1rem;
            color: #D1FAE5 !important;
        }

        /* KPI Cards */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #A7F3D0;
            border-left: 5px solid #059669;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            box-shadow: 0 3px 10px rgba(6, 95, 70, 0.05);
            margin-bottom: 1rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #047857;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .kpi-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #064E3B;
            margin-top: 0.25rem;
        }

        /* Bordered Streamlit container */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #D1FAE5 !important;
            border-radius: 14px !important;
            padding: 0.6rem 0.8rem !important;
            box-shadow: 0 4px 12px rgba(6, 95, 70, 0.04) !important;
        }

        /* Result Cards */
        .result-approved {
            background-color: #ECFDF5;
            border: 2px solid #10B981;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            color: #065F46;
            margin-top: 1rem;
        }
        .result-rejected {
            background-color: #FEF2F2;
            border: 2px solid #EF4444;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            color: #991B1B;
            margin-top: 1rem;
        }

        /* Primary Emerald Button */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #059669, #047857) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.7rem 1.6rem !important;
            font-weight: 600 !important;
            font-size: 1rem !important;
            box-shadow: 0 4px 12px rgba(5, 150, 105, 0.22) !important;
        }
        div.stButton > button[kind="primary"] p {
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #047857, #065F46) !important;
        }

        /* Headings inside main app */
        h2, h3 {
            color: #064E3B !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    with open("models/meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    metrics = pd.read_csv("models/metrics.csv")
    fi = pd.read_csv("models/feature_importance.csv")
    df = pd.read_csv("dataset/cleaned_dataset.csv")
    return meta, metrics, fi, df


meta, metrics, fi, df = load_assets()

MODEL_FILES = {
    "Random Forest (Tuned)": "models/best_model.joblib",
    "Random Forest": "models/random_forest.joblib",
    "Gradient Boosting": "models/gradient_boosting.joblib",
    "Decision Tree": "models/decision_tree.joblib",
    "Logistic Regression": "models/logistic_regression.joblib",
}

# Clean Sidebar (no broken emojis)
st.sidebar.markdown("## LoanLens AI")
st.sidebar.caption("End-to-End Loan Approval ML System")
st.sidebar.divider()
page = st.sidebar.radio(
    "Navigation",
    ["Loan Predictor", "Data Visualizations", "Model Performance"],
)
st.sidebar.divider()
st.sidebar.markdown(
    "**Dataset:** 45,000 Records  \n"
    "**Best Model:** Tuned Random Forest  \n"
    "**Test Accuracy:** 92.86%"
)

# ---------------- PAGE 1: PREDICTOR ----------------
if page == "Loan Predictor":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Loan Approval Prediction System</h1>
            <p>Enter applicant financial details to generate an instant approval decision with probability score.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_choice = st.sidebar.selectbox("Choose ML Model", list(MODEL_FILES.keys()))
    @st.cache_resource
    def get_model(choice: str):
        path = MODEL_FILES[choice]
        try:
            return joblib.load(path)
        except Exception:
            from sklearn.compose import ColumnTransformer
            from sklearn.pipeline import Pipeline
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import OneHotEncoder, StandardScaler
            from sklearn.linear_model import LogisticRegression
            from sklearn.tree import DecisionTreeClassifier
            from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

            X = df[meta["feature_cols"]]
            y = df[meta["target"]]
            prep = ColumnTransformer([
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), meta["num_cols"]),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), meta["cat_cols"]),
            ])
            clf_map = {
                "Random Forest (Tuned)": RandomForestClassifier(n_estimators=200, min_samples_split=10, max_depth=None, random_state=42, n_jobs=-1),
                "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
                "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
                "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            }
            pipe = Pipeline([("prep", prep), ("clf", clf_map[choice])])
            pipe.fit(X, y)
            return pipe

    model = get_model(model_choice)

    # KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Active Model</div>'
        f'<div class="kpi-value" style="font-size:1.1rem;">{model_choice}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        '<div class="kpi-card"><div class="kpi-label">Dataset Size</div>'
        '<div class="kpi-value">45,000</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        '<div class="kpi-card"><div class="kpi-label">Best F1 Score</div>'
        '<div class="kpi-value">0.8265</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        '<div class="kpi-card"><div class="kpi-label">ROC-AUC</div>'
        '<div class="kpi-value">0.9754</div></div>',
        unsafe_allow_html=True,
    )

    # Proper bordered container (no empty white bar!)
    with st.container(border=True):
        st.subheader("Applicant Details")
        input_data = {}
        cols = st.columns(3)
        base_features = [c for c in meta["feature_cols"] if c not in ("Loan_to_Income", "Income_per_Exp")]

        for i, col in enumerate(base_features):
            with cols[i % 3]:
                if col in meta["cat_options"]:
                    input_data[col] = st.selectbox(col, meta["cat_options"][col])
                else:
                    input_data[col] = st.number_input(col, value=float(meta["num_defaults"][col]))

        st.write("")
        predict_clicked = st.button("Predict Loan Status", type="primary", use_container_width=True)

    if predict_clicked:
        row = pd.DataFrame([input_data])
        if "Loan Amount" in row.columns and "Person Income" in row.columns:
            row["Loan_to_Income"] = row["Loan Amount"] / (row["Person Income"] + 1)
        if "Person Income" in row.columns and "Employee Experience" in row.columns:
            row["Income_per_Exp"] = row["Person Income"] / (row["Employee Experience"] + 1)
        row = row[meta["feature_cols"]]

        pred = model.predict(row)[0]
        proba = float(model.predict_proba(row)[0][1])

        if pred == 1:
            st.markdown(
                f"""
                <div class="result-approved">
                    <h2 style="margin:0; color:#065F46;">Loan Approved</h2>
                    <p style="margin:0.4rem 0 0 0; font-size:1.05rem;">
                        Estimated Approval Probability: <strong>{proba*100:.1f}%</strong>
                        &nbsp;|&nbsp; Model: <strong>{model_choice}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-rejected">
                    <h2 style="margin:0; color:#991B1B;">Loan Rejected</h2>
                    <p style="margin:0.4rem 0 0 0; font-size:1.05rem;">
                        Estimated Approval Probability: <strong>{proba*100:.1f}%</strong>
                        &nbsp;|&nbsp; Model: <strong>{model_choice}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.caption("Approval Confidence Meter")
        st.progress(proba)

# ---------------- PAGE 2: VISUALIZATIONS ----------------
elif page == "Data Visualizations":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Data Visualizations & Insights</h1>
            <p>Explore target balance, numerical correlations, and cleaned loan dataset records.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Target Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(
                data=df,
                x=meta["target"],
                hue=meta["target"],
                palette=["#065F46", "#34D399"],
                legend=False,
                ax=ax,
            )
            ax.set_facecolor("#FFFFFF")
            fig.patch.set_facecolor("#FFFFFF")
            st.pyplot(fig)

    with c2:
        with st.container(border=True):
            st.subheader("Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.heatmap(df.select_dtypes(include="number").corr(), cmap="YlGn", ax=ax)
            fig.patch.set_facecolor("#FFFFFF")
            st.pyplot(fig)

    with st.container(border=True):
        st.subheader("Cleaned Dataset Preview (Top 20 Rows)")
        st.dataframe(df.head(20), use_container_width=True)

# ---------------- PAGE 3: MODEL PERFORMANCE ----------------
else:
    st.markdown(
        """
        <div class="hero-card">
            <h1>Model Performance & Feature Importance</h1>
            <p>Side-by-side comparison of 4 trained ML models and RandomizedSearchCV tuning results.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Evaluation Metrics Comparison")
        st.dataframe(metrics, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Confusion Matrix (Tuned RF)")
            st.image("images/confusion_matrix.png", use_container_width=True)
    with c2:
        with st.container(border=True):
            st.subheader("ROC Curves Comparison")
            st.image("images/roc_curves.png", use_container_width=True)

    with st.container(border=True):
        st.subheader("Top 12 Feature Importances")
        st.image("images/feature_importance.png", use_container_width=True)