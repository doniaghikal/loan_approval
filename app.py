import streamlit as st
import pandas as pd
import joblib

# ===============================
# Page Configuration
# ===============================
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================
# Load Model and Features
# ===============================
model = joblib.load("loan_approval_model.pkl")
features = joblib.load("feature.pkl")
features = list(features)

# ===============================
# Detect Model Name
# ===============================
model_name = type(model).__name__

if model_name == "BaggingClassifier":
    display_model_name = "Bagging Classifier"
elif model_name == "RandomForestClassifier":
    display_model_name = "Random Forest Classifier"
else:
    display_model_name = model_name

# ===============================
# CSS Styling
# ===============================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #EEF4F8 0%, #F8FBFD 100%);
        color: #1F2937;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(135deg, #174A7C 0%, #2E86C1 100%);
        padding: 35px;
        border-radius: 26px;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.12);
        margin-bottom: 25px;
    }

    .hero h1 {
        font-size: 42px;
        margin-bottom: 8px;
        font-weight: 800;
    }

    .hero p {
        font-size: 17px;
        opacity: 0.95;
    }

    .card {
        background: white;
        padding: 26px;
        border-radius: 24px;
        border: 1px solid #E5EDF5;
        box-shadow: 0 8px 22px rgba(0,0,0,0.06);
        margin-bottom: 20px;
    }

    .card-title {
        color: #174A7C;
        font-size: 22px;
        font-weight: 750;
        margin-bottom: 20px;
    }

    .small-note {
        background: #F2F7FB;
        border-left: 5px solid #2E86C1;
        padding: 15px;
        border-radius: 12px;
        color: #475569;
        margin-bottom: 20px;
    }

    .approved {
        background: linear-gradient(135deg, #E9F8EF, #D5F5E3);
        color: #166534;
        padding: 32px;
        border-radius: 24px;
        border: 1px solid #B7E4C7;
        text-align: center;
        box-shadow: 0 8px 22px rgba(0,0,0,0.06);
    }

    .rejected {
        background: linear-gradient(135deg, #FDEDEC, #FADBD8);
        color: #991B1B;
        padding: 32px;
        border-radius: 24px;
        border: 1px solid #F5B7B1;
        text-align: center;
        box-shadow: 0 8px 22px rgba(0,0,0,0.06);
    }

    .result-title {
        font-size: 34px;
        font-weight: 850;
        margin-bottom: 8px;
    }

    .result-subtitle {
        font-size: 17px;
        opacity: 0.85;
    }

    .risk-low {
        background: #E9F8EF;
        color: #166534;
        padding: 18px;
        border-radius: 18px;
        font-weight: 700;
        text-align: center;
        border: 1px solid #B7E4C7;
    }

    .risk-medium {
        background: #FFF7E6;
        color: #92400E;
        padding: 18px;
        border-radius: 18px;
        font-weight: 700;
        text-align: center;
        border: 1px solid #FCD34D;
    }

    .risk-high {
        background: #FDEDEC;
        color: #991B1B;
        padding: 18px;
        border-radius: 18px;
        font-weight: 700;
        text-align: center;
        border: 1px solid #F5B7B1;
    }

    .stButton > button {
        background: linear-gradient(90deg, #174A7C, #2E86C1);
        color: white;
        border: none;
        border-radius: 16px;
        padding: 14px 20px;
        font-size: 18px;
        font-weight: 750;
        transition: 0.25s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        background: linear-gradient(90deg, #12385E, #1F6FA8);
        color: white;
    }

    .footer {
        text-align: center;
        color: #64748B;
        font-size: 14px;
        margin-top: 35px;
    }
</style>
""", unsafe_allow_html=True)

# ===============================
# Sidebar
# ===============================
with st.sidebar:
    st.markdown("## 🏦 Loan Prediction")
    st.markdown("This system predicts whether a loan application is likely to be approved or rejected.")

    st.divider()

    st.markdown("### Model Information")
    st.write(f"Algorithm: **{display_model_name}**")
    st.write("Task Type: **Binary Classification**")
    st.write("Target: **Loan Status**")

    st.divider()

    st.markdown("### Main Factors")
    st.write("• CIBIL Score")
    st.write("• Annual Income")
    st.write("• Loan Amount")
    st.write("• Loan Term")
    st.write("• Asset Values")

# ===============================
# Header
# ===============================
st.markdown("""
<div class="hero">
    <h1>🏦 Loan Approval Prediction System</h1>
    <p>
        A machine learning dashboard that evaluates applicant details and predicts whether a loan application should be approved or rejected.
    </p>
</div>
""", unsafe_allow_html=True)

# ===============================
# Form
# ===============================
st.markdown(
    '<div class="small-note">Fill in the applicant information below, then click Predict Loan Status to view the final decision and approval probability.</div>',
    unsafe_allow_html=True
)

with st.form("loan_form"):

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="card-title">👤 Applicant Information</div>', unsafe_allow_html=True)

        no_of_dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=10,
            value=0
        )

        education_text = st.selectbox(
            "Education Level",
            ["Graduate", "Not Graduate"]
        )

        self_employed_text = st.selectbox(
            "Self Employed",
            ["No", "Yes"]
        )

        income_annum = st.number_input(
            "Annual Income",
            min_value=0,
            value=5000000,
            step=100000
        )

        loan_amount = st.number_input(
            "Requested Loan Amount",
            min_value=0,
            value=10000000,
            step=100000
        )

    with col2:
        st.markdown('<div class="card-title">💼 Financial Information</div>', unsafe_allow_html=True)

        loan_term = st.slider(
            "Loan Term",
            min_value=2,
            max_value=20,
            value=10,
            step=2
        )

        cibil_score = st.slider(
            "CIBIL Score",
            min_value=300,
            max_value=900,
            value=650
        )

        residential_assets_value = st.number_input(
            "Residential Assets Value",
            min_value=0,
            value=2000000,
            step=100000
        )

        commercial_assets_value = st.number_input(
            "Commercial Assets Value",
            min_value=0,
            value=1000000,
            step=100000
        )

        luxury_assets_value = st.number_input(
            "Luxury Assets Value",
            min_value=0,
            value=3000000,
            step=100000
        )

        bank_asset_value = st.number_input(
            "Bank Asset Value",
            min_value=0,
            value=1000000,
            step=100000
        )

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )

# ===============================
# Encoding
# ===============================
education = 1 if education_text == "Graduate" else 0
self_employed = 1 if self_employed_text == "Yes" else 0

loan_income_ratio = loan_amount / income_annum if income_annum != 0 else 0

total_assets = (
    residential_assets_value +
    commercial_assets_value +
    luxury_assets_value +
    bank_asset_value
)

# ===============================
# Input Data
# ===============================
input_data = pd.DataFrame([{
    "no_of_dependents": no_of_dependents,
    "education": education,
    "self_employed": self_employed,
    "income_annum": income_annum,
    "loan_amount": loan_amount,
    "loan_term": loan_term,
    "cibil_score": cibil_score,
    "residential_assets_value": residential_assets_value,
    "commercial_assets_value": commercial_assets_value,
    "luxury_assets_value": luxury_assets_value,
    "bank_asset_value": bank_asset_value,
    "loan_income_ratio": loan_income_ratio,
    "total_assets": total_assets
}])

# Select only features used during training
input_data = input_data.reindex(columns=features, fill_value=0)

# ===============================
# Application Summary
# ===============================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="card-title">📊 Application Summary</div>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Annual Income", f"{income_annum:,}")
m2.metric("Loan Amount", f"{loan_amount:,}")
m3.metric("Loan / Income", f"{loan_income_ratio:.2f}")
m4.metric("Total Assets", f"{total_assets:,}")

st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# Warnings
# ===============================
warning_messages = []

if income_annum == 0:
    warning_messages.append("Annual income is zero, so the loan-to-income ratio cannot be evaluated correctly.")

if loan_income_ratio > 5:
    warning_messages.append("The requested loan amount is high compared to the annual income.")

if cibil_score < 600:
    warning_messages.append("The CIBIL score is low, which may reduce approval chances.")

if total_assets < loan_amount:
    warning_messages.append("Total assets are lower than the requested loan amount.")

if warning_messages:
    with st.expander("⚠️ Application Notes"):
        for message in warning_messages:
            st.warning(message)

# ===============================
# Prediction
# ===============================
if submitted:

    prediction = model.predict(input_data)[0]

    probability_percent = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]

        if hasattr(model, "classes_") and 1 in model.classes_:
            approved_index = list(model.classes_).index(1)
            approval_probability = probabilities[approved_index]
        else:
            approval_probability = probabilities[-1]

        probability_percent = round(approval_probability * 100, 2)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📌 Prediction Result</div>', unsafe_allow_html=True)

    result_col, risk_col = st.columns([2, 1], gap="large")

    with result_col:
        if prediction == 1:
            st.markdown("""
            <div class="approved">
                <div class="result-title">✅ Loan Approved</div>
                <div class="result-subtitle">The applicant is predicted to be eligible for loan approval.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="rejected">
                <div class="result-title">❌ Loan Rejected</div>
                <div class="result-subtitle">The applicant is predicted to be not eligible for loan approval.</div>
            </div>
            """, unsafe_allow_html=True)

    with risk_col:
        if probability_percent is not None:

            if probability_percent >= 75:
                st.markdown('<div class="risk-low">🟢 Low Risk Application</div>', unsafe_allow_html=True)
            elif probability_percent >= 50:
                st.markdown('<div class="risk-medium">🟡 Medium Risk Application</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="risk-high">🔴 High Risk Application</div>', unsafe_allow_html=True)

            st.markdown("### Approval Probability")
            st.progress(int(probability_percent))
            st.markdown(f"## {probability_percent}%")

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # Explanation Section
    # ===============================
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🧠 Decision Explanation</div>', unsafe_allow_html=True)

    exp1, exp2, exp3 = st.columns(3)

    with exp1:
        if cibil_score >= 750:
            st.success("Excellent CIBIL score")
        elif cibil_score >= 600:
            st.info("Moderate CIBIL score")
        else:
            st.error("Low CIBIL score")

    with exp2:
        if loan_income_ratio <= 3:
            st.success("Good loan-to-income ratio")
        elif loan_income_ratio <= 5:
            st.warning("Moderate loan-to-income ratio")
        else:
            st.error("High loan-to-income ratio")

    with exp3:
        if total_assets >= loan_amount:
            st.success("Assets cover the loan amount")
        else:
            st.warning("Assets are lower than the loan amount")

    st.markdown('</div>', unsafe_allow_html=True)

    # ===============================
    # Data Preview
    # ===============================
    with st.expander("View Model Input Data"):
        st.dataframe(input_data, use_container_width=True)

# ===============================
# Footer
# ===============================
st.markdown("""
<div class="footer">
    Machine Learning Loan Approval Prediction System | Streamlit Dashboard
</div>
""", unsafe_allow_html=True)
