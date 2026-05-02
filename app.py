import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("loan_approval_model.pkl")
features = joblib.load("feature.pkl")

# Page settings
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="💰",
    layout="wide"
)

# Title
st.markdown(
    "<h1 style='text-align: center; color: #2E86C1;'>💰 Loan Approval Prediction System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Enter applicant details to predict loan approval status.</p>",
    unsafe_allow_html=True
)

st.divider()

# Create columns
col1, col2 = st.columns(2)

with col1:

    st.subheader("👤 Personal Information")

    no_of_dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=10,
        value=0
    )

    education_text = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed_text = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    income_annum = st.number_input(
        "Annual Income",
        min_value=0,
        value=5000000
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0,
        value=10000000
    )

with col2:

    st.subheader("🏦 Financial Information")

    loan_term = st.slider(
        "Loan Term (Years)",
        min_value=1,
        max_value=30,
        value=10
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
        value=2000000
    )

    commercial_assets_value = st.number_input(
        "Commercial Assets Value",
        min_value=0,
        value=1000000
    )

    luxury_assets_value = st.number_input(
        "Luxury Assets Value",
        min_value=0,
        value=3000000
    )

    bank_asset_value = st.number_input(
        "Bank Asset Value",
        min_value=0,
        value=1000000
    )

# Encoding
education = 1 if education_text == "Graduate" else 0
self_employed = 1 if self_employed_text == "Yes" else 0

# Feature engineering
loan_income_ratio = (
    loan_amount / income_annum
    if income_annum != 0 else 0
)

total_assets = (
    residential_assets_value +
    commercial_assets_value +
    luxury_assets_value +
    bank_asset_value
)

# Create dataframe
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

input_data = input_data[features]

st.divider()

# Predict button centered
colA, colB, colC = st.columns([1, 2, 1])

with colB:

    predict_button = st.button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )

# Prediction
if predict_button:

    prediction = model.predict(input_data)[0]

    st.divider()

    if prediction == 1:

        st.success(
            "✅ Loan Approved",
            icon="✅"
        )

    else:

        st.error(
            "❌ Loan Rejected",
            icon="❌"
        )

    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(input_data)[0][1]

        st.info(
            f"Approval Probability: {round(probability * 100, 2)} %"
        )

st.divider()

st.markdown(
    "<p style='text-align: center;'>Machine Learning Loan Prediction System</p>",
    unsafe_allow_html=True
)