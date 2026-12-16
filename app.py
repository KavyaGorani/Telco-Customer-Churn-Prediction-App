import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

# Load saved pipeline (cached so it only loads once)
@st.cache_resource
def load_model():
    return joblib.load("Churn_pipeline.joblib")

model = load_model()

st.title("📉 Telco Customer Churn Predictor")
st.write("Enter customer details below to estimate their churn probability and risk level.")

# Sidebar: Threshold tuning control
st.sidebar.header("⚙️ Model Settings")
threshold = st.sidebar.slider(
    "Churn Decision Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.35,  # Tuned for higher recall
    step=0.05,
    help="Lower threshold catches more churners (higher Recall) but triggers more false alarms.",
)

# Input form organized into 3 columns
with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer Profile")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=12)

    with col2:
        st.subheader("Services")
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    with col3:
        st.subheader("Billing & Contract")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=1.0)
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=18.0,
            max_value=10000.0,
            value=float(round(monthly_charges * tenure, 2)),
            step=10.0,
        )

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

# Prediction output
if submitted:
    # Column names must match X_train exactly
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    churn_prob = model.predict_proba(input_data)[0, 1]
    is_churn = churn_prob >= threshold

    st.divider()
    res_col1, res_col2 = st.columns(2)

    with res_col1:
        st.metric("Predicted Churn Probability", f"{churn_prob * 100:.1f}%")
        st.progress(float(churn_prob))

    with res_col2:
        if is_churn:
            st.error(f"⚠️ **HIGH CHURN RISK** (Above {threshold:.2f} threshold)")
            st.write("**Suggested Action:** Offer a 1-year contract discount or complimentary Tech Support.")
        else:
            st.success(f"✅ **LOW CHURN RISK** (Below {threshold:.2f} threshold)")
            st.write("**Suggested Action:** No immediate retention intervention needed.")