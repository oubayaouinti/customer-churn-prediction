import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and feature names
@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(ROOT_DIR, 'models', 'best_model.joblib'))
    with open(os.path.join(ROOT_DIR, 'src', 'feature_names.json'), 'r') as f:
        feature_names = json.load(f)
    with open(os.path.join(ROOT_DIR, 'models', 'best_model_name.txt'), 'r') as f:
        model_name = f.read().strip()
    return model, feature_names, model_name

model, feature_names, model_name = load_model()

# Title and description
st.title("📊 Customer Churn Prediction - Telecom")
st.markdown(f"""
**Model:** {model_name} | **Dataset:** IBM Telco Customer Churn

This application predicts whether a telecommunications customer will churn (leave the company) 
based on their demographic, account, service, and billing information.
""")

# Sidebar for input
st.sidebar.header("Customer Information")

# Define input fields based on original dataset structure
def get_user_input():
    st.sidebar.subheader("Demographics")
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
    
    st.sidebar.subheader("Account Information")
    tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.sidebar.selectbox("Payment Method", [
        "Electronic check", "Mailed check", 
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.sidebar.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.1)
    total_charges = st.sidebar.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=monthly_charges * tenure, step=0.1)
    
    st.sidebar.subheader("Services")
    phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    
    # Internet-dependent services
    if internet_service == "No":
        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"
    else:
        online_security = st.sidebar.selectbox("Online Security", ["Yes", "No"])
        online_backup = st.sidebar.selectbox("Online Backup", ["Yes", "No"])
        device_protection = st.sidebar.selectbox("Device Protection", ["Yes", "No"])
        tech_support = st.sidebar.selectbox("Tech Support", ["Yes", "No"])
        streaming_tv = st.sidebar.selectbox("Streaming TV", ["Yes", "No"])
        streaming_movies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No"])
    
    # Create input dataframe matching the original structure
    input_data = {
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    
    return pd.DataFrame([input_data])

# Get user input
input_df = get_user_input()

# Preprocess input to match training features
def preprocess_input(df):
    """Preprocess input data to match the training feature set."""
    # Drop customerID if present
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # One-hot encode without drop_first so single-row categories are preserved
    cat_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)
    
    # Align with training features (adds missing dummy cols as 0 and drops reference levels)
    df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)
    
    return df_encoded

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Customer Profile")
    profile_df = input_df.T.rename(columns={0: "Value"}).astype(str)
    st.dataframe(profile_df, width='stretch')

# Preprocess and predict
input_processed = preprocess_input(input_df)

# Make prediction
prediction = model.predict(input_processed)[0]
prediction_proba = model.predict_proba(input_processed)[0]

with col2:
    st.subheader("Prediction Result")
    
    # Display prediction with color
    if prediction == 1:
        st.error("⚠️ **HIGH RISK: Customer likely to CHURN**")
    else:
        st.success("✅ **LOW RISK: Customer likely to STAY**")
    
    # Probability gauge
    churn_prob = prediction_proba[1]
    st.metric("Churn Probability", f"{churn_prob:.1%}")
    
    # Progress bar for probability
    st.progress(float(churn_prob))
    
    # Interpretation
    st.markdown("---")
    st.subheader("Interpretation")
    if churn_prob >= 0.7:
        st.warning("**High churn risk.** Consider proactive retention: personalized offers, loyalty discounts, or dedicated support.")
    elif churn_prob >= 0.4:
        st.info("**Moderate churn risk.** Monitor engagement; consider targeted campaigns or service improvements.")
    else:
        st.success("**Low churn risk.** Customer appears satisfied. Maintain current service quality.")

# Feature importance (if available)
st.markdown("---")
st.subheader("Model Information")
st.markdown(f"""
- **Algorithm:** {model_name}
- **Features used:** {len(feature_names)}
- **Training data:** IBM Telco Customer Churn (7,043 customers)
- **Test ROC-AUC:** 0.834
- **Test F1-Score:** 0.618
""")

# Show top feature importances if available
if hasattr(model, 'feature_importances_'):
    importances = model.feature_importances_
elif hasattr(model, 'named_steps') and hasattr(model.named_steps.get('model', None), 'feature_importances_'):
    importances = model.named_steps['model'].feature_importances_
else:
    importances = None

if importances is not None:
    # Get top 10 features
    indices = np.argsort(importances)[::-1][:10]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    # Create a DataFrame for display
    importance_df = pd.DataFrame({
        'Feature': top_features,
        'Importance': top_importances
    })
    
    st.subheader("Top 10 Most Important Features")
    st.bar_chart(importance_df.set_index('Feature'))

# Footer
st.markdown("---")
st.markdown("""
**Disclaimer:** This model was trained on the IBM Telco Customer Churn dataset (fictional California-based telecom company). 
Results may not generalize to other markets or operators without retraining.
""")