"""
Prediction module for Customer Churn Prediction.
Loads trained model and makes predictions on new data.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from typing import Dict, Union, List

from preprocessing import preprocess_single_customer, load_feature_names


# Get the directory of this file for relative paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, '..', 'models')


def load_model(model_path: str = None):
    """Load trained model from disk."""
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, 'best_model.joblib')
    model = joblib.load(model_path)
    feature_names = load_feature_names(os.path.join(BASE_DIR, 'feature_names.json'))
    with open(os.path.join(MODEL_DIR, 'best_model_name.txt'), 'r') as f:
        model_name = f.read().strip()
    return model, feature_names, model_name


def predict_churn(customer_data: Dict, model=None, feature_names: List[str] = None) -> Dict:
    """
    Predict churn probability for a single customer.
    
    Args:
        customer_data: Dictionary with raw customer features
        model: Loaded model (optional, will load if not provided)
        feature_names: List of feature names (optional, will load if not provided)
        
    Returns:
        Dictionary with prediction, probability, and risk level
    """
    # Load model if not provided
    if model is None or feature_names is None:
        model, feature_names, model_name = load_model()
    
    # Preprocess
    X_processed = preprocess_single_customer(customer_data, feature_names)
    
    # Predict
    prediction = model.predict(X_processed)[0]
    probability = model.predict_proba(X_processed)[0]
    
    churn_prob = probability[1]
    
    # Determine risk level
    if churn_prob >= 0.7:
        risk_level = 'HIGH'
        risk_message = 'High churn risk. Immediate retention action recommended.'
    elif churn_prob >= 0.4:
        risk_level = 'MODERATE'
        risk_message = 'Moderate churn risk. Monitor and consider targeted campaign.'
    else:
        risk_level = 'LOW'
        risk_message = 'Low churn risk. Maintain current service quality.'
    
    return {
        'prediction': int(prediction),
        'prediction_label': 'Churn' if prediction == 1 else 'No Churn',
        'churn_probability': float(churn_prob),
        'stay_probability': float(probability[0]),
        'risk_level': risk_level,
        'risk_message': risk_message,
        'model_used': model_name if 'model_name' in locals() else 'Unknown'
    }


def predict_batch(customers_df: pd.DataFrame, model=None, feature_names: List[str] = None) -> pd.DataFrame:
    """
    Predict churn for multiple customers.
    
    Args:
        customers_df: DataFrame with raw customer data (one row per customer)
        model: Loaded model (optional)
        feature_names: List of feature names (optional)
        
    Returns:
        DataFrame with predictions added
    """
    if model is None or feature_names is None:
        model, feature_names, _ = load_model()
    
    results = []
    for _, row in customers_df.iterrows():
        customer_dict = row.to_dict()
        result = predict_churn(customer_dict, model, feature_names)
        results.append(result)
    
    results_df = pd.DataFrame(results)
    return pd.concat([customers_df.reset_index(drop=True), results_df], axis=1)


def get_feature_importance(model, feature_names: List[str], top_n: int = 15) -> pd.DataFrame:
    """Extract feature importance from tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'named_steps') and hasattr(model.named_steps.get('model', None), 'feature_importances_'):
        importances = model.named_steps['model'].feature_importances_
    else:
        return pd.DataFrame()
    
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    return pd.DataFrame({
        'feature': top_features,
        'importance': top_importances
    })


if __name__ == '__main__':
    # Test prediction with sample customer
    sample_customer = {
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 12,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 85.5,
        'TotalCharges': 1026.0
    }
    
    result = predict_churn(sample_customer)
    print('Sample Prediction:')
    for key, value in result.items():
        print(f'  {key}: {value}')