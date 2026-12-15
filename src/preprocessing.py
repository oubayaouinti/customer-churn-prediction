"""
Preprocessing module for Customer Churn Prediction.
Contains functions to preprocess raw data for training and prediction.
"""

import pandas as pd
import numpy as np
import json
from typing import Tuple, List


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load raw data and apply cleaning steps.
    
    Args:
        filepath: Path to raw CSV file
        
    Returns:
        Cleaned DataFrame
    """
    df = pd.read_csv(filepath)
    
    # Clean TotalCharges: convert to numeric, impute missing with 0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    return df


def prepare_features(df: pd.DataFrame, target_col: str = 'Churn') -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Prepare features for modeling: drop ID, encode target, one-hot encode categoricals.
    
    Args:
        df: Cleaned DataFrame
        target_col: Name of target column
        
    Returns:
        X (features), y (target), feature_names (list)
    """
    df_prep = df.copy()
    
    # Drop customerID
    if 'customerID' in df_prep.columns:
        df_prep = df_prep.drop('customerID', axis=1)
    
    # Encode target
    df_prep[target_col] = df_prep[target_col].map({'No': 0, 'Yes': 1})
    
    # One-hot encode categorical variables
    cat_cols = df_prep.select_dtypes(include=['object', 'string']).columns.tolist()
    df_encoded = pd.get_dummies(df_prep, columns=cat_cols, drop_first=True)
    
    # Separate features and target
    X = df_encoded.drop(target_col, axis=1)
    y = df_encoded[target_col]
    feature_names = X.columns.tolist()
    
    return X, y, feature_names


def preprocess_single_customer(customer_dict: dict, feature_names: List[str]) -> pd.DataFrame:
    """
    Preprocess a single customer input for prediction.
    
    Args:
        customer_dict: Dictionary with raw customer data
        feature_names: List of feature names from training
        
    Returns:
        Processed DataFrame aligned with training features
    """
    df = pd.DataFrame([customer_dict])
    
    # Drop customerID if present
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # One-hot encode without drop_first so single-row categories are preserved
    cat_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)
    
    # Align with training features (adds missing dummy cols as 0 and drops reference levels)
    df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)
    
    return df_encoded


def save_feature_names(feature_names: List[str], filepath: str):
    """Save feature names to JSON for later use."""
    with open(filepath, 'w') as f:
        json.dump(feature_names, f)


def load_feature_names(filepath: str) -> List[str]:
    """Load feature names from JSON."""
    with open(filepath, 'r') as f:
        return json.load(f)


if __name__ == '__main__':
    # Test preprocessing
    df = load_and_clean_data('../data/raw/Telco-Customer-Churn.csv')
    X, y, feature_names = prepare_features(df)
    print(f'Features: {len(feature_names)}')
    print(f'Shape: {X.shape}')
    print(f'Target distribution:\n{y.value_counts(normalize=True)}')
    save_feature_names(feature_names, '../src/feature_names.json')
    print('Feature names saved.')