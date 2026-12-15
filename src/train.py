"""
Training module for Customer Churn Prediction.
Trains multiple models, evaluates them, and saves the best one.
"""

import pandas as pd
import numpy as np
import json
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

from preprocessing import load_and_clean_data, prepare_features, save_feature_names


def get_models(y_train: pd.Series) -> dict:
    """Return dictionary of models with appropriate configurations."""
    scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
    
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42,
            solver='lbfgs'
        ),
        'Decision Tree': DecisionTreeClassifier(
            class_weight='balanced',
            random_state=42,
            max_depth=10
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            max_depth=15
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric='logloss',
            n_jobs=-1
        )
    }


def cross_validate_models(models: dict, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Run 5-fold stratified cross-validation on all models."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    
    for name, model in models.items():
        print(f'Running CV for {name}...')
        
        if name == 'Logistic Regression':
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
        else:
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
        
        cv_results[name] = {
            'mean_roc_auc': scores.mean(),
            'std_roc_auc': scores.std(),
            'scores': scores
        }
        print(f'  ROC-AUC: {scores.mean():.4f} (+/- {scores.std()*2:.4f})')
    
    return cv_results


def train_and_evaluate(models: dict, X_train: pd.DataFrame, X_test: pd.DataFrame,
                       y_train: pd.Series, y_test: pd.Series) -> tuple:
    """Train all models on full training set and evaluate on test set."""
    test_results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f'Training {name}...')
        
        if name == 'Logistic Regression':
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
            trained_models[name] = pipeline
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            trained_models[name] = model
        
        test_results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f'  Accuracy:  {test_results[name]["accuracy"]:.4f}')
        print(f'  Precision: {test_results[name]["precision"]:.4f}')
        print(f'  Recall:    {test_results[name]["recall"]:.4f}')
        print(f'  F1-Score:  {test_results[name]["f1"]:.4f}')
        print(f'  ROC-AUC:   {test_results[name]["roc_auc"]:.4f}')
        print()
    
    return test_results, trained_models


def select_best_model(test_results: dict, trained_models: dict, metric: str = 'f1') -> tuple:
    """Select best model based on specified metric."""
    metrics_df = pd.DataFrame({
        name: {
            'Accuracy': results['accuracy'],
            'Precision': results['precision'],
            'Recall': results['recall'],
            'F1-Score': results['f1'],
            'ROC-AUC': results['roc_auc']
        }
        for name, results in test_results.items()
    }).T
    
    # Map metric parameter to column name
    metric_col_map = {
        'accuracy': 'Accuracy',
        'precision': 'Precision',
        'recall': 'Recall',
        'f1': 'F1-Score',
        'roc_auc': 'ROC-AUC',
        'roc-auc': 'ROC-AUC'
    }
    metric_col = metric_col_map.get(metric.lower(), 'F1-Score')
    
    best_model_name = metrics_df[metric_col].idxmax()
    best_model = trained_models[best_model_name]
    
    print(f'Best model selected: {best_model_name}')
    print(f'{metric_col}: {metrics_df.loc[best_model_name, metric_col]:.4f}')
    
    return best_model_name, best_model, metrics_df


def main():
    """Main training pipeline."""
    print('=== Customer Churn Prediction - Training Pipeline ===\n')
    
    # Load and prepare data
    print('Loading and preparing data...')
    df = load_and_clean_data(os.path.join(ROOT_DIR, 'data', 'raw', 'Telco-Customer-Churn.csv'))
    X, y, feature_names = prepare_features(df)
    save_feature_names(feature_names, os.path.join(BASE_DIR, 'feature_names.json'))
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f'Train: {X_train.shape}, Test: {X_test.shape}\n')
    
    # Get models
    models = get_models(y_train)
    
    # Cross-validation
    print('=== Cross-Validation (5-Fold Stratified) ===')
    cv_results = cross_validate_models(models, X_train, y_train)
    print()
    
    # Train and evaluate
    print('=== Training on Full Train Set & Test Evaluation ===')
    test_results, trained_models = train_and_evaluate(models, X_train, X_test, y_train, y_test)
    
    # Select best model
    print('=== Model Selection ===')
    best_model_name, best_model, metrics_df = select_best_model(
        test_results, trained_models, metric='f1'
    )
    
    # Save best model
    models_dir = os.path.join(ROOT_DIR, 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_out = os.path.join(models_dir, 'best_model.joblib')
    joblib.dump(best_model, model_out)
    with open(os.path.join(models_dir, 'best_model_name.txt'), 'w') as f:
        f.write(best_model_name)
    
    print('\n=== Training Complete ===')
    print(f'Best model: {best_model_name}')
    print(f'Saved to: {model_out}')
    
    # Detailed report for best model
    print(f'\n=== Detailed Report: {best_model_name} ===')
    best_results = test_results[best_model_name]
    print(classification_report(
        y_test, best_results['y_pred'],
        target_names=['No Churn', 'Churn']
    ))
    
    return best_model_name, best_model, metrics_df, test_results


if __name__ == '__main__':
    main()