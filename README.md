# Customer Churn Prediction - Telecom

**End-to-end machine learning project predicting customer churn in the telecommunications industry.**

## 📋 Project Overview

This project implements a complete machine learning pipeline for predicting customer churn using the IBM Telco Customer Churn dataset. It covers all seven tasks of the academic mini-project roadmap:

1. **Explorer & choisir** - Research topic and dataset selection
2. **Analyser l'existant** - Literature review of existing approaches
3. **Préparer les données** - Data exploration, cleaning, transformation, and splitting
4. **Concevoir la solution** - Problem definition and ML model implementation
5. **Comparer & évaluer** - Model comparison and evaluation with cross-validation
6. **Déployer & partager** - Streamlit web interface, Git version control
7. **Présenter & valoriser** - Digital report and scientific poster

## 📊 Dataset

- **Source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- **Records:** 7,043 customers
- **Features:** 21 columns (demographics, account info, services, billing)
- **Target:** Churn (Yes/No) - 26.53% churn rate
- **Note:** This is fictional California-based telecom data, not Tunisian operator data. Results cannot be automatically generalized to the Tunisian market.

## 🛠️ Technical Stack

- **Language:** Python 3.10+
- **Data:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **ML:** scikit-learn, xgboost
- **Web App:** Streamlit
- **Model Persistence:** joblib

## 📁 Project Structure

```
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv
│   └── processed/
│       ├── Telco-Customer-Churn-cleaned.csv
│       └── Telco-Customer-Churn-prepared.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_training_evaluation.ipynb
│
├── src/
│   ├── feature_names.json
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── models/
│   ├── best_model.joblib
│   └── best_model_name.txt
│
├── app/
│   └── streamlit_app.py
│
├── report/
│   ├── report.md
│   └── scientific_poster.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd customer-churn-prediction

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run Notebooks

```bash
# Execute data exploration
jupyter nbconvert --to notebook --execute notebooks/01_data_exploration.ipynb

# Execute model training
jupyter nbconvert --to notebook --execute notebooks/02_model_training_evaluation.ipynb
```

### Run Streamlit App

```bash
python -m streamlit run app/streamlit_app.py
```

The app will be available at `http://localhost:8501`

## 📈 Model Performance

Evaluated on the stratified held-out test set (20% = 1,409 customers; 5,634 training records, 30 encoded features):

| Model | CV ROC-AUC (5-fold) | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC |
|-------|---------------------|----------|-----------|--------|----------|--------------|
| Logistic Regression | 0.8460 ± 0.0125 | 0.7402 | 0.5069 | 0.7861 | 0.6164 | 0.8414 |
| Decision Tree | 0.7661 ± 0.0108 | 0.7260 | 0.4891 | 0.7219 | 0.5832 | 0.7602 |
| Random Forest | 0.8335 ± 0.0114 | 0.7615 | 0.5406 | 0.6765 | 0.6010 | 0.8302 |
| **XGBoost (Best F1)** | **0.8306 ± 0.0087** | **0.7622** | **0.5388** | **0.7246** | **0.6180** | **0.8339** |

**Best Model Selected:** XGBoost (highest F1-Score on the held-out test set for balanced evaluation on imbalanced data; note Logistic Regression achieves a slightly higher ROC-AUC of 0.8414 and Recall of 0.7861, while XGBoost gives the best Precision/Recall balance with F1 = 0.6180).

### Key Metrics for XGBoost (Test Set)
- **Accuracy:** 76.22%
- **Precision (Churn):** 53.88%
- **Recall (Churn):** 72.46%
- **F1-Score (Churn):** 61.80%
- **ROC-AUC:** 83.39%

## 🔬 Methodology

### Data Preparation
1. **TotalCharges cleaning:** 11 missing values (blank strings) converted to numeric, imputed with 0 (justified by tenure=0)
2. **Feature engineering:** Removed customerID, one-hot encoded categorical variables (drop_first=True)
3. **Target encoding:** Churn mapped to binary (0=No, 1=Yes)
4. **Stratified split:** 80/20 train/test preserving class distribution

### Model Training
- **Cross-validation:** 5-fold stratified on training data
- **Class imbalance:** Handled via `class_weight='balanced'` (sklearn) and `scale_pos_weight` (XGBoost)
- **Hyperparameters:** Tuned for each model (max_depth, n_estimators, learning_rate, etc.)

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion matrices and ROC curves
- Classification reports per class

## 📝 Report & Poster

- **Digital Report:** `report/report.md` (convert to PDF as needed)
- **Scientific Poster:** `report/scientific_poster.md` (convert to PDF as needed)

## ⚠️ Limitations

1. **Dataset bias:** Fictional California telecom data, not representative of Tunisian market
2. **Class imbalance:** 26.5% churn rate - accuracy alone is misleading
3. **Feature limitations:** No customer tenure history beyond current snapshot
4. **No temporal validation:** Single train/test split, no time-series validation

## 📅 Timeline

- **Start:** 15 December 2026
- **Deadline:** 18 December 2026
- **Submission:** Written report + practical implementation

## 👥 Authors

Student project for academic mini-project submission.

## 📄 License

Academic use only.