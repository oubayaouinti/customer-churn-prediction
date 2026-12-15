# POSTER SCIENTIFIQUE
## Prédiction du Désabonnement des Clients dans le Secteur des Télécommunications à l'Aide des Techniques d'Apprentissage Automatique

---

### 1. CONTEXTE & QUESTION DE RECHERCHE

- **Enjeu métier :** Retenir un client coûte nettement moins cher que d'en acquérir un nouveau. Identifier les clients à risque permet d'agir avant la résiliation.
- **Question de recherche :** *Les algorithmes d'apprentissage supervisé peuvent-ils prédire si un client de télécommunications va quitter l'entreprise à partir de ses données démographiques, contractuelles, de services et de facturation ?*
- **Dataset :** IBM Telco Customer Churn — **7 043 clients**, **21 colonnes**, **26,53 % de churn** (1 869 `Yes` / 5 174 `No`), **0 doublon**.
- ⚠️ **Limite de portée :** Données fictives d'un opérateur californien ; non généralisables directement au marché tunisien sans données locales.

---

### 2. MÉTHODOLOGIE & PRÉPARATION DES DONNÉES

```
Données Brutes (7043 × 21)
   ├─ Nettoyage TotalCharges : 11 valeurs blanches (tenure=0, Churn=No) → 0
   ├─ Suppression customerID + Encodage cible (No=0, Yes=1)
   ├─ One-Hot Encoding (drop_first=True) → 30 features
   └─ Split Stratifié 80/20 → Train (5634) / Test Hold-out (1409)
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
   Logistic Regression       Decision Tree             Random Forest
   (StandardScaler +         (max_depth=10,            (200 arbres,
    balanced)                 balanced)                 balanced)
                                    │
                                    ▼
                                 XGBoost
                   (200 arbres, scale_pos_weight=2.77)
                                    │
                                    ▼
                  Validation Croisée 5-Fold Stratifiée (ROC-AUC)
                     + Sélection finale par F1-Score
```

---

### 3. RÉSULTATS EXPÉRIMENTAUX (VALIDATION CROISÉE & JEU DE TEST)

#### Comparaison des Modèles

| Modèle | CV ROC-AUC (5-Fold) | Accuracy | Precision | Recall | **F1-Score** | Test ROC-AUC |
|--------|---------------------|----------|-----------|--------|--------------|--------------|
| Logistic Regression | **0,8460 ± 0,0125** | 0,7402 | 0,5069 | **0,7861** | 0,6164 | **0,8414** |
| Decision Tree | 0,7661 ± 0,0108 | 0,7260 | 0,4891 | 0,7219 | 0,5832 | 0,7602 |
| Random Forest | 0,8335 ± 0,0114 | 0,7615 | **0,5406** | 0,6765 | 0,6010 | 0,8302 |
| **XGBoost (Retenu)** | 0,8306 ± 0,0087 | **0,7622** | 0,5388 | 0,7246 | **0,6180** | 0,8339 |

🏆 **Modèle retenu : XGBoost** — meilleur **F1-Score (0,6180)** et meilleure **Accuracy (76,22 %)**, avec un **ROC-AUC de 0,8339** et un rappel de **72,46 %**. *(Logistic Regression reste une excellente baseline avec ROC-AUC = 0,8414 et Recall = 78,61 %).*

#### Matrice de Confusion — XGBoost (Test, n = 1 409)

| | Prédit : No Churn | Prédit : Churn |
|---|---|---|
| **Réel : No Churn (1 035)** | **803** (TN) | 232 (FP) |
| **Réel : Churn (374)** | 103 (FN) | **271** (TP) |

---

### 4. VARIABLES LES PLUS INFLUENTES (XGBOOST)

| Rang | Variable | Importance |
|------|----------|------------|
| 1 | `Contract_Two year` | 0,3429 |
| 2 | `InternetService_Fiber optic` | 0,1872 |
| 3 | `Contract_One year` | 0,1426 |
| 4 | `InternetService_No` | 0,0671 |
| 5 | `StreamingMovies_Yes` | 0,0417 |
| 6 | `PaymentMethod_Electronic check` | 0,0183 |
| 7 | `tenure` | 0,0171 |

**Insights métier :** L'absence d'engagement long terme (contrats mensuels), l'accès fibre optique et le paiement par chèque électronique sont fortement associés au churn, tandis que l'ancienneté (`tenure`) et les contrats 1–2 ans stabilisent la clientèle.

---

### 5. APPLICATION STREAMLIT & DÉPLOIEMENT

- **Interface Web (`app/streamlit_app.py`) :** Formulaire interactif (démographie, compte, services, facturation) retournant la classe prédite, la probabilité de churn, le niveau de risque (`LOW` / `MODERATE` / `HIGH`) et une recommandation d'action.
- **Reproductibilité & Architecture :** Code modulaire (`src/`), notebooks exécutés (`notebooks/`), modèle sauvegardé (`models/best_model.joblib`), prêt pour conteneurisation Docker / GCP Cloud Run.

---

### 6. LIMITES, PERSPECTIVES & RÉFÉRENCES

- **Limites :** Données californiennes non tunisiennes ; absence d'historique temporel ; seuil fixe à 0,50.
- **Perspectives :** Explicabilité locale SHAP, optimisation du seuil par coût métier, réentraînement sur données tunisiennes, déploiement serverless GCP Cloud Run.
- **Références :** Barsotti et al. (2024) ; *Explaining customer churn prediction in telecom industry using tabular ML models* (2024) ; *ML-Based Customer Churn Prediction in Telecommunication Industry* (2026) ; *End-to-end ML framework for customer churn prediction and interactive decision support* (2026) ; IBM Telco Dataset.

---
*Mini-Projet ML — 7 Tâches | Date : Décembre 2026 | Soumission : 18/12/2026*