# Prédiction du Désabonnement des Clients dans le Secteur des Télécommunications
## À l'aide des Techniques d'Apprentissage Automatique

**Rapport de Mini-Projet**

---

**Date :** 15 Décembre 2026  
**Date limite de soumission :** 18 Décembre 2026  
**Auteur :** [Étudiant]  
**Encadrant :** [Professeur]

---

## Table des Matières

1. [Introduction](#1-introduction)
2. [État de l'Art - Analyse de l'Existant](#2-état-de-lart---analyse-de-lexistant)
3. [Préparation des Données](#3-préparation-des-données)
4. [Conception de la Solution](#4-conception-de-la-solution)
5. [Comparaison et Évaluation des Modèles](#5-comparaison-et-évaluation-des-modèles)
6. [Déploiement et Partage](#6-déploiement-et-partage)
7. [Conclusion et Perspectives](#7-conclusion-et-perspectives)
8. [Références](#8-références)

---

## 1. Introduction

### 1.1 Contexte et Problématique

Le désabonnement client (*customer churn*) représente un enjeu stratégique majeur pour les opérateurs de télécommunications, où le coût d'acquisition d'un nouveau client dépasse largement le coût de rétention d'un client existant. La prédiction précoce des clients à risque permet de cibler les campagnes de fidélisation de manière proactive.

**Question de recherche :**  
*Les algorithmes d'apprentissage supervisé peuvent-ils prédire si un client de télécommunications va quitter l'entreprise en utilisant des informations démographiques, de compte, de services et de facturation ?*

### 1.2 Objectifs du Projet

Ce mini-projet couvre les 7 tâches obligatoires de la feuille de route :

| Tâche | Description | Statut |
|-------|-------------|--------|
| 1. Explorer & Choisir | Exploration du sujet, littérature scientifique et dataset | ✅ Complété |
| 2. Analyser l'Existant | Revue et comparaison des approches scientifiques | ✅ Complété |
| 3. Préparer les Données | Exploration, nettoyage, transformation et split stratifié | ✅ Complété |
| 4. Concevoir la Solution | Formalisation du problème et implémentation des modèles ML | ✅ Complété |
| 5. Comparer & Évaluer | Comparaison multi-modèles et validation croisée | ✅ Complété |
| 6. Déployer & Partager | Versioning Git, application Streamlit, préparation cloud | ✅ Complété (local ; GCP en attente de crédits) |
| 7. Présenter & Valoriser | Rapport numérique, poster scientifique et préparation soutenance | ✅ Complété |

### 1.3 Dataset Utilisé

**IBM Telco Customer Churn Dataset**
- **Source :** [IBM Telco Customer Churn (GitHub)](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- **Taille :** 7 043 enregistrements × 21 colonnes
- **Variable cible :** `Churn` (`Yes` / `No`) — 1 869 churners (**26,53 %**) vs 5 174 retenus (**73,47 %**)
- **Catégories de variables :** Démographie (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), compte (`tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`), services (`PhoneService`, `MultipleLines`, `InternetService`, options internet) et facturation (`MonthlyCharges`, `TotalCharges`).

> ⚠️ **Limitation géographique :** Ce jeu de données décrit une entreprise de télécommunications fictive basée en Californie. Il ne s'agit pas de données d'opérateurs tunisiens, et les résultats **ne peuvent pas être généralisés automatiquement** au marché tunisien sans collecte et réentraînement sur des données locales.

---

## 2. État de l'Art - Analyse de l'Existant

### 2.1 Revue de Littérature

Quatre travaux scientifiques pertinents ont été identifiés et synthétisés :

| Référence | Année | Focus principal | Approches / Modèles étudiés | Aspects clés d'évaluation & interprétabilité |
|-----------|-------|-----------------|-----------------------------|----------------------------------------------|
| Barsotti et al. | 2024 | Revue systématique sur une décennie de prédiction du churn dans les télécoms | Régression Logistique, Arbres, Random Forest, Boosting (XGBoost), SVM, Réseaux de Neurones | Souligne l'importance des métriques adaptées au déséquilibre (ROC-AUC, F1) et des biais méthodologiques entre études |
| *Explaining customer churn prediction in telecom industry using tabular machine learning models* | 2024 | Prédiction tabulaire et explicabilité dans le secteur télécom | Modèles tabulaires supervisés (linéaires, arbres, ensembles) | Met en avant les méthodes d'interprétabilité post-hoc (ex. importance des variables / SHAP) pour traduire les scores en décisions |
| *Machine Learning–Based Customer Churn Prediction in Telecommunication Industry* | 2026 | Évaluation comparative de modèles ML sur données télécoms | Classifieurs supervisés classiques et ensembles par gradient boosting | Confirme la compétitivité des modèles d'ensemble et l'impact de la préparation des variables |
| *An end-to-end machine learning framework for customer churn prediction and interactive decision support* | 2026 | Architecture bout-en-bout jusqu'à l'aide à la décision interactive | Pipeline ML complet intégré à une interface utilisateur | Montre la valeur opérationnelle du couplage modèle + tableau de bord interactif pour les équipes rétention |

### 2.2 Analyse Critique et Précautions Méthodologiques

1. **Non-comparabilité directe des scores publiés :** Les valeurs d'accuracy ou d'AUC rapportées dans la littérature ne doivent pas être comparées comme si elles provenaient de conditions expérimentales identiques (jeux de données différents, prétraitements distincts, stratégies de rééchantillonnage et découpages train/test variables).
2. **Déséquilibre des classes :** Les jeux de données télécoms présentent typiquement 15 % à 30 % de churn ; l'accuracy seule surestime la qualité d'un modèle conservateur. Le rappel (*recall*), le F1-score de la classe `Churn` et le ROC-AUC sont indispensables.
3. **Explicabilité vs Performance :** Les méthodes d'ensemble (Random Forest, XGBoost) sont généralement plus expressives que les modèles linéaires sur des interactions non linéaires, mais nécessitent une analyse d'importance des variables pour rester exploitables par les métiers.

---

## 3. Préparation des Données

### 3.1 Exploration Initiale

L'inspection du fichier brut `Telco-Customer-Churn.csv` confirme :
- **Dimensions :** 7 043 lignes × 21 colonnes
- **Doublons exacts :** 0
- **Valeurs manquantes explicites (`NaN`) :** 0 au chargement, mais **11 chaînes blanches (`" "`)** dans `TotalCharges`, stockée initialement en type texte (`object`/`str`).

![Distribution du Churn](figures/churn_distribution.png)

### 3.2 Nettoyage de `TotalCharges`

L'examen ciblé des 11 enregistrements non numériques dans `TotalCharges` montre que :
- Tous ont `tenure = 0` (nouveaux clients sans ancienneté facturée).
- Tous ont `Churn = No`.

**Décision de nettoyage :**
1. Conversion de `TotalCharges` en numérique (`pd.to_numeric(..., errors='coerce')`).
2. Imputation des 11 valeurs manquantes résultantes par **0**, justifiée par `tenure = 0`.
3. Sauvegarde du jeu nettoyé dans `data/processed/Telco-Customer-Churn-cleaned.csv`.

### 3.3 Transformation et Encodage

| Traitement | Détail |
|------------|--------|
| Suppression identifiant | Retrait de `customerID` (identifiant unique sans pouvoir prédictif) |
| Encodage cible | `Churn` : `No` → `0`, `Yes` → `1` |
| Encodage catégoriel | One-hot encoding (`pd.get_dummies(..., drop_first=True)`) sur les 15 variables catégorielles |
| Variables numériques | `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges` conservées |

**Résultat :** **30 variables explicatives** encodées (`data/processed/Telco-Customer-Churn-prepared.csv`).

### 3.4 Découpage Stratifié et Prévention des Fuites de Données

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```
- **Jeu d'entraînement :** 5 634 clients (taux de churn = 26,54 %)
- **Jeu de test (hold-out) :** 1 409 clients (taux de churn = 26,54 %)
- **Prévention du data leakage :** La standardisation (`StandardScaler` pour la Régression Logistique) est encapsulée dans un `Pipeline` scikit-learn ajusté **uniquement** sur chaque pli d'entraînement lors de la validation croisée, puis sur `X_train` seul avant évaluation sur `X_test`. Lors de l'inférence unitaire (`src/preprocessing.py` et `app/streamlit_app.py`), le encodage utilise `drop_first=False` suivi d'un réalignement sur `src/feature_names.json` pour éviter la perte de modalités sur une ligne unique.

---

## 4. Conception de la Solution

### 4.1 Formalisation et Modèles Candidats

Le problème est formulé comme une classification binaire supervisée estimant la probabilité $P(\text{Churn}=1 \mid X)$. Quatre familles d'algorithmes sont comparées avec graine aléatoire fixe (`random_state=42`) :

| Modèle | Rôle | Configuration retenue |
|--------|------|-----------------------|
| **Logistic Regression** | Baseline linéaire interprétable | `Pipeline(StandardScaler, LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs'))` |
| **Decision Tree** | Modèle non linéaire simple | `DecisionTreeClassifier(max_depth=10, class_weight='balanced')` |
| **Random Forest** | Ensemble par bagging | `RandomForestClassifier(n_estimators=200, max_depth=15, class_weight='balanced')` |
| **XGBoost** | Gradient boosting optimisé | `XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, scale_pos_weight=2.768)` |

### 4.2 Gestion du Déséquilibre

Plutôt que de rééchantillonner le jeu de test (ce qui fausserait l'évaluation), le déséquilibre (73,47 % / 26,53 %) est pris en compte au niveau de la fonction de perte via `class_weight='balanced'` (scikit-learn) et `scale_pos_weight = N_neg / N_pos ≈ 2,77` calculé uniquement sur `y_train` (XGBoost).

---

## 5. Comparaison et Évaluation des Modèles

### 5.1 Validation Croisée (5-Fold Stratifié sur `X_train`)

| Modèle | ROC-AUC Moyenne | Écart-Type | Intervalle (±2σ) |
|--------|-----------------|------------|------------------|
| **Logistic Regression** | **0,8460** | 0,0125 | ±0,0250 |
| Decision Tree | 0,7661 | 0,0108 | ±0,0216 |
| Random Forest | 0,8335 | 0,0114 | ±0,0227 |
| XGBoost | 0,8306 | **0,0087** | ±0,0173 |

![Comparaison CV ROC-AUC](figures/cv_roc_auc.png)

### 5.2 Performance sur le Jeu de Test Hold-Out (`X_test`, n = 1 409)

| Modèle | Accuracy | Precision (Churn) | Recall (Churn) | **F1-Score (Churn)** | ROC-AUC |
|--------|----------|-------------------|----------------|----------------------|---------|
| Logistic Regression | 0,7402 | 0,5069 | **0,7861** | 0,6164 | **0,8414** |
| Decision Tree | 0,7260 | 0,4891 | 0,7219 | 0,5832 | 0,7602 |
| Random Forest | 0,7615 | **0,5406** | 0,6765 | 0,6010 | 0,8302 |
| **XGBoost (Sélectionné)** | **0,7622** | 0,5388 | 0,7246 | **0,6180** | 0,8339 |

**Analyse comparative :**
- **XGBoost** obtient le meilleur **F1-Score (0,6180)** et la meilleure **Accuracy (0,7622)** tout en maintenant un excellent **ROC-AUC (0,8339)** et un rappel solide de **72,46 %**.
- **Logistic Regression** constitue une excellente baseline avec le plus haut rappel (**78,61 %**) et le plus haut ROC-AUC (**0,8414**), mais avec une précision légèrement plus faible (0,5069), générant davantage de faux positifs.
- **Decision Tree** seul sous-performe (F1 = 0,5832, ROC-AUC = 0,7602), illustrant l'apport des méthodes d'ensemble.

### 5.3 Matrices de Confusion et Courbes ROC

![Matrices de Confusion](figures/confusion_matrices.png)

Pour **XGBoost** sur le jeu de test (1 035 `No Churn`, 374 `Churn`) :
- **Vrais Négatifs (TN) :** 803 clients fidèles correctement classés
- **Faux Positifs (FP) :** 232 clients fidèles alertés à tort
- **Faux Négatifs (FN) :** 103 churners non détectés
- **Vrais Positifs (TP) :** 271 churners correctement détectés (**72,46 %** de détection)

![Courbes ROC](figures/roc_curves.png)

### 5.4 Importance des Variables (XGBoost)

![Top 10 Features XGBoost](figures/feature_importance_xgb.png)

Les 10 variables les plus contributives dans le modèle XGBoost entraîné sont :
1. `Contract_Two year` (0,3429)
2. `InternetService_Fiber optic` (0,1872)
3. `Contract_One year` (0,1426)
4. `InternetService_No` (0,0671)
5. `StreamingMovies_Yes` (0,0417)
6. `PaymentMethod_Electronic check` (0,0183)
7. `tenure` (0,0171)
8. `PhoneService_Yes` (0,0167)
9. `MultipleLines_Yes` (0,0154)
10. `PaperlessBilling_Yes` (0,0138)

**Interprétation métier :** La durée d'engagement contractuel (`Contract_Two year`, `Contract_One year`) et le type de connexion (`Fiber optic` vs sans internet) dominent la prédiction, suivis par le mode de paiement (`Electronic check`) et l'ancienneté (`tenure`).

---

## 6. Déploiement et Partage

### 6.1 Interface Web Interactive (Streamlit)

L'application `app/streamlit_app.py` charge `models/best_model.joblib` (XGBoost) et `src/feature_names.json` et propose :
- Un formulaire latéral complet (démographie, compte, facturation, services avec gestion logique de `InternetService == "No"`).
- Le calcul en temps réel du statut prédit (`Churn` / `No Churn`) et de la probabilité associée.
- Des recommandations d'action différenciées par niveau de risque (`LOW` < 40 %, `MODERATE` 40–70 %, `HIGH` ≥ 70 %).
- L'affichage des 10 variables les plus influentes et l'avertissement sur la portée des données.

### 6.2 Versioning et Reproductibilité

- Code structuré en modules réutilisables (`src/preprocessing.py`, `src/train.py`, `src/predict.py`) et notebooks reproductibles (`notebooks/01_data_exploration.ipynb`, `notebooks/02_model_training_evaluation.ipynb`).
- Fichier `.gitignore` configuré pour exclure artefacts lourds, environnements virtuels et secrets.
- Dépendances figées dans `requirements.txt`.

### 6.3 Déploiement Cloud (GCP / Serverless)

L'architecture cible sur Google Cloud Platform repose sur **Cloud Run** (conteneurisation Docker de l'application Streamlit, mise à l'échelle automatique à zéro). Le déploiement effectif sur GCP dépend de la disponibilité et de l'activation des crédits étudiants/enseignants de l'utilisateur.

---

## 7. Conclusion et Perspectives

Ce projet a permis de construire et valider de bout en bout un système complet de prédiction du désabonnement client sur le jeu IBM Telco Customer Churn. Le modèle **XGBoost** atteint un **F1-Score de 0,6180** et un **ROC-AUC de 0,8339** sur le jeu de test, avec un rappel de **72,46 %** sur la classe minoritaire.

**Limites principales :**
- Jeu de données synthétique californien, non directement transférable au marché tunisien.
- Absence de dimension temporelle longitudinale (coupe transversale uniquement).
- Seuil de décision fixé à 0,50 (un ajustement coût-bénéfice pourrait optimiser le compromis FP/FN).

**Perspectives :** Intégration de valeurs SHAP locales dans Streamlit, optimisation du seuil de décision selon les coûts de rétention, réentraînement sur données opérateur locales et déploiement continu sur GCP Cloud Run.

---

## 8. Références

1. Barsotti, F., et al. (2024). *A Decade of Churn Prediction Techniques in the TelCo Domain: A Survey*.
2. *Explaining customer churn prediction in telecom industry using tabular machine learning models* (2024).
3. *Machine Learning–Based Customer Churn Prediction in Telecommunication Industry* (2026).
4. *An end-to-end machine learning framework for customer churn prediction and interactive decision support* (2026).
5. IBM. *Telco Customer Churn Dataset*. Disponible sur : https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv

---

*Rapport généré à partir d'exécutions réelles et vérifiées du pipeline (15 Décembre 2026).*