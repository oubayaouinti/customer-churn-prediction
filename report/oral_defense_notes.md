# Guide de Soutenance Orale (Sans PowerPoint)
**Projet :** Prédiction du désabonnement des clients dans le secteur des télécommunications à l'aide des techniques d'apprentissage automatique

---

## Structure de présentation (5–7 minutes, appuyée sur le Poster Scientifique & Démo Streamlit)

1. **Accroche & Problématique (1 min)**
   - En télécoms, retenir un client coûte moins cher que d'en acquérir un nouveau.
   - Question de recherche : peut-on prédire le churn à partir des données démographiques, contractuelles, de services et de facturation ?
   - Jeu de données : IBM Telco Customer Churn (7 043 clients, 21 colonnes, 26,53 % de churn).
   - Précision méthodologique importante : données fictives californiennes, non généralisables automatiquement au marché tunisien.

2. **État de l'art & Positionnement (1 min)**
   - Revue basée sur 4 études (2024–2026, dont le survey de Barsotti et al., 2024).
   - Constat : les ensembles (XGBoost, Random Forest) dominent sur données tabulaires, mais il ne faut pas comparer les métriques publiées hors contexte expérimental.
   - Notre protocole reprend : comparaison multi-modèles, validation croisée stratifiée, métriques adaptées au déséquilibre (F1, Recall, ROC-AUC).

3. **Préparation des données (1 min)**
   - 0 doublon ; 11 valeurs blanches dans `TotalCharges` identifiées chez de nouveaux clients (`tenure = 0`, `Churn = No`) → imputées à 0.
   - Suppression de `customerID`, one-hot encoding → 30 variables explicatives.
   - Split stratifié 80/20 (5 634 train / 1 409 test), aucune fuite de données (standardisation dans `Pipeline`, rééchantillonnage interdit sur le test).

4. **Modélisation & Résultats (1 min 30)**
   - 4 modèles comparés avec gestion du déséquilibre (`class_weight='balanced'` / `scale_pos_weight=2.77`).
   - Validation croisée 5-fold : Logistic Regression (0,8460), Random Forest (0,8335), XGBoost (0,8306), Decision Tree (0,7661).
   - Sur test hold-out : **XGBoost sélectionné par F1-Score (0,6180)** — Accuracy 76,22 %, Recall 72,46 % (271 churners détectés sur 374), Precision 53,88 %, ROC-AUC 0,8339.
   - Variables clés : type de contrat (`Contract_Two year`, `Contract_One year`), type d'accès (`Fiber optic`), mode de paiement (`Electronic check`) et ancienneté (`tenure`).

5. **Démonstration Streamlit & Déploiement (1 min)**
   - Démonstration en direct : simulation d'un client à risque élevé (contrat mensuel, fibre optique, ancienneté faible, paiement électronique → probabilité ~95,7 %) vs client fidèle (contrat 2 ans, DSL, ancienneté 60 mois → probabilité ~3,6 %).
   - Code structuré (`src/`, `notebooks/`, `models/`), prêt pour GitHub et conteneurisé (`Dockerfile`) pour GCP Cloud Run.

6. **Limites & Perspectives (30 s)**
   - Limites : dataset synthétique non tunisien, coupe statique sans historique temporel, seuil fixe 0,50.
   - Perspectives : SHAP pour explication locale par client, calibration du seuil selon coût métier, données locales tunisiennes.

---

## Questions probables du jury & Éléments de réponse

1. **Pourquoi ne pas avoir utilisé uniquement l'Accuracy pour choisir le meilleur modèle ?**
   - Avec 73,47 % de `No Churn`, un modèle trivial qui prédit toujours `No` aurait 73,5 % d'accuracy mais 0 % de rappel sur les churners. Le F1-score et le ROC-AUC reflètent bien mieux la détection de la classe minoritaire.

2. **Comment avez-vous évité le *data leakage* ?**
   - Le split 80/20 stratifié est effectué avant l'ajustement du `StandardScaler` (encapsulé dans un `Pipeline` scikit-learn pour la CV et le fit final) et avant le calcul de `scale_pos_weight`. Le jeu de test n'est jamais rééchantillonné ni utilisé pour sélectionner les hyperparamètres.

3. **Pourquoi choisir XGBoost (F1 = 0,6180) alors que la Régression Logistique a un ROC-AUC de 0,8414 ?**
   - Les deux modèles sont très proches : la Régression Logistique a un meilleur rappel (78,61 % vs 72,46 %) et un ROC-AUC légèrement supérieur (0,8414 vs 0,8339), tandis que XGBoost obtient une meilleure précision (53,88 % vs 50,69 %), une meilleure accuracy (76,22 % vs 74,02 %) et le meilleur F1-score (0,6180). En pratique, si l'entreprise veut capter un maximum de churners à faible coût d'intervention, la Régression Logistique est aussi une excellente candidate ou on peut ajuster le seuil de probabilité de XGBoost.

4. **Vos résultats sont-ils applicables à un opérateur tunisien (Tunisie Telecom, Ooredoo, Orange) ?**
   - Non directement : le dataset IBM est fictif et basé sur le marché californien (tarifs en USD, habitudes contractuelles différentes). La méthodologie et le pipeline sont réutilisables, mais les modèles doivent être réentraînés sur les données de l'opérateur local.
