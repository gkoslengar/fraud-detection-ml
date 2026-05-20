# Détection de Fraude Financière par Machine Learning

Projet de recherche réalisé dans le cadre de la **Maîtrise en mathématiques et informatique appliquées** — Université du Québec à Trois-Rivières (UQTR), 2026.

---

## Contexte

La fraude financière représente des milliards de dollars de pertes annuelles pour les entreprises e-commerce. Ce projet explore plusieurs algorithmes d'apprentissage automatique pour analyser l'évolution comportementale des utilisateurs. Plutôt que de traiter chaque transaction de manière isolée, cette approche modélise les comportements graduels afin de détecter des schémas de fraude évolutifs dans le temps.

---

## Données

- **Source** : IEEE-CIS Fraud Detection — Vesta Corporation
- **Disponible sur** : [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection)
- **Publication** : 2019 (compétition Kaggle)
- **Caractéristiques** : Transactions e-commerce réelles anonymisées
- **Défi principal** : Fort déséquilibre entre transactions 
  légitimes et frauduleuses

---

## Objectif

Comparer plusieurs approches de machine learning pour maximiser la détection de fraudes en s'appuyant sur un **feature engineering temporel avancé** tout en limitant les faux positifs, et proposer un modèle hybride combinant les forces de XGBoost et TabNet.

### Feature Engineering temporel
- Extraction de features temporelles : heure, jour, mois
- **Moyenne glissante** des montants par carte (fenêtre de 3 transactions) → détecte une montée progressive des montants
- **Écart-type glissant** des montants par carte (fenêtre de 3 transactions) → détecte une instabilité inhabituelle des dépenses.

## Modèles utilisés

- Régression Logistique (modèle de référence)
- XGBoost
- Autoencoder (réseau de neurones non supervisé)
- TabNet (réseau de neurones tabulaires)
- **Modèle Hybride XGBoost + TabNet** (contribution originale)

---

## Résultats

| Modèle | AUC-ROC | Précision | Rappel | F1-score |
|--------|---------|-----------|--------|----------|
| Régression Logistique | 0.8389 | 0.1169 | 0.7350 | 0.2017 |
| Autoencoder | 0.6846 | 0.0909 | 0.1305 | 0.1071 |
| TabNet | 0.8479 | 0.0874 | 0.8282 | 0.1581 |
| XGBoost | 0.9342 | 0.5476 | 0.6848 | 0.6086 |
| **Hybride XGB+TabNet** | **0.9165** | **0.7920** | **0.5583** | **0.6549** |

> **Meilleur AUC-ROC** : XGBoost (0.9342)
> **Meilleur équilibre précision/rappel** : Modèle Hybride 
> XGBoost+TabNet (F1 = 0.6549, Précision = 0.7920)

---

## Points clés

- Le modèle hybride XGBoost+TabNet offre le **meilleur équilibre** entre précision et rappel, réduisant significativement les faux positifs par rapport aux modèles individuels.
- XGBoost seul atteint le meilleur AUC-ROC (0.9342), démontrant sa robustesse sur des données tabulaires déséquilibrées.
- La Régression Logistique et TabNet maximisent le rappel mais génèrent beaucoup de faux positifs.

---

## Structure du projet
fraud-detection-ml/
├── script final python.py   → Script principal (entraînement
et évaluation des modèles)
└── README.md

---

## Comment exécuter

### Prérequis
```bash
pip install pandas numpy scikit-learn xgboost pytorch-tabnet torch
```

### Exécution
```bash
python "script final python.py"
```

---

## Technologies utilisées

![Python](https://img.shields.io/badge/Python-3.x-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-green)

---

## Auteure

**Gertrude Dedam Koslengar**
Maîtrise en mathématiques et informatique appliquées — UQTR (2026)
gerkoslengar@gmail.com
