# Rapport de validation avant livraison

## Données et environnement

- NASA FD001, archive téléchargée depuis https://data.nasa.gov/docs/legacy/CMAPSSData.zip.
- SHA-256 de l'archive téléchargée : 74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f.
- 20 631 lignes train, 100 moteurs train ; split 80 entraînement / 20 validation ; 100 moteurs test.
- Linux x86_64, Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3.
- PyTorch 2.16.0 CPU, XGBoost 2.1.4, SHAP 0.48.0, MLflow 2.22.5, Streamlit 1.69.0, Plotly 6.9.0.

## Exécution réellement réalisée

Les sept modèles ont été exécutés sur FD001, en trois runs rapides distincts. Même seed, split moteur et preprocessing. DL limité à une époque, RF 30 arbres, XGBoost 40 arbres. Le CSV `benchmark_fd001_quick.csv` réunit les métriques brutes ; les trois manifests documentent les configurations. Ce n'est pas un benchmark optimisé et les durées ne prédisent pas celles du Mac.

| Modèle | RMSE validation | RMSE test | MAE test |
|---|---:|---:|---:|
| Linear | 29.22 | 31.79 | 26.40 |
| Random Forest | 23.07 | 29.96 | 21.51 |
| XGBoost | 22.83 | 26.33 | 21.00 |
| LSTM | 25.23 | 36.38 | 27.30 |
| GRU | 32.72 | 33.90 | 27.40 |
| CNN 1D | 22.19 | 32.21 | 24.96 |
| Transformer | 19.27 | 29.64 | 22.40 |

Unités : cycles. Ne pas sélectionner un modèle selon les résultats test ; le meilleur RMSE validation de ces essais rapides est celui du Transformer, mais les budgets d'entraînement ne sont pas comparables.

## Vérifications

- Acquisition réelle de l'archive et EDA (CSV).
- 9 tests automatisés réussis (aucun ignoré lors du dernier passage) : labels, split, features causales, fenêtres, métriques, validation des entrées, entraînement et API.
- Entraînement des quatre réseaux PyTorch, sauvegarde / rechargement et prédiction CPU.
- Entraînement XGBoost et enregistrement du run dans MLflow SQLite ; SQLAlchemy limité à 2.0.x après correction d’une incompatibilité MLflow/SQLAlchemy 2.1.
- SHAP Random Forest via API et XGBoost via classe d'inférence.
- AppTest Streamlit : quatre pages chargées avec API locale réelle ; calcul SHAP déclenché sans erreur. Ce contrôle est fonctionnel, non une inspection visuelle manuelle.
- Compilation Python réussie.

## Non vérifié

- Entraînement final à 20 époques, recherche d'hyperparamètres, FD002–FD004.
- Installation et accélération MPS sur Mac physique ; Docker build/Compose (Docker indisponible dans l'environnement).
- Déploiement public, sécurité production, validation sur données de machines réelles.

Les essais sont honnêtes et reproductibles, pas des résultats inventés ni des garanties de performance. Le ZIP ne contient pas les données ni les poids ; utiliser le script d'acquisition et réentraîner localement.
