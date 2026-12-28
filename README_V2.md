# PredictMaint AI V2

Extension compatible avec les artefacts V1 (manifest schema 1). L'API V1 et dashboard/app.py restent disponibles. V2 ajoute une interface Streamlit orientée maintenance et une API passerelle qui isole chaque famille de modèles dans un processus distinct (le crash XGBoost après PyTorch sur macOS est un conflit probable, non encore reproduit ici).

## Installation sur le Mac (sans nouveau dataset ni entraînement)
1. Arrêter les anciens serveurs si souhaité. Depuis le dépôt PredictMaint-AI, conserver les changements locaux ; créer la branche `develop` si elle n'existe pas.
2. Décompresser le ZIP de mise à jour, exécuter son installeur depuis la racine du projet :
```bash
conda activate predictmaint
export PATH="$CONDA_PREFIX/bin:$PATH"
python ~/Downloads/PredictMaint-AI-V2-update/apply_update.py --project .
python -m pip install -r requirements-v2.txt
```
L'installeur sauvegarde les fichiers sources remplacés dans un dossier voisin. Il ne copie rien dans data, artifacts, mlruns ou la base MLflow. Il n'écrase pas README.md ni dashboard/app.py. Voir la liste des fichiers modifiés dans git diff.
3. Lancer l'ensemble en une commande :
```bash
python scripts/start_v2.py
```
- http://127.0.0.1:8510 : dashboard V2
- http://127.0.0.1:8010/docs : API V2
- Workers internes ML 8011 et DL 8012 ; ne pas les exposer publiquement.
- Ctrl+C arrête uniquement les processus du lanceur. Les anciens ports 8001/8502 et MLflow 5000 peuvent rester ouverts. Si un port est occupé, choisir d'autres valeurs avec `--api-port`, `--ml-port`, `--dl-port`, `--ui-port`.

La V2 réutilise `artifacts/ml` et `artifacts/dl`, chacun avec son préprocesseur, ses poids et son Isolation Forest. La passerelle vérifie la cohérence des métadonnées (subset, source, seed, fraction de validation, fenêtre glissante, nombres de moteurs) et des ID/vérités test. Elle ne désérialise aucun modèle. Une répartition réellement identique dépend du dataset et de la même version du code ; les runs existants ont été créés séparément. Les résultats de test ne servent pas à choisir le modèle. Le modèle global présélectionné est celui au meilleur RMSE de validation. Les métriques restent celles des artefacts générés sur le Mac.

## Fonctionnalités
- Pilotage : sélection des 7 modèles disponibles, seuils critique/vigilance configurables, priorités du parc, filtres, export CSV/PDF.
- Analyse moteur : courbes RUL, capteurs, anomalies. Prédiction causale sur observations historiques.
- Benchmark : ML et DL fusionnés, scores validation/test, RUL réelle vs prédite pour le dernier cycle de chaque moteur test, résidus, comparaison par moteur, courbes DL.
- SHAP : contributions locales de Random Forest et XGBoost uniquement. Aucun SHAP neural supposé.
- Historique : instantanés enregistrés volontairement, stockage SQLite local dans predictmaint_history.db, sans données capteurs brutes. Exports CSV/PDF des instantanés.
- Les seuils sont heuristiques, pas une probabilité de panne. Prototype de recherche sur données simulées, pas un système certifié. Les CSV importés doivent avoir les mêmes colonnes et calibrations que les données C-MAPSS.

## Optuna (facultatif, après avoir testé V2)
Recherche d'hyperparamètres RF et XGBoost, uniquement sur les moteurs de validation du train. Aucune lecture du jeu test durant la recherche. Le fichier config contient les paramètres retenus ; le CSV contient les essais réels.

```bash
python -m predictmaint.tune --subset FD001 --model xgboost --trials 15 --out reports/tuned
python -m predictmaint.train --config reports/tuned/FD001_xgboost_config.json --models linear,random_forest,xgboost --out artifacts/ml_tuned
```
Pour tester la nouvelle expérience sans écraser l'ancienne :
```bash
python scripts/start_v2.py --ml-dir artifacts/ml_tuned
```
Ne pas choisir une configuration selon le test. Une fois le test utilisé à répétition, rapporter cette limite ; un jeu final indépendant serait nécessaire pour une évaluation confirmatoire.

## FD002 / FD003 / FD004
Le téléchargement initial fournit les quatre sous-ensembles. Ils nécessitent un entraînement séparé ; ne jamais utiliser un artefact FD001 sur FD002. Exemple :
```bash
python -m predictmaint.eda --subset FD002 --out reports/eda_FD002
python -m predictmaint.train --subset FD002 --models linear,random_forest,xgboost --out artifacts/FD002/ml
python -m predictmaint.train --subset FD002 --models lstm,gru,cnn,transformer --device cpu --out artifacts/FD002/dl
python scripts/start_v2.py --subset FD002
```
La sélection du subset se fait au démarrage, pas à chaud. Sur un Mac à 8 Go, commencer par un seul modèle DL et surveiller la mémoire ; les grosses séquences consomment plus de RAM. Les régimes multiples de FD002/FD004 méritent une normalisation spécifique dans une future expérience.

## Tests sur Mac
Lancer indépendamment pour respecter l'isolation native :
```bash
python -m unittest discover -s tests -p test_pipeline.py -v
python -m unittest discover -s tests -p test_v2.py -v
python -m unittest discover -s tests -p test_optional.py -k test_xgboost -v
python -m unittest discover -s tests -p test_optional.py -k test_all_deep_architectures -v
```
Docker V2 optionnel sur FD001 : `docker compose -f docker-compose.v2.yml up --build`. Stockage des modèles en lecture seule. Les joblib sauvegardés sur le Mac doivent avoir une version scikit-learn compatible avec celle du conteneur ; sinon réentraîner dans l'image (ne pas écraser les artefacts Mac). Le build Docker et MPS ne sont pas validés ici. N'expose pas l'API locale sans authentification.

## Git
```bash
git status
git diff
git add api dashboard predictmaint scripts tests .github .streamlit README_V2.md requirements-v2.txt Dockerfile.v2 docker-compose.v2.yml
git commit -m "feat: PredictMaint AI V2 isolated inference and analytics"
git push -u origin develop
```
Le guide V1 reste inchangé ; ajouter un lien vers README_V2.md dans README.md lorsque tu souhaites publier V2 comme version principale. Vérifie que les fichiers .db, données, artefacts et résultats privés restent ignorés.

## Validation de cette livraison
- 7 tests de non-régression V1 + 5 nouveaux tests V2 (catalogue, incohérence des vérités test, routage DL simulé, seuils, instantanés, PDF) réussis sur Linux.
- Lanceur, worker ML et passerelle exécutés réellement sur un petit dataset synthétique ; AppTest a chargé les cinq pages et enregistré un instantané. Ce n'est pas une inspection visuelle manuelle.
- Optuna : un essai RF sur données synthétiques, génération d'une configuration et de métriques authentiques.
- La procédure d'installation a conservé à l'identique les fichiers témoins de données, artefacts et MLflow.
- Le chargement simultané des deux workers avec les modèles Mac réels, le bouton SHAP dans V2, la recherche XGBoost Optuna complète, Docker et MPS restent à valider sur ton environnement. V1 SHAP et les quatre architectures DL avaient déjà été testés séparément lors de la première livraison. Ne pas présenter les essais synthétiques comme des résultats NASA.
