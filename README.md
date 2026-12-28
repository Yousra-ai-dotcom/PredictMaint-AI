# PredictMaint AI
**Plateforme de maintenance prédictive · NASA C-MAPSS · Machine Learning & Deep Learning**

Prototype de recherche et d’ingénierie pour estimer la durée de vie restante (Remaining Useful Life, RUL) de moteurs à partir de trajectoires de capteurs. Tout fonctionne localement : pas de compte cloud, pas de clé API, pas de service payant obligatoire.

> Ce projet est un démonstrateur académique. Il ne constitue pas un système de décision de maintenance certifié. Les données C-MAPSS sont simulées, les scores d’anomalie ne sont pas des probabilités et les seuils de risque sont heuristiques.

## 1. Architecture

```mermaid
flowchart LR
 A[NASA C-MAPSS] --> B[Validation et préparation]
 B --> C[Split par moteur]
 C --> D[Features causales]
 D --> E[Linear · RF · XGBoost]
 D --> F[LSTM · GRU · CNN · Transformer]
 D --> G[Isolation Forest]
 E --> H[Benchmark et MLflow]
 F --> H
 H --> I[Artefacts versionnés par dossier]
 G --> I
 I --> J[FastAPI]
 J --> K[Dashboard Streamlit]
 I --> L[Tree SHAP]
 L --> J
```

| Composant | Technologies |
|---|---|
| Données, features | Pandas, NumPy, scikit-learn |
| ML | Linear Regression, Random Forest, XGBoost |
| DL | PyTorch : LSTM, GRU, 1D-CNN, Transformer |
| Anomalies et explications | Isolation Forest, Tree SHAP |
| Expérimentation | MLflow local, SQLite, CSV |
| Application | FastAPI, Streamlit, Plotly |
| Industrialisation | Docker Compose, unittest, GitHub Actions |

## 2. Installation sur ton MacBook Air M3

Ouvre le dossier extrait dans VS Code, puis son terminal. Utilise de préférence Python 3.11 arm64 natif (Python 3.12 possible selon les roues des dépendances). Ne lance pas sous Rosetta. Si XGBoost réclame OpenMP, installe `brew install libomp` via Homebrew.

```bash
cd PredictMaint-AI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si `python3.11` n'existe pas, installe-le via `brew install python@3.11` ou choisis une installation Python compatible. Vérifie `python --version` et `python -c "import platform; print(platform.machine())"` (attendu sur M3 : arm64). Une installation allégée pour ML classique sans XGBoost, MLflow, UI ni DL est possible avec `pip install -r requirements-core.txt`.

## 3. Acquisition et exploration

```bash
python scripts/download_data.py
python -m predictmaint.eda --subset FD001
```

Sources :
- NASA Open Data : https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- Archive historique : https://data.nasa.gov/docs/legacy/CMAPSSData.zip
- Archive de secours référencée sur Zenodo : https://zenodo.org/records/15346912 (DOI 10.5281/zenodo.15346912).
- Saxena et al., *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008.

Si téléchargement bloqué, récupère manuellement CMAPSSData.zip depuis NASA ou Zenodo, puis :
```bash
python scripts/download_data.py --archive ~/Downloads/CMAPSSData.zip
```

Le script extrait les 12 fichiers attendus, sans extraire de chemins arbitraires. Il vérifie le MD5 publié pour le miroir Zenodo. Les données NASA elles-mêmes ne sont pas fournies dans cette archive.

Format : une ligne = un moteur, un cycle, 3 réglages opérationnels, 21 mesures capteurs. FD001 : une condition et un mode de dégradation ; FD002 : six conditions ; FD003 : une condition et deux modes ; FD004 : six conditions et deux modes. Commencer par FD001.

## 4. Entraînement

### Premier essai (2 modèles et quelques secondes/minutes selon machine)

```bash
python -m predictmaint.train --subset FD001 --models linear,random_forest --quick --out artifacts/quick
```

### Exécution complète (7 modèles, entraînement plus long)

```bash
python -m predictmaint.train --subset FD001 --device cpu --out artifacts
```

Le CPU est le choix par défaut. Pour tester l'accélération Apple Metal sur les modèles DL : `--device mps`. Si une opération n’est pas supportée, relance avec CPU. La durée et la mémoire varient avec les modèles et le sous-ensemble. Sur un Mac 8 Go, commencer par FD001 et un seul DL à la fois, par exemple :

```bash
python -m predictmaint.train --models lstm --epochs 5 --out artifacts/lstm_trial
```

Les paramètres se trouvent dans `configs/default.json`. Chaque dossier correspond à une expérience ; une exécution terminée n'est jamais écrasée automatiquement. Pour comparer d'autres hyperparamètres, crée des dossiers distincts et ne choisis qu'avec la validation. Le script complet implémente une configuration par architecture, pas une recherche automatique d'hyperparamètres. Les modes `--quick` diminuent le nombre d'arbres et d'époques et ne constituent pas le benchmark final.

### MLflow

Par défaut les runs sont stockés dans `mlflow.db` et leurs artefacts sur disque. Ouvre un deuxième terminal, active le venv et lance :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Interface : http://127.0.0.1:5000. Un run par modèle, paramètres, métriques et fichiers du modèle. Option `--no-mlflow` pour exécuter sans MLflow.

### Méthodologie et résultats

- Trajectoires train complètes : RUL = dernier cycle observé d'un moteur moins le cycle courant.
- Test tronqué : RUL = cycles jusqu'à la dernière observation + vrai RUL terminal fourni séparément.
- Split groupé par identifiant moteur. Les moteurs de validation sont exclus de l'apprentissage, de la normalisation et du choix des variables.
- Variables : cycle, réglages, capteurs, moyenne et écart-type glissants causaux, différences entre cycles. Ni identifiant moteur ni RUL dans les entrées.
- Les séquences DL sont des fenêtres de 30 observations, jamais à cheval sur deux moteurs. Au début, remplissage avec la première observation connue.
- Un point de troncature pseudo-aléatoire reproductible par moteur de validation. Comparaison avec les derniers cycles de chaque moteur test. Sélection exclusivement par RMSE validation. Tous les modèles utilisent la même séparation. Pas de réentraînement final sur validation.
- MAE/RMSE en cycles (plus bas = mieux), R² (plus haut = mieux), score asymétrique NASA (plus bas = mieux ; surestimer la durée de vie est davantage pénalisé). Attention, le score est une somme dépendante du nombre de moteurs.
- RUL non plafonnée en apprentissage ; prédictions négatives ramenées à zéro. SHAP explique la prédiction brute d'un arbre, avant ce clipping.
- Isolation Forest entraînée sur les observations à RUL élevée (ou le quart initial si trop peu). Les 5 % de contamination sont un paramètre, pas un taux réel de panne. Ce module n'a pas de labels d'anomalies ni de benchmark supervisé.

Fichiers produits : `manifest.json`, `benchmark.csv`, `test_predictions.csv`, `history.json`, `sample.csv`, préprocesseur et modèles. Le dossier reports contient les résultats réellement obtenus avant livraison sur FD001 en mode rapide (30 arbres RF, 40 arbres XGBoost, 1 époque DL, trois exécutions distinctes). Voir VALIDATION.md. Ces résultats ne sont pas le benchmark final à 20 époques ; les reproduire et les compléter avant de publier les chiffres dans le portfolio. Les artefacts binaires entraînés ne sont pas inclus, pour éviter les incompatibilités de versions et garder le ZIP léger.

## 5. Lancement du produit

Terminal 1 :
```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 :
```bash
source .venv/bin/activate
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

- Dashboard : http://127.0.0.1:8501
- Swagger : http://127.0.0.1:8000/docs
- Santé API : http://127.0.0.1:8000/health

Pour afficher les artefacts rapides ou une autre expérience, arrête puis relance l'API ainsi :
```bash
PREDICTMAINT_ARTIFACTS=artifacts/quick uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Le dashboard montre l'état du parc, les alertes, les courbes par moteur, le benchmark et les contributions SHAP. L'échantillon provient du jeu test observé, sans labels RUL dans les entrées. Import possible d'un CSV avec les en-têtes :
```
engine_id,cycle,setting_1,setting_2,setting_3,sensor_1,...,sensor_21
```
Remplacer les points de suspension par tous les champs. Les mesures doivent être numériques, non manquantes et issues de capteurs calibrés de manière compatible. Fournir l'historique complet disponible de chaque moteur pour les modèles DL et les variables glissantes. Les cycles sont supposés ordonnés et les fenêtres correspondent au nombre d'observations, pas aux intervalles de temps irréguliers.

API : GET /models, /sample, /benchmark, /history ; POST /predict (rows, model optionnel, timeline optionnel), POST /explain (rows, engine_id, modèle random_forest ou xgboost). Seuls les artefacts locaux de confiance doivent être chargés, car joblib désérialise du code. API locale sans authentification, non destinée à être exposée publiquement.

## 6. Docker

Une fois `artifacts/manifest.json` généré par l'entraînement local :

```bash
docker compose up --build
```

Dashboard et API aux mêmes adresses. Les artefacts sont montés en lecture seule. L'image installe PyTorch et les autres libs, elle peut être volumineuse. Le conteneur utilise CPU, pas MPS. Le build nécessite un accès internet aux registres. Le suivi MLflow reste local hors Compose. Arrêt : `docker compose down`.

## 7. Tests et mode hors ligne

```bash
python -m unittest discover -s tests -v
python -m compileall -q predictmaint api dashboard scripts tests
```

Pour essayer sans NASA, créer uniquement un jeu artificiel dédié à la validation technique :
```bash
python scripts/make_demo_data.py
python -m predictmaint.train --data data/demo --source "SYNTHETIC SMOKE TEST" --models linear,random_forest --quick --no-mlflow --out artifacts/demo
PREDICTMAINT_ARTIFACTS=artifacts/demo uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Les performances synthétiques ne doivent jamais être présentées comme des résultats C-MAPSS. Les tests couvrent le split par moteur, les labels, le caractère causal des features, les fenêtres et l'intégration entraînement/inférence/API. Les tests DL/XGBoost sont ignorés si les dépendances ne sont pas installées. Voir `reports/VALIDATION.md` pour les vérifications effectuées avant livraison.

## 8. GitHub et portfolio

```bash
git init
git branch -M main
git add .
git commit -m "Initial PredictMaint AI pipeline"
```

Créer un dépôt privé ou public sur GitHub puis suivre les commandes proposées pour le remote et le push. Le .gitignore exclut les données, modèles entraînés, bases MLflow et environnements.

Dans ton portfolio, présente ce projet comme un **prototype ML/DL de maintenance prédictive sur données simulées**. Après entraînement, ajoute : architecture, captures du dashboard, métriques réelles, comparaison validation/test, difficultés et limites. Sois prête à expliquer le split par moteur, le choix des fenêtres et la différence entre prédiction RUL et détection d'anomalies.

### Limites et prochaines étapes
- Pas de certification, d'intervalles d'incertitude, de diagnostic de panne physique ou de surveillance industrielle temps réel.
- Pour FD002/FD004, un traitement des régimes opérationnels peut améliorer les résultats. Normalisation globale entraînée sur train dans cette V1.
- Benchmarks à répéter sur plusieurs seeds ; conserver un test final indépendant pour tout choix futur.
- SHAP local uniquement sur modèles à arbres ; ni explication causale ni SHAP des réseaux DL.
- Déploiement local, sans authentification, pas de gestion d'utilisateurs ni de base de données de production.
