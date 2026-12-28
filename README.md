# PredictMaint AI

**End-to-end predictive maintenance platform for aircraft engine degradation | Machine Learning · Deep Learning · Explainable AI · MLOps**

PredictMaint AI estimates remaining useful life (RUL) from multivariate engine sensor histories, detects atypical behavior, and presents maintenance priorities in an interactive dashboard. It was developed as an independent AI engineering portfolio project using NASA's simulated C-MAPSS turbofan dataset.

The platform runs locally on a MacBook Air M3 with CPU inference and training. No paid cloud services or API keys are required.

> **Research prototype — V2.1.** This is not a certified aviation maintenance system. Predictions, anomaly scores and configurable alert thresholds are experimental decision-support indicators, not failure probabilities or operational recommendations.

## Dashboard

![Fleet overview: remaining useful life, maintenance priorities and inventory](docs/screenshots/fleet-overview.webp)

The example above uses the FD001 test trajectories and the validation-selected LSTM: 100 engines, 13,096 observed records, a median predicted RUL of 84.0 cycles, 11 critical alerts and 31 anomaly flags. The alert counts are model- and threshold-dependent, not confirmed faults.

<details>
<summary>Engine-level analysis</summary>

![Engine analysis and sensor telemetry](docs/screenshots/engine-analysis.webp)

</details>

<details>
<summary>ML / DL benchmark</summary>

![Model comparison dashboard](docs/screenshots/model-benchmark.webp)

</details>

<details>
<summary>Prediction errors, per-engine comparison and learning curves</summary>

![Prediction analysis](docs/screenshots/prediction-analysis.webp)

</details>

## Main capabilities

- **Fleet monitoring:** configurable critical and warning thresholds, sortable maintenance priorities, engine search, status filters and CSV/PDF export.
- **Engine diagnostics:** historical RUL estimates, raw sensor trends and Isolation Forest anomaly scores.
- **Seven regression models:** Linear Regression, Random Forest, XGBoost, LSTM, GRU, 1D CNN and Transformer.
- **Benchmarking:** MAE, RMSE, R², asymmetric NASA score, measured training time, error distributions, per-engine comparison and neural learning curves.
- **Explainable AI:** local Tree SHAP contributions for Random Forest and XGBoost.
- **Experiment tracking:** local MLflow, separate run artifacts and optional Optuna search for tree-based models.
- **Application layer:** FastAPI gateway, isolated ML and DL inference workers, Streamlit/Plotly interface and SQLite analysis snapshots.
- **Engineering:** automated unit/integration tests, GitHub Actions configuration and optional Docker Compose.

## Architecture

```mermaid
flowchart TD
    A["NASA C-MAPSS / sensor CSV"] --> B["Validation and engine-level split"]
    B --> C["Causal feature engineering and preprocessing"]
    C --> D["ML: Linear, RF, XGBoost"]
    C --> E["DL: LSTM, GRU, CNN, Transformer"]
    C --> F["Isolation Forest"]
    D --> G["Benchmark and MLflow"]
    E --> G
    D --> H["ML inference worker"]
    E --> I["DL inference worker"]
    F --> H
    F --> I
    H --> J["FastAPI gateway"]
    I --> J
    H --> K["Tree SHAP"]
    K --> J
    J --> L["Streamlit dashboard"]
    J --> M["SQLite snapshots"]
    G --> N["Run artifacts and metrics"]
```

The V2 gateway routes inference to independent processes. This avoids loading XGBoost and PyTorch into the same inference process, an arrangement adopted after a native crash was observed in the combined Mac test process. The exact native cause was not isolated.

## Data and methodology

| Property | FD001 experiment |
| --- | --- |
| Data source | NASA C-MAPSS, simulated turbofan degradation |
| Full training trajectories | 100 engines, 20,631 observations |
| Model fitting / validation | 80 / 20 engines |
| Independent test trajectories | 100 engines, 13,096 observed records |
| Inputs | Cycle, 3 operating settings, 21 sensor channels; derived causal features |
| Neural sequence length | 30 observations |
| Model selection | Minimum validation RMSE |

The RUL target is the number of remaining cycles. Complete training trajectories are labeled from their terminal cycles. Truncated test trajectories use the supplied terminal RUL ground truth. A reproducible pseudo-truncation point is used for each validation engine; evaluation on test uses the last observed cycle of each engine.

- Engine IDs are used for grouping, not as predictors.
- Normalization and feature selection are fitted on training engines only.
- Rolling statistics and differences use observed history only. Neural sequence windows never cross engine boundaries.
- Training uses uncapped RUL; negative predicted RUL is clipped to zero.
- The four neural architectures use a maximum of 20 epochs with early stopping (patience 4). Early stopping can end training before 20 epochs.
- Test metrics are reported after model selection and do not determine the validation-selected model.

Sources: [NASA C-MAPSS data catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), [C-MAPSS archive mirror](https://zenodo.org/records/15346912), and Saxena et al., *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008.

## Experimental results

Reported from the standard FD001 training runs performed locally on 28 December 2026, as displayed in the actual dashboard and terminal logs. These are not synthetic smoke-test results. Values are rounded; both model families were trained separately under the project's common evaluation protocol.

| Model | Validation RMSE ↓ | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ | Test NASA score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| LSTM | **18.671** | 32.774 | 23.767 | 0.378 | 622752.903 |
| Transformer | 19.266 | 29.639 | 22.404 | 0.491 | 7686.141 |
| XGBoost | 20.318 | **29.026** | **20.983** | **0.512** | 22111.182 |
| CNN 1D | 21.562 | 29.769 | 22.986 | 0.487 | 7733.275 |
| Random Forest | 22.214 | 29.809 | 21.387 | 0.485 | 43824.310 |
| GRU | 27.006 | 31.462 | 24.583 | 0.427 | 33559.135 |
| Linear Regression | 29.221 | 31.788 | 26.396 | 0.415 | **7417.191** |

MAE and RMSE are in cycles. R² is unitless. The NASA score penalizes RUL overestimation more heavily than underestimation and is a sum over evaluated engines.

**Interpretation:** LSTM was selected by validation RMSE, but XGBoost had the lowest observed test RMSE and MAE. Linear Regression achieved the lowest observed test NASA score. The LSTM validation-to-test gap and large NASA score motivate further generalization and error-asymmetry analysis. The test ranking is descriptive, not a reason to retrospectively select a model. Training budgets differ across architectures; results are a single experiment, not a multi-seed or state-of-the-art comparison.

## Technology stack

| Area | Tools |
| --- | --- |
| Data engineering | Python, NumPy, pandas |
| Machine learning | scikit-learn, XGBoost, Isolation Forest |
| Deep learning | PyTorch |
| Explainability | SHAP |
| MLOps | MLflow, Optuna |
| Backend | FastAPI, Uvicorn, SQLite |
| Frontend | Streamlit, Plotly |
| Reporting | ReportLab |
| Quality and deployment | unittest, GitHub Actions, Docker Compose |

## Getting started

Run the following from the repository root. Python 3.11 and a native ARM64 environment are recommended on Apple Silicon.

### 1. Install dependencies

```bash
conda create -n predictmaint python=3.11 -y
conda activate predictmaint
export PATH="$CONDA_PREFIX/bin:$PATH"
python --version
python -m pip install -r requirements-v2.txt
```

The PATH line is useful when pyenv shims take priority over Conda. If using an existing environment, skip creation.

### 2. Download and explore the dataset

```bash
python scripts/download_data.py
python -m predictmaint.eda --subset FD001
```

The script downloads and extracts the four C-MAPSS subsets. If the legacy NASA URL is unavailable, the configured Zenodo mirror is tried. An existing local C-MAPSS ZIP may also be supplied:

```bash
python scripts/download_data.py --archive /path/to/CMAPSSData.zip
```

### 3. Train the models

Keep ML and DL training in separate Python processes on macOS:

```bash
python -m predictmaint.train --subset FD001 \
  --models linear,random_forest,xgboost --out artifacts/ml

python -m predictmaint.train --subset FD001 \
  --models lstm,gru,cnn,transformer \
  --epochs 20 --device cpu --out artifacts/dl
```

Existing trained run directories are protected from overwriting. Reuse them to launch the app or specify a new output directory for new experiments. Data and model binaries are intentionally not required in Git; they are generated locally.

### 4. Launch the V2.1 application

```bash
python scripts/start_v2.py
```

| Service | Local address |
| --- | --- |
| Streamlit dashboard | http://127.0.0.1:8510 |
| FastAPI interactive documentation | http://127.0.0.1:8010/docs |
| API health | http://127.0.0.1:8010/health |
| Internal ML / DL workers | 127.0.0.1:8011 / 8012 |

Use Ctrl+C to stop the launcher. If a port is occupied, use the launcher options shown by `python scripts/start_v2.py --help`.

### 5. View MLflow experiments

In a separate activated terminal:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000.

### 6. Optional Docker deployment

After generating both artifact directories:

```bash
docker compose -f docker-compose.v2.yml up --build
```

The containers use CPU inference. Train with compatible library versions for serialized model artifacts. Docker configuration is provided; the full Docker deployment has not yet been verified on the Mac. Do not expose this unauthenticated local prototype publicly.

## Testing

Run each family separately to preserve process isolation on macOS:

```bash
python -m unittest discover -s tests -p test_pipeline.py -v
python -m unittest discover -s tests -p test_v2.py -v
python -m unittest discover -s tests -p test_optional.py -k test_xgboost -v
python -m unittest discover -s tests -p test_optional.py -k test_all_deep_architectures -v
```

Core pipeline and isolated model tests have run locally; the seven core tests passed in the shared Mac logs. The V2 regression suite (seven core tests plus five V2 tests) previously passed in the Linux development environment. Technical smoke tests on synthetic data do not establish predictive accuracy on NASA data.

The V2.1 local screenshots confirm the fleet, engine and benchmark views and API connection. SHAP computation, saved snapshot recovery, CSV/PDF exports and the V2 test suite should be checked on the Mac before declaring all user-facing functions validated.

## Repository structure

```text
PredictMaint-AI/
├── api/                  # FastAPI worker and gateway
├── dashboard/            # Streamlit applications
├── predictmaint/         # Data preparation, training, inference, tuning
├── configs/              # Model and experiment configuration
├── scripts/              # Data download and service launcher
├── tests/                # Regression and integration tests
├── docs/screenshots/     # Dashboard evidence
├── data/                 # Locally downloaded data (not tracked)
├── artifacts/            # Locally trained bundles (not tracked)
├── reports/              # Selected reproducible reports
├── .github/workflows/    # CI configuration
├── Dockerfile.v2
├── docker-compose.v2.yml
└── requirements-v2.txt
```

## Limitations and future work

- C-MAPSS contains simulated engine trajectories; actual equipment deployment would require domain validation, calibration, monitoring and safety review.
- Isolation Forest flags unusual sensor patterns without verified fault labels; anomaly flags do not prove failure.
- SHAP provides local tree-model attribution, not physical causation or neural-network explanations.
- Only FD001 standard results are reported here. FD002–FD004 need independent training and validation, especially across varying operating regimes.
- Repeat experiments across seeds, evaluate overestimation and uncertainty, and use a new held-out evaluation set for future model selection.
- Optional Optuna tuning is implemented but no optimized NASA benchmark is claimed.
- The local API has no production authentication or production deployment safeguards.

## Author

**Yousra Ameur** — AI engineering student  
[GitHub profile](https://github.com/Yousra-ai-dotcom)

Independent learning and portfolio project, focused on applied machine learning, deep learning, explainability and end-to-end model integration.
