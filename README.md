
# MedPredict AI 2.0

### AI-Powered Disease Classification and Research Platform

![Python](https://img.shields.io/badge/Python-3.12-blue)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Ensemble-orange)
![Status](https://img.shields.io/badge/Status-Deployed-success)

MedPredict AI is an end-to-end machine learning research platform designed to explore disease classification using structured symptom and patient evidence data.

The platform combines five machine learning models through a weighted soft-voting ensemble, supported by uncertainty assessment, interactive visualizations, REST APIs and a modern React interface.

> Educational research prototype trained on synthetic data. Not intended for medical diagnosis or clinical decision-making.

## Live Demonstration

- [Live Website](https://medpredict-ai-final.vercel.app/)
- [Backend API](https://medpredict-ai-v2.onrender.com/)
- [Swagger API Documentation](https://medpredict-ai-v2.onrender.com/docs)

The backend is hosted on Render's free tier and may require additional startup time after inactivity.

## Project Highlights

| Metric | Result |
|---|---:|
| Clean synthetic test accuracy | 99.7347% |
| Macro F1-score | 99.6724% |
| Macro precision | 99.7359% |
| Macro recall | 99.6355% |
| Top-3 accuracy | 100% |
| Top-5 accuracy | 100% |
| Training records | 99,266 |
| Clean validation records | 19,887 |
| Clean test records | 133,437 |
| Disease categories | 49 |
| Evidence categories | 223 |
| Encoded features | 509 |
| Ensemble components | 5 |

All performance metrics are based on synthetic DDXPlus benchmark data and do not establish real-world clinical accuracy.

## Key Features

- Five-model weighted soft-voting ensemble
- Structured symptom and evidence encoding
- Binary, categorical and multiple-choice evidence support
- Top-five disease classification scores
- Model agreement analysis
- Prediction uncertainty assessment
- Evidence sufficiency checks
- Interactive performance dashboard
- Incomplete-evidence robustness analysis
- Dataset exploration
- Public synthetic demonstration cases
- Controlled local custom simulation
- Request validation and rate limiting
- Memory-optimized model deployment
- Responsive React user interface
- FastAPI REST API documentation

## System Architecture

```mermaid
flowchart TD
    A[React Frontend] --> B[FastAPI REST API]
    B --> C[Request Validation]
    C --> D[Evidence Encoding]
    D --> E[Five-Model Ensemble]
    E --> F[Logistic Regression]
    E --> G[Tuned Logistic Regression]
    E --> H[Random Forest]
    E --> I[LightGBM]
    E --> J[Tuned LightGBM]
    F --> K[Weighted Soft Voting]
    G --> K
    H --> K
    I --> K
    J --> K
    K --> L[Uncertainty Assessment]
    L --> M[Display or Withhold Results]
    M --> A
```

## Machine Learning Pipeline

1. Dataset exploration
2. Data cleaning and duplicate removal
3. Evidence metadata analysis
4. Feature engineering
5. Sparse feature encoding
6. Label encoding
7. Individual model training
8. Hyperparameter optimization
9. Validation leakage analysis
10. Ensemble selection
11. Probability calibration experiments
12. Independent dataset split evaluation
13. Incomplete-evidence robustness testing
14. Model memory optimization
15. Backend integration and deployment

## Dataset

The project uses the DDXPlus synthetic medical research dataset.

- 49 disease categories
- 223 evidence categories
- Binary, categorical and multiple-choice evidence
- Demographic features
- Structured symptom and antecedent information

Dataset preparation includes duplicate removal, feature validation and cross-split overlap analysis.

Dataset source:

[DDXPlus Official Repository](https://github.com/mila-iqia/ddxplus)

## Models Evaluated

The following machine learning approaches were evaluated during development:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- Artificial Neural Network
- Tuned Logistic Regression
- Tuned LightGBM
- Soft-voting ensembles

## Final Ensemble

The deployed ensemble contains five components.

| Model | Weight |
|---|---:|
| Logistic Regression | 20% |
| Tuned Logistic Regression | 20% |
| Random Forest | 20% |
| LightGBM | 20% |
| Tuned LightGBM | 20% |

The final prediction scores are calculated by averaging the class probabilities from the five component models.

## Model Optimization

The original Random Forest component contained 200 trees. To support resource-constrained cloud deployment, it was optimized to 75 trees.

| Metric | Original | Optimized |
|---|---:|---:|
| Random Forest trees | 200 | 75 |
| Random Forest file size | 18.04 MiB | 6.74 MiB |
| Ensemble validation accuracy | 99.7234% | 99.7184% |
| Ensemble clean test accuracy | 99.7362% | 99.7347% |

The optimization reduced the Random Forest model file size by approximately 62.63% while maintaining comparable benchmark performance.

Local backend peak memory measurements decreased from approximately 702 MiB to 374 MiB during the optimization workflow.

Cloud memory consumption may differ from local measurements.

## Uncertainty Assessment

The platform includes a rule-based mechanism that can withhold classifications when evidence or model agreement is insufficient.

| Criterion | Threshold |
|---|---:|
| Minimum active evidence for inference | 3 |
| Minimum active evidence for displaying results | 5 |
| Minimum top model score | 60% |
| Minimum score margin | 20 percentage points |
| Minimum model agreement | 80% |
| Maximum normalized entropy | 0.50 |

These thresholds are experimental and have not been clinically validated.

## Evidence Robustness

The optimized ensemble was evaluated under simulated incomplete-evidence conditions using the clean validation dataset.

| Available Evidence Groups | Raw Accuracy | Accepted Prediction Accuracy | Coverage |
|---|---:|---:|---:|
| 3 | 57.81% | N/A | 0.00% |
| 5 | 76.58% | 96.18% | 46.15% |
| 7 | 87.13% | 97.34% | 64.06% |
| 10 | 94.65% | 98.20% | 82.77% |
| All available | 99.72% | 99.77% | 99.35% |

Accepted prediction accuracy measures performance only on results that satisfy the experimental uncertainty thresholds.

Coverage represents the proportion of evaluated records for which results are displayed.

## Application Screenshots

### 1. Dashboard

Overview of system health, model performance, dataset statistics and optimization results.

![Dashboard](screenshots/dashboard.png)

### 2. Prediction Interface

Dual-mode interface supporting predefined synthetic demonstrations and controlled local simulation.

![Prediction Interface](screenshots/prediction.png)

### 3. Ensemble Classification Result

Disease classification scores, evidence assessment and experimental uncertainty checks.

![Prediction Result](screenshots/prediction_result.png)

### 4. Model Performance

Interactive visualization of model comparisons, evaluation metrics and ensemble performance.

![Model Performance](screenshots/performance.png)

### 5. Reliability Analysis

Analysis of incomplete evidence, prediction coverage and classification reliability.

![Reliability Analysis](screenshots/reliability.png)

### 6. Dataset Explorer

Overview of the DDXPlus synthetic dataset, disease categories and structured evidence.

![Dataset Explorer](screenshots/dataset.png)

### 7. About the Project

Project architecture, technologies, research objectives and limitations.

![About](screenshots/about.png)

---


## Application Pages

### Dashboard

Displays system status, dataset statistics, model information and evaluation metrics.

### Prediction

Supports two operating modes:

- Quick Demo: predefined synthetic research cases.
- Custom Simulation: controlled local experimentation with fictional inputs.

Custom Simulation is disabled in the public deployment.

### Performance

Displays model comparisons, classification metrics and optimization results.

### Reliability

Explores incomplete-evidence performance, uncertainty and prediction coverage.

### Dataset Explorer

Provides information about disease categories, evidence types and dataset preparation.

### About

Explains the project architecture, technologies, limitations and research objectives.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Machine Learning | Scikit-learn, LightGBM, XGBoost, CatBoost |
| Data Processing | NumPy, Pandas, SciPy |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React, Vite, CSS |
| Visualization | Recharts, Matplotlib, Seaborn |
| API Communication | Axios |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |
| Backend Deployment | Render |
| Frontend Deployment | Vercel |

## Project Structure

```text
MedPredict-AI/
├── backend/
│   ├── assets_v2/
│   │   ├── models/
│   │   ├── metadata/
│   │   └── reports/
│   ├── main.py
│   ├── config_v2.py
│   ├── evidence_v2.py
│   ├── predict_v2.py
│   ├── uncertainty_v2.py
│   ├── schemas_v2.py
│   ├── routes_v2.py
│   └── simulation_security.py
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── hooks/
│   │   ├── utils/
│   │   └── styles/
│   ├── package.json
│   └── vercel.json
├── experiments/
├── dataset/
├── models/
├── notebooks/
├── visualizations/
├── requirements.txt
├── render.yaml
├── .gitignore
└── README.md
```

Large research datasets and intermediate experimental outputs are excluded from version control.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/v2/health | Model and system health |
| GET | /api/v2/evidences | Evidence catalog |
| GET | /api/v2/diseases | Supported disease categories |
| GET | /api/v2/performance | Evaluation metrics |
| GET | /api/v2/thresholds | Experimental uncertainty thresholds |
| GET | /api/v2/demo-cases | Synthetic demonstration cases |
| POST | /api/v2/demo-cases/{case_id}/predict | Run synthetic demonstration |
| GET | /api/v2/simulation/config | Simulation configuration |
| POST | /api/v2/simulation/predict | Controlled custom simulation |
| POST | /api/v2/predict | Local research prediction |

Custom prediction endpoints are restricted in the public deployment.

## Local Installation

### Prerequisites

- Python 3.12
- Node.js compatible with the project's Vite version
- npm
- Git

### 1. Clone the repository

```bash
git clone -b accuracy-upgrade https://github.com/lizzan5/MedPredict-AI.git
cd MedPredict-AI
```

### 2. Create a virtual environment

```powershell
python -m venv venv
```

### 3. Install backend dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Configure the local research environment

```powershell
$env:PUBLIC_DEMO="false"
$env:ENABLE_CUSTOM_SIMULATION="true"
$env:FRONTEND_URL="http://localhost:5173"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
```

### 5. Start the backend

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Backend URL:

http://127.0.0.1:8000

### 6. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev -- --port 5173 --strictPort
```

Frontend URL:

http://localhost:5173

## Testing

The project includes automated testing scripts for backend functionality, public demonstration restrictions and custom simulation security.

```powershell
.\venv\Scripts\python.exe -m backend.simulation_security
```

```powershell
.\venv\Scripts\python.exe -m experiments.test_simulation_api
```

The simulation API tests require the backend to be running in local simulation mode.

Frontend production build:

```bash
cd frontend
npm run build
```

## Security and Privacy

- Strict request schema validation
- Request size restrictions
- Simulation rate limiting
- Simulation concurrency restrictions
- Restricted public prediction endpoints
- Disabled public prediction history
- Environment-based configuration
- Fictional-input acknowledgement
- Sanitized simulation validation errors

The simulation rate limiter is process-local and shared across requests. These controls are intended for a research prototype rather than a production clinical system.

## Limitations

- The dataset contains synthetic patient records.
- Benchmark accuracy does not establish clinical effectiveness.
- The system supports only predefined disease categories.
- Incomplete evidence can significantly reduce classification performance.
- Missing and absent evidence are not always distinguishable.
- Model scores are not clinically validated disease probabilities.
- Probability calibration is disabled in the deployed optimized ensemble.
- Uncertainty thresholds are experimental.
- Robustness experiments use simulated evidence removal.
- External clinical validation has not been performed.

## Future Improvements

- External dataset validation
- Improved missing-evidence representation
- Explainable AI integration
- Model monitoring
- Automated CI/CD testing
- Containerized deployment
- Improved uncertainty calibration
- Additional robustness experiments

## Skills Demonstrated

- End-to-end machine learning development
- Exploratory data analysis
- Feature engineering
- Hyperparameter optimization
- Ensemble learning
- Model evaluation
- Data leakage analysis
- Uncertainty estimation
- Model memory optimization
- REST API development
- Full-stack application development
- Cloud deployment
- Software testing
- Git version control

## Author

**Anees C**

Artificial Intelligence and Machine Learning Engineering Graduate

Interested in Machine Learning Engineering, Artificial Intelligence, Data Science and Full-Stack AI Application Development.

[GitHub Profile](https://github.com/lizzan5)

## Disclaimer

MedPredict AI is an educational machine learning research project. It must not be used for medical diagnosis, treatment recommendations or clinical decision-making.
