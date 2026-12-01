
# MedPredict AI

## AI-Powered Multiple Disease Prediction System

MedPredict AI is a full-stack Machine Learning application
that demonstrates symptom-based disease classification
using supervised learning algorithms.

The application integrates a trained Machine Learning
model with a FastAPI backend, React frontend and
SQLite database.

> Educational project only. Not intended for medical diagnosis.



## Live Demo

- Live Website: https://med-predict-ai-sage.vercel.app/
- Backend API: https://medpredict-ai-rfou.onrender.com
- API Documentation: https://medpredict-ai-rfou.onrender.com/docs

The frontend is deployed on Vercel and the backend
is deployed on Render.

Prediction history is intentionally disabled in the
public version to protect user privacy.

The backend may take some time to respond after inactivity.

This application is an educational demonstration only
and is not intended for medical diagnosis.


## Features

- Interactive dashboard
- 132 selectable symptom features
- Classification across 41 disease categories
- Top three model predictions
- Experimental model scores
- Searchable prediction history
- CSV export
- Algorithm performance comparison
- Confusion matrix and EDA visualizations
- Responsive dark-themed interface
- REST API integration

## Technology Stack

### Frontend

- React.js
- JavaScript
- HTML5
- CSS3
- Vite
- Axios
- Recharts
- Lucide React

### Backend

- Python
- FastAPI
- Uvicorn
- REST APIs

### Machine Learning

- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Joblib

### Database

- SQLite

## Dataset

Dataset: Disease Prediction Using Machine Learning

Source:
https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning

| Description | Value |
|---|---:|
| Original training records | 4920 |
| Duplicate records removed | 4616 |
| Unique records | 304 |
| Symptom features | 132 |
| Disease classes | 41 |
| Training records | 243 |
| Testing records | 61 |

## Machine Learning Algorithms

1. Logistic Regression
2. Random Forest
3. K-Nearest Neighbors
4. Naive Bayes
5. Decision Tree

## Model Performance

Four-fold stratified cross-validation results:

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 100% |
| Random Forest | 100% |
| K-Nearest Neighbors | 100% |
| Naive Bayes | 90.53% |
| Decision Tree | 72.85% |

Logistic Regression was selected for its simplicity,
computational efficiency and experimental performance.

These results are specific to the experimental dataset
and do not establish real-world clinical reliability.

## System Architecture

React Frontend
       |
       | REST API / Axios
       |
FastAPI Backend
       |
       |---- Machine Learning Model
       |
       |---- SQLite Database

## Project Methodology

1. Dataset collection
2. Data cleaning
3. Duplicate removal
4. Exploratory data analysis
5. Feature preparation
6. Stratified train-test splitting
7. Model training
8. Cross-validation
9. Model evaluation
10. Backend development
11. Frontend development
12. Application testing

## Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Prediction

![Prediction](screenshots/prediction.png)

### Prediction History

![History](screenshots/history.png)

### Model Performance

![Performance](screenshots/performance.png)

### About Project

![About](screenshots/about.png)

## Installation

### Clone the repository

```bash
git clone https://github.com/lizzan5/MedPredict-AI.git
cd MedPredict-AI
```

### Create a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

### Start the backend

```bash
python -m uvicorn backend.main:app --reload --port 8000
```

### Install frontend dependencies

Open another terminal.

```bash
cd frontend
npm ci
```

### Start the frontend

```bash
npm run dev
```

Open:

http://localhost:5173

API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Server status |
| GET | /api/stats | Project statistics |
| GET | /api/symptoms | Available symptoms |
| POST | /api/predict | Generate prediction |
| GET | /api/history | Retrieve history |
| DELETE | /api/history | Clear history |
| GET | /api/performance | Model evaluation |

## Limitations

- Small experimental dataset.
- Limited number of unique records per disease class.
- Original testing dataset contained overlapping records.
- No external clinical validation.
- Model scores are not clinical probabilities.
- Not suitable for medical diagnosis or treatment.
- Local history storage is intended for fictional data only.
- Public deployment requires additional privacy and security controls.

## Future Enhancements

- Larger and more diverse datasets
- External model validation
- Automated testing
- Docker containerization
- CI/CD integration
- Model monitoring
- Secure user authentication

## Author

Muhammed Lizzan Anees

Artificial Intelligence and Machine Learning Engineering Graduate

## Disclaimer

This project is developed for educational and research
demonstration purposes only. It must not be used as a
substitute for professional medical advice.
