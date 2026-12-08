
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path

import os
import pandas as pd

from database import (
    initialize_database,
    save_prediction,
    get_history,
    clear_history
)

# V2 router
from backend.routes_v2 import router as v2_router


# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

PUBLIC_DEMO = (
    os.getenv("PUBLIC_DEMO", "false").strip().lower()
    == "true"
)

app = FastAPI(
    title="MedPredict AI API",
    description=(
        "Educational machine learning research API. "
        "Supports V1 and V2 disease classification. "
        "Not intended for medical diagnosis."
    ),
    version="2.0.0"
)


# --------------------------------------------------
# 2. CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        *[
            origin.strip()
            for origin in os.getenv(
                "FRONTEND_URL", ""
            ).split(",")
            if origin.strip()
        ],
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"]
)


# --------------------------------------------------
# 3. V1 database initialization
# --------------------------------------------------

# Skip database initialization in public demo mode.

if not PUBLIC_DEMO:
    initialize_database()


# --------------------------------------------------
# 4. Existing visualization files
# --------------------------------------------------

visualization_dir = BASE_DIR / "visualizations"

visualization_dir.mkdir(exist_ok=True)

app.mount(
    "/visualizations",
    StaticFiles(directory=visualization_dir),
    name="visualizations"
)


# --------------------------------------------------
# 5. V2 router integration
# --------------------------------------------------

app.include_router(v2_router)


# --------------------------------------------------
# 6. Existing V1 request schema
# --------------------------------------------------

class PredictionRequest(BaseModel):

    symptoms: list[str]

    save_history: bool = False


# --------------------------------------------------
# 7. Root endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "MedPredict AI API is running",
        "status": "online",
        "version": "2.0.0",
        "supported_versions": ["v1", "v2"],
        "documentation": "/docs"
    }


# --------------------------------------------------
# 8. Existing V1 statistics endpoint
# --------------------------------------------------

@app.get("/api/stats")
def get_stats():

    # Use known V1 statistics in public mode
    # without loading the original model.

    if PUBLIC_DEMO:

        return {
            "symptoms": 132,
            "diseases": 41,
            "algorithms": 5,
            "model": "Logistic Regression",
            "records": 304
        }

    # Lazy-load V1 model only when required.

    from predict import symptoms, model

    return {
        "symptoms": len(symptoms),
        "diseases": len(model.classes_),
        "algorithms": 5,
        "model": "Logistic Regression",
        "records": 304
    }


# --------------------------------------------------
# 9. Existing V1 symptoms endpoint
# --------------------------------------------------

@app.get("/api/symptoms")
def get_symptoms():

    if PUBLIC_DEMO:

        import joblib

        symptoms = joblib.load(
            BASE_DIR / "models" / "symptoms.pkl"
        )

        return {
            "symptoms": sorted(symptoms)
        }

    # Lazy-load V1 resources in local mode.

    from predict import symptoms

    return {
        "symptoms": sorted(symptoms)
    }


# --------------------------------------------------
# 10. V1 prediction endpoint with public protection
# --------------------------------------------------

@app.post("/api/predict")
def predict(request: PredictionRequest):

    # Disable unrestricted V1 predictions
    # in the public educational demonstration.

    if PUBLIC_DEMO:

        raise HTTPException(
            status_code=403,
            detail=(
                "V1 prediction is disabled in the public demo. "
                "Please use the V2 synthetic demonstration."
            )
        )

    try:

        # Lazy-load the V1 prediction engine.
        # This import runs only in local mode.

        from predict import predict_disease

        prediction, top_predictions = predict_disease(
            request.symptoms
        )

        if request.save_history and not PUBLIC_DEMO:

            save_prediction(
                request.symptoms,
                str(prediction),
                top_predictions[0]["score"]
            )

        return {
            "prediction": str(prediction),

            "top_predictions": top_predictions,

            "saved": (
                request.save_history
                and not PUBLIC_DEMO
            ),

            "disclaimer": (
                "Educational demonstration only. "
                "Not a medical diagnosis."
            )
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# --------------------------------------------------
# 11. Existing V1 history endpoint
# --------------------------------------------------

@app.get("/api/history")
def prediction_history():

    if PUBLIC_DEMO:

        raise HTTPException(
            status_code=403,
            detail=(
                "History is disabled in the public demo."
            )
        )

    records = get_history()

    return [
        {
            "id": record[0],
            "symptoms": record[1],
            "disease": record[2],
            "score": record[3],
            "timestamp": record[4]
        }
        for record in records
    ]


# --------------------------------------------------
# 12. Existing V1 delete history endpoint
# --------------------------------------------------

@app.delete("/api/history")
def delete_history():

    if PUBLIC_DEMO:

        raise HTTPException(
            status_code=403,
            detail=(
                "History is disabled in the public demo."
            )
        )

    clear_history()

    return {
        "message": "History cleared successfully"
    }


# --------------------------------------------------
# 13. Existing V1 performance endpoint
# --------------------------------------------------

@app.get("/api/performance")
def model_performance():

    path = (
        BASE_DIR
        / "models"
        / "model_comparison.csv"
    )

    if not path.exists():

        raise HTTPException(
            status_code=404,
            detail="Model comparison file not found"
        )

    df = pd.read_csv(path)

    return df.to_dict(orient="records")
