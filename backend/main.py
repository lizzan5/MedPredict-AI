
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
import os
import pandas as pd

from predict import predict_disease, symptoms, model

from database import (
    initialize_database,
    save_prediction,
    get_history,
    clear_history
)

BASE_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "false").lower() == "true"

app = FastAPI(
    title="MedPredict AI API",
    description="Educational disease classification API",
    version="1.0.0"
)

# Allow requests from React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    *[
        origin.strip()
        for origin in os.getenv("FRONTEND_URL", "").split(",")
        if origin.strip()
    ],
],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"]
)

initialize_database()

# Serve existing visualization images
visualization_dir = BASE_DIR / "visualizations"
visualization_dir.mkdir(exist_ok=True)

app.mount(
    "/visualizations",
    StaticFiles(directory=visualization_dir),
    name="visualizations"
)


# Request schema
class PredictionRequest(BaseModel):
    symptoms: list[str]
    save_history: bool = False


@app.get("/")
def home():
    return {
        "message": "MedPredict AI API is running",
        "status": "online"
    }


@app.get("/api/stats")
def get_stats():
    return {
        "symptoms": len(symptoms),
        "diseases": len(model.classes_),
        "algorithms": 5,
        "model": "Logistic Regression",
        "records": 304
    }


@app.get("/api/symptoms")
def get_symptoms():
    return {
        "symptoms": sorted(symptoms)
    }


@app.post("/api/predict")
def predict(request: PredictionRequest):

    try:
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
            "saved": request.save_history and not PUBLIC_DEMO,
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


@app.get("/api/history")
def prediction_history():
    if PUBLIC_DEMO:
       raise HTTPException(
          status_code=403,
          detail="History is disabled in the public demo."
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


@app.delete("/api/history")
def delete_history():
    if PUBLIC_DEMO:
       raise HTTPException(
          status_code=403,
          detail="History is disabled in the public demo."
       )

    clear_history()

    return {
        "message": "History cleared successfully"
    }


@app.get("/api/performance")
def model_performance():

    path = BASE_DIR / "models" / "model_comparison.csv"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Model comparison file not found"
        )

    df = pd.read_csv(path)

    return df.to_dict(orient="records")
