"""API FastAPI pour la prédiction du risque de défaut de crédit."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from mangum import Mangum

from src.schemas import CreditApplication, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

ml_model: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Modèle introuvable à {MODEL_PATH}. Lance 'python src/train.py' d'abord."
        )
    ml_model["pipeline"] = joblib.load(MODEL_PATH)
    yield
    ml_model.clear()


app = FastAPI(
    title="Credit Risk API",
    description="Prédit la probabilité de défaut de crédit d'un demandeur.",
    version="1.0.0",
    lifespan=lifespan,
)


def _risk_level(probability: float) -> str:
    if probability < 0.3:
        return "faible"
    if probability < 0.6:
        return "modéré"
    return "élevé"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in ml_model}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: CreditApplication):
    pipeline = ml_model.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    input_df = pd.DataFrame([application.model_dump()])

    prediction = int(pipeline.predict(input_df)[0])
    probability = float(pipeline.predict_proba(input_df)[0][1])

    return PredictionResponse(
        loan_status=prediction,
        default_probability=round(probability, 4),
        risk_level=_risk_level(probability),
    )


# Point d'entrée AWS Lambda. Mangum traduit les événements API Gateway /
# Function URL en requêtes ASGI et gère le lifespan (chargement du modèle
# au "cold start", réutilisé tant que l'environnement d'exécution est chaud).
handler = Mangum(app, lifespan="auto")
