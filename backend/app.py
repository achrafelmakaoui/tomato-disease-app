"""API de prédiction des maladies de la tomate."""
import csv
import io
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel

import database
from preprocessing import prepare_bytes

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "best_model.keras"
INFO = json.loads((MODELS_DIR / "model_info.json").read_text(encoding="utf-8"))

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 Mo
CONFIDENCE_THRESHOLD = 0.80  # choisi sur le jeu de validation

model = None  # reste None tant que best_model.keras n'existe pas (mode démo)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Prépare la base de données et charge le modèle une seule fois, au démarrage."""
    global model
    database.init_db()
    if MODEL_PATH.exists():
        import keras

        model = keras.models.load_model(MODEL_PATH, compile=False)
        if model.output_shape[-1] != len(INFO["classes"]):
            raise RuntimeError("Le modèle et model_info.json n'ont pas le même nombre de classes.")
    yield


app = FastAPI(title="Maladies de la tomate", lifespan=lifespan)


class Feedback(BaseModel):
    """Avis de l'utilisateur sur une prédiction."""

    id: int
    correct: bool


def predict_probabilities(image: np.ndarray) -> np.ndarray:
    if model is None:
        # Mode démo : probabilités FICTIVES, sans rapport avec l'image.
        return np.random.default_rng().dirichlet(np.full(len(INFO["classes"]), 0.2))
    return np.asarray(model(image[np.newaxis], training=False))[0]


@app.get("/health")
def health():
    return {"status": "ok", "demo": model is None}


@app.get("/model-info")
def model_info():
    return {**INFO, "demo": model is None}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(MAX_FILE_SIZE + 1)
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "Fichier trop volumineux (5 Mo maximum).")

    start = time.perf_counter()
    try:
        image = prepare_bytes(data)
    except Exception as error:
        raise HTTPException(400, "Le fichier n'est pas une image valide.") from error

    probabilities = predict_probabilities(image)
    top = np.argsort(probabilities)[::-1][:3]
    classes = INFO["classes"]
    best = classes[top[0]]
    confidence = float(probabilities[top[0]])
    uncertain = confidence < CONFIDENCE_THRESHOLD
    processing_time_ms = round((time.perf_counter() - start) * 1000, 1)
    prediction_id = database.save_prediction(file.filename or "", best["label"], confidence, uncertain)
    return {
        "id": prediction_id,
        "class": best["label"],
        "confidence": confidence,
        "top3": [
            {"class": classes[i]["label"], "probability": float(probabilities[i])} for i in top
        ],
        "processing_time_ms": processing_time_ms,
        "advice": best["advice"],
        "uncertain": uncertain,
        "demo": model is None,
    }


@app.get("/history")
def history(limit: int = Query(50, ge=1, le=500)):
    """Retourne les dernières prédictions."""
    return database.get_predictions(limit)


@app.get("/export")
def export():
    """Retourne tout l'historique dans un fichier CSV."""
    columns = ["id", "created_at", "filename", "class", "confidence", "uncertain", "correct"]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns, delimiter=";")
    writer.writeheader()
    writer.writerows(database.get_predictions())
    return Response(
        output.getvalue().encode("utf-8-sig"),  # les accents s'affichent bien dans Excel
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=historique.csv"},
    )


@app.post("/feedback")
def feedback(data: Feedback):
    """Enregistre si la prédiction était correcte ou non."""
    if not database.save_feedback(data.id, data.correct):
        raise HTTPException(404, "Prédiction introuvable.")
    return {"status": "ok"}
