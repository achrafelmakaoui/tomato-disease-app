"""API de prédiction des maladies de la tomate."""
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from preprocessing import prepare_bytes

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "best_model.keras"
INFO = json.loads((MODELS_DIR / "model_info.json").read_text(encoding="utf-8"))

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 Mo
CONFIDENCE_THRESHOLD = 0.60  # à ajuster sur le jeu de validation

model = None  # reste None tant que best_model.keras n'existe pas (mode démo)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Charge le modèle une seule fois, au démarrage."""
    global model
    if MODEL_PATH.exists():
        import keras

        model = keras.models.load_model(MODEL_PATH, compile=False)
        if model.output_shape[-1] != len(INFO["classes"]):
            raise RuntimeError("Le modèle et model_info.json n'ont pas le même nombre de classes.")
    yield


app = FastAPI(title="Maladies de la tomate", lifespan=lifespan)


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
    return {
        "class": best["label"],
        "confidence": confidence,
        "top3": [
            {"class": classes[i]["label"], "probability": float(probabilities[i])} for i in top
        ],
        "processing_time_ms": round((time.perf_counter() - start) * 1000, 1),
        "advice": best["advice"],
        "uncertain": confidence < CONFIDENCE_THRESHOLD,
        "demo": model is None,
    }
