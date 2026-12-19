"""Enregistrement des prédictions dans une base SQLite."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "predictions.db"


def connect():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row  # accéder aux colonnes par leur nom
    return connection


def init_db():
    """Crée la table si elle n'existe pas encore."""
    with closing(connect()) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                class TEXT NOT NULL,
                confidence REAL NOT NULL,
                uncertain INTEGER NOT NULL,
                correct INTEGER
            )
            """
        )


def save_prediction(filename: str, predicted_class: str, confidence: float, uncertain: bool) -> int:
    """Enregistre une prédiction et retourne son identifiant."""
    with closing(connect()) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO predictions (created_at, filename, class, confidence, uncertain) VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(sep=" ", timespec="seconds"), filename, predicted_class, confidence, uncertain),
        )
        return cursor.lastrowid


def get_predictions(limit: int = -1) -> list[dict]:
    """Retourne les prédictions, de la plus récente à la plus ancienne (-1 : toutes)."""
    with closing(connect()) as connection:
        rows = connection.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    predictions = [dict(row) for row in rows]
    for prediction in predictions:
        prediction["uncertain"] = bool(prediction["uncertain"])
        if prediction["correct"] is not None:
            prediction["correct"] = bool(prediction["correct"])
    return predictions


def save_feedback(prediction_id: int, correct: bool) -> bool:
    """Enregistre l'avis de l'utilisateur. Retourne False si la prédiction n'existe pas."""
    with closing(connect()) as connection, connection:
        cursor = connection.execute("UPDATE predictions SET correct = ? WHERE id = ?", (correct, prediction_id))
        return cursor.rowcount == 1
