import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import database  # noqa: E402
from app import MAX_FILE_SIZE, app  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # Base temporaire pour ne pas toucher à la vraie
    database.DB_PATH = tmp_path_factory.mktemp("db") / "test.db"
    with TestClient(app) as test_client:
        yield test_client


def send_image(client):
    """Envoie une image de test et retourne la réponse."""
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "green").save(buffer, "JPEG")
    return client.post("/predict", files={"file": ("f.jpg", buffer.getvalue(), "image/jpeg")})


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_model_info(client):
    assert len(client.get("/model-info").json()["classes"]) == 10


def test_predict(client):
    response = send_image(client)
    assert response.status_code == 200
    body = response.json()
    assert len(body["top3"]) == 3
    assert body["class"] == body["top3"][0]["class"]
    assert 0 <= body["confidence"] <= 1


def test_invalid_image(client):
    response = client.post("/predict", files={"file": ("f.jpg", b"not an image", "image/jpeg")})
    assert response.status_code == 400


def test_file_too_large(client):
    data = b"0" * (MAX_FILE_SIZE + 1)
    response = client.post("/predict", files={"file": ("f.jpg", data, "image/jpeg")})
    assert response.status_code == 413


def test_missing_file(client):
    assert client.post("/predict").status_code == 422


def test_history(client):
    prediction = send_image(client).json()
    history = client.get("/history").json()
    assert history[0]["id"] == prediction["id"]
    assert history[0]["class"] == prediction["class"]
    assert len(client.get("/history?limit=1").json()) == 1
    assert client.get("/history?limit=0").status_code == 422


def test_invalid_image_is_not_saved(client):
    before = len(client.get("/history").json())
    client.post("/predict", files={"file": ("f.jpg", b"not an image", "image/jpeg")})
    assert len(client.get("/history").json()) == before


def test_export(client):
    prediction = send_image(client).json()
    response = client.get("/export")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.content.decode("utf-8-sig").splitlines()
    assert lines[0] == "id;created_at;filename;class;confidence;uncertain;correct"
    assert lines[1].startswith(f"{prediction['id']};")


def test_feedback(client):
    prediction = send_image(client).json()
    response = client.post("/feedback", json={"id": prediction["id"], "correct": True})
    assert response.status_code == 200
    assert client.get("/history").json()[0]["correct"] is True


def test_feedback_errors(client):
    assert client.post("/feedback", json={"id": 999999, "correct": True}).status_code == 404
    assert client.post("/feedback", json={"id": 1}).status_code == 422
