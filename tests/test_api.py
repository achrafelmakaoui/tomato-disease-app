import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from app import MAX_FILE_SIZE, app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_model_info(client):
    assert len(client.get("/model-info").json()["classes"]) == 10


def test_predict(client):
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "green").save(buffer, "JPEG")
    response = client.post("/predict", files={"file": ("f.jpg", buffer.getvalue(), "image/jpeg")})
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
