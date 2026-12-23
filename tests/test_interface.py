"""Tests de l'interface, reliée à la vraie API avec une base temporaire."""
import sys
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import database  # noqa: E402
from app import app  # noqa: E402


@pytest.fixture
def page(tmp_path, monkeypatch):
    """Ouvre l'interface. Les requêtes HTTP sont envoyées à l'API de test."""
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as client:

        def send(method, url, timeout=None, **kwargs):
            response = client.request(method, url.replace("http://127.0.0.1:8000", ""), **kwargs)
            result = requests.Response()
            result.status_code = response.status_code
            result._content = response.content
            return result

        monkeypatch.setattr(requests, "request", send)
        yield AppTest.from_file(str(ROOT / "interface" / "main.py"), default_timeout=60).run()


def click(page, label):
    next(button for button in page.button if button.label == label).click().run()


def open_page(page, name):
    page.sidebar.radio[0].set_value(name).run()


def predict(page, filename, data):
    open_page(page, "Prédiction")
    page.file_uploader[0].upload(filename, data, "image/jpeg").run()
    click(page, "Lancer la prédiction")


def test_all_pages_open(page):
    for name in ["Accueil", "Prédiction", "Résultats", "Historique", "Modèle"]:
        open_page(page, name)
        assert not page.exception
        assert not page.error


def test_prediction_feedback_and_history(page):
    predict(page, "feuille.jpg", (ROOT / "samples" / "exemple_1.jpg").read_bytes())
    click(page, "Voir le résultat")
    assert page.title[0].value == "Résultats"
    assert not page.exception

    click(page, "✅ Correcte")
    assert "Merci" in page.info[0].value

    open_page(page, "Historique")
    table = page.dataframe[0].value
    assert table["Fichier"].tolist() == ["feuille.jpg"]
    assert table["Avis"].tolist() == ["Correcte"]


def test_invalid_image_shows_error(page):
    predict(page, "faux.jpg", b"pas une image")
    assert "image valide" in page.error[0].value
