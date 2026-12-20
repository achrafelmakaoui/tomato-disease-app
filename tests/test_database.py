import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import database  # noqa: E402


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    """Utilise une base temporaire pour ne pas toucher à la vraie."""
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    database.init_db()


def test_save_and_read():
    first = database.save_prediction("a.jpg", "Mildiou", 0.95, False)
    second = database.save_prediction("b.jpg", "Plante saine", 0.55, True)
    predictions = database.get_predictions()
    assert [p["id"] for p in predictions] == [second, first]
    assert predictions[1]["class"] == "Mildiou"
    assert predictions[0]["uncertain"] is True
    assert predictions[0]["correct"] is None
    assert len(database.get_predictions(limit=1)) == 1


def test_feedback():
    prediction_id = database.save_prediction("a.jpg", "Mildiou", 0.95, False)
    assert database.save_feedback(prediction_id, False) is True
    assert database.get_predictions()[0]["correct"] is False
    assert database.save_feedback(999, True) is False
