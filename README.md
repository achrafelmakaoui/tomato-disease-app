# Maladies de la tomate

Application qui identifie une maladie probable à partir de la photo d'une feuille de tomate.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r backend/requirements.txt
```

## Lancement

Dans deux terminaux, depuis la racine du projet :

```bash
uvicorn app:app --app-dir backend --port 8000
streamlit run interface/main.py
```

Documentation de l'API : http://127.0.0.1:8000/docs

## Routes de l'API

| Route | Rôle |
|---|---|
| `GET /health` | Vérifier que l'API fonctionne |
| `GET /model-info` | Informations sur le modèle |
| `POST /predict` | Prédire la maladie à partir d'une image |
| `GET /history?limit=50` | Dernières prédictions |
| `GET /export` | Historique complet en CSV |
| `POST /feedback` | Avis de l'utilisateur : `{"id": 1, "correct": true}` |

Les prédictions sont enregistrées dans `backend/predictions.db` (SQLite). Les photos ne sont pas conservées.

Sans `models/best_model.keras`, l'API fonctionne en **mode démo** avec des résultats fictifs.

## Tests

```bash
python -m pytest tests
```
