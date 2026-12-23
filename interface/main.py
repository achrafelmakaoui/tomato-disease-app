"""Interface Streamlit : elle communique avec l'API uniquement par HTTP."""
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
EXAMPLE_IMAGE = Path(__file__).resolve().parent / "assets" / "exemple.jpg"
PAGES = ["Accueil", "Prédiction", "Résultats", "Modèle"]

st.set_page_config(page_title="Maladies de la tomate", page_icon="🍅")


def call_api(method: str, path: str, **kwargs):
    """Appelle l'API et affiche un message clair en cas d'erreur."""
    try:
        response = requests.request(method, API_URL + path, timeout=30, **kwargs)
        if response.ok:
            return response.json()
        detail = response.json().get("detail", "Erreur inconnue.")
        st.error(detail if isinstance(detail, str) else "Requête invalide.")
    except requests.ConnectionError:
        st.error("API injoignable. Vérifiez qu'elle est démarrée sur le port 8000.")
    except (requests.RequestException, ValueError):
        st.error("L'API n'a pas répondu correctement.")
    return None


def go_to(page: str):
    st.session_state.page = page


def show_home():
    st.title("🍅 Maladies de la tomate")
    st.write(
        "Certaines maladies de la tomate se ressemblent et sont difficiles à reconnaître. "
        "Déposez la photo d'une feuille pour obtenir la maladie probable, "
        "le niveau de confiance et un conseil."
    )
    left, right = st.columns(2)
    left.image(str(EXAMPLE_IMAGE), caption="Exemple : feuille atteinte de mildiou", width=300)
    right.subheader("Pour un bon résultat")
    right.write("- Une seule feuille par photo")
    right.write("- Un fond uni, sans autres plantes")
    right.write("- Une photo nette et bien éclairée")
    right.button("Commencer", type="primary", on_click=go_to, args=("Prédiction",))
    st.caption("Prototype pédagogique : il ne remplace pas l'avis d'un spécialiste.")


def show_prediction():
    st.title("Prédiction")
    file = st.file_uploader("Photo de la feuille", type=["jpg", "jpeg", "png"])
    if file is None:
        return
    try:
        st.image(file, width=300)
    except Exception:
        st.warning("Aperçu impossible pour ce fichier.")
    if st.button("Lancer la prédiction", type="primary"):
        with st.spinner("Analyse en cours..."):
            files = {"file": (file.name, file.getvalue(), file.type)}
            result = call_api("POST", "/predict", files=files)
        if result:
            st.session_state.result = result
            st.success("Analyse terminée.")
            st.button("Voir le résultat", on_click=go_to, args=("Résultats",))


def show_results():
    st.title("Résultats")
    result = st.session_state.get("result")
    if result is None:
        st.info("Aucune prédiction pour le moment.")
        return
    if result["demo"]:
        st.warning("Mode démo : ce résultat est fictif, le modèle n'est pas encore installé.")
    if result["uncertain"]:
        st.warning("Résultat incertain : essayez une photo plus nette d'une seule feuille.")
    left, right = st.columns(2)
    left.metric("Confiance", f"{result['confidence']:.0%}")
    right.metric("Temps de traitement", f"{result['processing_time_ms']} ms")
    st.write(
        f"Le modèle classe cette image comme **{result['class']}** avec une confiance de "
        f"{result['confidence']:.0%}. Ce résultat doit être interprété en tenant compte "
        "des limites du modèle."
    )
    st.subheader("Trois classes les plus probables")
    st.bar_chart(pd.DataFrame(result["top3"]).set_index("class"), horizontal=True)
    st.subheader("Conseil")
    st.write(result["advice"])


def show_model():
    st.title("Informations sur le modèle")
    info = call_api("GET", "/model-info")
    if info is None:
        return
    st.write(f"**Framework :** {info['framework']}")
    st.write(f"**Architecture :** {info['architecture']}")
    st.write("**Classes :** " + ", ".join(c["label"] for c in info["classes"]))
    st.write("**Métriques :**", info["metrics"] or "à compléter après l'entraînement")
    st.write("**Limites :**")
    for limit in info["limits"]:
        st.write(f"- {limit}")
    st.subheader("Sources des conseils")
    for item in info["classes"]:
        st.write(f"- {item['label']} : [{item['source']}]({item['source_url']})")
    st.info("Les prédictions sont produites par une intelligence artificielle.")


st.sidebar.radio("Navigation", PAGES, key="page")
{
    "Accueil": show_home,
    "Prédiction": show_prediction,
    "Résultats": show_results,
    "Modèle": show_model,
}[st.session_state.page]()
