"""Interface Streamlit : elle communique avec l'API uniquement par HTTP."""
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
EXAMPLE_IMAGE = Path(__file__).resolve().parent / "assets" / "exemple.jpg"
PAGES = ["Accueil", "Prédiction", "Résultats", "Historique", "Modèle"]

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
            result["image"] = file.getvalue()  # pour afficher la photo avec le résultat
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
    confidence = f"{result['confidence']:.1%}"
    left, right = st.columns(2)
    left.image(result["image"], caption="Photo analysée", width=300)
    right.subheader(result["class"])
    right.metric("Confiance", confidence)
    right.metric("Temps de traitement", f"{result['processing_time_ms']:.0f} ms")

    if result["uncertain"]:
        st.warning(
            f"**Résultat incertain.** Le modèle hésite : la réponse la plus probable est "
            f"**{result['class']}**, avec une confiance de {confidence} seulement. "
            "Essayez une photo plus nette d'une seule feuille sur un fond uni."
        )
    else:
        st.success(
            f"Le modèle classe cette image comme **{result['class']}** avec une confiance de {confidence}. "
            "Ce résultat doit être interprété en tenant compte des limites du modèle."
        )

    st.subheader("Trois classes les plus probables")
    top3 = pd.DataFrame(result["top3"]).rename(columns={"class": "Classe", "probability": "Probabilité (%)"})
    top3["Probabilité (%)"] = (top3["Probabilité (%)"] * 100).round(1)
    for name, probability in top3.itertuples(index=False):
        st.write(f"- {name} : {probability} %")
    st.bar_chart(top3, x="Classe", y="Probabilité (%)", horizontal=True, sort=False)

    st.subheader("Conseil (à confirmer)" if result["uncertain"] else "Conseil")
    st.write(result["advice"])
    show_feedback(result)


def show_feedback(result: dict):
    """Demande à l'utilisateur si la prédiction était correcte."""
    st.subheader("Cette prédiction est-elle correcte ?")
    if result.get("feedback_sent"):
        st.info("Merci, votre avis est enregistré.")
        return
    yes, no = st.columns(2)
    correct = None
    if yes.button("✅ Correcte", width="stretch"):
        correct = True
    if no.button("❌ Incorrecte", width="stretch"):
        correct = False
    if correct is not None and call_api("POST", "/feedback", json={"id": result["id"], "correct": correct}):
        result["feedback_sent"] = True
        st.rerun()


def show_history():
    st.title("Historique")
    history = call_api("GET", "/history", params={"limit": 500})
    if history is None:
        return
    if not history:
        st.info("Aucune prédiction enregistrée.")
        return

    table = pd.DataFrame(history)
    opinions = table["correct"].dropna()
    left, middle, right = st.columns(3)
    left.metric("Prédictions", len(table))
    middle.metric("Avis reçus", len(opinions))
    right.metric("Jugées correctes", f"{opinions.astype(bool).mean():.0%}" if len(opinions) else "-")

    table["confidence"] = (table["confidence"] * 100).round(1)
    table["uncertain"] = table["uncertain"].map({True: "Oui", False: "Non"})
    table["correct"] = table["correct"].map({True: "Correcte", False: "Incorrecte"}).fillna("-")
    table = table[["created_at", "filename", "class", "confidence", "uncertain", "correct"]]
    table.columns = ["Date", "Fichier", "Classe", "Confiance (%)", "Incertain", "Avis"]
    st.dataframe(table, hide_index=True)

    try:
        export = requests.request("GET", API_URL + "/export", timeout=30)
        export.raise_for_status()
        st.download_button("Télécharger en CSV", export.content, "historique.csv", "text/csv")
    except requests.RequestException:
        st.error("Le fichier CSV n'est pas disponible.")


def show_model():
    st.title("Informations sur le modèle")
    info = call_api("GET", "/model-info")
    if info is None:
        return
    st.write(f"**Framework :** {info['framework']}")
    st.write(f"**Architecture :** {info['architecture']}")
    st.write("**Classes :** " + ", ".join(c["label"] for c in info["classes"]))
    st.subheader("Performances")
    metrics = info["metrics"]
    columns = st.columns(3)
    columns[0].metric("Exactitude (PlantVillage)", f"{metrics['accuracy']:.1%}")
    columns[1].metric("F1 macro (PlantVillage)", f"{metrics['f1_macro']:.1%}")
    columns[2].metric("Exactitude (photos réelles)", f"{metrics['accuracy_photos_reelles']:.1%}")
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
    "Historique": show_history,
    "Modèle": show_model,
}[st.session_state.page]()
