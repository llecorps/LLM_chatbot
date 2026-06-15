"""Interface conversationnelle Streamlit pour le chatbot analytique APD."""

import os

import httpx
import pandas as pd
import plotly.io as pio
import streamlit as st

API_URL = os.environ.get("APD_API_URL", "http://127.0.0.1:8000")

EXAMPLES = [
    "Quel pays a reçu le plus d'aide en 2023 ?",
    "Compare les engagements de l'AFD et du Ministère des affaires étrangères sur le secteur éducation",
    "Quelle est la tendance des prêts en Afrique sub-saharienne depuis 2018 ?",
    "Répartition des montants versés par secteur en 2024",
    "Carte des montants versés par pays en 2023",
]

st.set_page_config(page_title="APD Analytics", page_icon="🌍", layout="wide")
st.title("🌍 Chatbot analytique — Aide Publique au Développement")
st.caption(
    "Posez une question en langage naturel : le LLM génère du code pandas, "
    "l'exécute dans une sandbox, puis rédige la réponse."
)

with st.sidebar:
    st.subheader("Backend")
    try:
        health = httpx.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"API OK — {health['rows']:,} lignes ({health['years'][0]}–{health['years'][1]})")
        st.caption(f"Modèle : `{health['model']}`\n\nServeur : `{health['llm_base_url']}`")
    except Exception:
        st.error(f"API injoignable sur {API_URL}.\n\nLancez `make api`.")

    st.subheader("Exemples")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending_question = example

if "history" not in st.session_state:
    st.session_state.history = []


def render_answer(payload: dict) -> None:
    if not payload.get("ok"):
        st.error(f"Échec après {payload.get('attempts', '?')} tentative(s) : {payload.get('error')}")
        if payload.get("code"):
            with st.expander("Dernier code essayé"):
                st.code(payload["code"], language="python")
        return

    st.markdown(payload["answer"])
    if payload.get("fig_json"):
        st.plotly_chart(pio.from_json(payload["fig_json"]), use_container_width=True)
    if payload.get("result_table"):
        st.dataframe(pd.DataFrame(payload["result_table"]), use_container_width=True)
    with st.expander("🔍 Code pandas généré et exécuté"):
        st.code(payload["code"], language="python")
        timings = payload.get("timings", {})
        if timings:
            st.caption(" · ".join(f"{k}: {v}s" for k, v in timings.items())
                       + f" · tentatives : {payload.get('attempts')}")


for entry in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        render_answer(entry["response"])

question = st.chat_input("Ex. : Quel pays a reçu le plus d'aide en 2023 ?")
if not question and "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Génération du code, exécution sandboxée, narration…"):
            try:
                response = httpx.post(
                    f"{API_URL}/ask", json={"question": question}, timeout=300
                ).json()
            except Exception as exc:
                response = {"ok": False, "error": f"Appel API impossible : {exc}", "attempts": 0}
        render_answer(response)
    st.session_state.history.append({"question": question, "response": response})
