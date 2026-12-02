"""Streamlit demo for the SIBI HOG-SVM API."""
from __future__ import annotations

import io

import requests
import streamlit as st

API_BASE = st.secrets.get("API_BASE", "http://localhost:8000")
CONFIDENCE_THRESHOLD = 0.6


def _predict(file_bytes: bytes, name: str):
    resp = requests.post(
        f"{API_BASE}/v1/predict",
        files={"file": (name, file_bytes)},
        data={"top_k": "3"},
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


st.set_page_config(page_title="SIBI/ASL HOG-SVM", page_icon="✋")
st.title("Pengenalan Huruf Isyarat")
st.caption("SIBI/ASL · HOG-SVM")
st.info(
    "Petunjuk: posisikan tangan menghadap kamera, tangan besar dan jelas di "
    "tengah bingkai, latar polos bila bisa. Huruf **J** dan **Z** belum "
    "didukung (bersifat gerakan)."
)

cam = st.camera_input("Ambil gambar", key="cam")
uploaded = st.file_uploader("atau unggah gambar", type=["jpg", "jpeg", "png"])

source = cam if cam is not None else uploaded
if source is None:
    st.stop()

image_bytes = source.getvalue()
if st.button("Coba lagi"):
    st.rerun()

try:
    with st.spinner("Memprediksi..."):
        result = _predict(image_bytes, source.name)
except (requests.ConnectionError, requests.HTTPError) as exc:
    message = "Layanan tidak tersedia."
    if hasattr(exc, "response") and exc.response is not None:
        try:
            message = exc.response.json()["error"].get("message", message)
        except Exception:
            pass
    st.error(message)
    st.button("Coba lagi", on_click=st.rerun)
    st.stop()

top = result["top_k"]
best = top[0]
st.subheader(f":blue[Prediksi: {best['label']}]")
if best["score"] < CONFIDENCE_THRESHOLD:
    st.warning(
        "Tidak yakin, coba posisi tangan lebih dekat dan latar lebih polos."
    )
for cand in top:
    st.progress(min(cand["score"], 1.0), text=f"{cand['label']} · {cand['score']:.0%}")
