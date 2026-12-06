"""Streamlit demo for the SIBI HOG-SVM API."""
from __future__ import annotations

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

try:
    from .client import predict_image
except ImportError:
    from sibi_hogsvm.demo.client import predict_image

try:
    API_BASE = st.secrets.get("API_BASE", "http://localhost:8000")
    CONFIDENCE_THRESHOLD = float(
        st.secrets.get("CONFIDENCE_THRESHOLD", "0.6")
    )
except StreamlitSecretNotFoundError:
    API_BASE = "http://localhost:8000"
    CONFIDENCE_THRESHOLD = 0.6


st.set_page_config(
    page_title="Pengenalan huruf isyarat",
    page_icon=":material/sign_language:",
)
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

col1, col2 = st.columns(2)
with col1:
    top_k = st.select_slider("Jumlah kandidat", options=[1, 2, 3, 4, 5], value=3)
with col2:
    crop = st.selectbox("Praproses", ("none", "auto"),
                        format_func=lambda value:
                        "Tanpa pemotongan" if value == "none"
                        else "Deteksi tangan otomatis")

image_bytes = source.getvalue()
with st.spinner("Memprediksi..."):
    result, error = predict_image(
        API_BASE,
        image_bytes,
        getattr(source, "name", "camera.png"),
        top_k=top_k,
        crop=crop,
    )

if error is not None:
    st.error(error.message)
    if error.code in {"CONNECTION_ERROR", "REQUEST_TIMEOUT", "MODEL_NOT_LOADED"}:
        st.caption("Periksa bahwa API sudah berjalan di alamat yang dikonfigurasi.")
    if st.button(
        "Coba lagi",
        icon=":material/refresh:",
        key="retry_prediction",
        width="stretch",
    ):
        st.rerun()
    st.stop()

top = result["top_k"]
best = top[0]
st.subheader(f":blue[Prediksi: {best['label']}]")
if result.get("hand_detected") is False:
    st.warning(
        "Tangan tidak terdeteksi jelas. Coba dekatkan tangan dan gunakan "
        "latar yang lebih polos."
    )
if best["score"] < CONFIDENCE_THRESHOLD:
    st.warning(
        "Tidak yakin, coba posisi tangan lebih dekat dan latar lebih polos."
    )
for cand in top:
    st.progress(min(cand["score"], 1.0), text=f"{cand['label']} · {cand['score']:.0%}")
