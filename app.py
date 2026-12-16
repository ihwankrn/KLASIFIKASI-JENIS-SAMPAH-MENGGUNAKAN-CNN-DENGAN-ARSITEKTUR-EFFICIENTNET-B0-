import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "artifacts" / "model_sampah_efficientnetb0.keras"
CLASS_NAMES_PATH = PROJECT_DIR / "artifacts" / "class_names.json"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Klasifikasi Sampah")
st.title("Klasifikasi Jenis Sampah")
st.write("Unggah gambar untuk mengklasifikasikan sampah ke salah satu dari enam kelas model.")

if not MODEL_PATH.is_file() or not CLASS_NAMES_PATH.is_file():
    st.error(
        "File model belum ditemukan. Salin `model_sampah_efficientnetb0.keras` "
        "dan `class_names.json` dari Google Drive ke folder lokal "
        f"`{PROJECT_DIR / 'artifacts'}`."
    )
    st.stop()

with CLASS_NAMES_PATH.open(encoding="utf-8") as file:
    class_names = json.load(file)

if not isinstance(class_names, list) or not all(isinstance(name, str) for name in class_names):
    raise ValueError(f"Format daftar kelas tidak valid: {CLASS_NAMES_PATH}")


@st.cache_resource
def load_model() -> tf.keras.Model:
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()
uploaded_file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    try:
        with Image.open(uploaded_file) as source:
            image = source.convert("RGB")
    except UnidentifiedImageError:
        st.error("File yang diunggah bukan gambar yang dapat dibaca.")
        st.stop()

    st.image(image, caption="Gambar yang diunggah", use_container_width=True)
    resized = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    image_array = tf.keras.utils.img_to_array(resized, dtype="float32")
    probabilities = model.predict(np.expand_dims(image_array, axis=0), verbose=0)[0]

    if len(class_names) != len(probabilities):
        raise ValueError("Jumlah kelas di class_names.json tidak sesuai dengan keluaran model.")

    ranked = sorted(zip(class_names, probabilities), key=lambda item: item[1], reverse=True)
    top_class, top_probability = ranked[0]
    st.subheader(f"Prediksi: {top_class}")
    st.metric("Skor model", f"{top_probability:.1%}")
    st.bar_chart({"Probabilitas": {name: float(value) for name, value in ranked}})
