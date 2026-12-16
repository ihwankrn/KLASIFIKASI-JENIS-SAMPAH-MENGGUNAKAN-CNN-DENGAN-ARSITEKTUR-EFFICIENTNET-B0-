import html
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

CLASS_INFO = {
    "battery": {
        "label": "Baterai",
        "description": "Baterai bekas perlu dipisahkan dari sampah rumah tangga biasa.",
        "tip": "Simpan terpisah dan serahkan ke titik pengumpulan baterai atau limbah elektronik di daerahmu.",
    },
    "biological": {
        "label": "Sampah organik",
        "description": "Sisa bahan organik dapat dipilah terpisah dari kemasan dan material daur ulang.",
        "tip": "Kosongkan dari plastik atau benda nonorganik. Komposkan jika fasilitas dan kondisinya memungkinkan.",
    },
    "cardboard": {
        "label": "Kardus",
        "description": "Kardus umumnya lebih mudah didaur ulang saat bersih dan tidak basah.",
        "tip": "Lipat agar ringkas, jaga tetap kering, dan pisahkan dari sisa makanan atau minyak.",
    },
    "metal": {
        "label": "Logam",
        "description": "Benda berbahan logam dapat dipilah untuk dibawa ke fasilitas daur ulang yang menerima jenisnya.",
        "tip": "Kosongkan dan bersihkan wadah bila aman dilakukan. Ikuti panduan pemilahan setempat.",
    },
    "paper": {
        "label": "Kertas",
        "description": "Kertas bersih dan kering biasanya lebih mudah diproses untuk didaur ulang.",
        "tip": "Pisahkan dari kertas berminyak atau basah, lalu jaga tetap kering.",
    },
    "plastic": {
        "label": "Plastik",
        "description": "Jenis plastik yang berbeda dapat memiliki aturan penerimaan daur ulang yang berbeda.",
        "tip": "Kosongkan dan bilas bila memungkinkan, lalu periksa tanda bahan serta panduan fasilitas setempat.",
    },
}

st.set_page_config(
    page_title="PilahAI · Klasifikasi Sampah",
    page_icon="♻️",
    layout="wide",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { --ink: #172b26; --muted: #64746d; --green: #16835d; --mint: #e8f5ee; }
      [data-testid="stAppViewContainer"] { background: #f5f8f6; }
      [data-testid="stHeader"] { background: rgba(245,248,246,.92); }
      .block-container { max-width: 1160px; padding-top: 1.8rem; padding-bottom: 4rem; }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .brand-row { display:flex; align-items:center; gap:.7rem; color:var(--ink); font-weight:700; letter-spacing:-.02em; }
      .brand-icon { display:grid; place-items:center; width:2.35rem; height:2.35rem; border-radius:.8rem; background:#dff2e7; font-size:1.25rem; }
      .brand-name { font-family:'Manrope',sans-serif; font-size:1.05rem; }
      .brand-tag { margin-left:auto; padding:.38rem .72rem; border:1px solid #dfe9e3; border-radius:999px; background:#fff; color:#567267; font-size:.75rem; font-weight:600; }
      .hero { padding:2.8rem 0 1.8rem; }
      .eyebrow { color:var(--green); font-size:.75rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }
      .hero-title { margin:.55rem 0 .65rem; color:var(--ink); font-family:'Manrope',sans-serif; font-size:clamp(2rem,4vw,3.35rem); font-weight:800; letter-spacing:-.055em; line-height:1.08; }
      .hero-title span { color:var(--green); }
      .hero-copy { max-width:650px; color:var(--muted); font-size:1.03rem; line-height:1.7; }
      .section-label { margin:0 0 .5rem; color:#789087; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
      .upload-note { margin:.45rem 0 0; color:#74837d; font-size:.83rem; }
      [data-testid="stFileUploaderDropzone"] { border:1px dashed #a9c5b6; border-radius:1rem; background:#fff; }
      [data-testid="stFileUploaderDropzone"]:hover { border-color:var(--green); background:#fbfefc; }
      .result-card { padding:1.25rem 1.35rem; border:1px solid #e3ebe6; border-radius:1.15rem; background:#fff; box-shadow:0 8px 26px rgba(24,62,43,.045); }
      .result-kicker { color:#718279; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
      .result-name { margin:.38rem 0 .4rem; color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.9rem; font-weight:800; letter-spacing:-.04em; }
      .result-description { margin:0; color:var(--muted); font-size:.94rem; line-height:1.6; }
      .tip-card { padding:1rem 1.1rem; border:1px solid #d8ecdf; border-radius:1rem; background:#eff8f2; color:#315344; line-height:1.6; }
      .tip-title { margin-bottom:.25rem; color:#16835d; font-size:.72rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
      .subtle-card { padding:1rem 1.1rem; border:1px solid #e3ebe6; border-radius:1rem; background:#fff; color:#596a62; font-size:.9rem; line-height:1.65; }
      div[data-testid="stMetric"] { padding:.85rem 1rem; border:1px solid #e3ebe6; border-radius:.9rem; background:#fff; }
      div[data-testid="stMetricLabel"] { color:#718279; }
      hr { border-color:#e4ece7; }
      @media (max-width: 700px) {
        .hero { padding-top:2rem; }
        .brand-tag { display:none; }
      }
    </style>
    <div class="brand-row">
      <div class="brand-icon">♻️</div>
      <div class="brand-name">PilahAI</div>
      <div class="brand-tag">KLASIFIKASI CITRA · EFFICIENTNET-B0</div>
    </div>
    <section class="hero">
      <div class="eyebrow">Pilah lebih bijak</div>
      <div class="hero-title">Kenali jenis sampah<span>.</span></div>
      <div class="hero-copy">
        Unggah satu foto dan lihat kelas yang paling sesuai menurut model.
        Gunakan hasilnya sebagai panduan awal sebelum memilah.
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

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
st.markdown('<div class="section-label">Mulai analisis</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Unggah foto sampah",
    type=["jpg", "jpeg", "png", "webp"],
    help="Gunakan foto yang jelas, objek terlihat utuh, dan pencahayaan cukup.",
)
st.markdown(
    '<div class="upload-note">Format JPG, JPEG, PNG, atau WEBP · Satu gambar per analisis</div>',
    unsafe_allow_html=True,
)

if uploaded_file is None:
    st.markdown("---")
    st.markdown(
        """
        <div class="subtle-card">
          <strong>Enam kelas yang dikenali</strong><br>
          Baterai · Sampah organik · Kardus · Logam · Kertas · Plastik
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Tentang hasil dan batasan model"):
        st.write(
            "Model EfficientNet-B0 ini dilatih untuk enam kelas di atas. "
            "Benda di luar kelas tersebut tetap dapat diprediksi sebagai salah satu kelas yang tersedia."
        )
        st.write(
            "Skor yang ditampilkan berasal dari keluaran model, bukan probabilitas yang dijamin terkalibrasi "
            "dan bukan jaminan bahwa prediksi benar. Periksa kondisi benda dan aturan pemilahan di daerahmu."
        )
else:
    try:
        with Image.open(uploaded_file) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("File tidak dapat dibaca sebagai gambar. Coba unggah JPG, PNG, atau WEBP yang valid.")
        st.stop()

    resized = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    image_array = tf.keras.utils.img_to_array(resized, dtype="float32")
    probabilities = model.predict(np.expand_dims(image_array, axis=0), verbose=0)[0]

    if len(class_names) != len(probabilities):
        raise ValueError("Jumlah kelas di class_names.json tidak sesuai dengan keluaran model.")

    ranked = sorted(
        zip(class_names, probabilities),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    top_class, top_probability = ranked[0]
    second_probability = float(ranked[1][1]) if len(ranked) > 1 else 0.0
    margin = float(top_probability) - second_probability
    info = CLASS_INFO.get(
        top_class,
        {
            "label": top_class,
            "description": "Model menempatkan gambar ini pada kelas tersebut.",
            "tip": "Periksa kembali bahan benda dan panduan pemilahan setempat.",
        },
    )
    label = html.escape(info["label"])
    description = html.escape(info["description"])
    tip = html.escape(info["tip"])

    st.markdown("---")
    preview_col, analysis_col = st.columns([0.92, 1.08], gap="large")
    with preview_col:
        st.markdown('<div class="section-label">Foto yang dianalisis</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.caption(f"Ukuran asli: {image.width} × {image.height} px")

    with analysis_col:
        st.markdown('<div class="section-label">Hasil analisis</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="result-card">
              <div class="result-kicker">Kandidat utama</div>
              <div class="result-name">{label}</div>
              <p class="result-description">{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        score_col, margin_col = st.columns(2)
        score_col.metric(
            "Skor model",
            f"{float(top_probability):.1%}",
            help="Nilai keluaran relatif model; bukan jaminan akurasi atau probabilitas terkalibrasi.",
        )
        margin_col.metric(
            "Selisih dari kandidat #2",
            f"{margin:.1%}",
            help="Selisih kecil berarti dua kelas teratas memiliki skor yang berdekatan.",
        )
        st.progress(
            float(np.clip(top_probability, 0.0, 1.0)),
            text="Skor relatif kandidat utama",
        )
        st.markdown(
            f"""
            <div class="tip-card">
              <div class="tip-title">Saran pemilahan umum</div>
              {tip}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Skor untuk semua kelas")
    chart_data = {
        "Skor model": {
            CLASS_INFO.get(name, {"label": name})["label"]: float(score)
            for name, score in ranked
        }
    }
    st.bar_chart(chart_data, horizontal=True, height=250)

    with st.expander("Bagaimana membaca hasil ini?"):
        st.write(
            f"Model memberi skor tertinggi kepada **{info['label']}**. "
            f"Kandidat kedua memperoleh skor {second_probability:.1%}; selisih kedua skor adalah {margin:.1%}."
        )
        st.write(
            "Skor softmax hanya menunjukkan pembagian keluaran model di antara enam kelas yang dikenal. "
            "Skor bukan ukuran kepastian yang terkalibrasi. Jika benda tidak termasuk keenam kelas, "
            "atau fotonya buram/gelap, hasil bisa keliru."
        )
        st.write(
            "Untuk foto yang lebih informatif: tampilkan satu benda dengan jelas, gunakan cahaya cukup, "
            "dan hindari latar yang ramai. Saran pemilahan di atas bersifat umum—ikuti aturan daerah setempat."
        )
