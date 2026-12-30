import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from prediction_guidance import (
    EvaluationSummary,
    analyze_prediction,
    get_class_info,
    load_evaluation_metrics,
)


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model_sampah_efficientnetb0.keras"
CLASS_NAMES_PATH = ARTIFACTS_DIR / "class_names.json"
EVALUATION_METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"
IMG_SIZE = (224, 224)

st.set_page_config(
    page_title="PilahAI · Klasifikasi Sampah",
    page_icon=":material/recycling:",
    layout="wide",
)


@st.cache_resource
def load_model() -> tf.keras.Model:
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names() -> list[str]:
    with CLASS_NAMES_PATH.open(encoding="utf-8") as file:
        names = json.load(file)
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"Format daftar kelas tidak valid: {CLASS_NAMES_PATH}")
    return names


@st.cache_data
def get_evaluation_summary() -> EvaluationSummary | None:
    return load_evaluation_metrics(EVALUATION_METRICS_PATH)


def build_per_class_evaluation_df(
    class_names: list[str],
    evaluation: EvaluationSummary,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for class_key in class_names:
        metrics = evaluation.per_class.get(class_key)
        if metrics is None:
            continue
        info = get_class_info(class_key)
        rows.append(
            {
                "Kategori": info.label,
                "Presisi": metrics.precision,
                "Recall": metrics.recall,
                "F1-score": metrics.f1_score,
                "Benar / Uji": f"{metrics.correct} / {metrics.support}",
            }
        )
    return pd.DataFrame(rows)


def render_evaluation_details(
    class_names: list[str],
    evaluation: EvaluationSummary,
    *,
    key: str,
) -> None:
    expander = st.expander(
        f"Rincian akurasi evaluasi model ({evaluation.test_samples} foto uji)",
        icon=":material/fact_check:",
        on_change="rerun",
        key=key,
    )
    if expander.open:
        with expander:
            st.markdown(
                f"Model **{evaluation.model_name}** dievaluasi pada **{evaluation.test_samples} foto uji** "
                f"yang dipisahkan sejak awal (rasio train/val/test `{evaluation.split_ratio}`, "
                f"total **{evaluation.total_images:,} citra**, `seed={evaluation.seed}`)."
            )
            eval_df = build_per_class_evaluation_df(class_names, evaluation)
            st.dataframe(
                eval_df,
                hide_index=True,
                column_config={
                    "Kategori": st.column_config.TextColumn("Kategori sampah"),
                    "Presisi": st.column_config.ProgressColumn(
                        "Presisi",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                        help="Persentase prediksi benar saat model memilih kelas tersebut.",
                    ),
                    "Recall": st.column_config.ProgressColumn(
                        "Recall",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                        help="Persentase gambar asli kelas tersebut yang berhasil dikenali model.",
                    ),
                    "F1-score": st.column_config.NumberColumn(
                        "F1-score",
                        format="percent",
                        help="Rata-rata harmonis antara presisi dan recall.",
                    ),
                    "Benar / Uji": st.column_config.TextColumn("Benar / total uji"),
                },
                alt=(
                    f"Performa evaluasi per kelas pada {evaluation.test_samples} foto uji "
                    f"dengan akurasi keseluruhan {evaluation.test_accuracy:.1%}"
                ),
            )
            st.caption(
                f"Akurasi uji keseluruhan: {evaluation.test_accuracy:.1%} "
                f"({evaluation.correct_predictions}/{evaluation.test_samples} benar) · "
                f"Macro F1: {evaluation.macro_f1:.1%} · Test loss: {evaluation.test_loss:.4f}"
            )


if not MODEL_PATH.is_file() or not CLASS_NAMES_PATH.is_file():
    st.error(
        "File model belum ditemukan. Salin `model_sampah_efficientnetb0.keras` "
        "dan `class_names.json` dari Google Drive ke folder lokal "
        f"`{ARTIFACTS_DIR}`.",
        title="Model belum tersedia",
        icon=":material/error:",
    )
    st.stop()

class_names = load_class_names()
evaluation_metrics = get_evaluation_summary()

# Header & brand badges
with st.container(horizontal=True, vertical_alignment="center"):
    st.badge("PilahAI", icon=":material/recycling:", color="green")
    st.badge(
        f"EfficientNet-B0 · {len(class_names)} kelas",
        icon=":material/neurology:",
        color="gray",
    )
    if evaluation_metrics is not None:
        st.badge(
            f"Akurasi uji {evaluation_metrics.test_accuracy:.1%}",
            icon=":material/verified:",
            color="green",
        )

st.title("Kenali jenis sampah dengan PilahAI", anchor=False)
st.markdown(
    "Unggah satu foto sampah untuk mengetahui **kategori terpilih**, "
    "**persentase keyakinan model**, **kesimpulan keandalan hasil**, serta "
    "rekomendasi pemilahannya."
)

model = load_model()

st.subheader("Mulai analisis foto", icon=":material/photo_camera:", anchor=False)
uploaded_file = st.file_uploader(
    "Unggah foto sampah",
    type=["jpg", "jpeg", "png", "webp"],
    key="waste_image_uploader",
    help="Gunakan foto satu objek sampah yang terlihat utuh dengan pencahayaan cukup.",
)
st.caption(
    "Format JPG, JPEG, PNG, atau WEBP · Satu gambar per analisis · "
    "Foto diubah ukurannya otomatis ke 224 × 224 piksel sebelum diprediksi."
)

if uploaded_file is None:
    if evaluation_metrics is not None:
        st.subheader("Keandalan model pada data uji", icon=":material/verified:", anchor=False)
        acc_col, f1_col, scope_col = st.columns(3)
        acc_col.metric(
            "Akurasi uji model",
            f"{evaluation_metrics.test_accuracy:.1%}",
            delta=f"{evaluation_metrics.correct_predictions}/{evaluation_metrics.test_samples} foto uji benar",
            delta_color="green",
            delta_arrow="off",
            icon=":material/verified:",
            border=True,
            height="stretch",
            help="Persentase prediksi benar pada data uji terpisah yang tidak pernah dipakai saat pelatihan.",
        )
        f1_col.metric(
            "Macro F1-score",
            f"{evaluation_metrics.macro_f1:.1%}",
            delta=f"Presisi {evaluation_metrics.macro_precision:.1%} · Recall {evaluation_metrics.macro_recall:.1%}",
            delta_color="off",
            delta_arrow="off",
            icon=":material/analytics:",
            border=True,
            height="stretch",
            help="Rata-rata keseimbangan presisi dan recall pada seluruh 6 kategori sampah.",
        )
        scope_col.metric(
            "Cakupan klasifikasi",
            f"{len(class_names)} kategori",
            delta=f"Total dataset {evaluation_metrics.total_images:,} citra",
            delta_color="off",
            delta_arrow="off",
            icon=":material/category:",
            border=True,
            height="stretch",
            help="Model dilatih dengan pembagian data stratified 70% latih, 15% validasi, dan 15% uji.",
        )

    with st.container(border=True):
        st.markdown("**Enam kategori sampah yang dikenali**")
        with st.container(horizontal=True):
            for name in class_names:
                info = get_class_info(name)
                st.badge(info.label, icon=info.icon, color="gray")

    if evaluation_metrics is not None:
        render_evaluation_details(
            class_names,
            evaluation_metrics,
            key="landing_evaluation_details",
        )

    with st.expander("Tentang cara kerja dan batasan model", icon=":material/info:"):
        st.markdown(
            "Model **EfficientNet-B0** ini dilatih menggunakan *transfer learning* untuk mengenali "
            "enam kategori sampah di atas. Setelah foto diunggah, aplikasi menampilkan "
            "**persentase kelas terpilih**, **selisih terhadap kelas kedua**, **akurasi uji model**, "
            "serta **kesimpulan tingkat keyakinan** agar kamu tahu seberapa kuat hasil prediksi tersebut."
        )
        st.markdown(
            "Jika benda di foto berada di luar enam kategori tersebut, terlalu gelap, atau memuat banyak "
            "benda sekaligus, model tetap akan memilih salah satu kelas—perhatikan indikator "
            "**tingkat keyakinan** dan pastikan kondisi objek sebelum memilah."
        )
else:
    try:
        with Image.open(uploaded_file) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error(
            "File tidak dapat dibaca sebagai gambar. Coba unggah file JPG, JPEG, PNG, atau WEBP yang valid.",
            title="Gambar tidak valid",
            icon=":material/error:",
        )
        st.stop()

    resized = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    image_array = tf.keras.utils.img_to_array(resized, dtype="float32")
    raw_probabilities = model.predict(np.expand_dims(image_array, axis=0), verbose=0)[0]
    probabilities = [float(p) for p in raw_probabilities]

    analysis = analyze_prediction(class_names, probabilities, evaluation_metrics)
    assessment = analysis.assessment
    top_info = analysis.top_info

    preview_col, result_col = st.columns([0.85, 1.15], gap="large")

    with preview_col:
        with st.container(border=True):
            st.markdown("**Foto yang dianalisis**")
            st.image(
                image,
                width="stretch",
                alt=(
                    f"Foto sampah yang diunggah pengguna, diprediksi sebagai "
                    f"{top_info.label} dengan keyakinan {analysis.top_probability:.1%}"
                ),
            )
            st.caption(
                f"Resolusi asli: {image.width} × {image.height} px · "
                f"Input model: {IMG_SIZE[0]} × {IMG_SIZE[1]} px"
            )

    with result_col:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(
                    assessment.badge_label,
                    icon=assessment.badge_icon,
                    color=assessment.badge_color,
                )
                st.badge(
                    f"Kelas terpilih · {analysis.top_probability:.1%}",
                    icon=top_info.icon,
                    color="primary",
                )

            st.subheader(
                f"{top_info.label} — {analysis.top_probability:.1%}",
                icon=top_info.icon,
                anchor=False,
            )
            st.markdown(top_info.description)
            st.progress(
                float(np.clip(analysis.top_probability, 0.0, 1.0)),
                text=(
                    f"Persentase keyakinan kelas terpilih (**{top_info.label}**): "
                    f"**{analysis.top_probability:.1%}**"
                ),
            )

        if assessment.alert_kind == "success":
            st.success(
                assessment.statement,
                title=assessment.headline,
                icon=assessment.badge_icon,
            )
        elif assessment.alert_kind == "info":
            st.info(
                assessment.statement,
                title=assessment.headline,
                icon=assessment.badge_icon,
            )
        else:
            st.warning(
                assessment.statement,
                title=assessment.headline,
                icon=assessment.badge_icon,
            )

        kpi_cols = st.columns(3 if evaluation_metrics is not None else 2)
        kpi_cols[0].metric(
            "Persentase kelas terpilih",
            f"{analysis.top_probability:.1%}",
            delta=assessment.short_verdict,
            delta_color=assessment.badge_color,
            delta_arrow="off",
            icon=":material/percent:",
            border=True,
            height="stretch",
            help="Probabilitas softmax model untuk kategori sampah yang terpilih pada foto ini.",
        )

        second_caption = (
            f"vs {analysis.second_label} ({analysis.second_probability:.1%})"
            if analysis.second_label is not None
            else "Tidak ada kelas pembanding"
        )
        kpi_cols[1].metric(
            "Unggul dari kelas #2",
            f"+{analysis.margin:.1%}",
            delta=second_caption,
            delta_color="off",
            delta_arrow="off",
            icon=":material/compare_arrows:",
            border=True,
            height="stretch",
            help="Selisih persentase antara kelas terpilih dan kandidat kedua. Semakin besar, semakin tegas prediksi model.",
        )

        if evaluation_metrics is not None:
            class_delta = (
                f"Presisi {top_info.label}: {analysis.selected_class_metrics.precision:.1%}"
                if analysis.selected_class_metrics is not None
                else f"Macro F1: {evaluation_metrics.macro_f1:.1%}"
            )
            kpi_cols[2].metric(
                "Akurasi uji model",
                f"{evaluation_metrics.test_accuracy:.1%}",
                delta=class_delta,
                delta_color="off",
                delta_arrow="off",
                icon=":material/verified:",
                border=True,
                height="stretch",
                help=(
                    f"Akurasi model pada {evaluation_metrics.test_samples} foto uji "
                    f"({evaluation_metrics.correct_predictions} benar). "
                    "Presisi menunjukkan ketepatan saat model memilih kategori ini."
                ),
            )

        with st.container(border=True):
            st.markdown(":material/eco: **Saran pemilahan**")
            st.markdown(top_info.tip)

    st.subheader(
        "Distribusi persentase seluruh kelas",
        icon=":material/bar_chart:",
        anchor=False,
    )
    st.caption(
        "Perbandingan probabilitas prediksi model pada keenam kategori sampah "
        "(diurutkan dari persentase tertinggi, total 100%)."
    )

    ranked_df = pd.DataFrame(analysis.ranked_rows)
    chart_df = ranked_df[["Kategori", "Persentase"]].copy()

    chart_col, table_col = st.columns([1.2, 1.0], gap="large")
    with chart_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Grafik persentase per kategori**")
            st.echarts_chart(
                {
                    "dataset": {"source": chart_df},
                    "tooltip": {
                        "trigger": "axis",
                        "axisPointer": {"type": "shadow"},
                        "valueFormatter": "percent",
                    },
                    "grid": {"left": 12, "right": 56, "top": 12, "bottom": 12, "containLabel": True},
                    "xAxis": {
                        "type": "value",
                        "min": 0,
                        "max": 1,
                        "axisLabel": {"formatter": "percent"},
                    },
                    "yAxis": {
                        "type": "category",
                        "inverse": True,
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Persentase prediksi",
                            "encode": {"x": "Persentase", "y": "Kategori"},
                            "label": {
                                "show": True,
                                "position": "right",
                                "formatter": "percent",
                            },
                        }
                    ],
                },
                height=250,
                alt=(
                    f"Persentase prediksi 6 kelas sampah, tertinggi "
                    f"{top_info.label} sebesar {analysis.top_probability:.1%}"
                ),
            )

    with table_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Rincian peringkat dan persentase**")
            st.dataframe(
                ranked_df[["Peringkat", "Kategori", "Persentase", "Status"]],
                hide_index=True,
                column_config={
                    "Peringkat": st.column_config.NumberColumn("#", format="%d", width="small"),
                    "Kategori": st.column_config.TextColumn("Kategori sampah"),
                    "Persentase": st.column_config.ProgressColumn(
                        "Persentase",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                    ),
                    "Status": st.column_config.TextColumn("Status"),
                },
                alt=(
                    f"Peringkat persentase 6 kelas sampah dengan "
                    f"{top_info.label} ({analysis.top_probability:.1%}) sebagai kelas terpilih"
                ),
            )

    if evaluation_metrics is not None:
        render_evaluation_details(
            class_names,
            evaluation_metrics,
            key="result_evaluation_details",
        )

    with st.expander(
        "Bagaimana membaca persentase keyakinan dan akurasi model?",
        icon=":material/help:",
    ):
        st.markdown(
            "- **Persentase kelas terpilih** menunjukkan besarnya probabilitas softmax model untuk "
            f"foto yang baru kamu unggah (saat ini **{top_info.label}: {analysis.top_probability:.1%}**).\n"
            "- **Akurasi uji model** menunjukkan performa model secara keseluruhan saat diuji pada "
            "foto-foto terpisah yang belum pernah dilihat saat pelatihan.\n"
            "- **Kriteria tingkat keyakinan:**\n"
            "  - **Keyakinan tinggi:** persentase kelas terpilih ≥ 80% dan unggul ≥ 20% dari kelas #2.\n"
            "  - **Keyakinan sedang:** persentase kelas terpilih ≥ 55% dan unggul ≥ 15% dari kelas #2.\n"
            "  - **Keyakinan rendah:** di bawah ambang tersebut—disarankan memotret ulang satu objek "
            "dengan pencahayaan lebih jelas."
        )
