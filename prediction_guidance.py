"""Pure helper logic for waste prediction interpretation and evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal


HIGH_CONFIDENCE_THRESHOLD = 0.80
MEDIUM_CONFIDENCE_THRESHOLD = 0.55
HIGH_MARGIN_THRESHOLD = 0.20
MEDIUM_MARGIN_THRESHOLD = 0.15


@dataclass(frozen=True)
class WasteClassInfo:
    key: str
    label: str
    icon: str
    description: str
    tip: str


@dataclass(frozen=True)
class ClassEvaluationMetrics:
    precision: float
    recall: float
    f1_score: float
    support: int
    correct: int


@dataclass(frozen=True)
class EvaluationSummary:
    model_name: str
    dataset_name: str
    split_ratio: str
    seed: int
    total_images: int
    train_samples: int
    val_samples: int
    test_samples: int
    correct_predictions: int
    test_accuracy: float
    test_loss: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    per_class: dict[str, ClassEvaluationMetrics]


@dataclass(frozen=True)
class ConfidenceAssessment:
    level: Literal["high", "medium", "low"]
    badge_label: str
    badge_color: Literal["green", "blue", "orange"]
    badge_icon: str
    alert_kind: Literal["success", "info", "warning"]
    short_verdict: str
    headline: str
    statement: str


@dataclass(frozen=True)
class PredictionAnalysis:
    top_class: str
    top_info: WasteClassInfo
    top_probability: float
    second_class: str | None
    second_label: str | None
    second_probability: float
    margin: float
    selected_class_metrics: ClassEvaluationMetrics | None
    assessment: ConfidenceAssessment
    ranked_rows: list[dict[str, object]]


CLASS_INFO: dict[str, WasteClassInfo] = {
    "battery": WasteClassInfo(
        key="battery",
        label="Baterai",
        icon=":material/battery_charging_full:",
        description="Baterai bekas termasuk limbah khusus yang perlu dipisahkan dari sampah rumah tangga biasa.",
        tip="Simpan terpisah dalam wadah kering dan serahkan ke titik pengumpulan baterai atau limbah elektronik (e-waste) di daerahmu.",
    ),
    "biological": WasteClassInfo(
        key="biological",
        label="Sampah organik",
        icon=":material/compost:",
        description="Sisa bahan organik mudah terurai dan sebaiknya dipisahkan dari kemasan serta material daur ulang.",
        tip="Pisahkan dari plastik atau benda nonorganik. Olah menjadi kompos atau buang ke wadah organik jika tersedia.",
    ),
    "cardboard": WasteClassInfo(
        key="cardboard",
        label="Kardus",
        icon=":material/inventory_2:",
        description="Kardus umumnya mudah didaur ulang selama kondisinya bersih, kering, dan tidak berminyak.",
        tip="Lipat hingga pipih agar hemat ruang, jaga tetap kering, dan pisahkan dari sisa makanan atau minyak.",
    ),
    "metal": WasteClassInfo(
        key="metal",
        label="Logam",
        icon=":material/hardware:",
        description="Benda berbahan logam seperti kaleng dapat dipilah untuk didaur ulang pada fasilitas penerima logam.",
        tip="Kosongkan dan bilas wadah logam bila aman dilakukan, lalu masukkan ke jalur daur ulang anorganik/logam setempat.",
    ),
    "paper": WasteClassInfo(
        key="paper",
        label="Kertas",
        icon=":material/description:",
        description="Kertas yang bersih dan kering memiliki peluang tinggi untuk didaur ulang kembali.",
        tip="Pisahkan dari kertas yang basah atau berminyak, lalu simpan dalam kondisi kering sebelum disalurkan ke daur ulang.",
    ),
    "plastic": WasteClassInfo(
        key="plastic",
        label="Plastik",
        icon=":material/recycling:",
        description="Sampah plastik perlu dipisahkan dari sampah organik agar lebih mudah diproses sesuai jenis bahannya.",
        tip="Kosongkan dan bilas wadah plastik bila memungkinkan, lalu sesuaikan pemilahan dengan panduan fasilitas daur ulang setempat.",
    ),
}


def get_class_info(class_key: str) -> WasteClassInfo:
    """Return Indonesian metadata for a class key with a safe fallback."""
    return CLASS_INFO.get(
        class_key,
        WasteClassInfo(
            key=class_key,
            label=class_key,
            icon=":material/category:",
            description="Model menempatkan gambar ini pada kategori tersebut.",
            tip="Periksa kembali bahan benda dan ikuti panduan pemilahan di daerahmu.",
        ),
    )


def load_evaluation_metrics(metrics_path: Path) -> EvaluationSummary | None:
    """Load saved held-out test metrics from JSON, or return None if unavailable."""
    if not metrics_path.is_file():
        return None

    raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    per_class_raw = raw.get("per_class", {})
    per_class: dict[str, ClassEvaluationMetrics] = {}
    for class_key, values in per_class_raw.items():
        per_class[str(class_key)] = ClassEvaluationMetrics(
            precision=float(values["precision"]),
            recall=float(values["recall"]),
            f1_score=float(values["f1_score"]),
            support=int(values["support"]),
            correct=int(values["correct"]),
        )

    return EvaluationSummary(
        model_name=str(raw["model_name"]),
        dataset_name=str(raw["dataset_name"]),
        split_ratio=str(raw["split_ratio"]),
        seed=int(raw["seed"]),
        total_images=int(raw["total_images"]),
        train_samples=int(raw["train_samples"]),
        val_samples=int(raw["val_samples"]),
        test_samples=int(raw["test_samples"]),
        correct_predictions=int(raw["correct_predictions"]),
        test_accuracy=float(raw["test_accuracy"]),
        test_loss=float(raw["test_loss"]),
        macro_precision=float(raw["macro_precision"]),
        macro_recall=float(raw["macro_recall"]),
        macro_f1=float(raw["macro_f1"]),
        weighted_f1=float(raw["weighted_f1"]),
        per_class=per_class,
    )


def build_confidence_assessment(
    *,
    top_label: str,
    top_probability: float,
    second_label: str | None,
    second_probability: float,
    margin: float,
    evaluation: EvaluationSummary | None,
    class_metrics: ClassEvaluationMetrics | None,
) -> ConfidenceAssessment:
    """Create a clear, user-facing confidence statement backed by evaluation metrics."""
    pct = f"{top_probability:.1%}"
    margin_pct = f"{margin:.1%}"
    second_text = (
        f"**{second_label}** ({second_probability:.1%})"
        if second_label is not None
        else "kelas lainnya"
    )

    if evaluation is not None and class_metrics is not None:
        accuracy_sentence = (
            f"Sebagai acuan keandalan, model {evaluation.model_name} ini mencapai "
            f"**akurasi uji {evaluation.test_accuracy:.1%}** pada {evaluation.test_samples} foto uji "
            f"(presisi kelas **{top_label}**: **{class_metrics.precision:.1%}**, "
            f"F1-score: **{class_metrics.f1_score:.1%}**)."
        )
    elif evaluation is not None:
        accuracy_sentence = (
            f"Sebagai acuan keandalan, model {evaluation.model_name} ini mencapai "
            f"**akurasi uji {evaluation.test_accuracy:.1%}** pada {evaluation.test_samples} foto uji."
        )
    else:
        accuracy_sentence = ""

    if top_probability >= HIGH_CONFIDENCE_THRESHOLD and margin >= HIGH_MARGIN_THRESHOLD:
        statement = (
            f"Model sangat yakin (**{pct}**) bahwa objek pada foto ini termasuk kategori "
            f"**{top_label}**, unggul jauh (**+{margin_pct}**) dibanding kandidat terdekat "
            f"{second_text}. {accuracy_sentence} Hasil ini kuat dijadikan acuan untuk "
            "memilah sampah ke kategori tersebut."
        ).strip()
        return ConfidenceAssessment(
            level="high",
            badge_label="Keyakinan tinggi",
            badge_color="green",
            badge_icon=":material/verified:",
            alert_kind="success",
            short_verdict="Sangat meyakinkan",
            headline=f"Prediksi sangat meyakinkan: {top_label} ({pct})",
            statement=statement,
        )

    if top_probability >= MEDIUM_CONFIDENCE_THRESHOLD and margin >= MEDIUM_MARGIN_THRESHOLD:
        statement = (
            f"Model memperkirakan objek ini sebagai **{top_label}** dengan persentase **{pct}**, "
            f"berjarak **{margin_pct}** di atas kandidat kedua {second_text}. "
            f"{accuracy_sentence} Hasil ini cukup kuat sebagai panduan awal, namun tetap "
            "disarankan memastikan bahan benda secara langsung atau memotret lebih dekat agar "
            "lebih pasti."
        ).strip()
        return ConfidenceAssessment(
            level="medium",
            badge_label="Keyakinan sedang",
            badge_color="blue",
            badge_icon=":material/fact_check:",
            alert_kind="info",
            short_verdict="Cukup meyakinkan",
            headline=f"Prediksi cukup meyakinkan: {top_label} ({pct})",
            statement=statement,
        )

    statement = (
        f"Persentase kelas terpilih (**{top_label}**, **{pct}**) belum dominan dan masih "
        f"berdekatan dengan {second_text} (selisih **{margin_pct}**). "
        f"{accuracy_sentence} Kondisi ini biasanya terjadi jika pencahayaan kurang, foto buram, "
        "ada lebih dari satu objek, atau benda berada di luar 6 kategori sampah yang dilatih. "
        "Coba unggah ulang foto satu objek yang lebih jelas sebelum memilah."
    ).strip()
    return ConfidenceAssessment(
        level="low",
        badge_label="Keyakinan rendah",
        badge_color="orange",
        badge_icon=":material/warning:",
        alert_kind="warning",
        short_verdict="Perlu verifikasi ulang",
        headline=f"Keyakinan rendah: {top_label} ({pct})",
        statement=statement,
    )


def analyze_prediction(
    class_names: Sequence[str],
    probabilities: Sequence[float],
    evaluation: EvaluationSummary | None,
) -> PredictionAnalysis:
    """Rank class probabilities and build structured prediction analysis."""
    if not class_names or len(class_names) != len(probabilities):
        raise ValueError("Jumlah kelas harus sama dengan jumlah probabilitas keluaran model.")

    ranked = sorted(
        ((str(name), float(prob)) for name, prob in zip(class_names, probabilities)),
        key=lambda item: item[1],
        reverse=True,
    )
    top_class, top_probability = ranked[0]
    top_info = get_class_info(top_class)

    if len(ranked) > 1:
        second_class, second_probability = ranked[1]
        second_label: str | None = get_class_info(second_class).label
    else:
        second_class = None
        second_label = None
        second_probability = 0.0

    margin = top_probability - second_probability
    selected_class_metrics = (
        evaluation.per_class.get(top_class) if evaluation is not None else None
    )
    assessment = build_confidence_assessment(
        top_label=top_info.label,
        top_probability=top_probability,
        second_label=second_label,
        second_probability=second_probability,
        margin=margin,
        evaluation=evaluation,
        class_metrics=selected_class_metrics,
    )

    ranked_rows: list[dict[str, object]] = []
    for rank_idx, (class_key, prob) in enumerate(ranked, start=1):
        info = get_class_info(class_key)
        ranked_rows.append(
            {
                "Peringkat": rank_idx,
                "Kategori": info.label,
                "Persentase": prob,
                "Persen_angka": round(prob * 100.0, 1),
                "Status": "Kelas terpilih" if rank_idx == 1 else "Alternatif",
            }
        )

    return PredictionAnalysis(
        top_class=top_class,
        top_info=top_info,
        top_probability=top_probability,
        second_class=second_class,
        second_label=second_label,
        second_probability=second_probability,
        margin=margin,
        selected_class_metrics=selected_class_metrics,
        assessment=assessment,
        ranked_rows=ranked_rows,
    )
