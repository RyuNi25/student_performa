from pathlib import Path
import logging
import warnings

import streamlit as st


# Model hasil evaluasi notebook, bukan model yang dilatih ulang saat aplikasi berjalan.
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "dropout_model.joblib",
    BASE_DIR / "model" / "dropout_model.joblib",
]
LOGGER = logging.getLogger(__name__)


def resolve_model_path():
    for path in MODEL_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "dropout_model.joblib tidak ditemukan. Letakkan di sebelah app.py "
        "atau di folder model/."
    )
EXPECTED_FEATURES = [
    "Previous_qualification_grade",
    "Admission_grade",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_without_evaluations",
]

# Rentang observasi pada dataset proyek, digunakan untuk memberi peringatan OOD.
OBSERVED_RANGES = {
    "Previous_qualification_grade": (95.0, 190.0),
    "Admission_grade": (95.0, 190.0),
    "Curricular_units_1st_sem_enrolled": (0, 26),
    "Curricular_units_1st_sem_approved": (0, 26),
    "Curricular_units_1st_sem_grade": (0.0, 18.875),
    "Curricular_units_1st_sem_evaluations": (0, 45),
    "Curricular_units_1st_sem_without_evaluations": (0, 12),
}

FIELD_LABELS = {
    "Previous_qualification_grade": "Nilai pendidikan sebelumnya",
    "Admission_grade": "Nilai masuk perguruan tinggi",
    "Curricular_units_1st_sem_enrolled": "Mata kuliah terdaftar",
    "Curricular_units_1st_sem_approved": "Mata kuliah lulus",
    "Curricular_units_1st_sem_grade": "Rata-rata nilai semester pertama",
    "Curricular_units_1st_sem_evaluations": "Jumlah evaluasi",
    "Curricular_units_1st_sem_without_evaluations": "Mata kuliah tanpa evaluasi",
}


@st.cache_resource
def load_model(model_path, modified_ns):
    # Impor di sini supaya masalah dependensi tampil sebagai pesan yang jelas.
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning

    # Jangan melakukan inferensi diam-diam dengan versi scikit-learn berbeda.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            artifact = joblib.load(model_path)
    except InconsistentVersionWarning as err:
        raise RuntimeError(
            f"Model disimpan menggunakan scikit-learn {err.original_sklearn_version}, "
            f"tetapi aplikasi menggunakan {err.current_sklearn_version}. "
            "Samakan versi scikit-learn pada requirements.txt dengan versi saat training."
        ) from err

    if not isinstance(artifact, dict):
        raise ValueError("Format model harus berupa dictionary hasil ekspor notebook.")
    if not {"model", "features", "model_name"}.issubset(artifact):
        raise ValueError("Artefak harus memuat model, features, dan model_name.")
    if list(artifact["features"]) != EXPECTED_FEATURES:
        raise ValueError("Urutan fitur artefak berbeda dari skema aplikasi.")
    model = artifact["model"]
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise ValueError("Artefak tidak mendukung prediksi klasifikasi.")
    if list(model.classes_) != [0, 1]:
        raise ValueError("Kelas model tidak sesuai dengan target Graduate/Dropout.")
    if artifact["model_name"] != "Gradient Boosting":
        raise ValueError("Artefak bukan Gradient Boosting hasil evaluasi proyek.")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != EXPECTED_FEATURES:
        raise ValueError("Nama fitur estimator tidak sesuai urutan fitur notebook.")
    return artifact


def validate_input(values):
    enrolled = values["Curricular_units_1st_sem_enrolled"]
    approved = values["Curricular_units_1st_sem_approved"]
    grade = values["Curricular_units_1st_sem_grade"]
    evaluations = values["Curricular_units_1st_sem_evaluations"]
    without_evaluation = values["Curricular_units_1st_sem_without_evaluations"]

    errors = []
    if approved > enrolled:
        errors.append("Jumlah mata kuliah lulus tidak boleh melebihi jumlah mata kuliah terdaftar.")
    if without_evaluation > enrolled:
        errors.append("Mata kuliah tanpa evaluasi tidak boleh melebihi jumlah mata kuliah terdaftar.")
    if approved > evaluations:
        errors.append("Jumlah mata kuliah lulus tidak boleh melebihi jumlah evaluasi.")
    if enrolled == 0 and (approved > 0 or evaluations > 0 or without_evaluation > 0 or grade > 0):
        errors.append("Jika tidak ada mata kuliah terdaftar, masukkan 0 untuk seluruh data akademik semester pertama.")
    if approved == 0 and grade > 0:
        errors.append("Jika tidak ada mata kuliah lulus, masukkan 0 untuk rata-rata nilai semester pertama.")

    outside = [
        FIELD_LABELS[name] for name, (minimum, maximum) in OBSERVED_RANGES.items()
        if not minimum <= values[name] <= maximum
    ]
    return errors, outside


def predict_student(artifact, values):
    import pandas as pd

    # DataFrame menjamin nama serta susunan fitur identik dengan notebook.
    row = pd.DataFrame([values], columns=artifact["features"])
    model = artifact["model"]
    prediction = int(model.predict(row)[0])
    positive_index = list(model.classes_).index(1)
    score = float(model.predict_proba(row)[0, positive_index])
    return prediction, score


def render_header():
    st.markdown(
        """
        <div class="hero">
            <div class="institution">Jaya Jaya Institut</div>
            <div class="hero-title">Prediksi Risiko Dropout Mahasiswa</div>
            <div class="hero-copy">Skrining akademik pada akhir semester pertama untuk mendukung identifikasi mahasiswa yang memerlukan pendampingan.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_styles():
    st.markdown(
        """
        <style>
        .block-container {max-width: 1220px; padding-top: 2rem; padding-bottom: 2.5rem;}
        [data-testid="stAppViewContainer"] {background: #f5f7fa;}
        .hero {
            background: #142e42; color: #ffffff; padding: 30px 34px;
            border-radius: 12px; margin-bottom: 8px; border-left: 5px solid #39ae9b;
        }
        .institution {font-size: 0.88rem; font-weight: 650; letter-spacing: .035em; color: #b5e5da;}
        .hero-title {font-size: clamp(1.55rem, 3vw, 2.15rem); font-weight: 700; line-height: 1.24; margin: 8px 0;}
        .hero-copy {font-size: .96rem; color: #dbe6ee; line-height: 1.6; max-width: 780px;}
        [data-testid="stVerticalBlockBorderWrapper"] {border-color: #dce3e9;}
        [data-testid="stForm"] {background: #fff; border: 1px solid #dce3e9; border-radius: 12px; padding: 22px;}
        [data-testid="stFormSubmitButton"] button {min-height: 46px; font-weight: 650; border-radius: 7px;}
        .result-panel {border: 1px solid #dce3e9; border-radius: 10px; padding: 20px; background: white;}
        .result-label {font-size: .83rem; font-weight: 600; color: #526476; margin-bottom: 5px;}
        .result-heading {font-size: 1.32rem; font-weight: 700; line-height: 1.3;}
        .risk-positive {border-left: 5px solid #b34d42; background: #fff7f5;}
        .risk-negative {border-left: 5px solid #24816d; background: #f2faf7;}
        .score-value {font-size: 2.65rem; font-weight: 700; color: #142e42; line-height: 1.2; margin: 14px 0 3px;}
        .score-caption {font-size: .84rem; color: #526476; line-height: 1.5;}
        .result-empty {border: 1px dashed #aebdc9; background: #fff; border-radius: 10px; padding: 28px 20px; color: #526476; line-height: 1.75;}
        [data-testid="stMetric"] {background: #fff; border: 1px solid #dce3e9; border-radius: 9px; padding: 14px 16px;}
        @media (max-width: 700px) {.hero {padding: 22px;} .block-container {padding-top: 1rem;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Prediksi Dropout | Jaya Jaya Institut", layout="wide")
    render_styles()
    render_header()
    st.caption("Masukkan data akademik yang telah diverifikasi. Nilai awal formulir hanya contoh dan dapat disesuaikan.")

    try:
        model_path = resolve_model_path()
        artifact = load_model(str(model_path), model_path.stat().st_mtime_ns)
    except Exception as error:
        LOGGER.exception("Gagal memuat model dropout")
        st.error(
            "Model tidak dapat dimuat. Periksa file dropout_model.joblib "
            "dan versi dependencies pada requirements.txt."
        )
        with st.expander("Detail teknis"):
            st.code(f"{type(error).__name__}: {error}", language="text")
        st.stop()

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Data akademik mahasiswa")
        with st.form("student_form", border=True):
            st.markdown("**Data saat penerimaan**")
            grade_col, admission_col = st.columns(2)
            with grade_col:
                previous_grade = st.number_input(
                    "Nilai pendidikan sebelumnya (0–200)",
                    min_value=0.0, max_value=200.0, value=133.1, step=0.1,
                    help="Previous qualification grade pada skala dataset 0–200.",
                )
            with admission_col:
                admission_grade = st.number_input(
                    "Nilai masuk (0–200)",
                    min_value=0.0, max_value=200.0, value=126.1, step=0.1,
                    help="Admission grade pada skala dataset 0–200.",
                )

            st.divider()
            st.markdown("**Performa semester pertama**")
            enrolled_col, approved_col = st.columns(2)
            with enrolled_col:
                enrolled = st.number_input(
                    "Mata kuliah terdaftar", min_value=0, max_value=100, value=6, step=1,
                    help="Jumlah curricular units yang diambil pada semester pertama.",
                )
            with approved_col:
                approved = st.number_input(
                    "Mata kuliah lulus", min_value=0, max_value=100, value=5, step=1,
                    help="Jumlah curricular units yang berhasil diluluskan.",
                )
            grade = st.number_input(
                "Rata-rata nilai semester pertama (0–20)",
                min_value=0.0, max_value=20.0, value=12.3, step=0.1,
                help="Skala asli dataset adalah 0–20, bukan skala IPK 0–4. Gunakan 0 jika tidak ada mata kuliah lulus.",
            )
            eval_col, without_col = st.columns(2)
            with eval_col:
                evaluations = st.number_input(
                    "Jumlah evaluasi", min_value=0, max_value=200, value=8, step=1,
                    help="Jumlah evaluasi akademik; dapat melebihi jumlah mata kuliah.",
                )
            with without_col:
                without_evaluation = st.number_input(
                    "Mata kuliah tanpa evaluasi", min_value=0, max_value=100, value=0, step=1,
                    help="Jumlah mata kuliah yang belum atau tidak memiliki evaluasi.",
                )

            submitted = st.form_submit_button("Analisis risiko dropout", type="primary", use_container_width=True)

        if submitted:
            values = dict(zip(EXPECTED_FEATURES, [
                previous_grade, admission_grade, enrolled, approved, grade, evaluations, without_evaluation,
            ]))
            errors, outside = validate_input(values)
            if errors:
                st.session_state["analysis_result"] = None
                for error in errors:
                    st.error(error)
            else:
                try:
                    prediction, score = predict_student(artifact, values)
                except Exception as error:
                    LOGGER.exception("Gagal menjalankan inferensi")
                    st.session_state["analysis_result"] = None
                    st.error("Prediksi gagal. Periksa format model dan kompatibilitas dependencies.")
                    with st.expander("Detail teknis prediksi"):
                        st.code(f"{type(error).__name__}: {error}", language="text")
                else:
                    st.session_state["analysis_result"] = {
                        "prediction": prediction,
                        "score": score,
                        "values": values,
                        "outside": outside,
                    }

    with right:
        st.subheader("Hasil analisis")
        result = st.session_state.get("analysis_result")
        if result is None:
            st.markdown(
                '<div class="result-empty"><strong>Belum ada hasil prediksi.</strong><br>'
                'Lengkapi data akademik dan pilih Analisis risiko dropout untuk menampilkan hasil.</div>',
                unsafe_allow_html=True,
            )
        else:
            is_dropout = result["prediction"] == 1
            score = result["score"]
            status = "Berisiko dropout" if is_dropout else "Diprediksi graduate"
            class_style = "risk-positive" if is_dropout else "risk-negative"
            st.markdown(
                f'<div class="result-panel {class_style}">'
                f'<div class="result-label">Prediksi model</div>'
                f'<div class="result-heading">{status}</div>'
                f'<div class="score-value">{score:.2%}</div>'
                f'<div class="score-caption">Skor risiko dropout dari Gradient Boosting</div></div>',
                unsafe_allow_html=True,
            )
            st.progress(score)
            st.caption("Skor model belum dikalibrasi; skor ini bukan probabilitas pasti kejadian dropout.")
            v = result["values"]
            if result["outside"]:
                st.warning("Nilai di luar rentang yang ditemukan pada dataset: " + ", ".join(result["outside"]) + ". Interpretasikan hasil dengan lebih hati-hati.")
            if v["Curricular_units_1st_sem_enrolled"] == 0:
                st.warning("Tidak ada mata kuliah terdaftar. Verifikasi kondisi akademik mahasiswa sebelum menindaklanjuti hasil.")
            enrolled_count = v["Curricular_units_1st_sem_enrolled"]
            approved_count = v["Curricular_units_1st_sem_approved"]
            rate = approved_count / enrolled_count if enrolled_count else None
            k1, k2 = st.columns(2)
            k1.metric("Mata kuliah lulus", f"{approved_count}/{enrolled_count}")
            k2.metric("Persentase kelulusan", f"{rate:.1%}" if rate is not None else "Tidak tersedia")

            st.subheader("Rekomendasi tindak lanjut")
            if is_dropout:
                st.markdown(
                    "- Jadwalkan asesmen bersama dosen pembimbing akademik.\n"
                    "- Tinjau hambatan belajar dan mata kuliah yang belum lulus.\n"
                    "- Susun rencana pendampingan berdasarkan kondisi individu dan pantau kemajuannya."
                )
            else:
                st.markdown(
                    "- Lanjutkan pemantauan performa akademik secara berkala.\n"
                    "- Pertahankan akses mahasiswa terhadap layanan pembimbingan.\n"
                    "- Lakukan asesmen ulang apabila terdapat penurunan performa atau kendala akademik."
                )
            st.caption("Hasil ini menunjukkan prediksi kelas, bukan keputusan kelulusan atau pemberhentian mahasiswa.")

    st.divider()
    st.subheader("Kinerja model")
    st.caption("Gradient Boosting dipilih melalui stratified 5-fold cross-validation dan dievaluasi pada 726 data uji.")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", "85.95%")
    b.metric("Precision dropout", "84.21%")
    c.metric("Recall dropout", "78.87%")
    d.metric("F1-score dropout", "81.45%")
    with st.expander("Metodologi dan batasan"):
        st.markdown(
            "Model menggunakan tujuh fitur hingga akhir semester pertama. "
            "Data training dan testing terdiri dari mahasiswa berstatus Dropout atau Graduate; "
            "mahasiswa Enrolled tidak digunakan sebagai label akhir. "
            "Prediksi dipilih dengan aturan klasifikasi bawaan model (ambang 0,5 untuk kelas Dropout). "
            "Evaluasi retrospektif belum membuktikan kemampuan prediksi sebelum kejadian dropout. "
            "Aplikasi hanya alat skrining pendampingan; perlu verifikasi manusia dan validasi pada kohort baru."
        )
    st.caption("Jaya Jaya Institut | Student Dropout Analysis and Prediction | Resti Ayu Anjani")


if __name__ == "__main__":
    main()
