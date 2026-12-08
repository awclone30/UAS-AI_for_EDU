# ============================================================
# Aplikasi Streamlit - Klasifikasi Alat Tulis Pendidikan
# CNN From Scratch vs Transfer Learning MobileNetV2
# Penyusun: Varel Evan Heriyawan (K3523073)
# ============================================================
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ------------------------------------------------------------
# 1. KONFIGURASI (harus SAMA dengan notebook training)
# ------------------------------------------------------------
IMG_SIZE = (224, 224)
CLASS_NAMES = ["gunting", "pulpen", "rautan pensil"]   # urutan label_encoded 0,1,2
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
ASSET_DIR = BASE_DIR / "assets"
MODELS = {
    "CNN From Scratch": "model_cnn",
    "Transfer Learning MobileNetV2": "model_mobilenetv2",
}
LOW_CONF = 0.60   # di bawah ini hasil dianggap kurang yakin

st.set_page_config(page_title="Klasifikasi Alat Tulis | CNN vs MobileNetV2",
                   page_icon="✏️", layout="wide")


# ------------------------------------------------------------
# 2. FUNGSI BANTU
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_models():
    """Memuat kedua model sekali saja (di-cache). Mencari .keras dulu, lalu .h5."""
    import tensorflow as tf   # import di dalam fungsi agar halaman cepat tampil
    loaded, errors = {}, {}
    for name, stem in MODELS.items():
        path = next((MODEL_DIR / f"{stem}{ext}" for ext in (".keras", ".h5")
                     if (MODEL_DIR / f"{stem}{ext}").exists()), None)
        if path is None:
            errors[name] = f"File model '{stem}.keras / .h5' tidak ditemukan di folder models/"
            continue
        try:
            loaded[name] = tf.keras.models.load_model(path, compile=False)
        except Exception as e:  # noqa: BLE001
            errors[name] = f"Gagal memuat {path.name}: {e}"
    return loaded, errors


def preprocess(img: Image.Image) -> np.ndarray:
    """Preprocessing identik dengan notebook: koreksi EXIF -> RGB -> resize 224x224 -> /255."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype="float32") / 255.0
    return np.expand_dims(arr, axis=0)          # bentuk (1, 224, 224, 3)


def predict(model, batch):
    t0 = time.time()
    probs = model.predict(batch, verbose=0)[0]
    return probs, (time.time() - t0) * 1000


def show_figure(filename, caption):
    path = ASSET_DIR / "figures" / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)


# ------------------------------------------------------------
# 3. HEADER & SIDEBAR
# ------------------------------------------------------------
st.title("✏️ Klasifikasi Alat Tulis Pendidikan")
st.caption("Perbandingan **CNN From Scratch** vs **Transfer Learning MobileNetV2** "
           "| Proyek Akhir Artificial Intelligence for Education")

with st.sidebar:
    st.header("Tentang")
    st.write("**Penyusun**  \nVarel Evan Heriyawan  \nNIM K3523073")
    st.write("**Kelas yang dikenali**")
    for c in CLASS_NAMES:
        st.write(f"- {c}")
    st.divider()
    st.caption("Dataset dibuat sendiri dengan memotret objek secara langsung "
               "(tanpa gambar dari internet).")

models, load_errors = load_models()
for msg in load_errors.values():
    st.error(msg)

tab_pred, tab_eval, tab_about = st.tabs(["🔍 Prediksi Gambar", "📊 Hasil Evaluasi", "📘 Tentang Proyek"])

# ------------------------------------------------------------
# 4. TAB PREDIKSI
# ------------------------------------------------------------
with tab_pred:
    st.subheader("Unggah atau foto objek")
    mode = st.radio("Sumber gambar", ["Unggah file", "Ambil foto (kamera)"], horizontal=True)
    if mode == "Unggah file":
        src = st.file_uploader("Pilih gambar (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])
    else:
        src = st.camera_input("Arahkan kamera ke gunting, pulpen, atau rautan pensil")

    if src is not None and models:
        image = Image.open(src)
        col_img, col_res = st.columns([1, 2])
        with col_img:
            st.image(ImageOps.exif_transpose(image), caption="Gambar masukan", use_container_width=True)

        batch = preprocess(image)
        results = {}
        with col_res:
            cols = st.columns(len(models))
            for col, (name, model) in zip(cols, models.items()):
                probs, ms = predict(model, batch)
                idx = int(np.argmax(probs))
                results[name] = idx
                with col:
                    st.markdown(f"**{name}**")
                    st.metric("Prediksi", CLASS_NAMES[idx], f"{probs[idx] * 100:.1f}% yakin")
                    if probs[idx] < LOW_CONF:
                        st.warning("Keyakinan rendah, hasil kurang dapat dipercaya.")
                    st.bar_chart(pd.DataFrame({"Probabilitas": probs}, index=CLASS_NAMES))
                    st.caption(f"Waktu inferensi: {ms:.0f} ms")

            if len(set(results.values())) == 1:
                st.success("Kedua model memberikan prediksi yang sama.")
            elif len(results) > 1:
                st.info("Kedua model memberikan prediksi yang **berbeda**.")
    elif src is None:
        st.info("Silakan unggah gambar atau ambil foto untuk memulai prediksi.")

# ------------------------------------------------------------
# 5. TAB HASIL EVALUASI
# ------------------------------------------------------------
with tab_eval:
    st.subheader("Tabel perbandingan (data uji)")
    csv_path = ASSET_DIR / "hasil_perbandingan_model.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path).set_index("Model").T      # baris = metrik, kolom = model
        df.index.name = "Metrik"
        st.dataframe(df.astype(str), use_container_width=True)
    else:
        st.warning("File assets/hasil_perbandingan_model.csv belum ditambahkan.")

    st.subheader("Grafik")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("kurva_training_perbandingan.png", "Perbandingan accuracy & loss selama training")
        show_figure("eda_distribusi_kelas.png", "Distribusi jumlah gambar per kelas")
    with c2:
        show_figure("confusion_matrix.png", "Confusion matrix kedua model (data uji)")
        show_figure("eda_sampel_gambar.png", "Sampel gambar tiap kelas")
    show_figure("kurva_training_per_model.png", "Kurva training per model")
    show_figure("preprocessing_augmentasi.png", "Contoh augmentasi data")

# ------------------------------------------------------------
# 6. TAB TENTANG PROYEK
# ------------------------------------------------------------
with tab_about:
    st.subheader("Latar belakang")
    st.write("Alat tulis seperti gunting, pulpen, dan rautan pensil adalah perlengkapan sehari-hari "
             "di lingkungan pendidikan. Proyek ini membandingkan dua pendekatan klasifikasi gambar "
             "pada dataset foto buatan sendiri.")
    st.subheader("Metodologi singkat")
    st.markdown(
        "- **Dataset**: 238 foto asli (3 kelas), dibagi stratified 70/15/15 untuk train/validation/test.\n"
        "- **Preprocessing**: koreksi orientasi EXIF, resize 224×224, normalisasi piksel 0-1, "
        "augmentasi (flip, rotasi, zoom) hanya pada data latih.\n"
        "- **Model 1**: CNN empat blok konvolusi dibangun dari awal.\n"
        "- **Model 2**: MobileNetV2 pretrained ImageNet (base dibekukan) + classification head baru.\n"
        "- **Evaluasi**: accuracy, precision, recall, F1-score, confusion matrix, dan waktu training."
    )
