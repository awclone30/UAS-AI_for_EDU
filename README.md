# Klasifikasi Alat Tulis Pendidikan: CNN vs MobileNetV2

Penyusun: Varel Evan Heriyawan (K3523073)

## Struktur repo GitHub
```
.
├── app.py
├── requirements.txt
├── models/
│   ├── model_cnn.h5               (atau .keras)
│   └── model_mobilenetv2.h5       (atau .keras)
└── assets/
    ├── hasil_perbandingan_model.csv
    └── figures/                   (seluruh PNG dari AI_FOR_EDU_Output/figures)
```
Cukup satu format model (.h5 atau .keras). Batas ukuran file GitHub: 100 MB per file.

## Langkah
1. Dari Google Drive `AI_FOR_EDU_Output`, unduh model, `hasil_perbandingan_model.csv`, dan folder `figures`.
2. Susun sesuai struktur di atas, lalu unggah ke repo GitHub publik.
3. Buka https://share.streamlit.io, login GitHub, pilih **Create app**, pilih repo, branch, dan `app.py`.
4. Di **Advanced settings**, pilih versi Python yang sama dengan Colab (notebook mencatat Python 3.13).
5. Klik **Deploy**, lalu salin URL aplikasi untuk laporan.

## Uji lokal (opsional)
```
pip install -r requirements.txt
streamlit run app.py
```
