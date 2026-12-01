# FairRent IE — Sistem Deteksi Harga Sewa Wajar & Pemetaan Kesenjangan Hunian Irlandia (2020–2025)

**Live App:** `[LIVE_STREAMLIT_URL]`  
**Kelompok:** `Group 5` (`Pangeran Natanael Napitupulu`, `-`, `-`, `-`)  
**Mata Kuliah:** IS389 Data Analysis (Final Project) & IS388 Data Analysis Practicum (Week 13)

---

## Ringkasan Proyek & Business Hook

Pasar sewa hunian Irlandia mengalami kesenjangan harga geografis dan tekanan inflasi yang tajam sepanjang **2020–2025**. Pada dataset terstandarisasi resmi **Residential Tenancies Board (RTB) Ireland** (`irish_rent_specific.csv`, `22.484` baris × `15` kolom):
- Rata-rata harga sewa bulanan di **Dublin adalah €1.785,62**, atau **+75,8% lebih tinggi** dibandingkan wilayah **Non-Dublin (€1.015,56)**.
- Secara nasional, rata-rata sewa segmen spesifik meningkat **+23,8%** dari **€1.209,00 (`2020H1`)** menjadi **€1.497,05 (`2025H1`)**.

**FairRent IE** membantu calon penyewa, pemilik/agen properti, dan pembuat kebijakan untuk:
1. **Menilai kewajaran harga iklan** (`Good Deal`, `Fair Price`, atau `Overpriced (+X%)`) menggunakan rentang toleransi adaptif `max(±5% prediksi, ±Segmented MAE wilayah)`.
2. **Mensimulasikan penghematan bulanan/tahunan** jika berpindah dari Dublin ke *commuter counties* (`Wicklow`, `Kildare`, `Meath`, `Louth`) atau county lainnya.
3. **Membandingkan performa & perilaku *bias–variance* 4 model ML** secara langsung melalui *Model Arena*.

---

## Sumber Dataset Resmi

- **Kaggle:** [Irish Rent Prices 2020–2025 (RTB Official Data)](https://www.kaggle.com/datasets/adamvakar/irish-rent-prices-2020-2025-rtb-official-data) (update: 25 Januari 2026)
- **Sumber Pemerintah:** [Residential Tenancies Board (RTB) Ireland](https://www.rtb.ie/) — Lisensi: **Irish Open Data**
- **File Utama:** `irish_rent_specific.csv` (`22.484` baris × `15` kolom, `0` missing values, `0` duplikat).  
  *(File `irish_rent_by_county.csv` yang hanya berisi `286` baris tidak digunakan sebagai dataset utama karena tidak memenuhi syarat minimal IS389 `≥ 2.000` baris.)*

---

## Struktur Proyek

```text
irish-rent-prices/
├── .streamlit/
│   └── config.toml                          # Tema light Streamlit
├── data/
│   ├── raw/rtb-irish-rent-prices/           # CSV mentah Kaggle (di-ignore Git)
│   └── processed/                           # Output olahan opsional (di-ignore Git)
├── models/
│   ├── ridge_baseline.joblib                # Model 1: Pangeran Natanael Napitupulu
│   ├── decision_tree.joblib                 # Model 2: -
│   ├── random_forest.joblib                 # Model 3: -
│   ├── xgboost.joblib                       # Model 4: - (Champion)
│   ├── metrics_summary.json                 # Metrik Train/Test/CV5, Learning Curves, Segmented Error
│   └── app_metadata.json                    # Metadata agregat ringan untuk Streamlit Cloud
├── notebooks/
│   ├── 01_explore.ipynb                     # Notebook eksplorasi awal
│   └── Group5_FinalProject_Notebook.ipynb   # Notebook utama IS389 & Week 13
├── reports/figures/                         # 6 grafik PNG resolusi 300 DPI untuk slide & laporan
├── src/irish_rent_prices/
│   ├── __init__.py
│   ├── download.py                          # Unduh dataset via kagglehub
│   ├── preprocessing.py                     # Pembersihan stateless, split 80/20, ColumnTransformer
│   ├── modeling.py                          # Training 4 model, CV 5-fold, simpan joblib (compress=3)
│   └── evaluation.py                        # Metrik, fit diagnosis, learning curves, metadata, PNG
├── app.py                                   # Aplikasi web Streamlit (3 tab interaktif)
├── pyproject.toml                           # Konfigurasi paket & dependensi uv
├── requirements.txt                         # Dependensi deployment Streamlit Community Cloud
└── uv.lock
```

---

## Cara Reproduksi Lokal (dengan `uv`)

```bash
# 1. Sinkronisasi environment Python 3.12 & dependensi
uv sync

# 2. Unduh dataset Kaggle ke data/raw/rtb-irish-rent-prices/
uv run download-data

# 3. Jalankan ulang pipeline training, 5-fold CV, evaluasi, metadata & grafik 300 DPI
uv run run-evaluation

# 4. Jalankan aplikasi Streamlit secara lokal
uv run streamlit run app.py
```

---

## Ringkasan Evaluasi 4 Model (Train vs Test & Fit Diagnosis)

Seluruh model dilatih pada split **80/20** (`17.987` train / `4.497` test, `random_state=42`) dengan preprocessing `ColumnTransformer` + `OneHotEncoder` + `StandardScaler` di dalam `sklearn.pipeline.Pipeline` (**zero data leakage**):

| Model | Anggota | Status Fit | Train MAE / RMSE | Test MAE / RMSE | Test MSE | Train R² / Test R² | R² Gap | Rasio RMSE (`Test/Train`) | CV5 R² (Train) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** (`alpha=10.0`) | `Pangeran Natanael Napitupulu` | **Underfit** | €103,62 / €155,68 | €104,11 / €155,91 | 24.306,72 | 0,9066 / 0,9052 | `+0,0014` | `1,00×` | `0,9020 ± 0,0068` |
| **Decision Tree** (`max_depth=None`) | `-` | **Overfit** | €0,44 / €5,14 | €54,74 / €87,74 | 7.698,93 | 0,9999 / 0,9700 | `+0,0299` | `17,07×` | `0,9595 ± 0,0063` |
| **Random Forest** (`n=40, split=5`) | `-` | **Good Fit** | €28,89 / €43,73 | €51,47 / €77,11 | 5.946,40 | 0,9926 / 0,9768 | `+0,0158` | `1,76×` | `0,9699 ± 0,0026` |
| **XGBoost Regressor** *(Champion)* | `-` | **Good Fit** | €24,21 / €35,66 | **€37,27 / €57,87** | **3.348,70** | 0,9951 / **0,9869** | **`+0,0082`** | `1,62×` | **`0,9851 ± 0,0012`** |

Total ukuran 4 file `.joblib` terkompresi di `models/` adalah **`10,56 MB`** (`< 25 MB`), sehingga aman untuk di-commit dan di-deploy langsung.

---

## Langkah Deploy ke Streamlit Community Cloud

`app.py` hanya membaca `models/*.joblib`, `models/metrics_summary.json`, dan `models/app_metadata.json` (tanpa bergantung pada `data/raw/` yang di-ignore Git).

1. Pastikan seluruh perubahan terbaru (termasuk `app.py`, `requirements.txt`, `.streamlit/config.toml`, `models/`, dan `notebooks/Group5_FinalProject_Notebook.ipynb`) sudah di-commit dan di-push ke branch `main` di GitHub (`https://github.com/imnatann/irish-rent-prices`).
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login dengan akun GitHub Anda.
3. Klik **Create app** → pilih **Yup, I have an app** (Deploy a public app from GitHub).
4. Isi konfigurasi deployment:
   - **Repository:** `imnatann/irish-rent-prices`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Buka **Advanced settings** dan pilih **Python version: `3.12`** (sesuai `.python-version` dan `requirements.txt`).
6. Klik **Deploy!** dan tunggu proses instalasi `requirements.txt` selesai (~1–3 menit).
7. Salin URL aplikasi yang aktif dan tempelkan pada bagian `[LIVE_STREAMLIT_URL]` di bagian atas `README.md` serta di slide presentasi.
