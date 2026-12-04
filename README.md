# FairRent IE — Sistem Acuan Sewa Wajar & Pemetaan Kesenjangan Hunian Irlandia (2020–2025)

**Live App:** [https://fairrent-ie-group5.streamlit.app](https://fairrent-ie-group5.streamlit.app)  
**Kelompok:** `Group 5`  
**Anggota & Pembagian Model:**
- **Asty Felyshia Eka Danastri** (`00000163600`) — Model 1: Ridge Regression (Linear Baseline)
- **Matthew Fernando Sheldon** (`00000147843`) — Model 2: Decision Tree Regressor
- **Joyandro Gerard Diasz** (`00000158474`) — Model 3: Random Forest Regressor
- **Pangeran Natanael Napitupulu** (`00000139616`) — Model 4: XGBoost Regressor (Champion)

**Mata Kuliah:** IS389 Data Analysis (Final Project) & IS388 Data Analysis Practicum (Week 13–14)

---

## Ringkasan Proyek & Business Hook

Pasar sewa hunian Irlandia mengalami kesenjangan harga geografis dan tekanan inflasi yang tajam sepanjang **2020–2025**. Pada dataset terstandarisasi resmi **Residential Tenancies Board (RTB) Ireland** (`irish_rent_specific.csv`, `22.484` baris × `15` kolom setelah perbaikan anomali geografis):
- Pada dataset penuh, rata-rata harga sewa bulanan di **Dublin adalah €1.784,98**, atau **+76,0% lebih tinggi** dibandingkan wilayah **Non-Dublin (€1.013,92)**. Pada observasi sub-area murni (`16.497` baris tanpa agregat county), kesenjangan tetap kuat sebesar **+69,5%** (`€1.778,42` vs `€1.048,95`).
- Secara nasional, rata-rata sewa segmen spesifik meningkat **+23,8%** dari **€1.209,00 (`2020 H1`)** menjadi **€1.497,05 (`2025 H1`)**.

**FairRent IE** berfungsi sebagai **Macro Area Benchmark** untuk:
1. **Menilai posisi harga iklan** (`Di Bawah Rata-Rata Area (Potensi Good Deal)`, `Sesuai Rata-Rata Area (Fair Range)`, atau `Di Atas Rata-Rata Area (+X%)`) dengan toleransi adaptif `max(±5% prediksi, ±Segmented MAE)` serta deteksi input *Out-of-Distribution* (OOD).
2. **Mensimulasikan penghematan bruto & penghematan bersih (Net Savings)** setelah memperhitungkan estimasi biaya komuter antara Dublin dan *commuter counties* (`Wicklow`, `Kildare`, `Meath`, `Louth`).
3. **Menampilkan transparansi & evaluasi menyeluruh 4 model ML** termasuk *Temporal Holdout*, *Sub-Area Only Evaluation*, dan *Decision Tree Pruning*.

---

## Sumber Dataset & Perbaikan Data Hygiene

- **Kaggle:** [Irish Rent Prices 2020–2025 (RTB Official Data)](https://www.kaggle.com/datasets/adamvakar/irish-rent-prices-2020-2025-rtb-official-data) (update: 25 Januari 2026)
- **Sumber Pemerintah:** [Residential Tenancies Board (RTB) Ireland](https://www.rtb.ie/) — Lisensi: **Irish Open Data**
- **File Utama:** `irish_rent_specific.csv` (`22.484` baris × `15` kolom, `0` missing values, `0` duplikat; file `irish_rent_by_county.csv` berisi `286` baris tidak dipakai sebagai dataset utama karena di bawah syarat minimal IS389 `≥ 2.000` baris).
- **Perbaikan Anomali Geografis (`Cork Street`):** Pada dataset mentah ditemukan `38` baris `area == "Cork Street"` dengan kolom `location == "Cork Street, Dublin 8"` yang salah tercatat sebagai `county == "Cork"` (`Munster`, `is_dublin=False`). Modul `clean_rent_data()` di `src/irish_rent_prices/preprocessing.py` memetakan ulang 38 baris tersebut secara eksplisit ke `county = "Dublin"`, `province = "Leinster"`, `is_dublin = 1`, dan `is_city = 1` tanpa membuang baris.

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
│   ├── ridge_baseline.joblib                # Model 1: Asty Felyshia Eka Danastri
│   ├── decision_tree.joblib                 # Model 2: Matthew Fernando Sheldon
│   ├── random_forest.joblib                 # Model 3: Joyandro Gerard Diasz
│   ├── xgboost.joblib                       # Model 4: Pangeran Natanael Napitupulu (Champion)
│   ├── metrics_summary.json                 # Metrik utama + Temporal Holdout + Sub-Area + DT Pruning
│   └── app_metadata.json                    # Metadata agregat & daftar kombinasi valid untuk OOD check
├── notebooks/
│   ├── 01_explore.ipynb                     # Notebook eksplorasi awal
│   └── Group5_FinalProject_Notebook.ipynb   # Notebook utama IS389 & Week 13
├── reports/figures/                         # 6 grafik PNG resolusi 300 DPI untuk slide & laporan
├── src/irish_rent_prices/
│   ├── __init__.py
│   ├── download.py                          # Unduh dataset via kagglehub
│   ├── preprocessing.py                     # Pembersihan stateless (incl. fix Cork Street), split, ColumnTransformer
│   ├── modeling.py                          # Training 4 model, CV 5-fold, Temporal Holdout, Sub-Area, DT Pruning
│   └── evaluation.py                        # Metrik, fit diagnosis, learning curves, metadata, PNG
├── app.py                                   # Aplikasi Streamlit 3 tab (Cek Sewa, Simulasi Commuter, Evaluasi Model)
├── pyproject.toml                           # Konfigurasi paket & dependensi uv
├── requirements.txt                         # Dependensi deployment Streamlit Community Cloud
└── uv.lock
