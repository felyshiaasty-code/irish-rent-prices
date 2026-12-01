# FairRent IE — Sistem Acuan Sewa Wajar & Pemetaan Kesenjangan Hunian Irlandia (2020–2025)

**Live App:** `[LIVE_STREAMLIT_URL]`  
**Kelompok:** `Group 5`  
**Anggota:** `Pangeran Natanael Napitupulu` (Model 1: Ridge Regression, Model 2: Decision Tree, Model 3: Random Forest, Model 4: XGBoost Champion)  
**Mata Kuliah:** IS389 Data Analysis (Final Project) & IS388 Data Analysis Practicum (Week 13)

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
│   ├── ridge_baseline.joblib                # Model 1: Pangeran Natanael Napitupulu
│   ├── decision_tree.joblib                 # Model 2: Pangeran Natanael Napitupulu
│   ├── random_forest.joblib                 # Model 3: Pangeran Natanael Napitupulu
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
```

---

## Cara Reproduksi Lokal (dengan `uv`)

```bash
uv sync
uv run download-data
uv run run-evaluation
uv run streamlit run app.py
```

---

## Ringkasan Evaluasi 4 Model & Validasi Pendamping

### 1. Evaluasi Utama (`80/20` Random Split, `random_state=42`, Zero Data Leakage)

| Model | Anggota | Status Fit | Train MAE / RMSE | Test MAE / RMSE | Test MSE | Train R² / Test R² | R² Gap | Rasio RMSE | CV5 R² (Train) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** (`alpha=10.0`) | `Pangeran Natanael Napitupulu` | **Underfit** *(Relative High Bias)* | €103,51 / €155,61 | €103,91 / €155,78 | 24.268,26 | 0,9067 / 0,9054 | `+0,0013` | `1,00×` | `0,9021 ± 0,0068` |
| **Decision Tree** (`max_depth=None`) | `Pangeran Natanael Napitupulu` | **Overfit** *(High Variance)* | €0,44 / €5,14 | €54,61 / €87,86 | 7.719,74 | 0,9999 / 0,9699 | `+0,0300` | `17,09×` | `0,9593 ± 0,0053` |
| **Random Forest** (`n=40, split=5`) | `Pangeran Natanael Napitupulu` | **Good Fit** | €28,75 / €43,49 | €51,63 / €77,42 | 5.994,18 | 0,9927 / 0,9766 | `+0,0161` | `1,78×` | `0,9697 ± 0,0027` |
| **XGBoost Regressor** *(Champion)* | `Pangeran Natanael Napitupulu` | **Good Fit** | €24,52 / €35,93 | **€37,36 / €57,64** | **3.322,31** | 0,9950 / **0,9870** | **`+0,0080`** | `1,60×` | **`0,9853 ± 0,0011`** |

Total ukuran 4 file `.joblib` terkompresi di `models/` adalah **`10,53 MB`** (`< 25 MB`).

### 2. Temporal Holdout (`2020 H1–2024 H2` → `2025 H1`) & Evaluasi Murni Sub-Area

| Model | Temporal Test MAE (`2025 H1`) | Temporal Test RMSE (`2025 H1`) | Temporal Test R² | Bias Temporal | Sub-Area Only Test RMSE (`16.497` baris) | Sub-Area Only Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** | €120,35 | €171,47 | `0,8762` | `-€56,48` | €156,90 | `0,9049` |
| **Decision Tree** | €117,19 | €141,53 | `0,9157` | `-€112,65` | €100,56 | `0,9609` |
| **Random Forest** | €113,24 | €139,20 | `0,9184` | `-€109,77` | €85,44 | `0,9718` |
| **XGBoost Regressor** | **€115,98** | **€138,20** | **`0,9196`** | `-€112,55` | **€60,18** | **`0,9860`** |

- **Temuan Temporal Holdout:** Model berbasis pohon tidak mengekstrapolasi tren inflasi melampaui tahun pelatihan terakhir (`2024`), sehingga menimbulkan bias negatif ~`-€110` s.d. `-€113` di `2025 H1` — pembaruan data RTB berkala wajib dilakukan untuk peramalan masa depan.
- **Decision Tree Pruning (CV 5-Fold):** Pruning (`ccp_alpha=0.5`) memangkas rasio overfitting RMSE dari **`17,09×`** (`Train €5,14 / Test €87,86`) menjadi **`2,67×`** (`Train €33,90 / Test €90,61`, `Test R² = 0,9680`).

---

## Langkah Deploy ke Streamlit Community Cloud

`app.py` hanya membaca `models/*.joblib`, `models/metrics_summary.json`, dan `models/app_metadata.json` (tanpa bergantung pada `data/raw/`).

1. Pastikan seluruh perubahan terbaru sudah di-push ke branch `main` di GitHub (`https://github.com/imnatann/irish-rent-prices`).
2. Buka [share.streamlit.io](https://share.streamlit.io/) → **Create app** → pilih repository `imnatann/irish-rent-prices`, branch `main`, main file path `app.py`.
3. Pada **Advanced settings**, pilih **Python `3.12`** (sesuai `.python-version` dan `requirements.txt`), lalu klik **Deploy**.
4. Salin URL publik ke placeholder `[LIVE_STREAMLIT_URL]` di bagian atas `README.md`.
