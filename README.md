# Irish Rent Prices (2020–2025 RTB Official Data)

Project workspace for downloading and analyzing the Kaggle dataset [`adamvakar/irish-rent-prices-2020-2025-rtb-official-data`](https://www.kaggle.com/datasets/adamvakar/irish-rent-prices-2020-2025-rtb-official-data).

## Project Structure

```text
irish-rent-prices/
├── data/
│   ├── raw/
│   │   └── rtb-irish-rent-prices/   # Downloaded CSVs (gitignored)
│   └── processed/                   # Cleaned / aggregated outputs (gitignored)
├── notebooks/
│   └── 01_explore.ipynb             # Starter exploration notebook
├── src/
│   └── irish_rent_prices/
│       ├── __init__.py
│       └── download.py              # kagglehub download CLI & helper
├── pyproject.toml
└── uv.lock
```

## Setup & Usage

Dependencies are managed with `uv` (Python 3.12, `.venv`). If you are setting up from scratch:

```bash
uv sync
```

### Download Dataset

Download the dataset into `data/raw/rtb-irish-rent-prices/`:

```bash
uv run download-data
```

To force a fresh re-download:

```bash
uv run download-data --force
```

Downloaded files:
- `irish_rent_by_county.csv` (286 rows, 15 columns)
- `irish_rent_full.csv` (50,208 rows, 15 columns)
- `irish_rent_specific.csv` (22,484 rows, 15 columns)

### Explore & Process Data

Open `notebooks/01_explore.ipynb` and select the `.venv` Python kernel (`Python 3.12`), or import paths/helpers in your own scripts:

```python
from irish_rent_prices import RAW_DATASET_DIR, PROCESSED_DATA_DIR, download_dataset
```
