"""Data loading, stateless cleaning, splitting, and scikit-learn preprocessing pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from irish_rent_prices.download import RAW_DATASET_DIR, download_dataset

DATASET_FILENAME = "irish_rent_specific.csv"
TARGET_COL = "rent_euro"

NUMERIC_FEATURES = ["year", "half", "bedrooms_num"]
BOOLEAN_FEATURES = ["is_dublin", "is_city", "is_county_aggregate"]
LOW_CARD_CAT_FEATURES = ["county", "province", "property_type", "bedrooms"]
HIGH_CARD_CAT_FEATURES = ["area"]

FEATURE_COLUMNS = (
    NUMERIC_FEATURES
    + BOOLEAN_FEATURES
    + LOW_CARD_CAT_FEATURES
    + HIGH_CARD_CAT_FEATURES
)

# Excluded columns and rationale:
# - half_year, time_period: deterministic aliases of (year, half)
# - location: deterministic string derived from (area, county)
EXCLUDED_COLUMNS = ("half_year", "time_period", "location")

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_raw_data(csv_path: Path | None = None) -> pd.DataFrame:
    """Load ``irish_rent_specific.csv``, downloading the dataset if missing."""
    path = csv_path or (RAW_DATASET_DIR / DATASET_FILENAME)
    if not path.exists():
        downloaded_dir = download_dataset()
        path = downloaded_dir / DATASET_FILENAME
    return pd.read_csv(path)


def clean_rent_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Perform stateless row-level cleaning while retaining valid market outliers.

    No dataset-wide learned parameters (means, medians, encoders, scalers) are
    computed or applied here so there is zero train/test data leakage.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    str_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()

    for col in [*NUMERIC_FEATURES, TARGET_COL]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in BOOLEAN_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(int)

    # Fix known source anomaly: 38 rows for "Cork Street, Dublin 8" were mislabeled as Cork/Munster
    cork_street_mask = (cleaned["area"] == "Cork Street") & (cleaned["county"] == "Cork")
    reassigned_cork_street = int(cork_street_mask.sum())
    if reassigned_cork_street > 0:
        cleaned.loc[cork_street_mask, "county"] = "Dublin"
        cleaned.loc[cork_street_mask, "province"] = "Leinster"
        cleaned.loc[cork_street_mask, "is_dublin"] = 1
        cleaned.loc[cork_street_mask, "is_city"] = 1

    missing_target = int(cleaned[TARGET_COL].isna().sum())
    non_positive_target = int((cleaned[TARGET_COL] <= 0).sum())
    cleaned = cleaned[cleaned[TARGET_COL].notna() & (cleaned[TARGET_COL] > 0)]

    exact_duplicates = int(cleaned.duplicated().sum())
    if exact_duplicates > 0:
        cleaned = cleaned.drop_duplicates()

    cleaned = cleaned.reset_index(drop=True)

    q1 = float(cleaned[TARGET_COL].quantile(0.25))
    q3 = float(cleaned[TARGET_COL].quantile(0.75))
    iqr = q3 - q1
    iqr_low = q1 - 1.5 * iqr
    iqr_high = q3 + 1.5 * iqr
    iqr_outliers = int(
        ((cleaned[TARGET_COL] < iqr_low) | (cleaned[TARGET_COL] > iqr_high)).sum()
    )

    summary: dict[str, Any] = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "reassigned_cork_street_rows": reassigned_cork_street,
        "cork_street_fix_note": (
            f"Remapped {reassigned_cork_street} 'Cork Street, Dublin 8' rows from "
            "Cork/Munster to Dublin/Leinster (is_dublin=1, is_city=1)."
        ),
        "dropped_missing_target": missing_target,
        "dropped_non_positive_target": non_positive_target,
        "dropped_exact_duplicates": exact_duplicates,
        "missing_values_total": int(cleaned.isna().sum().sum()),
        "iqr_lower_bound": round(iqr_low, 2),
        "iqr_upper_bound": round(iqr_high, 2),
        "iqr_outlier_count_retained": iqr_outliers,
        "iqr_outlier_pct_retained": round(iqr_outliers / len(cleaned) * 100, 2),
    }
    return cleaned, summary


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract model feature matrix ``X`` and regression target ``y``."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].astype(float).copy()
    return X, y


def create_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split cleaned dataset into train and test sets reproducibly."""
    X, y = split_features_target(df)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )


def create_temporal_split(
    df: pd.DataFrame,
    cutoff_year: int = 2024,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset chronologically into train (year <= cutoff_year) and test (year > cutoff_year)."""
    train_df = df[df["year"] <= cutoff_year]
    test_df = df[df["year"] > cutoff_year]
    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    area_encoding: Literal["onehot", "target"] = "onehot",
    dense_output: bool = False,
) -> ColumnTransformer:
    """Create a zero-leakage ``ColumnTransformer`` for numeric, boolean, and categorical features.

    Parameters
    ----------
    area_encoding:
        ``"onehot"`` encodes the 345 ``area`` categories via ``OneHotEncoder``.
        ``"target"`` applies out-of-fold ``TargetEncoder`` (fit inside CV on train only)
        followed by ``StandardScaler`` for compact, high-performance tree/boosting inputs.
    dense_output:
        Set ``True`` for estimators (such as ``HistGradientBoostingRegressor``) that
        require dense arrays.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    boolean_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    low_card_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense_output,
                ),
            ),
        ]
    )

    if area_encoding == "onehot":
        area_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=not dense_output,
                    ),
                ),
            ]
        )
    elif area_encoding == "target":
        area_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "target_encoder",
                    TargetEncoder(
                        target_type="continuous",
                        smooth="auto",
                        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        raise ValueError(f"Unsupported area_encoding: {area_encoding!r}")

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("bool", boolean_transformer, BOOLEAN_FEATURES),
            ("low_cat", low_card_transformer, LOW_CARD_CAT_FEATURES),
            ("area_cat", area_transformer, HIGH_CARD_CAT_FEATURES),
        ],
        remainder="drop",
    )
