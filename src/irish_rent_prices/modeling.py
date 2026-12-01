"""Model specifications, training, 5-fold cross-validation, and persistence."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from irish_rent_prices.download import PROJECT_ROOT
from irish_rent_prices.preprocessing import (
    RANDOM_STATE,
    build_preprocessor,
    clean_rent_data,
    create_temporal_split,
    create_train_test_split,
    load_raw_data,
)

MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and factory for one regression model in the FairRent IE comparison."""

    key: str
    display_name: str
    member: str
    algorithm_family: str
    expected_fit_role: str
    builder: Callable[[], BaseEstimator]
    hyperparameters_summary: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="ridge_baseline",
        display_name="Ridge Regression (Linear Baseline)",
        member="Pangeran Natanael Napitupulu",
        algorithm_family="Regularized Linear Model",
        expected_fit_role="Underfit (High Bias)",
        builder=lambda: Ridge(alpha=10.0),
        hyperparameters_summary="alpha=10.0",
    ),
    ModelSpec(
        key="decision_tree",
        display_name="Decision Tree (Unconstrained)",
        member="Pangeran Natanael Napitupulu",
        algorithm_family="Single Regression Tree",
        expected_fit_role="Overfit (High Variance)",
        builder=lambda: DecisionTreeRegressor(
            max_depth=None,
            random_state=RANDOM_STATE,
        ),
        hyperparameters_summary="max_depth=None, min_samples_leaf=1",
    ),
    ModelSpec(
        key="random_forest",
        display_name="Random Forest (Tuned)",
        member="Pangeran Natanael Napitupulu",
        algorithm_family="Bagging Tree Ensemble",
        expected_fit_role="Good Fit",
        builder=lambda: RandomForestRegressor(
            n_estimators=40,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=1,
            max_features=0.6,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        hyperparameters_summary="n_estimators=40, min_samples_split=5, max_features=0.6",
    ),
    ModelSpec(
        key="xgboost",
        display_name="XGBoost Regressor (Tuned)",
        member="Pangeran Natanael Napitupulu",
        algorithm_family="Gradient Boosted Trees",
        expected_fit_role="Good Fit (Champion)",
        builder=lambda: XGBRegressor(
            n_estimators=1200,
            learning_rate=0.06,
            max_depth=11,
            min_child_weight=2,
            subsample=0.85,
            colsample_bytree=0.95,
            reg_lambda=3.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        hyperparameters_summary=(
            "n_estimators=1200, lr=0.06, max_depth=11, min_child_weight=2, "
            "subsample=0.85, colsample_bytree=0.95, reg_lambda=3.0"
        ),
    ),
)

MODEL_SPEC_BY_KEY: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}


def build_model_pipeline(spec: ModelSpec) -> Pipeline:
    """Wrap preprocessing ``ColumnTransformer`` and estimator into a single ``Pipeline``."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(area_encoding="onehot", dense_output=False)),
            ("model", spec.builder()),
        ]
    )


def train_and_cv_model(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Fit pipeline on ``X_train`` and run 5-fold cross-validation strictly inside ``X_train``."""
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    cv_pipeline = build_model_pipeline(spec)
    cv_scores = cross_validate(
        cv_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "r2": "r2",
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
        },
        n_jobs=1,
        return_train_score=True,
    )

    t0 = time.perf_counter()
    fitted_pipeline = build_model_pipeline(spec)
    fitted_pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    return {
        "spec": spec,
        "pipeline": fitted_pipeline,
        "train_seconds": round(train_seconds, 3),
        "cv_r2_mean": float(cv_scores["test_r2"].mean()),
        "cv_r2_std": float(cv_scores["test_r2"].std()),
        "cv_mae_mean": float(-cv_scores["test_neg_mae"].mean()),
        "cv_mae_std": float(cv_scores["test_neg_mae"].std()),
        "cv_rmse_mean": float(-cv_scores["test_neg_rmse"].mean()),
        "cv_rmse_std": float(cv_scores["test_neg_rmse"].std()),
        "cv_train_r2_mean": float(cv_scores["train_r2"].mean()),
        "cv_train_rmse_mean": float(-cv_scores["train_neg_rmse"].mean()),
    }


def save_model_pipeline(
    pipeline: Pipeline,
    model_key: str,
    models_dir: Path = MODELS_DIR,
    compress: int = 3,
) -> tuple[Path, float]:
    """Persist fitted pipeline using joblib compression and return ``(path, size_mb)``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / f"{model_key}.joblib"
    joblib.dump(pipeline, out_path, compress=compress)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return out_path, round(size_mb, 3)


def load_model_pipeline(model_key: str, models_dir: Path = MODELS_DIR) -> Pipeline:
    """Load a persisted model pipeline by key."""
    path = models_dir / f"{model_key}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def train_all_models(
    models_dir: Path = MODELS_DIR,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Run full loading, stateless cleaning, 80/20 split, CV, training, and persistence."""
    df_raw = load_raw_data()
    df_clean, clean_summary = clean_rent_data(df_raw)
    X_train, X_test, y_train, y_test = create_train_test_split(df_clean)

    results: dict[str, dict[str, Any]] = {}
    total_size_mb = 0.0

    for spec in MODEL_SPECS:
        trained = train_and_cv_model(spec, X_train, y_train, cv_splits=cv_splits)
        artifact_path, size_mb = save_model_pipeline(
            trained["pipeline"],
            spec.key,
            models_dir=models_dir,
        )
        total_size_mb += size_mb
        trained["artifact_path"] = str(artifact_path)
        trained["artifact_size_mb"] = size_mb
        results[spec.key] = trained

    return {
        "df_clean": df_clean,
        "clean_summary": clean_summary,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": results,
        "total_artifact_size_mb": round(total_size_mb, 3),
    }


def fit_models_on_split(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Pipeline]:
    """Fit all 4 ``MODEL_SPECS`` pipelines on a given training split."""
    fitted: dict[str, Pipeline] = {}
    for spec in MODEL_SPECS:
        pipe = build_model_pipeline(spec)
        pipe.fit(X_train, y_train)
        fitted[spec.key] = pipe
    return fitted


def train_temporal_holdout_models(
    df_clean: pd.DataFrame,
    cutoff_year: int = 2024,
) -> dict[str, Any]:
    """Train all 4 pipelines on ``year <= cutoff_year`` and return ``year > cutoff_year`` split."""
    X_train, X_test, y_train, y_test = create_temporal_split(
        df_clean, cutoff_year=cutoff_year
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "pipelines": fit_models_on_split(X_train, y_train),
    }


def train_sub_area_only_models(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Train all 4 pipelines strictly on sub-area rows (``is_county_aggregate == 0``)."""
    df_sub = df_clean[df_clean["is_county_aggregate"] == 0].reset_index(drop=True)
    X_train, X_test, y_train, y_test = create_train_test_split(df_sub)
    return {
        "df_sub": df_sub,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "pipelines": fit_models_on_split(X_train, y_train),
    }


def tune_pruned_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Tune pruned Decision Tree hyperparameters via 5-fold CV strictly inside ``X_train``."""
    base_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(area_encoding="onehot", dense_output=False)),
            ("model", DecisionTreeRegressor(random_state=RANDOM_STATE)),
        ]
    )
    param_grid = {
        "model__max_depth": [16, 24, 32, None],
        "model__min_samples_leaf": [1, 2, 4],
        "model__ccp_alpha": [0.5, 1.0, 2.0],
    }
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        base_pipe,
        param_grid=param_grid,
        cv=cv,
        scoring={
            "r2": "r2",
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
        },
        refit="neg_rmse",
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    best_idx = int(search.best_index_)
    cv_res = search.cv_results_
    return {
        "pipeline": search.best_estimator_,
        "best_params": {
            "max_depth": search.best_params_["model__max_depth"],
            "min_samples_leaf": search.best_params_["model__min_samples_leaf"],
            "ccp_alpha": search.best_params_["model__ccp_alpha"],
        },
        "cv_r2_mean": float(cv_res["mean_test_r2"][best_idx]),
        "cv_r2_std": float(cv_res["std_test_r2"][best_idx]),
        "cv_mae_mean": float(-cv_res["mean_test_neg_mae"][best_idx]),
        "cv_rmse_mean": float(-cv_res["mean_test_neg_rmse"][best_idx]),
    }


def main() -> None:
    """Train and persist all 4 regression models."""
    bundle = train_all_models()
    print(f"Dataset rows: {len(bundle['df_clean'])} | Split: {len(bundle['X_train'])} train / {len(bundle['X_test'])} test")
    for key, info in bundle["models"].items():
        print(
            f"  - {key:15s} ({info['spec'].member}): "
            f"CV R2={info['cv_r2_mean']:.4f}+/-{info['cv_r2_std']:.4f}, "
            f"CV RMSE={info['cv_rmse_mean']:.2f}, "
            f"size={info['artifact_size_mb']:.2f} MB, "
            f"fit={info['train_seconds']:.2f}s"
        )
    print(f"Total model artifacts size: {bundle['total_artifact_size_mb']:.2f} MB")


if __name__ == "__main__":
    main()
