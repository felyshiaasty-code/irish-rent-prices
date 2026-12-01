"""Evaluation, fit diagnostics, learning curves, segmented error analysis, and 300 DPI figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules and "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, learning_curve
from sklearn.pipeline import Pipeline

from irish_rent_prices.download import PROJECT_ROOT
from irish_rent_prices.modeling import (
    MODELS_DIR,
    MODEL_SPECS,
    build_model_pipeline,
    train_all_models,
    train_sub_area_only_models,
    train_temporal_holdout_models,
    tune_pruned_decision_tree,
)
from irish_rent_prices.preprocessing import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

COMMUTER_COUNTIES = ["Wicklow", "Kildare", "Meath", "Louth"]
BEDROOMS_ORDER = [
    "One bed",
    "1 to 2 bed",
    "1 to 3 bed",
    "Two bed",
    "Three bed",
    "Four plus bed",
]


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 for regression predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def diagnose_fit(
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    cv_r2_mean: float,
    best_rmse: float | None = None,
) -> dict[str, Any]:
    """Classify Underfit, Overfit, or Good Fit from train vs test metrics."""
    r2_train = train_metrics["r2"]
    r2_test = test_metrics["r2"]
    rmse_train = train_metrics["rmse"]
    rmse_test = test_metrics["rmse"]
    mae_train = train_metrics["mae"]
    mae_test = test_metrics["mae"]

    r2_gap = round(r2_train - r2_test, 4)
    rmse_ratio = round(rmse_test / max(rmse_train, 1e-9), 2)
    mae_ratio = round(mae_test / max(mae_train, 1e-9), 2)

    if r2_train < 0.94 and r2_test < 0.94:
        status = "Underfit"
        if best_rmse and best_rmse > 0:
            vs_best = rmse_test / best_rmse
            comp_txt = f"masih ~{vs_best:.1f}x lebih besar dibanding XGBoost (EUR {best_rmse:.2f})"
        else:
            comp_txt = "tetap jauh di atas kapasitas non-linear"
        explanation = (
            f"Relative High Bias (Linear Baseline): meskipun Test R2 mencapai {r2_test:.4f}, "
            f"error RMSE (EUR {rmse_test:.2f}) {comp_txt} karena model linear aditif "
            "tidak menangkap interaksi non-linear antar fitur."
        )
    elif r2_gap >= 0.020 or rmse_ratio >= 2.5:
        status = "Overfit"
        explanation = (
            f"High Variance: model nearly memorizes training rows (Train R2={r2_train:.4f}, "
            f"RMSE=EUR {rmse_train:.2f}, MAE=EUR {mae_train:.2f}), then degrades sharply on unseen "
            f"test data (Test R2={r2_test:.4f}, gap={r2_gap:+.4f}, Test/Train RMSE ratio={rmse_ratio:.2f}x)."
        )
    else:
        status = "Good Fit"
        explanation = (
            f"Balanced Bias-Variance: strong generalization on unseen test data (Test R2={r2_test:.4f}, "
            f"5-Fold CV R2={cv_r2_mean:.4f}, Test RMSE=EUR {rmse_test:.2f}) with a controlled "
            f"Train-Test R2 gap ({r2_gap:+.4f}) and RMSE ratio ({rmse_ratio:.2f}x)."
        )

    return {
        "status": status,
        "r2_gap": r2_gap,
        "rmse_ratio": rmse_ratio,
        "mae_ratio": mae_ratio,
        "explanation": explanation,
    }


def compute_learning_curves(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_sizes: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0),
    cv_splits: int = 5,
) -> dict[str, dict[str, list[float]]]:
    """Compute 5-fold learning curve RMSE arrays inside ``X_train`` for all 4 models."""
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    curves: dict[str, dict[str, list[float]]] = {}

    for spec in MODEL_SPECS:
        pipe = build_model_pipeline(spec)
        sizes, train_scores, val_scores = learning_curve(
            pipe,
            X_train,
            y_train,
            train_sizes=list(train_sizes),
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        train_rmse = -train_scores
        val_rmse = -val_scores
        curves[spec.key] = {
            "train_sizes": [int(s) for s in sizes],
            "train_rmse_mean": [round(float(v), 2) for v in train_rmse.mean(axis=1)],
            "train_rmse_std": [round(float(v), 2) for v in train_rmse.std(axis=1)],
            "val_rmse_mean": [round(float(v), 2) for v in val_rmse.mean(axis=1)],
            "val_rmse_std": [round(float(v), 2) for v in val_rmse.std(axis=1)],
        }
    return curves


def extract_feature_importance(pipeline: Pipeline) -> dict[str, Any]:
    """Extract top transformed features and parent-feature aggregated importance."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(estimator, "feature_importances_"):
        raw_scores = np.asarray(estimator.feature_importances_, dtype=float)
        metric_type = "impurity_or_gain_importance"
    elif hasattr(estimator, "coef_"):
        raw_scores = np.abs(np.asarray(estimator.coef_, dtype=float))
        total = raw_scores.sum()
        if total > 0:
            raw_scores = raw_scores / total
        metric_type = "normalized_abs_coefficient"
    else:
        return {"metric_type": "unavailable", "grouped": [], "top_encoded": []}

    grouped_totals: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    top_pairs: list[dict[str, Any]] = []

    for fname, score in zip(feature_names, raw_scores):
        clean_name = fname.split("__", 1)[-1]
        parent = _resolve_parent_feature(clean_name)
        if parent in grouped_totals:
            grouped_totals[parent] += float(score)
        top_pairs.append({"feature": clean_name, "importance": round(float(score), 5)})

    grouped_list = sorted(
        (
            {"feature": k, "importance": round(v, 5)}
            for k, v in grouped_totals.items()
        ),
        key=lambda x: x["importance"],
        reverse=True,
    )
    top_pairs.sort(key=lambda x: x["importance"], reverse=True)

    return {
        "metric_type": metric_type,
        "grouped": grouped_list,
        "top_encoded": top_pairs[:20],
    }


def _resolve_parent_feature(encoded_name: str) -> str:
    """Map an encoded feature name back to its original input column."""
    for col in sorted(FEATURE_COLUMNS, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(f"{col}_"):
            return col
    return encoded_name


def compute_permutation_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 5,
) -> list[dict[str, Any]]:
    """Compute test-set permutation importance (EUR RMSE increase when shuffled)."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    rows = [
        {
            "feature": col,
            "rmse_increase_mean": round(float(mean), 2),
            "rmse_increase_std": round(float(std), 2),
        }
        for col, mean, std in zip(
            X_test.columns, perm.importances_mean, perm.importances_std
        )
    ]
    rows.sort(key=lambda r: r["rmse_increase_mean"], reverse=True)
    return rows


def compute_segmented_errors(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Break down test MAE, RMSE, bias, and sample count across domain segments."""
    eval_df = X_test.copy()
    eval_df["y_true"] = y_test.values
    eval_df["y_pred"] = y_pred
    eval_df["error"] = eval_df["y_pred"] - eval_df["y_true"]
    eval_df["abs_error"] = eval_df["error"].abs()
    eval_df["sq_error"] = eval_df["error"] ** 2

    def _agg_segment(group_col: str, label_map: dict[Any, str] | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key, grp in eval_df.groupby(group_col, observed=True):
            label = label_map.get(key, str(key)) if label_map else str(key)
            rows.append(
                {
                    "segment": label,
                    "n": int(len(grp)),
                    "mean_rent": round(float(grp["y_true"].mean()), 2),
                    "mae": round(float(grp["abs_error"].mean()), 2),
                    "rmse": round(float(np.sqrt(grp["sq_error"].mean())), 2),
                    "mean_bias": round(float(grp["error"].mean()), 2),
                }
            )
        rows.sort(key=lambda r: r["mae"])
        return rows

    by_county = _agg_segment("county")
    return {
        "by_dublin": _agg_segment("is_dublin", {1: "Dublin", 0: "Non-Dublin"}),
        "by_property_type": _agg_segment("property_type"),
        "by_bedrooms": _agg_segment("bedrooms"),
        "by_county_aggregate": _agg_segment(
            "is_county_aggregate",
            {1: "County Average (Aggregate)", 0: "Specific Sub-Area"},
        ),
        "by_county": by_county,
        "top_5_accurate_counties": by_county[:5],
        "top_5_highest_error_counties": list(reversed(by_county[-5:])),
    }


def _compute_dataset_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core rent summary statistics for full or sub-area datasets."""
    dublin_mean = float(df.loc[df["is_dublin"] == 1, "rent_euro"].mean())
    non_dublin_mean = float(df.loc[df["is_dublin"] == 0, "rent_euro"].mean())
    h1_2020_mean = float(df.loc[df["half_year"] == "2020H1", "rent_euro"].mean())
    h1_2025_mean = float(df.loc[df["half_year"] == "2025H1", "rent_euro"].mean())
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "overall_mean_rent": round(float(df["rent_euro"].mean()), 2),
        "overall_median_rent": round(float(df["rent_euro"].median()), 2),
        "dublin_mean_rent": round(dublin_mean, 2),
        "non_dublin_mean_rent": round(non_dublin_mean, 2),
        "dublin_premium_pct": round((dublin_mean / non_dublin_mean - 1.0) * 100, 1),
        "h1_2020_mean_rent": round(h1_2020_mean, 2),
        "h1_2025_mean_rent": round(h1_2025_mean, 2),
        "growth_2020_2025_pct": round((h1_2025_mean / h1_2020_mean - 1.0) * 100, 1),
    }


def build_app_metadata(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Create lightweight aggregate lookup metadata for Streamlit Cloud deployment."""
    dataset_stats = _compute_dataset_summary_stats(df_clean)
    df_sub = df_clean[df_clean["is_county_aggregate"] == 0]
    sub_area_stats = _compute_dataset_summary_stats(df_sub)

    counties_meta: dict[str, dict[str, Any]] = {}
    for county, grp in df_clean.groupby("county"):
        sub_areas = sorted(
            grp.loc[grp["is_county_aggregate"] == 0, "area"].unique().tolist()
        )
        city_areas = sorted(
            grp.loc[(grp["is_county_aggregate"] == 0) & (grp["is_city"] == 1), "area"]
            .unique()
            .tolist()
        )
        agg_city_vals = grp.loc[grp["is_county_aggregate"] == 1, "is_city"]
        agg_is_city = int(agg_city_vals.iloc[0]) if len(agg_city_vals) > 0 else 0
        counties_meta[str(county)] = {
            "province": str(grp["province"].iloc[0]),
            "is_dublin": int(grp["is_dublin"].iloc[0]),
            "areas": sub_areas,
            "city_areas": city_areas,
            "county_aggregate_is_city": agg_is_city,
        }

    bedrooms_to_num = (
        df_clean[["bedrooms", "bedrooms_num"]]
        .drop_duplicates()
        .set_index("bedrooms")["bedrooms_num"]
        .to_dict()
    )
    bedrooms_options = [b for b in BEDROOMS_ORDER if b in bedrooms_to_num]

    overall_trend: list[dict[str, Any]] = []
    for (tp, hy, yr, hf), grp in df_clean.groupby(
        ["time_period", "half_year", "year", "half"]
    ):
        overall_trend.append(
            {
                "time_period": int(tp),
                "half_year": str(hy),
                "year": int(yr),
                "half": int(hf),
                "mean_rent": round(float(grp["rent_euro"].mean()), 2),
                "median_rent": round(float(grp["rent_euro"].median()), 2),
                "dublin_mean": round(
                    float(grp.loc[grp["is_dublin"] == 1, "rent_euro"].mean()), 2
                ),
                "non_dublin_mean": round(
                    float(grp.loc[grp["is_dublin"] == 0, "rent_euro"].mean()), 2
                ),
            }
        )
    overall_trend.sort(key=lambda r: r["time_period"])

    county_latest: dict[str, dict[str, Any]] = {}
    county_series: dict[str, list[dict[str, Any]]] = {}
    for county, grp in df_clean.groupby("county"):
        c_str = str(county)
        series = []
        for (tp, hy), tgrp in grp.groupby(["time_period", "half_year"]):
            series.append(
                {
                    "time_period": int(tp),
                    "half_year": str(hy),
                    "mean_rent": round(float(tgrp["rent_euro"].mean()), 2),
                    "median_rent": round(float(tgrp["rent_euro"].median()), 2),
                }
            )
        series.sort(key=lambda r: r["time_period"])
        county_series[c_str] = series
        first_mean = series[0]["mean_rent"]
        latest_mean = series[-1]["mean_rent"]
        growth_pct = round((latest_mean / first_mean - 1.0) * 100, 1)
        county_latest[c_str] = {
            "overall_mean": round(float(grp["rent_euro"].mean()), 2),
            "overall_median": round(float(grp["rent_euro"].median()), 2),
            "start_half_year": series[0]["half_year"],
            "start_mean": first_mean,
            "latest_half_year": series[-1]["half_year"],
            "latest_mean": latest_mean,
            "growth_pct": growth_pct,
            "n_rows": int(len(grp)),
        }

    segment_benchmarks: dict[str, dict[str, Any]] = {}
    for (county, ptype, bed), grp in df_clean.groupby(
        ["county", "property_type", "bedrooms"]
    ):
        latest_tp = int(grp["time_period"].max())
        latest_grp = grp[grp["time_period"] == latest_tp]
        key = f"{county}|{ptype}|{bed}"
        segment_benchmarks[key] = {
            "mean_rent": round(float(grp["rent_euro"].mean()), 2),
            "latest_half_year": str(latest_grp["half_year"].iloc[0]),
            "latest_mean_rent": round(float(latest_grp["rent_euro"].mean()), 2),
            "count": int(len(grp)),
        }

    valid_combinations: dict[str, int] = {}
    sub_area_segment_benchmarks: dict[str, dict[str, Any]] = {}
    for (county, area, ptype, bed), grp in df_clean.groupby(
        ["county", "area", "property_type", "bedrooms"]
    ):
        combo_key = f"{county}|{area}|{ptype}|{bed}"
        valid_combinations[combo_key] = int(len(grp))
        if int(grp["is_county_aggregate"].iloc[0]) == 0:
            latest_tp = int(grp["time_period"].max())
            latest_grp = grp[grp["time_period"] == latest_tp]
            sub_area_segment_benchmarks[combo_key] = {
                "mean_rent": round(float(grp["rent_euro"].mean()), 2),
                "latest_half_year": str(latest_grp["half_year"].iloc[0]),
                "latest_mean_rent": round(float(latest_grp["rent_euro"].mean()), 2),
                "count": int(len(grp)),
            }

    commuter_primary_towns: dict[str, list[str]] = {}
    for cc in COMMUTER_COUNTIES:
        sub_counts = (
            df_sub[df_sub["county"] == cc]["area"].value_counts().head(5).index.tolist()
        )
        commuter_primary_towns[cc] = [str(a) for a in sub_counts]

    return {
        "dataset_stats": dataset_stats,
        "sub_area_stats": sub_area_stats,
        "counties": counties_meta,
        "county_list": sorted(counties_meta.keys()),
        "property_types": sorted(df_clean["property_type"].unique().tolist()),
        "bedrooms_options": bedrooms_options,
        "bedrooms_to_num": {str(k): float(v) for k, v in bedrooms_to_num.items()},
        "years": sorted(int(y) for y in df_clean["year"].unique()),
        "halves": sorted(int(h) for h in df_clean["half"].unique()),
        "commuter_counties": COMMUTER_COUNTIES,
        "commuter_primary_towns": commuter_primary_towns,
        "historical_half_year_overall": overall_trend,
        "historical_county_latest": county_latest,
        "historical_county_series": county_series,
        "historical_segment_benchmarks": segment_benchmarks,
        "sub_area_segment_benchmarks": sub_area_segment_benchmarks,
        "valid_combinations": valid_combinations,
    }


def generate_figures(
    df_clean: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_results: dict[str, dict[str, Any]],
    learning_curves: dict[str, dict[str, list[float]]],
    segmented_errors: dict[str, Any],
    best_model_key: str,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate 6 high-resolution 300 DPI PNG figures for slides and PDF report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    # 1. Rent Distribution & Dublin vs Non-Dublin Gap
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df_clean["rent_euro"], bins=45, kde=True, color="#1D4ED8", ax=axes[0])
    mean_val = df_clean["rent_euro"].mean()
    med_val = df_clean["rent_euro"].median()
    axes[0].axvline(mean_val, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean: EUR {mean_val:,.2f}")
    axes[0].axvline(med_val, color="#059669", linestyle="-.", linewidth=1.8, label=f"Median: EUR {med_val:,.2f}")
    axes[0].set_title("Distribution of Monthly Rent (irish_rent_specific.csv, n=22,484)")
    axes[0].set_xlabel("Monthly Rent (EUR)")
    axes[0].set_ylabel("Observations")
    axes[0].legend()

    plot_df = df_clean.assign(
        Region=df_clean["is_dublin"].map({1: "Dublin", 0: "Non-Dublin"})
    )
    sns.boxplot(
        data=plot_df,
        x="Region",
        y="rent_euro",
        hue="Region",
        palette={"Dublin": "#DC2626", "Non-Dublin": "#0D9488"},
        legend=False,
        ax=axes[1],
    )
    dub_mean = df_clean.loc[df_clean["is_dublin"] == 1, "rent_euro"].mean()
    non_dub_mean = df_clean.loc[df_clean["is_dublin"] == 0, "rent_euro"].mean()
    gap_pct = (dub_mean / non_dub_mean - 1.0) * 100
    axes[1].set_title(
        f"Dublin (EUR {dub_mean:,.2f}) vs Non-Dublin (EUR {non_dub_mean:,.2f}) (+{gap_pct:.1f}%)"
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Monthly Rent (EUR)")

    fig.tight_layout()
    p1 = figures_dir / "01_eda_rent_distribution_and_dublin_gap.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Half-Year Rent Trend (2020H1 - 2025H1)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    tier_df = df_clean.copy()
    tier_df["Market Tier"] = np.where(
        tier_df["county"] == "Dublin",
        "Dublin",
        np.where(
            tier_df["county"].isin(COMMUTER_COUNTIES),
            "Commuter Belt (Wicklow, Kildare, Meath, Louth)",
            "Rest of Ireland",
        ),
    )
    trend = (
        tier_df.groupby(["time_period", "half_year", "Market Tier"], as_index=False)[
            "rent_euro"
        ]
        .mean()
        .sort_values("time_period")
    )
    overall_hy = (
        df_clean.groupby(["time_period", "half_year"], as_index=False)["rent_euro"]
        .mean()
        .sort_values("time_period")
    )
    sns.lineplot(
        data=trend,
        x="half_year",
        y="rent_euro",
        hue="Market Tier",
        marker="o",
        linewidth=2.3,
        palette={
            "Dublin": "#DC2626",
            "Commuter Belt (Wicklow, Kildare, Meath, Louth)": "#D97706",
            "Rest of Ireland": "#0D9488",
        },
        ax=ax,
    )
    ax.plot(
        overall_hy["half_year"],
        overall_hy["rent_euro"],
        linestyle="--",
        color="#1E293B",
        marker="s",
        linewidth=1.8,
        label="National Overall Mean (2020H1: EUR 1,209.00 -> 2025H1: EUR 1,497.05)",
    )
    ax.set_title("Irish Rent Price Trajectory (2020H1 - 2025H1): Dublin vs Commuter Belt vs Rest of Ireland")
    ax.set_xlabel("Half-Year Period")
    ax.set_ylabel("Mean Monthly Rent (EUR)")
    ax.set_ylim(750, 2280)
    ax.tick_params(axis="x", rotation=40)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=9)
    fig.tight_layout()
    p2 = figures_dir / "02_eda_rent_trend_2020_2025.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Model Comparison: Train vs Test R2 and RMSE + Fit Status
    comp_rows = []
    for key in [s.key for s in MODEL_SPECS]:
        m = model_results[key]
        short_label = f"{m['display_name'].split(' (')[0]}\n[{m['fit_diagnosis']['status']}]"
        comp_rows.append(
            {
                "Model": short_label,
                "Train R2": m["train_metrics"]["r2"],
                "Test R2": m["test_metrics"]["r2"],
                "Train RMSE": m["train_metrics"]["rmse"],
                "Test RMSE": m["test_metrics"]["rmse"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    x = np.arange(len(comp_df))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, comp_df["Train R2"], width=w, label="Train R2", color="#64748B")
    b2 = axes[0].bar(x + w / 2, comp_df["Test R2"], width=w, label="Test R2", color="#2563EB")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_df["Model"], fontsize=9)
    axes[0].set_ylim(0.85, 1.042)
    axes[0].set_ylabel("R2 Score")
    axes[0].set_title("Model Fit Comparison: Train vs Test R2")
    axes[0].legend(loc="upper left", ncol=2, frameon=True)
    for bar in list(b1) + list(b2):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.0025,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    b3 = axes[1].bar(x - w / 2, comp_df["Train RMSE"], width=w, label="Train RMSE", color="#94A3B8")
    b4 = axes[1].bar(x + w / 2, comp_df["Test RMSE"], width=w, label="Test RMSE", color="#DC2626")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(comp_df["Model"], fontsize=9)
    axes[1].set_ylim(0, 178)
    axes[1].set_ylabel("RMSE (EUR / month)")
    axes[1].set_title("Model Error Comparison: Train vs Test RMSE (Lower is Better)")
    axes[1].legend(loc="upper right", frameon=True)
    for bar in list(b3) + list(b4):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.5,
            f"EUR {bar.get_height():.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    p3 = figures_dir / "03_model_comparison_train_vs_test.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Learning Curves (2x2 Grid)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for ax, spec in zip(axes.flat, MODEL_SPECS):
        lc = learning_curves[spec.key]
        status = model_results[spec.key]["fit_diagnosis"]["status"]
        sizes = lc["train_sizes"]
        tr_mean = np.array(lc["train_rmse_mean"])
        tr_std = np.array(lc["train_rmse_std"])
        va_mean = np.array(lc["val_rmse_mean"])
        va_std = np.array(lc["val_rmse_std"])

        ax.plot(sizes, tr_mean, "o-", color="#2563EB", label="Train RMSE")
        ax.fill_between(sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.15, color="#2563EB")
        ax.plot(sizes, va_mean, "s-", color="#DC2626", label="5-Fold CV RMSE")
        ax.fill_between(sizes, va_mean - va_std, va_mean + va_std, alpha=0.15, color="#DC2626")
        ax.set_title(f"{spec.display_name} [{status}]", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Training Sample Size")
        ax.set_ylabel("RMSE (EUR)")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(True, alpha=0.4)

    fig.suptitle(
        "Learning Curves (5-Fold CV on Training Split): High Bias vs High Variance vs Good Fit",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p4 = figures_dir / "04_learning_curves.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Residual & Segmented Error Analysis for Champion Model
    best_info = model_results[best_model_key]
    y_pred_best = np.asarray(best_info["_y_test_pred"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes[0].scatter(y_test, y_pred_best, alpha=0.25, s=14, color="#2563EB", edgecolors="none")
    min_v = float(min(y_test.min(), y_pred_best.min()))
    max_v = float(max(y_test.max(), y_pred_best.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.8, label="Perfect Prediction (y = x)")
    axes[0].set_title(
        f"Actual vs Predicted Rent ({best_info['display_name']})\n"
        f"Test R2={best_info['test_metrics']['r2']:.4f}, RMSE=EUR {best_info['test_metrics']['rmse']:.2f}, MAE=EUR {best_info['test_metrics']['mae']:.2f}"
    )
    axes[0].set_xlabel("Actual Monthly Rent (EUR)")
    axes[0].set_ylabel("Predicted Monthly Rent (EUR)")
    axes[0].legend()

    seg_prop = pd.DataFrame(segmented_errors["by_property_type"]).sort_values("mae", ascending=True)
    axes[1].barh(seg_prop["segment"], seg_prop["mae"], color="#0D9488", label="MAE (EUR)")
    for idx, (_, row) in enumerate(seg_prop.iterrows()):
        axes[1].text(
            row["mae"] + 1.2,
            idx,
            f"MAE EUR {row['mae']:.1f} | RMSE EUR {row['rmse']:.1f} (n={int(row['n'])})",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, max(72.0, seg_prop["mae"].max() * 1.95))
    axes[1].set_title("Segmented Test Error by Property Type (Champion Model)")
    axes[1].set_xlabel("Test MAE (EUR / month)")

    fig.tight_layout()
    p5 = figures_dir / "05_residual_and_segmented_error.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Feature Importance (Test Permutation Importance + Random Forest Impurity Share)
    perm_rows = best_info.get("permutation_importance", [])
    perm_df = pd.DataFrame(perm_rows).sort_values("rmse_increase_mean", ascending=True)
    rf_grp_df = pd.DataFrame(
        model_results["random_forest"]["feature_importance"]["grouped"]
    ).sort_values("importance", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    if not perm_df.empty:
        axes[0].barh(
            perm_df["feature"],
            perm_df["rmse_increase_mean"],
            xerr=perm_df["rmse_increase_std"],
            color="#1D4ED8",
            capsize=3,
        )
        for idx, (_, row) in enumerate(perm_df.iterrows()):
            axes[0].text(
                row["rmse_increase_mean"] + row["rmse_increase_std"] + 4,
                idx,
                f"+EUR {row['rmse_increase_mean']:.1f}",
                va="center",
                fontsize=8.5,
            )
        axes[0].set_xlim(0, perm_df["rmse_increase_mean"].max() * 1.25)
    axes[0].set_title(
        f"Test-Set Permutation Importance ({best_info['display_name']})"
    )
    axes[0].set_xlabel("RMSE Increase When Feature Shuffled (EUR / month)")

    axes[1].barh(rf_grp_df["feature"], rf_grp_df["importance"] * 100, color="#7C3AED")
    for idx, (_, row) in enumerate(rf_grp_df.iterrows()):
        axes[1].text(
            row["importance"] * 100 + 0.6,
            idx,
            f"{row['importance'] * 100:.1f}%",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, rf_grp_df["importance"].max() * 100 * 1.18)
    axes[1].set_title("Random Forest Aggregated Feature Importance")
    axes[1].set_xlabel("Relative Impurity Reduction (%)")

    fig.tight_layout()
    p6 = figures_dir / "06_feature_importance.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p6)

    return saved_paths


def evaluate_temporal_holdout(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Evaluate all 4 models chronologically: train 2020-2024 -> test 2025H1."""
    temp_bundle = train_temporal_holdout_models(df_clean, cutoff_year=2024)
    X_tr, X_te = temp_bundle["X_train"], temp_bundle["X_test"]
    y_tr, y_te = temp_bundle["y_train"], temp_bundle["y_test"]

    models_out: dict[str, Any] = {}
    for spec in MODEL_SPECS:
        pipe = temp_bundle["pipelines"][spec.key]
        pred_tr = pipe.predict(X_tr)
        pred_te = pipe.predict(X_te)
        tr_m = compute_regression_metrics(y_tr, pred_tr)
        te_m = compute_regression_metrics(y_te, pred_te)
        models_out[spec.key] = {
            "display_name": spec.display_name,
            "train_metrics": tr_m,
            "test_metrics": te_m,
            "mean_bias_test": round(float(np.mean(pred_te - y_te.values)), 2),
        }

    return {
        "train_period": "2020H1-2024H2",
        "test_period": "2025H1",
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "models": models_out,
    }


def evaluate_sub_area_only(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Evaluate all 4 models strictly on sub-area observations (is_county_aggregate == 0)."""
    sub_bundle = train_sub_area_only_models(df_clean)
    df_sub = sub_bundle["df_sub"]
    X_tr, X_te = sub_bundle["X_train"], sub_bundle["X_test"]
    y_tr, y_te = sub_bundle["y_train"], sub_bundle["y_test"]

    models_out: dict[str, Any] = {}
    for spec in MODEL_SPECS:
        pipe = sub_bundle["pipelines"][spec.key]
        tr_m = compute_regression_metrics(y_tr, pipe.predict(X_tr))
        te_m = compute_regression_metrics(y_te, pipe.predict(X_te))
        models_out[spec.key] = {
            "display_name": spec.display_name,
            "train_metrics": tr_m,
            "test_metrics": te_m,
        }

    return {
        "eda_summary": _compute_dataset_summary_stats(df_sub),
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "models": models_out,
    }


def evaluate_decision_tree_pruning(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    before_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compare unconstrained Decision Tree vs CV-tuned Pruned Decision Tree."""
    tuned = tune_pruned_decision_tree(X_train, y_train, cv_splits=5)
    pruned_pipe: Pipeline = tuned["pipeline"]
    tr_m = compute_regression_metrics(y_train, pruned_pipe.predict(X_train))
    te_m = compute_regression_metrics(y_test, pruned_pipe.predict(X_test))
    diag = diagnose_fit(tr_m, te_m, cv_r2_mean=tuned["cv_r2_mean"])

    return {
        "before_pruning": {
            "label": "Decision Tree (Unconstrained)",
            "params": "max_depth=None, min_samples_leaf=1",
            "train_metrics": before_summary["train_metrics"],
            "test_metrics": before_summary["test_metrics"],
            "cv_r2_mean": before_summary["cv_metrics"]["r2_mean"],
            "r2_gap": before_summary["fit_diagnosis"]["r2_gap"],
            "rmse_ratio": before_summary["fit_diagnosis"]["rmse_ratio"],
            "status": before_summary["fit_diagnosis"]["status"],
        },
        "after_pruning": {
            "label": "Decision Tree (Pruned via 5-Fold CV)",
            "params": (
                f"max_depth={tuned['best_params']['max_depth']}, "
                f"min_samples_leaf={tuned['best_params']['min_samples_leaf']}, "
                f"ccp_alpha={tuned['best_params']['ccp_alpha']}"
            ),
            "best_params": tuned["best_params"],
            "train_metrics": tr_m,
            "test_metrics": te_m,
            "cv_r2_mean": round(tuned["cv_r2_mean"], 4),
            "cv_rmse_mean": round(tuned["cv_rmse_mean"], 2),
            "r2_gap": diag["r2_gap"],
            "rmse_ratio": diag["rmse_ratio"],
            "status": diag["status"],
        },
    }


def run_full_evaluation(
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Train all 4 models, compute metrics/learning curves/segments, and persist JSON + PNG outputs."""
    bundle = train_all_models(models_dir=models_dir)
    df_clean = bundle["df_clean"]
    X_train = bundle["X_train"]
    X_test = bundle["X_test"]
    y_train = bundle["y_train"]
    y_test = bundle["y_test"]

    model_summaries: dict[str, dict[str, Any]] = {}
    raw_evals: dict[str, tuple[dict[str, float], dict[str, float], dict[str, Any]]] = {}
    best_key = ""
    best_test_rmse = float("inf")

    for spec in MODEL_SPECS:
        trained = bundle["models"][spec.key]
        pipeline: Pipeline = trained["pipeline"]
        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)

        train_metrics = compute_regression_metrics(y_train, y_train_pred)
        test_metrics = compute_regression_metrics(y_test, y_test_pred)
        if test_metrics["rmse"] < best_test_rmse:
            best_test_rmse = test_metrics["rmse"]
            best_key = spec.key
        raw_evals[spec.key] = (train_metrics, test_metrics, {"trained": trained, "y_test_pred": y_test_pred})

    for spec in MODEL_SPECS:
        train_metrics, test_metrics, extra = raw_evals[spec.key]
        trained = extra["trained"]
        y_test_pred = extra["y_test_pred"]
        pipeline = trained["pipeline"]
        fit_diag = diagnose_fit(
            train_metrics=train_metrics,
            test_metrics=test_metrics,
            cv_r2_mean=trained["cv_r2_mean"],
            best_rmse=best_test_rmse,
        )
        fi = extract_feature_importance(pipeline)

        model_summaries[spec.key] = {
            "key": spec.key,
            "display_name": spec.display_name,
            "member": spec.member,
            "algorithm_family": spec.algorithm_family,
            "expected_fit_role": spec.expected_fit_role,
            "hyperparameters_summary": spec.hyperparameters_summary,
            "train_seconds": trained["train_seconds"],
            "artifact_size_mb": trained["artifact_size_mb"],
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "cv_metrics": {
                "folds": 5,
                "r2_mean": round(trained["cv_r2_mean"], 4),
                "r2_std": round(trained["cv_r2_std"], 4),
                "mae_mean": round(trained["cv_mae_mean"], 2),
                "mae_std": round(trained["cv_mae_std"], 2),
                "rmse_mean": round(trained["cv_rmse_mean"], 2),
                "rmse_std": round(trained["cv_rmse_std"], 2),
            },
            "fit_diagnosis": fit_diag,
            "feature_importance": fi,
            "_y_test_pred": y_test_pred,
        }

    learning_curves = compute_learning_curves(X_train, y_train)
    best_pipeline: Pipeline = bundle["models"][best_key]["pipeline"]
    perm_importance = compute_permutation_importance(best_pipeline, X_test, y_test)
    model_summaries[best_key]["permutation_importance"] = perm_importance
    segmented_errors = compute_segmented_errors(
        X_test=X_test,
        y_test=y_test,
        y_pred=model_summaries[best_key]["_y_test_pred"],
    )

    temporal_holdout = evaluate_temporal_holdout(df_clean)
    sub_area_only = evaluate_sub_area_only(df_clean)
    dt_pruning = evaluate_decision_tree_pruning(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        before_summary=model_summaries["decision_tree"],
    )

    figure_paths = generate_figures(
        df_clean=df_clean,
        X_test=X_test,
        y_test=y_test,
        model_results=model_summaries,
        learning_curves=learning_curves,
        segmented_errors=segmented_errors,
        best_model_key=best_key,
        figures_dir=figures_dir,
    )

    # Strip numpy prediction arrays before JSON serialization
    serializable_models = {
        k: {mk: mv for mk, mv in v.items() if mk != "_y_test_pred"}
        for k, v in model_summaries.items()
    }

    metrics_payload = {
        "dataset_file": "irish_rent_specific.csv",
        "cleaning_summary": bundle["clean_summary"],
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": 0.2,
            "random_state": RANDOM_STATE,
            "feature_count": len(FEATURE_COLUMNS),
            "features": FEATURE_COLUMNS,
        },
        "best_model_key": best_key,
        "total_artifact_size_mb": bundle["total_artifact_size_mb"],
        "models": serializable_models,
        "learning_curves": learning_curves,
        "segmented_errors_best_model": segmented_errors,
        "temporal_holdout_validation": temporal_holdout,
        "sub_area_only_validation": sub_area_only,
        "decision_tree_pruning_experiment": dt_pruning,
        "figures": [str(p.relative_to(PROJECT_ROOT)) for p in figure_paths],
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = models_dir / "metrics_summary.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    app_metadata = build_app_metadata(df_clean)
    metadata_path = models_dir / "app_metadata.json"
    metadata_path.write_text(json.dumps(app_metadata, indent=2), encoding="utf-8")

    return metrics_payload


def main() -> None:
    """Execute full Phase 2 training, evaluation, and artifact generation."""
    summary = run_full_evaluation()
    print("\n=== Phase 2 Evaluation Summary ===")
    print(f"Best model: {summary['best_model_key']} | Total artifacts: {summary['total_artifact_size_mb']:.2f} MB")
    for key, m in summary["models"].items():
        tr = m["train_metrics"]
        te = m["test_metrics"]
        cv = m["cv_metrics"]
        fd = m["fit_diagnosis"]
        print(
            f"{m['display_name']:36s} | {m['member']} | {fd['status']:8s} | "
            f"Train R2={tr['r2']:.4f} Test R2={te['r2']:.4f} (gap={fd['r2_gap']:+.4f}) | "
            f"Train RMSE={tr['rmse']:6.2f} Test RMSE={te['rmse']:6.2f} (ratio={fd['rmse_ratio']:.2f}x) | "
            f"Test MAE={te['mae']:6.2f} Test MSE={te['mse']:8.2f} | "
            f"CV5 R2={cv['r2_mean']:.4f}+/-{cv['r2_std']:.4f} ({m['artifact_size_mb']:.2f} MB)"
        )


if __name__ == "__main__":
    main()
