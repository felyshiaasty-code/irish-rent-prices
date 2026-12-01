"""FairRent IE — Aplikasi Cek Kewajaran Sewa & Pemetaan Pasar Hunian Irlandia."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
COUNTY_AVG_KEY = "__COUNTY_AVG__"

MODEL_ORDER = ["xgboost", "random_forest", "decision_tree", "ridge_baseline"]

MODEL_SHORT_LABELS: dict[str, str] = {
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "ridge_baseline": "Ridge",
}

PROPERTY_TYPE_LABELS: dict[str, str] = {
    "Apartment": "Apartemen",
    "Detached house": "Rumah Terpisah (Detached)",
    "Semi detached house": "Rumah Kopel (Semi-Detached)",
    "Terrace house": "Rumah Deret (Terrace)",
    "Other flats": "Flat / Unit Lainnya",
}

BEDROOM_LABELS: dict[str, str] = {
    "One bed": "1 Kamar",
    "1 to 2 bed": "1–2 Kamar",
    "1 to 3 bed": "1–3 Kamar",
    "Two bed": "2 Kamar",
    "Three bed": "3 Kamar",
    "Four plus bed": "4+ Kamar",
}

FEATURE_HUMAN_LABELS: dict[str, str] = {
    "is_dublin": "Lokasi Dublin",
    "bedrooms_num": "Jumlah Kamar",
    "area": "Sub-Area",
    "county": "County",
    "property_type": "Tipe Properti",
    "year": "Tahun",
    "is_city": "Area Kota",
    "province": "Provinsi",
    "bedrooms": "Kategori Kamar",
    "half": "Semester",
    "is_county_aggregate": "Agregat County",
}

MODEL_DIAGNOSIS_ID: dict[str, str] = {
    "ridge_baseline": (
        "Bias tinggi: error latih dan uji sama-sama tinggi karena bobot linear "
        "gagal menangkap interaksi lokasi, tipe properti, kamar, dan waktu."
    ),
    "decision_tree": (
        "Varians tinggi: pohon tanpa batas kedalaman menghafal data latih "
        "(RMSE €5) sehingga error melonjak 17,07× pada data uji."
    ),
    "random_forest": (
        "Seimbang: rata-rata 40 pohon menekan varians secara signifikan "
        "dan menurunkan error uji tanpa kehilangan pola non-linear."
    ),
    "xgboost": (
        "Terbaik (Champion): boosting bertahap menghasilkan akurasi tertinggi "
        "dan selisih R² latih–uji terketat (+0,0082)."
    ),
}

BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "Good Deal": ("#ECFDF5", "#065F46", "#6EE7B7"),
    "Fair Price": ("#EFF6FF", "#1E40AF", "#93C5FD"),
    "Overpriced": ("#FEF2F2", "#991B1B", "#FCA5A5"),
    "Good Fit": ("#ECFDF5", "#065F46", "#6EE7B7"),
    "Overfit": ("#FEF2F2", "#991B1B", "#FCA5A5"),
    "Underfit": ("#FFFBEB", "#92400E", "#FCD34D"),
}


def fmt_eur(value: float, show_sign: bool = False) -> str:
    """Format a Euro value rounded to whole integer using Indonesian dot grouping."""
    rounded = int(round(value))
    sign = "+" if show_sign and rounded > 0 else ("-" if rounded < 0 else "")
    return f"{sign}€{abs(rounded):,}".replace(",", ".")


def fmt_dec(value: float, decimals: int = 1, show_sign: bool = False) -> str:
    """Format decimal number with Indonesian comma decimal separator."""
    formatted = f"{value:+.{decimals}f}" if show_sign else f"{value:.{decimals}f}"
    return formatted.replace(".", ",")


@st.cache_data(show_spinner=False)
def load_json_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load precomputed evaluation metrics and lightweight app metadata."""
    metrics = json.loads((MODELS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((MODELS_DIR / "app_metadata.json").read_text(encoding="utf-8"))
    return metrics, metadata


@st.cache_resource(show_spinner=False)
def load_model(model_key: str) -> Any:
    """Load a compressed scikit-learn/XGBoost Pipeline artifact from ``models/``."""
    return joblib.load(MODELS_DIR / f"{model_key}.joblib")


def render_badge(label: str, extra_text: str = "") -> str:
    """Render an accessible high-contrast pill badge."""
    bg, fg, border = BADGE_STYLES.get(label, ("#F1F5F9", "#0F172A", "#CBD5E1"))
    text = f"{label} {extra_text}".strip()
    return (
        f'<span style="display:inline-block;padding:0.2rem 0.65rem;border-radius:999px;'
        f"background:{bg};color:{fg};border:1px solid {border};font-weight:700;"
        f'font-size:0.8rem;line-height:1.3;white-space:nowrap;">{text}</span>'
    )


def render_kpi_card(
    title: str,
    value: str,
    subtitle: str = "",
    accent_color: str = "#0F172A",
) -> str:
    """Render a clean, fixed-proportion HTML KPI card that never clips values."""
    sub_html = (
        f'<div style="margin-top:0.35rem;font-size:0.8rem;color:#475569;line-height:1.35;">{subtitle}</div>'
        if subtitle
        else ""
    )
    return (
        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;'
        'padding:0.9rem 1rem;min-height:140px;display:flex;flex-direction:column;'
        'justify-content:space-between;box-shadow:0 1px 2px rgba(15,23,42,0.04);">'
        '<div>'
        f'<div style="font-size:0.8rem;font-weight:600;color:#64748B;margin-bottom:0.35rem;">{title}</div>'
        f'<div style="font-size:clamp(1.02rem, 1.35vw, 1.28rem);font-weight:700;color:{accent_color};line-height:1.25;white-space:nowrap;">{value}</div>'
        '</div>'
        f"{sub_html}"
        "</div>"
    )


def build_feature_row(
    metadata: dict[str, Any],
    county: str,
    area_choice: str,
    property_type: str,
    bedrooms: str,
    year: int,
    half: int,
) -> pd.DataFrame:
    """Construct single-row input DataFrame matching the training Pipeline schema."""
    c_meta = metadata["counties"][county]
    is_aggregate = 1 if area_choice == COUNTY_AVG_KEY else 0
    resolved_area = county if is_aggregate else area_choice
    if is_aggregate:
        is_city = int(c_meta["county_aggregate_is_city"])
    else:
        is_city = 1 if resolved_area in c_meta["city_areas"] else 0

    return pd.DataFrame(
        [
            {
                "year": int(year),
                "half": int(half),
                "bedrooms_num": float(metadata["bedrooms_to_num"][bedrooms]),
                "is_dublin": int(c_meta["is_dublin"]),
                "is_city": int(is_city),
                "is_county_aggregate": int(is_aggregate),
                "county": county,
                "province": c_meta["province"],
                "property_type": property_type,
                "bedrooms": bedrooms,
                "area": resolved_area,
            }
        ]
    )


def predict_fair_rent(
    model_key: str,
    metadata: dict[str, Any],
    county: str,
    area_choice: str,
    property_type: str,
    bedrooms: str,
    year: int,
    half: int,
) -> float:
    """Predict monthly rent in EUR using the selected model pipeline."""
    pipeline = load_model(model_key)
    row = build_feature_row(
        metadata=metadata,
        county=county,
        area_choice=area_choice,
        property_type=property_type,
        bedrooms=bedrooms,
        year=year,
        half=half,
    )
    return max(float(pipeline.predict(row)[0]), 0.0)


def compute_fair_band(
    pred_rent: float,
    is_dublin: int,
    active_model_key: str,
    metrics: dict[str, Any],
) -> tuple[float, float, float, float, str]:
    """Compute adaptive tolerance band: max(5% prediction, segmented/model MAE)."""
    pct_band = 0.05 * pred_rent
    if active_model_key == metrics["best_model_key"]:
        by_dub = {
            row["segment"]: float(row["mae"])
            for row in metrics["segmented_errors_best_model"]["by_dublin"]
        }
        base_mae = by_dub["Dublin"] if is_dublin else by_dub["Non-Dublin"]
        region_txt = "Dublin" if is_dublin else "Non-Dublin"
        mae_source = f"MAE Segmen {region_txt} ({fmt_eur(base_mae)})"
    else:
        base_mae = float(metrics["models"][active_model_key]["test_metrics"]["mae"])
        mae_source = f"MAE Uji {MODEL_SHORT_LABELS[active_model_key]} ({fmt_eur(base_mae)})"

    tolerance = max(pct_band, base_mae)
    return pred_rent - tolerance, pred_rent + tolerance, tolerance, pct_band, mae_source


def classify_asking_rent(
    asking_rent: float,
    pred_rent: float,
    low_fair: float,
    high_fair: float,
) -> tuple[str, float, float]:
    """Classify asking rent into Good Deal, Fair Price, or Overpriced."""
    diff_eur = asking_rent - pred_rent
    diff_pct = (diff_eur / pred_rent * 100.0) if pred_rent > 0 else 0.0
    if asking_rent < low_fair:
        return "Good Deal", diff_eur, diff_pct
    if asking_rent <= high_fair:
        return "Fair Price", diff_eur, diff_pct
    return "Overpriced", diff_eur, diff_pct


def inject_custom_css() -> None:
    """Apply crisp canvas spacing, light minimalist header styling, and card utilities."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }
        [data-testid="collapsedControl"] { display: none; }
        .top-title {
            font-size: 1.85rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .top-subtitle {
            font-size: 0.96rem;
            color: #475569;
            margin: 0.25rem 0 0 0;
        }
        .top-facts {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.35rem;
        }
        .verdict-banner {
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.85rem;
            border: 1px solid;
        }
        .diag-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.05rem;
            min-height: 268px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_header(metrics: dict[str, Any], metadata: dict[str, Any]) -> str:
    """Render minimalist light header with compact top-right Model Aktif switcher."""
    stats = metadata["dataset_stats"]
    col_title, col_model = st.columns([0.66, 0.34], gap="large")

    with col_title:
        rows_fmt = f"{stats['rows']:,}".replace(",", ".")
        st.markdown(
            f'<h1 class="top-title">FairRent IE</h1>'
            f'<p class="top-subtitle">Cek kewajaran harga sewa &amp; analisis pasar properti Irlandia (RTB 2020–2025)</p>'
            f'<div class="top-facts">{rows_fmt} observasi resmi RTB · '
            f'Dublin {fmt_eur(stats["dublin_mean_rent"])}/bln vs Non-Dublin '
            f'{fmt_eur(stats["non_dublin_mean_rent"])}/bln (+{fmt_dec(stats["dublin_premium_pct"], 1)}%)</div>',
            unsafe_allow_html=True,
        )

    with col_model:
        available_keys = [k for k in MODEL_ORDER if k in metrics["models"]]
        active_key = st.selectbox(
            "Model Aktif",
            options=available_keys,
            index=0,
            format_func=lambda k: (
                f"{MODEL_SHORT_LABELS[k]} — {metrics['models'][k]['fit_diagnosis']['status']}"
            ),
            help="Ganti model secara langsung untuk membandingkan prediksi antar algoritma.",
        )
        m = metrics["models"][active_key]
        status = m["fit_diagnosis"]["status"]
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.55rem;flex-wrap:wrap;margin-top:-0.25rem;">'
            f'{render_badge(status)}'
            f'<span style="font-size:0.82rem;color:#475569;">'
            f'Test R² <b>{fmt_dec(m["test_metrics"]["r2"], 4)}</b> · '
            f'MAE <b>{fmt_eur(m["test_metrics"]["mae"])}</b></span></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    return active_key


def build_period_options(metadata: dict[str, Any]) -> list[tuple[int, int, str]]:
    """Build descending half-year period tuples matching RTB data availability."""
    periods: list[tuple[int, int, str]] = []
    for item in metadata["historical_half_year_overall"]:
        yr = int(item["year"])
        hf = int(item["half"])
        periods.append((yr, hf, f"{yr} H{hf}"))
    periods.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return periods


def render_tab_checker(
    active_key: str,
    metrics: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[str, str, int, int]:
    """Render Tab 1: Cek Harga Sewa with 36% input panel and 64% instant results."""
    col_in, col_out = st.columns([0.36, 0.64], gap="large")

    counties = metadata["county_list"]
    default_county_idx = counties.index("Dublin") if "Dublin" in counties else 0
    periods = build_period_options(metadata)
    period_labels = [p[2] for p in periods]
    period_lookup = {p[2]: (p[0], p[1]) for p in periods}

    with col_in:
        with st.container(border=True):
            st.markdown("#### Spesifikasi Properti")

            county = st.selectbox("County", options=counties, index=default_county_idx)
            county_meta = metadata["counties"][county]

            area_options = [COUNTY_AVG_KEY] + county_meta["areas"]
            area_choice = st.selectbox(
                "Area (Opsional)",
                options=area_options,
                index=0,
                format_func=lambda a: "Rata-rata County" if a == COUNTY_AVG_KEY else a,
            )

            prop_types = metadata["property_types"]
            default_prop_idx = prop_types.index("Apartment") if "Apartment" in prop_types else 0
            property_type = st.selectbox(
                "Tipe Properti",
                options=prop_types,
                index=default_prop_idx,
                format_func=lambda p: PROPERTY_TYPE_LABELS.get(p, p),
            )

            col_bed, col_per = st.columns(2)
            with col_bed:
                bed_options = metadata["bedrooms_options"]
                default_bed_idx = bed_options.index("Two bed") if "Two bed" in bed_options else 0
                bedrooms = st.selectbox(
                    "Jumlah Kamar",
                    options=bed_options,
                    index=default_bed_idx,
                    format_func=lambda b: BEDROOM_LABELS.get(b, b),
                )
            with col_per:
                period_label = st.selectbox("Periode", options=period_labels, index=0)
            year, half = period_lookup[period_label]

            asking_rent = st.number_input(
                "Harga Iklan (€/bln, opsional)",
                min_value=0,
                max_value=10000,
                value=2350,
                step=25,
                key="asking_rent_input",
                help="Isi 0 jika hanya ingin melihat estimasi tarif wajar tanpa membandingkan iklan.",
            )

            resolved_area = county if area_choice == COUNTY_AVG_KEY else area_choice
            is_agg = 1 if area_choice == COUNTY_AVG_KEY else 0
            is_city = (
                county_meta["county_aggregate_is_city"]
                if is_agg
                else (1 if resolved_area in county_meta["city_areas"] else 0)
            )
            st.caption(
                f"Provinsi: {county_meta['province']} · "
                f"{'Wilayah Dublin' if county_meta['is_dublin'] else 'Non-Dublin'} · "
                f"{'Area Kota' if is_city else 'Non-Kota'} · "
                f"{'Rata-rata County' if is_agg else resolved_area}"
            )

    pred_rent = predict_fair_rent(
        model_key=active_key,
        metadata=metadata,
        county=county,
        area_choice=area_choice,
        property_type=property_type,
        bedrooms=bedrooms,
        year=year,
        half=half,
    )
    low_fair, high_fair, tolerance, pct_band, mae_source = compute_fair_band(
        pred_rent=pred_rent,
        is_dublin=int(county_meta["is_dublin"]),
        active_model_key=active_key,
        metrics=metrics,
    )

    county_hist = metadata["historical_county_latest"][county]
    seg_key = f"{county}|{property_type}|{bedrooms}"
    seg_hist = metadata["historical_segment_benchmarks"].get(seg_key)
    hist_value = seg_hist["latest_mean_rent"] if seg_hist else county_hist["latest_mean"]
    hist_period = seg_hist["latest_half_year"] if seg_hist else county_hist["latest_half_year"]
    hist_period_spaced = f"{hist_period[:4]} {hist_period[4:]}"
    hist_label_prefix = "Segmen" if seg_hist else f"County {county}"

    with col_out:
        has_asking = asking_rent > 0
        if has_asking:
            verdict, diff_eur, diff_pct = classify_asking_rent(
                asking_rent=float(asking_rent),
                pred_rent=pred_rent,
                low_fair=low_fair,
                high_fair=high_fair,
            )
            bg, fg, border = BADGE_STYLES[verdict]
            if verdict == "Good Deal":
                summary_line = (
                    f"Tarif iklan <b>{fmt_eur(asking_rent)}/bln</b> lebih murah "
                    f"<b>{fmt_eur(abs(diff_eur))}</b> ({fmt_dec(diff_pct, 1, show_sign=True)}%) "
                    f"dari estimasi pasar dan berada di bawah batas bawah rentang wajar."
                )
            elif verdict == "Fair Price":
                summary_line = (
                    f"Tarif iklan <b>{fmt_eur(asking_rent)}/bln</b> tergolong wajar "
                    f"(selisih {fmt_dec(diff_pct, 1, show_sign=True)}% terhadap estimasi) "
                    f"dan masih berada di dalam rentang wajar pasar."
                )
            else:
                summary_line = (
                    f"Tarif iklan <b>{fmt_eur(asking_rent)}/bln</b> lebih mahal "
                    f"<b>{fmt_eur(diff_eur)}</b> ({fmt_dec(diff_pct, 1, show_sign=True)}%) "
                    f"dan melampaui batas atas kewajaran pasar."
                )
            st.markdown(
                f'<div class="verdict-banner" style="background:{bg};border-color:{border};color:{fg};">'
                f'<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.35rem;flex-wrap:wrap;">'
                f'{render_badge(verdict, f"({fmt_dec(diff_pct, 1, show_sign=True)}%)" if verdict == "Overpriced" else "")}'
                f'<span style="font-weight:700;font-size:1rem;">Hasil Penilaian Harga Iklan</span></div>'
                f'<div style="font-size:0.92rem;line-height:1.45;">{summary_line}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="verdict-banner" style="background:#EFF6FF;border-color:#BFDBFE;color:#1E40AF;">'
                '<div style="font-weight:700;font-size:1rem;margin-bottom:0.25rem;">Estimasi Acuan Pasar Aktif</div>'
                '<div style="font-size:0.92rem;">Masukkan harga iklan pada panel kiri untuk menilai status '
                "<b>Good Deal</b>, <b>Fair Price</b>, atau <b>Overpriced</b>.</div></div>",
                unsafe_allow_html=True,
            )

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            st.markdown(
                render_kpi_card(
                    "Estimasi Sewa Wajar",
                    f"{fmt_eur(pred_rent)}/bln",
                    f"Model: {MODEL_SHORT_LABELS[active_key]} · {period_label}",
                    "#1D4ED8",
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    "Rentang Wajar",
                    f"{fmt_eur(low_fair)}–{fmt_eur(high_fair)}",
                    f"Toleransi ±{fmt_eur(tolerance)} per bulan",
                    "#065F46",
                ),
                unsafe_allow_html=True,
            )
        with k3:
            delta_hist = pred_rent - hist_value
            st.markdown(
                render_kpi_card(
                    f"Rata-rata Historis {hist_period_spaced}",
                    f"{fmt_eur(hist_value)}/bln",
                    f"{hist_label_prefix} · {fmt_eur(delta_hist, show_sign=True)} vs prediksi",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        # Clean horizontal range chart with separated vertical lanes & explicit yshift
        fig = go.Figure()
        vals = [low_fair, high_fair, pred_rent, hist_value] + ([float(asking_rent)] if has_asking else [])
        x_min = max(0.0, min(vals) * 0.85)
        x_max = max(vals) * 1.12

        fig.add_shape(
            type="rect",
            x0=low_fair,
            x1=high_fair,
            y0=0.18,
            y1=0.82,
            fillcolor="rgba(16, 185, 129, 0.16)",
            line=dict(color="#059669", width=1.5),
            layer="below",
        )
        fig.add_shape(
            type="line",
            x0=pred_rent,
            x1=pred_rent,
            y0=0.14,
            y1=0.86,
            line=dict(color="#1D4ED8", width=3),
        )
        fig.add_shape(
            type="line",
            x0=hist_value,
            x1=hist_value,
            y0=0.18,
            y1=0.82,
            line=dict(color="#64748B", width=2, dash="dot"),
        )

        # Separated vertical annotations so zero text touches lines or shaded rect
        fig.add_annotation(
            x=(low_fair + high_fair) / 2,
            y=1.02,
            text=f"Zona Wajar: {fmt_eur(low_fair)}–{fmt_eur(high_fair)}",
            showarrow=False,
            font=dict(size=11, color="#065F46"),
            yshift=10,
        )
        fig.add_annotation(
            x=pred_rent,
            y=0.86,
            text=f"Prediksi: {fmt_eur(pred_rent)}",
            showarrow=False,
            font=dict(size=11, color="#1D4ED8"),
            yshift=2,
            xshift=-12 if abs(pred_rent - hist_value) < (x_max - x_min) * 0.14 else 0,
        )
        fig.add_annotation(
            x=hist_value,
            y=0.14,
            text=f"Historis {hist_period_spaced}: {fmt_eur(hist_value)}",
            showarrow=False,
            font=dict(size=11, color="#475569"),
            yshift=-16,
            xshift=14 if abs(pred_rent - hist_value) < (x_max - x_min) * 0.14 else 0,
        )

        if has_asking:
            dot_color = (
                "#059669"
                if verdict == "Good Deal"
                else ("#1D4ED8" if verdict == "Fair Price" else "#DC2626")
            )
            fig.add_trace(
                go.Scatter(
                    x=[float(asking_rent)],
                    y=[0.5],
                    mode="markers+text",
                    marker=dict(size=15, color=dot_color, symbol="diamond"),
                    text=[f"Iklan: {fmt_eur(asking_rent)}"],
                    textposition="top center",
                    textfont=dict(size=12, color=dot_color),
                    hovertemplate=f"Harga Iklan: {fmt_eur(asking_rent)}/bln<extra></extra>",
                )
            )

        fig.update_layout(
            title=dict(
                text=f"Posisi Harga terhadap Zona Wajar — {PROPERTY_TYPE_LABELS.get(property_type, property_type)} ({BEDROOM_LABELS.get(bedrooms, bedrooms)}, {county})",
                font=dict(size=14, color="#0F172A"),
            ),
            xaxis=dict(title="Harga Sewa Bulanan (€)", range=[x_min, x_max], tickprefix="€"),
            yaxis=dict(range=[0.0, 1.18], showticklabels=False, showgrid=False, zeroline=False),
            height=235,
            margin=dict(l=20, r=20, t=65, b=46),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

        start_hy_spaced = f"{county_hist['start_half_year'][:4]} {county_hist['start_half_year'][4:]}"
        latest_hy_spaced = f"{county_hist['latest_half_year'][:4]} {county_hist['latest_half_year'][4:]}"
        st.caption(
            f"**Ambang Toleransi Wajar:** `max(±5% prediksi = {fmt_eur(pct_band)}, ±{mae_source})` = "
            f"**±{fmt_eur(tolerance)}** · Pertumbuhan {county} ({start_hy_spaced}→{latest_hy_spaced}): "
            f"**{fmt_dec(county_hist['growth_pct'], 1, show_sign=True)}%**."
        )

    return property_type, bedrooms, year, half


def render_tab_commuter(
    active_key: str,
    metadata: dict[str, Any],
    default_property_type: str,
    default_bedrooms: str,
    default_year: int,
    default_half: int,
) -> None:
    """Render Tab 2: Simulasi Hemat Commuter Belt."""
    st.markdown(
        f"Bandingkan estimasi sewa di **Dublin** dengan **4 County Penyangga** "
        f"(Wicklow, Kildare, Meath, Louth) serta county pembanding lain untuk periode **{default_year} H{default_half}**."
    )

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        dub_areas = [COUNTY_AVG_KEY] + metadata["counties"]["Dublin"]["areas"]
        dub_area = st.selectbox(
            "Area Referensi Dublin",
            options=dub_areas,
            index=0,
            format_func=lambda a: "Rata-rata Dublin" if a == COUNTY_AVG_KEY else a,
            key="sim_dub_area",
        )
    with f2:
        other_options = [
            c for c in metadata["county_list"] if c not in ["Dublin", *metadata["commuter_counties"]]
        ]
        default_other_idx = other_options.index("Cork") if "Cork" in other_options else 0
        other_county = st.selectbox("County Pembanding Lain", options=other_options, index=default_other_idx)
    with f3:
        prop_types = metadata["property_types"]
        sim_prop = st.selectbox(
            "Tipe Properti",
            options=prop_types,
            index=prop_types.index(default_property_type),
            format_func=lambda p: PROPERTY_TYPE_LABELS.get(p, p),
            key="sim_prop",
        )
    with f4:
        bed_opts = metadata["bedrooms_options"]
        sim_bed = st.selectbox(
            "Jumlah Kamar",
            options=bed_opts,
            index=bed_opts.index(default_bedrooms),
            format_func=lambda b: BEDROOM_LABELS.get(b, b),
            key="sim_bed",
        )

    targets = [("Dublin", dub_area, "Dublin (Referensi)")]
    for cc in metadata["commuter_counties"]:
        targets.append((cc, COUNTY_AVG_KEY, "Commuter Belt"))
    targets.append((other_county, COUNTY_AVG_KEY, "Pembanding Lain"))

    rows = []
    for c_name, area_sel, tier in targets:
        est = predict_fair_rent(
            model_key=active_key,
            metadata=metadata,
            county=c_name,
            area_choice=area_sel,
            property_type=sim_prop,
            bedrooms=sim_bed,
            year=default_year,
            half=default_half,
        )
        loc_label = (
            f"Dublin ({area_sel})"
            if c_name == "Dublin" and area_sel != COUNTY_AVG_KEY
            else c_name
        )
        rows.append(
            {
                "Lokasi": loc_label,
                "County": c_name,
                "Kategori": tier,
                "est_raw": est,
            }
        )

    sim_df = pd.DataFrame(rows)
    dublin_rent = float(sim_df.iloc[0]["est_raw"])
    sim_df["save_month_raw"] = dublin_rent - sim_df["est_raw"]
    sim_df["save_year_raw"] = sim_df["save_month_raw"] * 12.0
    sim_df["diff_pct_raw"] = (sim_df["est_raw"] / dublin_rent - 1.0) * 100.0

    best_commuter = sim_df[sim_df["Kategori"] == "Commuter Belt"].sort_values("est_raw").iloc[0]
    save_pct_abs = abs(float(best_commuter["diff_pct_raw"]))

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(
            render_kpi_card(
                "Estimasi Sewa di Dublin",
                f"{fmt_eur(dublin_rent)}/bln",
                f"{PROPERTY_TYPE_LABELS.get(sim_prop, sim_prop)} · {BEDROOM_LABELS.get(sim_bed, sim_bed)}",
                "#DC2626",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi_card(
                f"Commuter Termurah ({best_commuter['County']})",
                f"{fmt_eur(best_commuter['est_raw'])}/bln",
                f"Lebih murah {fmt_dec(save_pct_abs, 1)}% dibanding Dublin",
                "#D97706",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi_card(
                "Potensi Penghematan",
                f"{fmt_eur(best_commuter['save_month_raw'])}/bln",
                f"≈ {fmt_eur(best_commuter['save_year_raw'])}/tahun · hemat {fmt_dec(save_pct_abs, 0)}% vs Dublin",
                "#059669",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        bar_df = sim_df.sort_values("est_raw", ascending=True).copy()
        bar_df["label_eur"] = bar_df["est_raw"].apply(fmt_eur)
        fig_bar = px.bar(
            bar_df,
            x="est_raw",
            y="Lokasi",
            color="Kategori",
            orientation="h",
            text="label_eur",
            color_discrete_map={
                "Dublin (Referensi)": "#DC2626",
                "Commuter Belt": "#D97706",
                "Pembanding Lain": "#0D9488",
            },
            title="Perbandingan Estimasi Sewa (€/bln)",
        )
        fig_bar.update_traces(textposition="outside", cliponaxis=False)
        fig_bar.update_xaxes(range=[0, float(bar_df["est_raw"].max()) * 1.22], tickprefix="€")
        fig_bar.update_layout(
            title=dict(text="Perbandingan Estimasi Sewa (€/bln)", y=0.96, x=0, xanchor="left"),
            xaxis_title="Estimasi Sewa (€/bln)",
            yaxis_title="",
            height=360,
            margin=dict(l=15, r=30, t=82, b=25),
            legend=dict(orientation="h", title_text="", yanchor="bottom", y=1.02, x=0),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_bar, width="stretch")

    with c_right:
        hist_rows = []
        for c_sel in ["Dublin", *metadata["commuter_counties"], other_county]:
            for pt in metadata["historical_county_series"][c_sel]:
                hy = pt["half_year"]
                hist_rows.append(
                    {
                        "County": c_sel,
                        "Periode": f"{hy[:4]} {hy[4:]}",
                        "time_period": pt["time_period"],
                        "Rata-rata Sewa (€)": pt["mean_rent"],
                    }
                )
        hist_df = pd.DataFrame(hist_rows).sort_values("time_period")
        fig_line = px.line(
            hist_df,
            x="Periode",
            y="Rata-rata Sewa (€)",
            color="County",
            markers=True,
            title="Tren Historis Sewa County (2020 H1–2025 H1)",
        )
        fig_line.update_yaxes(tickprefix="€")
        fig_line.update_layout(
            xaxis_title="Periode",
            yaxis_title="Rata-rata Sewa (€/bln)",
            height=350,
            margin=dict(l=15, r=20, t=55, b=25),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_line, width="stretch")

    table_view = st.segmented_control(
        "Tampilan Tabel Analisis Wilayah",
        options=["Simulasi Penghematan Commuter", "Top 10 County Pertumbuhan Tertinggi"],
        default="Simulasi Penghematan Commuter",
        required=True,
    )

    if table_view == "Simulasi Penghematan Commuter":
        sim_display = pd.DataFrame(
            {
                "Lokasi": sim_df["Lokasi"],
                "Kategori": sim_df["Kategori"],
                "Estimasi Sewa": sim_df["est_raw"].apply(lambda v: f"{fmt_eur(v)}/bln"),
                "Hemat per Bulan": sim_df["save_month_raw"].apply(fmt_eur),
                "Hemat per Tahun": sim_df["save_year_raw"].apply(fmt_eur),
                "Selisih vs Dublin": sim_df["diff_pct_raw"].apply(
                    lambda v: f"{fmt_dec(v, 1, show_sign=True)}%"
                ),
            }
        )
        st.dataframe(sim_display, width="stretch", hide_index=True)
    else:
        growth_rows = [
            {
                "County": c,
                "2020 H1": fmt_eur(info["start_mean"]),
                "2025 H1": fmt_eur(info["latest_mean"]),
                "Kenaikan (2020–2025)": f"{fmt_dec(info['growth_pct'], 1, show_sign=True)}%",
                "_sort_growth": info["growth_pct"],
            }
            for c, info in metadata["historical_county_latest"].items()
        ]
        growth_df = (
            pd.DataFrame(growth_rows)
            .sort_values("_sort_growth", ascending=False)
            .drop(columns=["_sort_growth"])
            .head(10)
        )
        st.dataframe(growth_df, width="stretch", hide_index=True)


def render_tab_arena(metrics: dict[str, Any]) -> None:
    """Render Tab 3: Evaluasi Model (Week 13) cleanly in Bahasa Indonesia."""
    st.markdown(
        "Perbandingan 4 model regresi pada pemisahan **80% Latih (17.987 baris) / 20% Uji (4.497 baris)** "
        "(`random_state=42`) dengan seluruh preprocessing di dalam `Pipeline` (*zero data leakage*)."
    )

    # 4 equal-height diagnosis cards
    cols = st.columns(4, gap="medium")
    for col, key in zip(cols, MODEL_ORDER):
        m = metrics["models"][key]
        status = m["fit_diagnosis"]["status"]
        te = m["test_metrics"]
        with col:
            st.markdown(
                f'<div class="diag-card">'
                f'<div>'
                f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.35rem;">'
                f'<strong style="font-size:1rem;color:#0F172A;">{MODEL_SHORT_LABELS[key]}</strong>'
                f'{render_badge(status)}</div>'
                f'<div style="font-size:0.78rem;color:#64748B;margin-bottom:0.5rem;min-height:2.1em;">Kontributor: {m["member"]}</div>'
                f'<div style="font-size:0.84rem;color:#334155;line-height:1.42;">{MODEL_DIAGNOSIS_ID[key]}</div>'
                f'</div>'
                f'<div style="border-top:1px solid #F1F5F9;padding-top:0.55rem;margin-top:0.65rem;'
                f'display:flex;justify-content:space-between;gap:0.25rem;font-size:0.75rem;color:#0F172A;white-space:nowrap;">'
                f'<span>R² <b>{fmt_dec(te["r2"], 4)}</b></span>'
                f'<span>MAE <b>{fmt_eur(te["mae"])}</b></span>'
                f'<span>RMSE <b>{fmt_eur(te["rmse"])}</b></span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # 2 side-by-side comparison charts with short horizontal labels & headroom
    comp_rows = []
    for key in MODEL_ORDER:
        m = metrics["models"][key]
        tr = m["train_metrics"]
        te = m["test_metrics"]
        cv = m["cv_metrics"]
        fd = m["fit_diagnosis"]
        comp_rows.append(
            {
                "Model": MODEL_SHORT_LABELS[key],
                "Anggota": m["member"],
                "Diagnosis": fd["status"],
                "Train R2_num": tr["r2"],
                "Test R2_num": te["r2"],
                "Train RMSE_num": tr["rmse"],
                "Test RMSE_num": te["rmse"],
                "Train MAE": fmt_eur(tr["mae"]),
                "Test MAE": fmt_eur(te["mae"]),
                "Train RMSE": fmt_eur(tr["rmse"]),
                "Test RMSE": fmt_eur(te["rmse"]),
                "Test MSE": f"{te['mse']:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
                "Train R²": fmt_dec(tr["r2"], 4),
                "Test R²": fmt_dec(te["r2"], 4),
                "Gap R²": fmt_dec(fd["r2_gap"], 4, show_sign=True),
                "Rasio RMSE": f"{fmt_dec(fd['rmse_ratio'], 2)}×",
                "CV5 R²": f"{fmt_dec(cv['r2_mean'], 4)} ± {fmt_dec(cv['r2_std'], 4)}",
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    p_left, p_right = st.columns(2, gap="large")
    with p_left:
        r2_melt = comp_df.melt(
            id_vars=["Model"],
            value_vars=["Train R2_num", "Test R2_num"],
            var_name="Set",
            value_name="Skor R²",
        )
        r2_melt["Set"] = r2_melt["Set"].map({"Train R2_num": "Data Latih", "Test R2_num": "Data Uji"})
        r2_melt["label"] = r2_melt["Skor R²"].apply(lambda v: fmt_dec(v, 3))
        fig_r2 = px.bar(
            r2_melt,
            x="Model",
            y="Skor R²",
            color="Set",
            barmode="group",
            text="label",
            color_discrete_map={"Data Latih": "#94A3B8", "Data Uji": "#1D4ED8"},
            title="Perbandingan Skor R² (Latih vs Uji)",
        )
        fig_r2.update_traces(textposition="outside", cliponaxis=False)
        fig_r2.update_yaxes(range=[0.84, 1.055])
        fig_r2.update_xaxes(tickangle=0)
        fig_r2.update_layout(
            title=dict(text="Perbandingan Skor R² (Latih vs Uji)", y=0.96, x=0, xanchor="left"),
            xaxis_title="",
            height=355,
            margin=dict(l=15, r=15, t=82, b=25),
            legend=dict(orientation="h", title_text="", yanchor="bottom", y=1.02, x=0),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_r2, width="stretch")

    with p_right:
        rmse_melt = comp_df.melt(
            id_vars=["Model"],
            value_vars=["Train RMSE_num", "Test RMSE_num"],
            var_name="Set",
            value_name="RMSE (€)",
        )
        rmse_melt["Set"] = rmse_melt["Set"].map({"Train RMSE_num": "Data Latih", "Test RMSE_num": "Data Uji"})
        rmse_melt["label"] = rmse_melt["RMSE (€)"].apply(lambda v: f"{round(v)}")
        max_rmse = float(rmse_melt["RMSE (€)"].max())
        fig_rmse = px.bar(
            rmse_melt,
            x="Model",
            y="RMSE (€)",
            color="Set",
            barmode="group",
            text="label",
            color_discrete_map={"Data Latih": "#CBD5E1", "Data Uji": "#DC2626"},
            title="Perbandingan Error RMSE (€/bln)",
        )
        fig_rmse.update_traces(textposition="outside", cliponaxis=False)
        fig_rmse.update_yaxes(range=[0, max_rmse * 1.18], tickprefix="€")
        fig_rmse.update_xaxes(tickangle=0)
        fig_rmse.update_layout(
            title=dict(text="Perbandingan Error RMSE (€/bln)", y=0.96, x=0, xanchor="left"),
            xaxis_title="",
            height=355,
            margin=dict(l=15, r=15, t=82, b=25),
            legend=dict(orientation="h", title_text="", yanchor="bottom", y=1.02, x=0),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_rmse, width="stretch")

    with st.expander("Tabel Metrik Lengkap 4 Model (MAE, MSE, RMSE, R², CV 5-Fold)", expanded=False):
        st.dataframe(
            comp_df[
                [
                    "Model",
                    "Anggota",
                    "Diagnosis",
                    "Train MAE",
                    "Test MAE",
                    "Train RMSE",
                    "Test RMSE",
                    "Test MSE",
                    "Train R²",
                    "Test R²",
                    "Gap R²",
                    "Rasio RMSE",
                    "CV5 R²",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    detail_view = st.segmented_control(
        "Analisis Mendalam Evaluasi",
        options=["Learning Curve", "Faktor Penentu Harga", "Error per Segmen & Catatan Q&A"],
        default="Learning Curve",
        required=True,
    )

    if detail_view == "Learning Curve":
        lc_choice = st.selectbox(
            "Pilih Model",
            options=MODEL_ORDER,
            format_func=lambda k: (
                f"{MODEL_SHORT_LABELS[k]} — {metrics['models'][k]['fit_diagnosis']['status']}"
            ),
        )
        lc = metrics["learning_curves"][lc_choice]
        fig_lc = go.Figure()
        fig_lc.add_trace(
            go.Scatter(
                x=lc["train_sizes"],
                y=lc["train_rmse_mean"],
                mode="lines+markers",
                name="RMSE Data Latih (€)",
                line=dict(color="#1D4ED8", width=2.5),
                error_y=dict(type="data", array=lc["train_rmse_std"], visible=True),
            )
        )
        fig_lc.add_trace(
            go.Scatter(
                x=lc["train_sizes"],
                y=lc["val_rmse_mean"],
                mode="lines+markers",
                name="RMSE Validasi CV 5-Fold (€)",
                line=dict(color="#DC2626", width=2.5),
                error_y=dict(type="data", array=lc["val_rmse_std"], visible=True),
            )
        )
        fig_lc.update_yaxes(tickprefix="€")
        fig_lc.update_layout(
            title=f"Learning Curve — {MODEL_SHORT_LABELS[lc_choice]} ({metrics['models'][lc_choice]['fit_diagnosis']['status']})",
            xaxis_title="Jumlah Sampel Latih",
            yaxis_title="RMSE (€/bln)",
            height=340,
            margin=dict(l=20, r=20, t=55, b=30),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_lc, width="stretch")

    elif detail_view == "Faktor Penentu Harga":
        best_key = metrics["best_model_key"]
        perm_df = pd.DataFrame(metrics["models"][best_key]["permutation_importance"]).copy()
        perm_df["Fitur"] = perm_df["feature"].map(lambda f: FEATURE_HUMAN_LABELS.get(f, f))
        perm_df = perm_df.sort_values("rmse_increase_mean", ascending=True)
        perm_df["label_eur"] = perm_df["rmse_increase_mean"].apply(
            lambda v: f"+{fmt_eur(v)}"
        )

        fig_perm = px.bar(
            perm_df,
            x="rmse_increase_mean",
            y="Fitur",
            orientation="h",
            error_x="rmse_increase_std",
            text="label_eur",
            color_discrete_sequence=["#1D4ED8"],
            title="Faktor Penentu Harga — Dampak Kenaikan Error RMSE saat Fitur Diacak (XGBoost)",
        )
        fig_perm.update_traces(textposition="outside", cliponaxis=False)
        fig_perm.update_xaxes(
            range=[0, float(perm_df["rmse_increase_mean"].max()) * 1.18],
            tickprefix="€",
        )
        fig_perm.update_layout(
            xaxis_title="Kenaikan Error RMSE (€/bln)",
            yaxis_title="",
            height=410,
            margin=dict(l=20, r=35, t=55, b=30),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_perm, width="stretch")

    else:
        seg_choice = st.selectbox(
            "Dimensi Segmentasi Error (Champion: XGBoost)",
            options=["by_dublin", "by_property_type", "by_bedrooms", "by_county_aggregate"],
            format_func=lambda s: {
                "by_dublin": "Wilayah: Dublin vs Non-Dublin",
                "by_property_type": "Tipe Properti",
                "by_bedrooms": "Kapasitas Kamar",
                "by_county_aggregate": "Agregat County vs Sub-Area",
            }[s],
        )
        seg_raw = pd.DataFrame(metrics["segmented_errors_best_model"][seg_choice]).copy()
        segment_id_map = {
            "County Average (Aggregate)": "Rata-rata County",
            "Specific Sub-Area": "Sub-Area Spesifik",
            **PROPERTY_TYPE_LABELS,
            **BEDROOM_LABELS,
        }
        seg_raw["Segmen"] = seg_raw["segment"].map(lambda x: segment_id_map.get(x, x))
        seg_plot = seg_raw.sort_values("mae", ascending=True).copy()
        seg_plot["label_mae"] = seg_plot["mae"].apply(fmt_eur)

        chart_height = max(210, 48 * len(seg_plot) + 75)
        fig_seg = px.bar(
            seg_plot,
            x="mae",
            y="Segmen",
            orientation="h",
            text="label_mae",
            color_discrete_sequence=["#0D9488"],
            title="Rata-rata Error Uji (MAE) per Segmen",
        )
        fig_seg.update_traces(textposition="outside", cliponaxis=False)
        fig_seg.update_xaxes(range=[0, float(seg_plot["mae"].max()) * 1.22], tickprefix="€")
        fig_seg.update_layout(
            xaxis_title="Test MAE (€/bln)",
            yaxis_title="",
            bargap=0.45,
            height=chart_height,
            margin=dict(l=20, r=30, t=50, b=25),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_seg, width="stretch")

        seg_table = pd.DataFrame(
            {
                "Segmen": seg_raw["Segmen"],
                "Sampel Uji": seg_raw["n"],
                "Rata-rata Sewa": seg_raw["mean_rent"].apply(fmt_eur),
                "Test MAE": seg_raw["mae"].apply(fmt_eur),
                "Test RMSE": seg_raw["rmse"].apply(fmt_eur),
                "Bias Rata-rata": seg_raw["mean_bias"].apply(lambda v: fmt_eur(v, show_sign=True)),
            }
        )
        st.dataframe(seg_table, width="stretch", hide_index=True)

        st.info(
            "**Catatan Q&A & Keterbatasan:**\n"
            "- **Mengapa Test R² XGBoost mencapai 0,9869 tanpa kebocoran data?** Data resmi RTB adalah tarif rata-rata per sel segmen "
            "`(area, property_type, bedrooms, half_year)` sehingga varians unit individual telah diratakan di sumber, sementara seluruh "
            "preprocessing (`OneHotEncoder`, `StandardScaler`, `SimpleImputer`) di-`fit` ketat hanya pada data latih.\n"
            "- **Random Split 80/20 vs Peramalan Masa Depan:** Evaluasi random split optimal untuk *benchmarking* kewajaran harga pada periode 2020–2025 H1; "
            "untuk proyeksi di luar 2025 H1, model berbasis pohon memerlukan pembaruan data RTB berkala.\n"
            "- **Anomali Data Sumber:** Ditemukan 38 baris `area == 'Cork Street'` yang tercatat di `county == 'Cork'` pada dataset asli dan dipertahankan secara transparan."
        )


def main() -> None:
    """Entrypoint aplikasi FairRent IE."""
    st.set_page_config(
        page_title="FairRent IE — Cek Kewajaran Sewa Irlandia",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    metrics, metadata = load_json_artifacts()
    active_key = render_top_header(metrics, metadata)

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Cek Harga Sewa",
            "2. Simulasi Hemat Commuter Belt",
            "3. Evaluasi Model (Week 13)",
        ]
    )

    with tab1:
        sel_prop, sel_bed, sel_year, sel_half = render_tab_checker(
            active_key=active_key,
            metrics=metrics,
            metadata=metadata,
        )
    with tab2:
        render_tab_commuter(
            active_key=active_key,
            metadata=metadata,
            default_property_type=sel_prop,
            default_bedrooms=sel_bed,
            default_year=sel_year,
            default_half=sel_half,
        )
    with tab3:
        render_tab_arena(metrics=metrics)


if __name__ == "__main__":
    main()
