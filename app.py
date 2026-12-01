"""FairRent IE — Interactive Fair Rent Checker & Housing Gap Dashboard (Streamlit)."""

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
COUNTY_AVG_LABEL = "County Average"

MODEL_ORDER = ["xgboost", "random_forest", "decision_tree", "ridge_baseline"]

BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "Good Deal": ("#ECFDF5", "#065F46", "#6EE7B7"),
    "Fair Price": ("#EFF6FF", "#1E40AF", "#93C5FD"),
    "Overpriced": ("#FEF2F2", "#991B1B", "#FCA5A5"),
    "Good Fit": ("#ECFDF5", "#065F46", "#6EE7B7"),
    "Overfit": ("#FEF2F2", "#991B1B", "#FCA5A5"),
    "Underfit": ("#FFFBEB", "#92400E", "#FCD34D"),
}


@st.cache_data(show_spinner=False)
def load_json_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load precomputed evaluation metrics and lightweight app metadata."""
    metrics_path = MODELS_DIR / "metrics_summary.json"
    metadata_path = MODELS_DIR / "app_metadata.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return metrics, metadata


@st.cache_resource(show_spinner=False)
def load_model(model_key: str) -> Any:
    """Load a compressed scikit-learn/XGBoost Pipeline artifact from ``models/``."""
    model_path = MODELS_DIR / f"{model_key}.joblib"
    return joblib.load(model_path)


def render_badge(label: str, extra_text: str = "") -> str:
    """Return high-contrast HTML pill badge for fit status or rent verdict."""
    bg, fg, border = BADGE_STYLES.get(label, ("#F1F5F9", "#0F172A", "#CBD5E1"))
    text = f"{label} {extra_text}".strip()
    return (
        f'<span style="display:inline-block;padding:0.25rem 0.7rem;border-radius:999px;'
        f'background:{bg};color:{fg};border:1px solid {border};font-weight:700;'
        f'font-size:0.88rem;letter-spacing:0.01em;">{text}</span>'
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
    is_aggregate = 1 if area_choice == COUNTY_AVG_LABEL else 0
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
    pred = float(pipeline.predict(row)[0])
    return max(pred, 0.0)


def compute_fair_band(
    pred_rent: float,
    is_dublin: int,
    active_model_key: str,
    metrics: dict[str, Any],
) -> tuple[float, float, float, float, str]:
    """Compute realistic tolerance band: max(5% of prediction, segmented/model MAE)."""
    pct_band = 0.05 * pred_rent
    if active_model_key == metrics["best_model_key"]:
        by_dub = {
            row["segment"]: float(row["mae"])
            for row in metrics["segmented_errors_best_model"]["by_dublin"]
        }
        base_mae = by_dub["Dublin"] if is_dublin else by_dub["Non-Dublin"]
        mae_source = (
            f"Segmented Test MAE {'Dublin' if is_dublin else 'Non-Dublin'} "
            f"(€{base_mae:,.2f})"
        )
    else:
        base_mae = float(metrics["models"][active_model_key]["test_metrics"]["mae"])
        mae_source = (
            f"Test MAE {metrics['models'][active_model_key]['display_name'].split(' (')[0]} "
            f"(€{base_mae:,.2f})"
        )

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
    """Apply subtle spacing, card, and contrast styling."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1200px; }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.7rem 0.85rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
            line-height: 1.25 !important;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.82rem !important;
            white-space: normal !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
            font-size: 1.1rem !important;
        }
        .info-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.8rem;
        }
        .hero-box {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #F8FAFC;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .hero-box h1 { color: #FFFFFF; margin: 0 0 0.35rem 0; font-size: 1.75rem; }
        .hero-box p { color: #E2E8F0; margin: 0; font-size: 0.96rem; line-height: 1.45; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(
    metrics: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    """Render sidebar model switcher and dataset overview."""
    st.sidebar.markdown("## FairRent IE")
    st.sidebar.caption("Irish Rent Fairness & Housing Gap Intelligence (2020–2025)")

    available_keys = [k for k in MODEL_ORDER if k in metrics["models"]]
    active_key = st.sidebar.selectbox(
        "Model Aktif (Live Switcher)",
        options=available_keys,
        index=0,
        format_func=lambda k: (
            f"{metrics['models'][k]['display_name']} — "
            f"{metrics['models'][k]['fit_diagnosis']['status']}"
        ),
        help="Ubah model secara live untuk melihat perbedaan prediksi antara Underfit, Overfit, dan Good Fit.",
    )

    m = metrics["models"][active_key]
    status = m["fit_diagnosis"]["status"]
    st.sidebar.markdown(
        f"**Kontributor:** {m['member']}  \n"
        f"**Diagnosis:** {render_badge(status)}",
        unsafe_allow_html=True,
    )
    col_a, col_b = st.sidebar.columns(2)
    col_a.metric("Test R²", f"{m['test_metrics']['r2']:.4f}")
    col_b.metric("Test MAE", f"€{m['test_metrics']['mae']:,.2f}")
    st.sidebar.caption(
        f"Train R²: {m['train_metrics']['r2']:.4f} | Test RMSE: €{m['test_metrics']['rmse']:,.2f} "
        f"| CV5 R²: {m['cv_metrics']['r2_mean']:.4f}"
    )

    st.sidebar.divider()
    stats = metadata["dataset_stats"]
    st.sidebar.markdown("**Ringkasan Data Resmi RTB**")
    st.sidebar.markdown(
        f"- Observasi: **{stats['rows']:,}** baris (`irish_rent_specific.csv`)\n"
        f"- Dublin vs Non-Dublin: **€{stats['dublin_mean_rent']:,.2f}** vs **€{stats['non_dublin_mean_rent']:,.2f}** (**+{stats['dublin_premium_pct']:.1f}%**)\n"
        f"- Kenaikan 2020H1 → 2025H1: **€{stats['h1_2020_mean_rent']:,.2f}** → **€{stats['h1_2025_mean_rent']:,.2f}** (**+{stats['growth_2020_2025_pct']:.1f}%**)"
    )
    st.sidebar.caption(
        "Sumber: RTB Ireland via Kaggle (Lisensi Irish Open Data). "
        "Seluruh inferensi berjalan dari artefak terkompresi di `models/`."
    )
    return active_key


def render_tab_checker(
    active_key: str,
    metrics: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[str, str, int, int]:
    """Render Tab 1: Fair Rent Checker and return shared property settings."""
    st.subheader("Detektor Kewajaran Harga Sewa (Fair Rent Checker)")
    st.write(
        "Masukkan spesifikasi properti dan tarif iklan opsional untuk mengevaluasi apakah "
        "harga tawaran tergolong **Good Deal**, **Fair Price**, atau **Overpriced**."
    )

    counties = metadata["county_list"]
    default_county_idx = counties.index("Dublin") if "Dublin" in counties else 0

    c1, c2, c3 = st.columns(3)
    with c1:
        county = st.selectbox("County", options=counties, index=default_county_idx)
        county_meta = metadata["counties"][county]
        area_options = [COUNTY_AVG_LABEL] + county_meta["areas"]
        area_choice = st.selectbox(
            "Area (Opsional, terfilter per County)",
            options=area_options,
            index=0,
            help="Default 'County Average' memetakan ke rata-rata tingkat county (is_county_aggregate=1).",
        )

    with c2:
        prop_types = metadata["property_types"]
        default_prop_idx = prop_types.index("Apartment") if "Apartment" in prop_types else 0
        property_type = st.selectbox("Tipe Properti", options=prop_types, index=default_prop_idx)

        bed_options = metadata["bedrooms_options"]
        default_bed_idx = bed_options.index("Two bed") if "Two bed" in bed_options else 0
        bedrooms = st.selectbox("Kapasitas Kamar", options=bed_options, index=default_bed_idx)

    with c3:
        years = metadata["years"]
        year = st.selectbox("Tahun", options=years, index=len(years) - 1)
        half = st.selectbox(
            "Periode Setengah Tahun",
            options=metadata["halves"],
            index=0,
            format_func=lambda h: f"H{h} ({'Jan–Jun' if h == 1 else 'Jul–Des'})",
        )

    if year == 2025 and half == 2:
        st.info(
            "Catatan: Dataset RTB 2020–2025 tersedia hingga **2025H1**. Pilihan **2025H2** menampilkan "
            "proyeksi model pada periode setengah tahun berikutnya dan tidak memiliki data historis pembanding."
        )

    with st.expander("Metadata Otomatis dari Dataset", expanded=False):
        resolved_area = county if area_choice == COUNTY_AVG_LABEL else area_choice
        is_agg = 1 if area_choice == COUNTY_AVG_LABEL else 0
        is_city = (
            county_meta["county_aggregate_is_city"]
            if is_agg
            else (1 if resolved_area in county_meta["city_areas"] else 0)
        )
        st.code(
            json.dumps(
                {
                    "province": county_meta["province"],
                    "is_dublin": county_meta["is_dublin"],
                    "is_city": is_city,
                    "is_county_aggregate": is_agg,
                    "area": resolved_area,
                    "bedrooms_num": metadata["bedrooms_to_num"][bedrooms],
                },
                indent=2,
            ),
            language="json",
        )

    col_ask_toggle, col_ask_input = st.columns([1.0, 2.0])
    with col_ask_toggle:
        compare_asking = st.checkbox("Cek harga iklan", value=True)
    with col_ask_input:
        asking_rent = st.number_input(
            "Harga Iklan (€/bulan)",
            min_value=200.0,
            max_value=10000.0,
            value=2100.0,
            step=25.0,
            key="asking_rent",
            disabled=not compare_asking,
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

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimasi Wajar (/bln)", f"€{pred_rent:,.2f}")
    m2.metric("Rentang Wajar", f"€{low_fair:,.0f}–€{high_fair:,.0f}")
    if seg_hist:
        delta_seg = pred_rent - seg_hist["latest_mean_rent"]
        m3.metric(
            f"Historis ({seg_hist['latest_half_year']})",
            f"€{seg_hist['latest_mean_rent']:,.2f}",
            delta=f"{delta_seg:+.0f}€ vs hist.",
            delta_color="off",
        )
    else:
        m3.metric(
            f"County ({county_hist['latest_half_year']})",
            f"€{county_hist['latest_mean']:,.2f}",
        )

    if compare_asking:
        verdict, diff_eur, diff_pct = classify_asking_rent(
            asking_rent=asking_rent,
            pred_rent=pred_rent,
            low_fair=low_fair,
            high_fair=high_fair,
        )
        m4.metric(
            "Harga Iklan",
            f"€{asking_rent:,.2f}",
            delta=f"{diff_pct:+.1f}% (€{diff_eur:+.0f})",
            delta_color="inverse",
        )
        st.markdown(
            f"**Status Penilaian Iklan:** {render_badge(verdict, f'({diff_pct:+.1f}%)')} &nbsp; "
            f"Iklan **€{asking_rent:,.2f}** berada "
            f"{'di bawah batas bawah wajar' if verdict == 'Good Deal' else ('di dalam rentang wajar' if verdict == 'Fair Price' else 'di atas batas atas wajar')} "
            f"(**€{low_fair:,.0f} – €{high_fair:,.0f}**).",
            unsafe_allow_html=True,
        )
    else:
        m4.metric("Rata-rata County", f"€{county_hist['overall_mean']:,.2f}")

    st.caption(
        f"**Transparansi Ambang Batas:** Rentang wajar dihitung sebagai "
        f"`max(±5% prediksi = €{pct_band:,.2f}, ±{mae_source})` = **±€{tolerance:,.2f}**. "
        f"Pertumbuhan historis {county} ({county_hist['start_half_year']}→{county_hist['latest_half_year']}): "
        f"**{county_hist['growth_pct']:+.1f}%**."
    )

    # Visual Bullet / Range Chart
    fig = go.Figure()
    x_min = max(0.0, min(low_fair, asking_rent if compare_asking else low_fair, county_hist["latest_mean"]) * 0.85)
    x_max = max(high_fair, asking_rent if compare_asking else high_fair, county_hist["latest_mean"]) * 1.12

    fig.add_vrect(
        x0=low_fair,
        x1=high_fair,
        fillcolor="rgba(16, 185, 129, 0.16)",
        line_width=1,
        line_color="#059669",
        annotation_text="Zona Fair Price",
        annotation_position="top left",
    )
    fig.add_vline(
        x=pred_rent,
        line_width=3,
        line_color="#1D4ED8",
        annotation_text=f"Prediksi: €{pred_rent:,.0f}",
        annotation_position="top",
    )
    fig.add_vline(
        x=county_hist["latest_mean"],
        line_width=2,
        line_dash="dot",
        line_color="#64748B",
        annotation_text=f"Rata-rata {county}: €{county_hist['latest_mean']:,.0f}",
        annotation_position="bottom left",
        annotation_xshift=-8,
    )
    if compare_asking:
        marker_color = "#059669" if verdict == "Good Deal" else ("#1D4ED8" if verdict == "Fair Price" else "#DC2626")
        fig.add_trace(
            go.Scatter(
                x=[asking_rent],
                y=[f"{county} ({area_choice})"],
                mode="markers+text",
                marker=dict(size=16, color=marker_color, symbol="diamond"),
                text=[f"Iklan: €{asking_rent:,.0f} ({verdict})"],
                textposition="top center",
                name="Harga Iklan",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[pred_rent],
                y=[f"{county} ({area_choice})"],
                mode="markers",
                marker=dict(size=14, color="#1D4ED8"),
                name="Estimasi FairRent",
            )
        )

    fig.update_layout(
        title=f"Harga Iklan vs Zona Wajar — {property_type} ({bedrooms}), {county}",
        xaxis_title="Harga Sewa Bulanan (EUR)",
        xaxis_range=[x_min, x_max],
        yaxis_title="",
        height=290,
        margin=dict(l=20, r=20, t=65, b=40),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")

    return property_type, bedrooms, year, half


def render_tab_commuter(
    active_key: str,
    metrics: dict[str, Any],
    metadata: dict[str, Any],
    default_property_type: str,
    default_bedrooms: str,
    default_year: int,
    default_half: int,
) -> None:
    """Render Tab 2: Commuter Savings & What-If Simulator."""
    st.subheader("Simulator Penghematan Commuter Belt & Peta Pertumbuhan Wilayah")
    st.write(
        "Bandingkan estimasi biaya sewa antara **Dublin** dan **4 Commuter Counties** "
        "(Wicklow, Kildare, Meath, Louth) atau county pilihan lain untuk tipe properti yang sama."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dub_areas = [COUNTY_AVG_LABEL] + metadata["counties"]["Dublin"]["areas"]
        dub_area = st.selectbox("Area Referensi Dublin", options=dub_areas, index=0, key="sim_dub_area")
    with c2:
        non_dub_options = [c for c in metadata["county_list"] if c not in ["Dublin", *metadata["commuter_counties"]]]
        default_other_idx = non_dub_options.index("Cork") if "Cork" in non_dub_options else 0
        other_county = st.selectbox("County Pembanding Tambahan", options=non_dub_options, index=default_other_idx)
    with c3:
        prop_types = metadata["property_types"]
        sim_prop = st.selectbox(
            "Tipe Properti",
            options=prop_types,
            index=prop_types.index(default_property_type),
            key="sim_prop",
        )
    with c4:
        bed_opts = metadata["bedrooms_options"]
        sim_bed = st.selectbox(
            "Kamar",
            options=bed_opts,
            index=bed_opts.index(default_bedrooms),
            key="sim_bed",
        )

    target_counties = [("Dublin", dub_area, "Dublin (Referensi)")]
    for cc in metadata["commuter_counties"]:
        target_counties.append((cc, COUNTY_AVG_LABEL, "Commuter Belt"))
    target_counties.append((other_county, COUNTY_AVG_LABEL, "Pembanding Lain"))

    rows = []
    for c_name, area_sel, tier in target_counties:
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
        rows.append(
            {
                "Lokasi": f"{c_name} ({area_sel})" if c_name == "Dublin" and area_sel != COUNTY_AVG_LABEL else c_name,
                "County": c_name,
                "Tier": tier,
                "Estimasi Sewa (€/bln)": round(est, 2),
            }
        )

    sim_df = pd.DataFrame(rows)
    dublin_rent = float(sim_df.iloc[0]["Estimasi Sewa (€/bln)"])
    sim_df["Hemat per Bulan (€)"] = (dublin_rent - sim_df["Estimasi Sewa (€/bln)"]).round(2)
    sim_df["Hemat per Tahun (€)"] = (sim_df["Hemat per Bulan (€)"] * 12).round(2)
    sim_df["Selisih (%)"] = ((sim_df["Estimasi Sewa (€/bln)"] / dublin_rent - 1.0) * 100).round(1)

    commuter_only = sim_df[sim_df["Tier"] == "Commuter Belt"].sort_values("Estimasi Sewa (€/bln)")
    best_commuter = commuter_only.iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dublin (/bln)", f"€{dublin_rent:,.2f}")
    k2.metric(f"Termurah: {best_commuter['County']}", f"€{best_commuter['Estimasi Sewa (€/bln)']:,.2f}")
    k3.metric(
        "Hemat / Bulan",
        f"€{best_commuter['Hemat per Bulan (€)']:,.2f}",
        delta=f"{best_commuter['Selisih (%)']:+.1f}% vs Dublin",
        delta_color="inverse",
    )
    k4.metric("Hemat / Tahun", f"€{best_commuter['Hemat per Tahun (€)']:,.0f}")

    col_left, col_right = st.columns(2)
    with col_left:
        fig_bar = px.bar(
            sim_df.sort_values("Estimasi Sewa (€/bln)", ascending=True),
            x="Estimasi Sewa (€/bln)",
            y="Lokasi",
            color="Tier",
            orientation="h",
            text_auto=",.0f",
            color_discrete_map={
                "Dublin (Referensi)": "#DC2626",
                "Commuter Belt": "#D97706",
                "Pembanding Lain": "#0D9488",
            },
            title=f"Perbandingan Estimasi Sewa ({sim_prop}, {sim_bed}, {default_year}H{default_half})",
        )
        fig_bar.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=20))
        st.plotly_chart(fig_bar, width="stretch")

    with col_right:
        hist_series_rows = []
        for c_sel in ["Dublin", *metadata["commuter_counties"], other_county]:
            for pt in metadata["historical_county_series"][c_sel]:
                hist_series_rows.append(
                    {
                        "County": c_sel,
                        "Periode": pt["half_year"],
                        "time_period": pt["time_period"],
                        "Rata-rata Sewa (€)": pt["mean_rent"],
                    }
                )
        hist_df = pd.DataFrame(hist_series_rows).sort_values("time_period")
        fig_line = px.line(
            hist_df,
            x="Periode",
            y="Rata-rata Sewa (€)",
            color="County",
            markers=True,
            title="Tren Historis Rata-Rata Sewa County (2020H1–2025H1)",
        )
        fig_line.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=20))
        st.plotly_chart(fig_line, width="stretch")

    st.markdown("**Tabel Simulasi Penghematan Commuter Belt**")
    st.dataframe(
        sim_df[
            [
                "Lokasi",
                "Tier",
                "Estimasi Sewa (€/bln)",
                "Hemat per Bulan (€)",
                "Hemat per Tahun (€)",
                "Selisih (%)",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    st.markdown("**Top 10 County dengan Kenaikan Sewa Tertinggi (2020H1 → 2025H1)**")
    growth_rows = [
        {
            "County": c,
            "2020H1 (€)": info["start_mean"],
            "2025H1 (€)": info["latest_mean"],
            "Kenaikan (%)": info["growth_pct"],
        }
        for c, info in metadata["historical_county_latest"].items()
    ]
    growth_df = pd.DataFrame(growth_rows).sort_values("Kenaikan (%)", ascending=False)
    st.dataframe(growth_df.head(10), width="stretch", hide_index=True)


def render_tab_arena(metrics: dict[str, Any]) -> None:
    """Render Tab 3: Model Arena (IS388 Week 13 Evaluation & Fit Diagnosis)."""
    st.subheader("Model Arena — Evaluasi & Diagnosis Bias–Variance (Week 13)")
    st.write(
        "Perbandingan 4 algoritma regresi pada split Train/Test identik (`80/20`, `random_state=42`, "
        "`17.987` latih / `4.497` uji) menggunakan preprocessing zero-leakage di dalam `Pipeline`."
    )

    table_rows = []
    for key in MODEL_ORDER:
        m = metrics["models"][key]
        tr = m["train_metrics"]
        te = m["test_metrics"]
        cv = m["cv_metrics"]
        fd = m["fit_diagnosis"]
        table_rows.append(
            {
                "Model": m["display_name"],
                "Anggota": m["member"],
                "Diagnosis": fd["status"],
                "Train MAE (€)": tr["mae"],
                "Test MAE (€)": te["mae"],
                "Test MSE": te["mse"],
                "Train RMSE (€)": tr["rmse"],
                "Test RMSE (€)": te["rmse"],
                "Train R²": tr["r2"],
                "Test R²": te["r2"],
                "R² Gap": fd["r2_gap"],
                "RMSE Ratio": f"{fd['rmse_ratio']:.2f}×",
                "CV5 R²": f"{cv['r2_mean']:.4f} ± {cv['r2_std']:.4f}",
                "Size (MB)": m["artifact_size_mb"],
            }
        )
    comp_df = pd.DataFrame(table_rows)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    # Diagnosis narrative cards
    cols = st.columns(4)
    for col, key in zip(cols, MODEL_ORDER):
        m = metrics["models"][key]
        fd = m["fit_diagnosis"]
        with col:
            st.markdown(
                f'<div class="info-card">'
                f'<div><strong>{m["display_name"].split(" (")[0]}</strong><br/>'
                f'<span style="color:#475569;font-size:0.84rem;">{m["member"]}</span></div>'
                f'<div style="margin:0.45rem 0;">{render_badge(fd["status"])}</div>'
                f'<div style="font-size:0.84rem;color:#334155;line-height:1.4;">{fd["explanation"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Interactive comparison plots
    p_left, p_right = st.columns(2)
    with p_left:
        r2_melt = comp_df.melt(
            id_vars=["Model", "Diagnosis"],
            value_vars=["Train R²", "Test R²"],
            var_name="Split",
            value_name="R²",
        )
        fig_r2 = px.bar(
            r2_melt,
            x="Model",
            y="R²",
            color="Split",
            barmode="group",
            text_auto=".3f",
            color_discrete_map={"Train R²": "#64748B", "Test R²": "#1D4ED8"},
            title="Perbandingan Skor R² (Train vs Test)",
        )
        fig_r2.update_yaxes(range=[0.85, 1.03])
        fig_r2.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=20))
        st.plotly_chart(fig_r2, width="stretch")

    with p_right:
        rmse_melt = comp_df.melt(
            id_vars=["Model", "Diagnosis"],
            value_vars=["Train RMSE (€)", "Test RMSE (€)"],
            var_name="Split",
            value_name="RMSE (€)",
        )
        fig_rmse = px.bar(
            rmse_melt,
            x="Model",
            y="RMSE (€)",
            color="Split",
            barmode="group",
            text_auto=".0f",
            color_discrete_map={"Train RMSE (€)": "#94A3B8", "Test RMSE (€)": "#DC2626"},
            title="Train vs Test RMSE (€/bln)",
        )
        max_rmse = float(rmse_melt["RMSE (€)"].max())
        fig_rmse.update_yaxes(range=[0, max_rmse * 1.18])
        fig_rmse.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=20))
        st.plotly_chart(fig_rmse, width="stretch")

    # Learning Curve Explorer
    st.markdown("### Learning Curve (5-Fold CV pada Training Split)")
    lc_choice = st.selectbox(
        "Pilih Model untuk Learning Curve",
        options=MODEL_ORDER,
        format_func=lambda k: f"{metrics['models'][k]['display_name']} [{metrics['models'][k]['fit_diagnosis']['status']}]",
    )
    lc = metrics["learning_curves"][lc_choice]
    fig_lc = go.Figure()
    fig_lc.add_trace(
        go.Scatter(
            x=lc["train_sizes"],
            y=lc["train_rmse_mean"],
            mode="lines+markers",
            name="Train RMSE (€)",
            line=dict(color="#1D4ED8", width=2.5),
            error_y=dict(type="data", array=lc["train_rmse_std"], visible=True),
        )
    )
    fig_lc.add_trace(
        go.Scatter(
            x=lc["train_sizes"],
            y=lc["val_rmse_mean"],
            mode="lines+markers",
            name="5-Fold CV RMSE (€)",
            line=dict(color="#DC2626", width=2.5),
            error_y=dict(type="data", array=lc["val_rmse_std"], visible=True),
        )
    )
    fig_lc.update_layout(
        title=f"Learning Curve — {metrics['models'][lc_choice]['display_name']} ({metrics['models'][lc_choice]['fit_diagnosis']['status']})",
        xaxis_title="Jumlah Sampel Latih",
        yaxis_title="RMSE (EUR / bulan)",
        height=340,
        margin=dict(l=20, r=20, t=50, b=25),
    )
    st.plotly_chart(fig_lc, width="stretch")

    # Permutation Importance & Segmented Error Analysis
    st.markdown("### Permutation Importance & Segmented Error Analysis (Champion: XGBoost)")
    col_pi, col_seg = st.columns(2)
    with col_pi:
        best_key = metrics["best_model_key"]
        perm_df = pd.DataFrame(metrics["models"][best_key]["permutation_importance"]).sort_values(
            "rmse_increase_mean", ascending=True
        )
        fig_perm = px.bar(
            perm_df,
            x="rmse_increase_mean",
            y="feature",
            orientation="h",
            error_x="rmse_increase_std",
            text_auto=".1f",
            color_discrete_sequence=["#1D4ED8"],
            title="Permutation Importance (Kenaikan RMSE €)",
        )
        fig_perm.update_layout(
            xaxis_title="Kenaikan RMSE (€/bulan)",
            yaxis_title="",
            height=360,
            margin=dict(l=15, r=15, t=50, b=20),
        )
        st.plotly_chart(fig_perm, width="stretch")

    with col_seg:
        seg_choice = st.selectbox(
            "Dimensi Segmentasi Error",
            options=["by_dublin", "by_property_type", "by_bedrooms", "by_county_aggregate"],
            format_func=lambda s: {
                "by_dublin": "Dublin vs Non-Dublin",
                "by_property_type": "Property Type",
                "by_bedrooms": "Bedrooms",
                "by_county_aggregate": "County Aggregate vs Sub-Area",
            }[s],
        )
        seg_df = pd.DataFrame(metrics["segmented_errors_best_model"][seg_choice])
        fig_seg = px.bar(
            seg_df.sort_values("mae", ascending=True),
            x="mae",
            y="segment",
            orientation="h",
            text_auto=".1f",
            color_discrete_sequence=["#0D9488"],
            title="Test MAE (€/bulan) per Segmen",
        )
        fig_seg.update_layout(
            xaxis_title="Test MAE (€/bulan)",
            yaxis_title="",
            height=300,
            margin=dict(l=15, r=15, t=45, b=15),
        )
        st.plotly_chart(fig_seg, width="stretch")

    with st.expander("Catatan Q&A Akademik: Validitas Skor R² = 0,9869 & Keterbatasan Data", expanded=False):
        st.markdown(
            "- **Mengapa Test R² mencapai 0,9869 tanpa data leakage?** Data RTB (`irish_rent_specific.csv`) "
            "berisi tarif rata-rata resmi per sel segmen `(area, property_type, bedrooms, half_year)`, "
            "sehingga noise acak per unit iklan sudah diratakan di sumber. Seluruh encoding & scaling "
            "berada di dalam `sklearn.pipeline.Pipeline` yang hanya di-`fit` pada `X_train`.\n"
            "- **Random Split 80/20 vs Temporal Forecasting:** Random split cocok untuk *fair rent benchmarking* "
            "antar segmen dalam periode 2020–2025H1, namun algoritma tree tidak mengekstrapolasi tren linier "
            "di luar tahun pelatihan maksimum (`2025`).\n"
            "- **Anomali Data Sumber:** Terdapat `38` baris `area == 'Cork Street'` yang tercatat pada "
            "`county == 'Cork'` (`is_city=True`) pada rilis RTB/Kaggle dan tetap dipertahankan secara transparan."
        )


def main() -> None:
    """Entrypoint for the FairRent IE Streamlit dashboard."""
    st.set_page_config(
        page_title="FairRent IE — Deteksi Sewa Wajar Irlandia",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    metrics, metadata = load_json_artifacts()
    active_key = render_sidebar(metrics, metadata)

    st.markdown(
        '<div class="hero-box">'
        '<h1>FairRent IE — Sistem Deteksi Harga Sewa Wajar & Pemetaan Kesenjangan Hunian</h1>'
        '<p>Analisis data resmi Residential Tenancies Board (RTB) Ireland (2020–2025, 22.484 observasi). '
        'Cek kewajaran harga iklan sewa, simulasi penghematan commuter belt Dublin, dan evaluasi 4 model ML secara interaktif.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Fair Rent Checker",
            "2. Commuter Savings & What-If",
            "3. Model Arena (Evaluasi Week 13)",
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
            metrics=metrics,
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
