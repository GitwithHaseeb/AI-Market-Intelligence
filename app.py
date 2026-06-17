"""
AI Market Intelligence Dashboard — main Streamlit application.

Run with: streamlit run app.py
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from data_fetcher import fetch_market_data, fetch_multi_asset_data, get_latest_quote
from ml_predictor import run_prediction_pipeline
from utils import (
    CRYPTO_SYMBOLS,
    DARK_THEME,
    PERIOD_OPTIONS,
    STOCK_SYMBOLS,
    add_technical_indicators,
    compute_market_sentiment,
    compute_price_change,
    format_currency,
    format_percent,
)
from visualizations import (
    create_candlestick_chart,
    create_feature_importance_chart,
    create_indicators_chart,
    create_multi_asset_chart,
    create_prediction_chart,
    create_sentiment_gauge,
)

# ---------------------------------------------------------------------------
# Page config & professional dark theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Market Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    """Apply polished dark-theme CSS across Streamlit components."""
    t = DARK_THEME
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }}

            .stApp {{
                background: linear-gradient(180deg, {t["bg"]} 0%, #0d1320 100%);
                color: {t["text"]};
            }}

            .block-container {{
                padding-top: 1.25rem;
                padding-bottom: 2rem;
                max-width: 1400px;
            }}

            /* Hide default Streamlit header chrome */
            header[data-testid="stHeader"] {{
                background: transparent;
            }}

            /* Sidebar */
            [data-testid="stSidebar"] {{
                background: linear-gradient(180deg, {t["panel"]} 0%, #0f1623 100%);
                border-right: 1px solid {t["card_border"]};
            }}
            [data-testid="stSidebar"] .block-container {{
                padding-top: 1.5rem;
            }}
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {{
                color: {t["text"]};
                font-weight: 600;
                letter-spacing: -0.02em;
            }}
            [data-testid="stSidebar"] hr {{
                border-color: {t["card_border"]};
                margin: 1rem 0;
            }}

            /* Sidebar section labels */
            .sidebar-brand {{
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                color: {t["muted"]};
                margin-bottom: 0.75rem;
            }}

            /* Inputs — dark selectboxes & multiselect */
            [data-testid="stSidebar"] .stSelectbox label,
            [data-testid="stSidebar"] .stSlider label,
            [data-testid="stSidebar"] .stCheckbox label,
            [data-testid="stSidebar"] .stMultiSelect label {{
                color: {t["muted"]} !important;
                font-size: 0.82rem;
                font-weight: 500;
            }}
            div[data-baseweb="select"] > div {{
                background-color: {t["card"]} !important;
                border-color: {t["card_border"]} !important;
                color: {t["text"]} !important;
                border-radius: 8px !important;
            }}
            div[data-baseweb="select"] span {{
                color: {t["text"]} !important;
            }}
            .stSlider [data-baseweb="slider"] div {{
                color: {t["accent"]} !important;
            }}

            /* Primary button */
            .stButton > button[kind="primary"] {{
                background: linear-gradient(135deg, {t["gradient_start"]}, {t["gradient_end"]});
                border: none;
                border-radius: 8px;
                font-weight: 600;
                letter-spacing: 0.01em;
                transition: opacity 0.2s ease, transform 0.15s ease;
            }}
            .stButton > button[kind="primary"]:hover {{
                opacity: 0.92;
                transform: translateY(-1px);
            }}
            .stButton > button[kind="secondary"] {{
                background: {t["card"]};
                border: 1px solid {t["card_border"]};
                color: {t["text"]};
                border-radius: 8px;
                font-weight: 500;
            }}

            /* Hero header */
            .dashboard-hero {{
                background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(99,102,241,0.08));
                border: 1px solid {t["card_border"]};
                border-radius: 16px;
                padding: 1.5rem 1.75rem;
                margin-bottom: 1.25rem;
            }}
            .dashboard-hero h1 {{
                font-size: 1.75rem;
                font-weight: 700;
                margin: 0 0 0.35rem 0;
                letter-spacing: -0.03em;
                background: linear-gradient(90deg, {t["text"]}, {t["muted"]});
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }}
            .dashboard-hero p {{
                color: {t["muted"]};
                margin: 0;
                font-size: 0.95rem;
            }}
            .hero-badges {{
                display: flex;
                gap: 0.5rem;
                margin-top: 0.85rem;
                flex-wrap: wrap;
            }}
            .hero-badge {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                background: {t["card"]};
                border: 1px solid {t["card_border"]};
                border-radius: 999px;
                padding: 0.25rem 0.75rem;
                font-size: 0.78rem;
                font-weight: 500;
                color: {t["muted"]};
            }}
            .hero-badge.live {{
                color: {t["bullish"]};
                border-color: rgba(34,197,94,0.35);
            }}
            .live-dot {{
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background: {t["bullish"]};
                box-shadow: 0 0 6px {t["bullish"]};
            }}

            /* Custom KPI cards */
            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 1rem;
                margin-bottom: 1.25rem;
            }}
            @media (max-width: 900px) {{
                .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
            }}
            .kpi-card {{
                background: {t["card"]};
                border: 1px solid {t["card_border"]};
                border-radius: 12px;
                padding: 1.1rem 1.25rem;
                transition: border-color 0.2s ease;
            }}
            .kpi-card:hover {{
                border-color: rgba(16,185,129,0.4);
            }}
            .kpi-label {{
                font-size: 0.78rem;
                font-weight: 500;
                color: {t["muted"]};
                text-transform: uppercase;
                letter-spacing: 0.06em;
                margin-bottom: 0.4rem;
            }}
            .kpi-value {{
                font-size: 1.45rem;
                font-weight: 700;
                color: {t["text"]};
                letter-spacing: -0.02em;
            }}
            .kpi-delta {{
                font-size: 0.82rem;
                font-weight: 500;
                margin-top: 0.35rem;
            }}
            .kpi-delta.up {{ color: {t["bullish"]}; }}
            .kpi-delta.down {{ color: {t["bearish"]}; }}
            .kpi-delta.neutral {{ color: {t["muted"]}; }}

            /* Section headers inside tabs */
            .section-header {{
                font-size: 1.05rem;
                font-weight: 600;
                color: {t["text"]};
                margin: 0 0 0.25rem 0;
                letter-spacing: -0.01em;
            }}
            .section-sub {{
                font-size: 0.85rem;
                color: {t["muted"]};
                margin-bottom: 1rem;
            }}

            /* Chart container */
            .chart-wrap {{
                background: {t["card"]};
                border: 1px solid {t["card_border"]};
                border-radius: 12px;
                padding: 0.5rem;
                margin-bottom: 1rem;
            }}

            /* Tabs */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.25rem;
                background: {t["card"]};
                border: 1px solid {t["card_border"]};
                border-radius: 10px;
                padding: 0.35rem;
            }}
            .stTabs [data-baseweb="tab"] {{
                background: transparent;
                border-radius: 7px;
                color: {t["muted"]};
                font-weight: 500;
                font-size: 0.88rem;
                padding: 0.5rem 1rem;
            }}
            .stTabs [aria-selected="true"] {{
                background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(99,102,241,0.15)) !important;
                color: {t["text"]} !important;
            }}
            .stTabs [data-baseweb="tab-highlight"] {{
                display: none;
            }}
            .stTabs [data-baseweb="tab-border"] {{
                display: none;
            }}

            /* Built-in metrics fallback */
            [data-testid="stMetric"] {{
                background: {t["card"]};
                padding: 1rem 1.1rem;
                border-radius: 10px;
                border: 1px solid {t["card_border"]};
            }}
            [data-testid="stMetricLabel"] {{
                color: {t["muted"]};
                font-size: 0.78rem;
                font-weight: 500;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }}
            [data-testid="stMetricValue"] {{
                color: {t["text"]};
                font-weight: 700;
            }}

            /* Dataframes */
            [data-testid="stDataFrame"] {{
                border: 1px solid {t["card_border"]};
                border-radius: 10px;
                overflow: hidden;
            }}

            /* Footer */
            .dashboard-footer {{
                text-align: center;
                color: {t["muted"]};
                font-size: 0.78rem;
                padding-top: 0.5rem;
            }}

            h2, h3 {{
                color: {t["text"]};
                letter-spacing: -0.02em;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _inject_auto_refresh(refresh_seconds: int) -> None:
    """Re-run the app on a timer when auto-refresh is enabled."""
    if refresh_seconds > 0:
        st.markdown(
            f"<meta http-equiv='refresh' content='{refresh_seconds}'>",
            unsafe_allow_html=True,
        )


def _render_hero(ticker: str, asset_type: str, period_label: str, sentiment_label: str) -> None:
    st.markdown(
        f"""<div class="dashboard-hero">
<h1>Market Intelligence Dashboard</h1>
<p>Real-time analysis &amp; ML-powered price predictions</p>
<div class="hero-badges">
<span class="hero-badge live"><span class="live-dot"></span> Live Data</span>
<span class="hero-badge">{asset_type} · {ticker}</span>
<span class="hero-badge">{period_label}</span>
<span class="hero-badge">Sentiment: {sentiment_label}</span>
</div></div>""",
        unsafe_allow_html=True,
    )


def _render_metric_row(
    quote: dict,
    abs_change: float | None,
    pct_change: float | None,
    df: pd.DataFrame,
) -> None:
    """Top-row KPI cards using native Streamlit metrics (styled via CSS)."""
    vol = quote.get("volume")
    if vol is None or (isinstance(vol, float) and vol == 0):
        vol = float(df["Volume"].iloc[-1]) if not df.empty else None

    daily_pct = quote.get("change_pct")
    daily_change = quote.get("change")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Current Price", format_currency(quote.get("price")))
    with c2:
        st.metric(
            "Daily Change",
            format_currency(daily_change) if daily_change is not None else "—",
            delta=round(daily_pct, 2) if daily_pct is not None else None,
            delta_color="normal",
        )
    with c3:
        st.metric("Volume", f"{vol:,.0f}" if vol else "—")
    with c4:
        st.metric(
            "Period Change",
            format_percent(pct_change) if pct_change is not None else "—",
            delta=round(abs_change, 2) if abs_change is not None else None,
            delta_color="normal",
        )


def _load_data(asset_type: str, ticker: str, period: str) -> pd.DataFrame | None:
    """Fetch and enrich market data with error handling."""
    try:
        with st.spinner("Loading market data..."):
            raw = fetch_market_data(
                symbol=ticker,
                period=period,
                asset_type=asset_type,
                ticker=ticker,
            )
            return add_technical_indicators(raw)
    except RuntimeError as exc:
        st.error(str(exc))
        return None


def _section(title: str, subtitle: str = "") -> None:
    st.markdown(f"**{title}**")
    if subtitle:
        st.caption(subtitle)


def main() -> None:
    _inject_styles()

    # -----------------------------------------------------------------------
    # Sidebar controls
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown('<p class="sidebar-brand">Configuration</p>', unsafe_allow_html=True)

        asset_type = st.selectbox("Asset Class", ["Cryptocurrency", "Stocks"])
        ticker_map = CRYPTO_SYMBOLS if asset_type == "Cryptocurrency" else STOCK_SYMBOLS
        ticker = st.selectbox("Symbol", list(ticker_map.keys()))
        period_label = st.selectbox("Time Period", list(PERIOD_OPTIONS.keys()))
        period = PERIOD_OPTIONS[period_label]

        st.divider()
        st.markdown('<p class="sidebar-brand">Machine Learning</p>', unsafe_allow_html=True)
        days_ahead = st.slider("Prediction Horizon (days)", min_value=1, max_value=30, value=7)
        train_model = st.button("Train Model", use_container_width=True, type="primary")

        st.divider()
        st.markdown('<p class="sidebar-brand">Data Refresh</p>', unsafe_allow_html=True)
        auto_refresh = st.checkbox("Auto-refresh", value=False)
        refresh_seconds = st.selectbox(
            "Interval",
            options=[0, 60, 120, 300],
            format_func=lambda s: "Off" if s == 0 else f"{s // 60} min" if s >= 60 else f"{s}s",
            disabled=not auto_refresh,
            index=2 if auto_refresh else 0,
        )

        if st.button("Refresh Now", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    if auto_refresh and refresh_seconds > 0:
        _inject_auto_refresh(refresh_seconds)
        st.sidebar.caption(f"Auto-refresh every {refresh_seconds}s")

    # -----------------------------------------------------------------------
    # Load data
    # -----------------------------------------------------------------------
    df = _load_data(asset_type, ticker, period)
    if df is None or df.empty:
        st.warning("No data available. Check your connection and try again.")
        return

    quote = get_latest_quote(asset_type, ticker, period)
    abs_change, pct_change = compute_price_change(df)
    sentiment = compute_market_sentiment(df)

    _render_hero(ticker, asset_type, period_label, sentiment["label"])
    _render_metric_row(quote, abs_change, pct_change, df)

    # -----------------------------------------------------------------------
    # Tabs
    # -----------------------------------------------------------------------
    tab_price, tab_ml, tab_indicators, tab_overview = st.tabs(
        ["Price Analysis", "AI Predictions", "Technical Indicators", "Market Overview"]
    )

    # --- Tab 1: Price Analysis ---
    with tab_price:
        _section(f"{ticker} Candlestick Chart", f"{period_label} · OHLC with moving averages")
        st.plotly_chart(
            create_candlestick_chart(df, title=f"{ticker} · {period_label}"),
            use_container_width=True,
        )

        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Period High", format_currency(float(df["High"].max())))
        with col_b:
            st.metric("Period Low", format_currency(float(df["Low"].min())))
        with col_c:
            st.metric("MA 7", format_currency(float(df["MA_7"].iloc[-1])))
        with col_d:
            st.metric("MA 20", format_currency(float(df["MA_20"].iloc[-1])))

        _section("Market Sentiment", "Composite score from RSI, trend & volume")
        st.plotly_chart(create_sentiment_gauge(sentiment), use_container_width=True)

    # --- Tab 2: AI Predictions ---
    with tab_ml:
        _section("Random Forest Predictions", "Train on technical indicators to forecast price")

        if "prediction_result" not in st.session_state:
            st.session_state.prediction_result = None

        if train_model:
            try:
                with st.spinner("Training model..."):
                    st.session_state.prediction_result = run_prediction_pipeline(
                        df, days_ahead=days_ahead
                    )
                st.success("Model trained successfully.")
            except ValueError as exc:
                st.error(str(exc))

        result = st.session_state.prediction_result

        if result is None:
            st.info("Use **Train Model** in the sidebar to generate predictions.")
        else:
            m = result.metrics
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("R² Score", f"{m.r2:.3f}")
            mc2.metric("MAE", format_currency(m.mae))
            mc3.metric("RMSE", format_currency(m.rmse))
            mc4.metric("MAPE", format_percent(m.mape))

            st.caption(
                f"Trained on {m.train_samples} samples · Tested on {m.test_samples} samples"
            )

            st.plotly_chart(
                create_prediction_chart(
                    df,
                    result.predictions,
                    title=f"{ticker} · {days_ahead}-Day Forecast",
                ),
                use_container_width=True,
            )

            col_left, col_right = st.columns(2)
            with col_left:
                st.plotly_chart(
                    create_feature_importance_chart(result.feature_importance),
                    use_container_width=True,
                )
            with col_right:
                _section("Forecast Table", f"Next {days_ahead} days")
                display_preds = result.predictions.copy()
                display_preds["Predicted_Close"] = display_preds["Predicted_Close"].apply(
                    lambda x: format_currency(x)
                )
                display_preds["Date"] = display_preds["Date"].dt.strftime("%Y-%m-%d")
                st.dataframe(
                    display_preds[["Date", "Day", "Predicted_Close"]],
                    use_container_width=True,
                    hide_index=True,
                )

    # --- Tab 3: Technical Indicators ---
    with tab_indicators:
        _section("Indicator Dashboard", "RSI · Volatility · Volume · Price/MA ratio")
        st.plotly_chart(
            create_indicators_chart(df, title=f"{ticker} · Technical Indicators"),
            use_container_width=True,
        )

        ic1, ic2, ic3, ic4, ic5 = st.columns(5)
        latest = df.iloc[-1]
        ic1.metric("RSI (14)", f"{latest['RSI']:.1f}" if pd.notna(latest["RSI"]) else "—")
        ic2.metric(
            "Volatility",
            format_percent(latest["Volatility"]) if pd.notna(latest["Volatility"]) else "—",
        )
        ic3.metric(
            "Volume Ratio",
            f"{latest['Volume_Ratio']:.2f}x" if pd.notna(latest["Volume_Ratio"]) else "—",
        )
        ic4.metric(
            "Price/MA20",
            f"{latest['Price_MA_Ratio']:.1f}" if pd.notna(latest["Price_MA_Ratio"]) else "—",
        )
        ic5.metric(
            "MA 50",
            format_currency(latest["MA_50"]) if pd.notna(latest["MA_50"]) else "—",
        )

    # --- Tab 4: Market Overview ---
    with tab_overview:
        _section("Multi-Asset Comparison", "Normalized performance across selected assets")

        all_tickers = list(ticker_map.keys())
        selected_assets = st.multiselect(
            "Select assets to compare",
            options=all_tickers,
            default=all_tickers[:3] if len(all_tickers) >= 3 else all_tickers,
            label_visibility="collapsed",
        )

        if not selected_assets:
            st.warning("Select at least one asset to compare.")
        else:
            try:
                with st.spinner("Loading comparison data..."):
                    multi_data = fetch_multi_asset_data(asset_type, selected_assets, period)

                st.plotly_chart(
                    create_multi_asset_chart(
                        multi_data,
                        title=f"{asset_type} · Normalized Performance ({period_label})",
                    ),
                    use_container_width=True,
                )

                summary_rows = []
                for sym, sym_df in multi_data.items():
                    enriched = add_technical_indicators(sym_df)
                    _, sym_pct = compute_price_change(enriched)
                    sym_sent = compute_market_sentiment(enriched)
                    summary_rows.append(
                        {
                            "Symbol": sym,
                            "Last Price": format_currency(float(sym_df["Close"].iloc[-1])),
                            "Period Change": format_percent(sym_pct),
                            "RSI": f"{enriched['RSI'].iloc[-1]:.1f}",
                            "Sentiment": sym_sent["label"],
                            "Score": f"{sym_sent['score']:.0f}",
                        }
                    )

                _section("Market Summary")
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            except RuntimeError as exc:
                st.error(str(exc))

    st.markdown(
        f"""
        <div class="dashboard-footer">
            Last updated {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}
            &nbsp;·&nbsp; Data: Yahoo Finance
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
