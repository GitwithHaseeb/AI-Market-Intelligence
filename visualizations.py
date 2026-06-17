"""
Plotly chart builders for the Market Intelligence Dashboard.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ml_predictor import ModelMetrics
from utils import DARK_THEME, get_plotly_layout_defaults


def _apply_layout(fig: go.Figure, **overrides) -> None:
    """Merge shared dark-theme defaults with chart-specific layout overrides."""
    layout = get_plotly_layout_defaults()
    layout.update(overrides)
    fig.update_layout(**layout)


def create_candlestick_chart(df: pd.DataFrame, title: str = "Price Analysis") -> go.Figure:
    """Candlestick chart with 7/20/50-day moving averages."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
            increasing_line_color=DARK_THEME["bullish"],
            decreasing_line_color=DARK_THEME["bearish"],
        ),
        row=1,
        col=1,
    )

    for col, color, width in [
        ("MA_7", DARK_THEME["accent"], 1),
        ("MA_20", "#f59e0b", 1.5),
        ("MA_50", DARK_THEME["accent_alt"], 2),
    ]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col],
                    mode="lines",
                    name=col.replace("_", " "),
                    line={"color": color, "width": width},
                ),
                row=1,
                col=1,
            )

    colors = [
        DARK_THEME["bullish"] if c >= o else DARK_THEME["bearish"]
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=colors, opacity=0.5),
        row=2,
        col=1,
    )

    _apply_layout(
        fig,
        title={"text": title, "x": 0.02, "xanchor": "left"},
        height=550,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


def create_prediction_chart(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    title: str = "AI Price Predictions",
) -> go.Figure:
    """Historical close prices with RandomForest forward predictions."""
    fig = go.Figure()

    recent = df.tail(60)
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["Close"],
            mode="lines",
            name="Historical Close",
            line={"color": DARK_THEME["accent"], "width": 2},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=predictions["Date"],
            y=predictions["Predicted_Close"],
            mode="lines+markers",
            name="Predicted Close",
            line={"color": DARK_THEME["accent_alt"], "width": 2, "dash": "dash"},
            marker={"size": 6},
        )
    )

    # Bridge last historical point to first prediction
    if not predictions.empty:
        fig.add_trace(
            go.Scatter(
                x=[recent.index[-1], predictions["Date"].iloc[0]],
                y=[recent["Close"].iloc[-1], predictions["Predicted_Close"].iloc[0]],
                mode="lines",
                line={"color": DARK_THEME["accent_alt"], "width": 1, "dash": "dot"},
                showlegend=False,
            )
        )

    _apply_layout(
        fig,
        title={"text": title, "x": 0.02, "xanchor": "left"},
        height=450,
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Price ($)")

    return fig


def create_feature_importance_chart(importance_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of RandomForest feature importances."""
    fig = go.Figure(
        go.Bar(
            x=importance_df["Importance"],
            y=importance_df["Feature"],
            orientation="h",
            marker_color=DARK_THEME["accent"],
        )
    )

    _apply_layout(
        fig,
        title={"text": "Feature Importance", "x": 0.02, "xanchor": "left"},
        height=350,
        xaxis_title="Importance",
    )

    return fig


def create_indicators_chart(df: pd.DataFrame, title: str = "Technical Indicators") -> go.Figure:
    """RSI, volatility, volume ratio, and price/MA ratio subplots."""
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("RSI (14)", "Volatility (%)", "Volume Ratio", "Price / MA20 Ratio"),
    )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["RSI"], name="RSI", line={"color": DARK_THEME["accent"]}),
        row=1,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color=DARK_THEME["bearish"], row=1, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color=DARK_THEME["bullish"], row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Volatility"],
            name="Volatility",
            line={"color": DARK_THEME["warning"]},
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Volume_Ratio"],
            name="Volume Ratio",
            line={"color": DARK_THEME["accent_alt"]},
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color=DARK_THEME["muted"], row=3, col=1)

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Price_MA_Ratio"],
            name="Price/MA Ratio",
            line={"color": "#a78bfa"},
        ),
        row=4,
        col=1,
    )
    fig.add_hline(y=100, line_dash="dot", line_color=DARK_THEME["muted"], row=4, col=1)

    _apply_layout(
        fig,
        title={"text": title, "x": 0.02, "xanchor": "left"},
        height=700,
        showlegend=False,
        hovermode="x unified",
    )

    return fig


def create_sentiment_gauge(sentiment: dict) -> go.Figure:
    """Gauge chart for composite market sentiment score."""
    score = sentiment.get("score", 50)
    label = sentiment.get("label", "Neutral")

    color = (
        DARK_THEME["bullish"]
        if score >= 65
        else DARK_THEME["bearish"]
        if score <= 35
        else DARK_THEME["warning"]
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            title={"text": f"Sentiment: {label}", "font": {"color": DARK_THEME["text"]}},
            delta={"reference": 50, "increasing": {"color": DARK_THEME["bullish"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": DARK_THEME["muted"]},
                "bar": {"color": color},
                "bgcolor": DARK_THEME["panel"],
                "bordercolor": "#2d3139",
                "steps": [
                    {"range": [0, 35], "color": "rgba(239,83,80,0.2)"},
                    {"range": [35, 65], "color": "rgba(255,183,77,0.2)"},
                    {"range": [65, 100], "color": "rgba(38,166,154,0.2)"},
                ],
                "threshold": {
                    "line": {"color": DARK_THEME["text"], "width": 2},
                    "thickness": 0.8,
                    "value": score,
                },
            },
            number={"suffix": "/100", "font": {"color": DARK_THEME["text"]}},
        )
    )

    _apply_layout(
        fig,
        height=280,
        margin={"l": 30, "r": 30, "t": 60, "b": 20},
    )

    return fig


def create_multi_asset_chart(
    asset_data: dict[str, pd.DataFrame],
    title: str = "Multi-Asset Comparison",
) -> go.Figure:
    """
    Normalized performance comparison (base = 100 at series start).

    Enables fair comparison across assets with different price scales.
    """
    fig = go.Figure()
    colors = ["#00d4aa", "#6366f1", "#f59e0b", "#ef5350", "#a78bfa"]

    for idx, (ticker, df) in enumerate(asset_data.items()):
        normalized = (df["Close"] / df["Close"].iloc[0]) * 100
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=normalized,
                mode="lines",
                name=ticker,
                line={"color": colors[idx % len(colors)], "width": 2},
            )
        )

    _apply_layout(
        fig,
        title={"text": title, "x": 0.02, "xanchor": "left"},
        height=450,
        yaxis_title="Normalized Price (Base = 100)",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "#2d3139",
        },
    )

    return fig


def metrics_summary_cards_html(metrics: ModelMetrics) -> str:
    """Return styled HTML snippet for ML metrics (used optionally)."""
    return (
        f"<span style='color:{DARK_THEME['accent']}'>R²: {metrics.r2:.3f}</span> | "
        f"MAE: ${metrics.mae:.2f} | RMSE: ${metrics.rmse:.2f} | MAPE: {metrics.mape:.2f}%"
    )
