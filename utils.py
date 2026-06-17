"""
Utility helpers for formatting, calculations, and shared constants.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import ta

AssetType = Literal["Cryptocurrency", "Stocks"]

CRYPTO_SYMBOLS: dict[str, str] = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "BNB": "BNB-USD",
    "SOL": "SOL-USD",
    "XRP": "XRP-USD",
}

STOCK_SYMBOLS: dict[str, str] = {
    "AAPL": "AAPL",
    "GOOGL": "GOOGL",
    "MSFT": "MSFT",
    "AMZN": "AMZN",
    "TSLA": "TSLA",
}

PERIOD_OPTIONS: dict[str, str] = {
    "1 Day": "1d",
    "5 Days": "5d",
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "2 Years": "2y",
}

# Dark theme palette used across Plotly charts and Streamlit metric cards.
DARK_THEME = {
    "bg": "#0a0e14",
    "panel": "#111827",
    "card": "#1a2234",
    "card_border": "#2a3548",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "accent": "#10b981",
    "accent_alt": "#6366f1",
    "bullish": "#22c55e",
    "bearish": "#ef4444",
    "warning": "#f59e0b",
    "gradient_start": "#10b981",
    "gradient_end": "#6366f1",
}


def get_yahoo_symbol(asset_type: AssetType, ticker: str) -> str:
    """Resolve display ticker to Yahoo Finance symbol."""
    mapping = CRYPTO_SYMBOLS if asset_type == "Cryptocurrency" else STOCK_SYMBOLS
    return mapping.get(ticker, ticker)


def format_currency(value: float | None, decimals: int = 2) -> str:
    """Format numeric price values as currency strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"${value:,.{decimals}f}"


def format_percent(value: float | None, decimals: int = 2) -> str:
    """Format ratio or change values as percentage strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"{value:.{decimals}f}%"


def compute_price_change(df: pd.DataFrame) -> tuple[float | None, float | None]:
    """
    Calculate absolute and percentage change from first to last close price.

    Returns (absolute_change, percent_change).
    """
    if df is None or df.empty or "Close" not in df.columns:
        return None, None

    closes = df["Close"].dropna()
    if len(closes) < 2:
        return None, None

    first, last = closes.iloc[0], closes.iloc[-1]
    absolute = last - first
    percent = (absolute / first) * 100 if first else None
    return float(absolute), float(percent) if percent is not None else None


def compute_volatility(series: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standard deviation of daily returns (annualized proxy)."""
    returns = series.pct_change()
    return returns.rolling(window=window).std() * np.sqrt(252) * 100


def compute_volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Current volume divided by rolling average volume."""
    avg_volume = volume.rolling(window=window).mean()
    return volume / avg_volume.replace(0, np.nan)


def compute_price_ma_ratio(price: pd.Series, ma: pd.Series) -> pd.Series:
    """Price relative to moving average (100 = at MA)."""
    return (price / ma.replace(0, np.nan)) * 100


def compute_market_sentiment(df: pd.DataFrame) -> dict[str, float | str]:
    """
    Derive a simple sentiment score from RSI, price trend, and volume.

    Score ranges from 0 (bearish) to 100 (bullish).
    """
    if df is None or df.empty:
        return {"score": 50.0, "label": "Neutral", "rsi": np.nan, "trend": 0.0}

    latest = df.iloc[-1]
    rsi = float(latest.get("RSI", 50))
    if np.isnan(rsi):
        rsi = 50.0

    # RSI contribution: oversold = bullish signal, overbought = bearish
    rsi_score = 100 - abs(rsi - 50) * 2 if rsi >= 50 else rsi * 2
    rsi_score = float(np.clip(rsi_score, 0, 100))

    # Short vs long MA trend
    ma7 = latest.get("MA_7")
    ma20 = latest.get("MA_20")
    trend = 0.0
    if ma7 is not None and ma20 is not None and not np.isnan(ma7) and not np.isnan(ma20):
        trend = 1.0 if ma7 > ma20 else -1.0 if ma7 < ma20 else 0.0

    trend_score = 75.0 if trend > 0 else 25.0 if trend < 0 else 50.0

    volume_ratio = float(latest.get("Volume_Ratio", 1.0))
    if np.isnan(volume_ratio):
        volume_ratio = 1.0
    volume_score = float(np.clip(50 + (volume_ratio - 1) * 25, 0, 100))

    score = float(np.clip(rsi_score * 0.4 + trend_score * 0.4 + volume_score * 0.2, 0, 100))

    if score >= 65:
        label = "Bullish"
    elif score <= 35:
        label = "Bearish"
    else:
        label = "Neutral"

    return {"score": score, "label": label, "rsi": rsi, "trend": trend}


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich OHLCV DataFrame with moving averages, RSI, volatility, and ratios.

    Uses the `ta` library for RSI; other indicators use pandas rolling windows.
    """
    enriched = df.copy()

    enriched["MA_7"] = enriched["Close"].rolling(window=7).mean()
    enriched["MA_20"] = enriched["Close"].rolling(window=20).mean()
    enriched["MA_50"] = enriched["Close"].rolling(window=50).mean()

    enriched["RSI"] = ta.momentum.RSIIndicator(
        close=enriched["Close"], window=14
    ).rsi()

    enriched["Volatility"] = compute_volatility(enriched["Close"], window=20)
    enriched["Volume_Ratio"] = compute_volume_ratio(enriched["Volume"], window=20)
    enriched["Price_MA_Ratio"] = compute_price_ma_ratio(enriched["Close"], enriched["MA_20"])

    enriched["Return_1d"] = enriched["Close"].pct_change(1)
    enriched["Return_5d"] = enriched["Close"].pct_change(5)

    return enriched


def get_plotly_layout_defaults() -> dict:
    """Shared Plotly layout settings for dark theme consistency."""
    return {
        "paper_bgcolor": DARK_THEME["bg"],
        "plot_bgcolor": DARK_THEME["panel"],
        "font": {"color": DARK_THEME["text"], "family": "Inter, sans-serif"},
        "margin": {"l": 40, "r": 20, "t": 50, "b": 40},
        "xaxis": {
            "gridcolor": "#2d3139",
            "linecolor": "#2d3139",
            "zerolinecolor": "#2d3139",
        },
        "yaxis": {
            "gridcolor": "#2d3139",
            "linecolor": "#2d3139",
            "zerolinecolor": "#2d3139",
        },
        "legend": {"bgcolor": "rgba(0,0,0,0)", "bordercolor": "#2d3139"},
    }
