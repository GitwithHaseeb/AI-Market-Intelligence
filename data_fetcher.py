"""
Fetch market data from Yahoo Finance with caching and error handling.
"""

from __future__ import annotations

import logging
import time
from typing import Literal

import pandas as pd
import streamlit as st
import yfinance as yf

from utils import AssetType, get_yahoo_symbol

logger = logging.getLogger(__name__)

IntervalType = Literal["1m", "2m", "5m", "15m", "30m", "1h", "1d"]

MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2


def _period_interval_candidates(period: str) -> list[tuple[str, IntervalType]]:
    """Ordered fallbacks: preferred interval first, then safer alternatives."""
    if period == "1d":
        return [("1d", "15m"), ("1d", "5m"), ("1d", "1h"), ("5d", "1h")]
    if period == "5d":
        return [("5d", "1h"), ("5d", "30m"), ("1mo", "1d")]
    return [(period, "1d")]


def _normalize_download(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Flatten yfinance download output (handles single and multi-index columns)."""
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    if isinstance(result.columns, pd.MultiIndex):
        # MultiIndex: level 0 = OHLCV field, level 1 = ticker
        if symbol in result.columns.get_level_values(-1):
            result = result.xs(symbol, axis=1, level=-1, drop_level=True)
        else:
            result.columns = result.columns.get_level_values(0)

    result.columns = [str(col).title() for col in result.columns]
    result.index = pd.to_datetime(result.index)
    result = result[~result.index.duplicated(keep="last")]
    result.sort_index(inplace=True)

    return result


def _download_history(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """
    Download OHLCV via yf.download (avoids extra Ticker.info network calls).

    yf.download is more reliable than Ticker.history under flaky connections.
    """
    df = yf.download(
        tickers=symbol,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
        group_by="column",
    )
    return _normalize_download(df, symbol)


def _fetch_with_retries(symbol: str, period: str) -> pd.DataFrame:
    """Try multiple period/interval combos with retries before giving up."""
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        for fetch_period, interval in _period_interval_candidates(period):
            try:
                df = _download_history(symbol, fetch_period, interval)
                if df is not None and not df.empty:
                    required = ["Open", "High", "Low", "Close", "Volume"]
                    missing = [col for col in required if col not in df.columns]
                    if not missing:
                        if fetch_period != period:
                            logger.info(
                                "Used fallback %s/%s for %s (requested period=%s)",
                                fetch_period,
                                interval,
                                symbol,
                                period,
                            )
                        return df[required]
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Attempt %d — %s %s/%s failed: %s",
                    attempt,
                    symbol,
                    fetch_period,
                    interval,
                    exc,
                )

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY_SECONDS * attempt)

    message = f"No data returned for {symbol}"
    if last_error:
        message = f"{message} (last error: {last_error})"
    raise ValueError(message)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_data(
    symbol: str,
    period: str = "1mo",
    asset_type: AssetType = "Stocks",
    ticker: str = "AAPL",
) -> pd.DataFrame:
    """
    Download OHLCV data for a single asset.

    Cached for 5 minutes to reduce API calls while keeping data reasonably fresh.
    """
    yahoo_symbol = get_yahoo_symbol(asset_type, ticker) if ticker else symbol

    try:
        return _fetch_with_retries(yahoo_symbol, period)
    except Exception as exc:
        logger.exception("Failed to fetch data for %s", yahoo_symbol)
        raise RuntimeError(f"Unable to fetch data for {yahoo_symbol}: {exc}") from exc


@st.cache_data(ttl=300, show_spinner=False)
def fetch_multi_asset_data(
    asset_type: AssetType,
    tickers: list[str],
    period: str = "1mo",
) -> dict[str, pd.DataFrame]:
    """
    Fetch normalized close prices for multiple assets (market overview tab).

    Returns dict mapping display ticker -> DataFrame with Close column.
    """
    results: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        try:
            df = fetch_market_data(
                symbol=get_yahoo_symbol(asset_type, ticker),
                period=period,
                asset_type=asset_type,
                ticker=ticker,
            )
            results[ticker] = df
        except RuntimeError as exc:
            logger.warning("Skipping %s: %s", ticker, exc)
            continue

    if not results:
        raise RuntimeError("Failed to fetch data for all selected assets.")

    return results


def get_latest_quote(asset_type: AssetType, ticker: str, period: str = "5d") -> dict:
    """Return latest price snapshot for metric cards."""
    try:
        df = fetch_market_data(
            symbol=get_yahoo_symbol(asset_type, ticker),
            period=period,
            asset_type=asset_type,
            ticker=ticker,
        )
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        change = latest["Close"] - prev["Close"]
        change_pct = (change / prev["Close"]) * 100 if prev["Close"] else 0.0

        return {
            "price": float(latest["Close"]),
            "change": float(change),
            "change_pct": float(change_pct),
            "volume": float(latest["Volume"]),
            "high": float(latest["High"]),
            "low": float(latest["Low"]),
        }
    except RuntimeError:
        return {
            "price": None,
            "change": None,
            "change_pct": None,
            "volume": None,
            "high": None,
            "low": None,
        }
