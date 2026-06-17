"""
Machine learning price prediction using RandomForestRegressor and technical features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Features derived from technical indicators for the regression model.
FEATURE_COLUMNS = [
    "MA_7",
    "MA_20",
    "MA_50",
    "RSI",
    "Volatility",
    "Volume_Ratio",
    "Price_MA_Ratio",
    "Return_1d",
    "Return_5d",
]


@dataclass
class ModelMetrics:
    """Container for model evaluation results."""

    mae: float
    rmse: float
    r2: float
    mape: float
    train_samples: int
    test_samples: int


@dataclass
class PredictionResult:
    """Container for trained model and forward predictions."""

    model: RandomForestRegressor
    metrics: ModelMetrics
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame


def _build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare lagged feature matrix and next-day target for supervised learning.

    Target is the next period's closing price (shifted -1).
    """
    features = df[FEATURE_COLUMNS].copy()
    features["Target"] = df["Close"].shift(-1)
    features.dropna(inplace=True)
    return features


def train_random_forest(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
) -> tuple[RandomForestRegressor, ModelMetrics, pd.DataFrame]:
    """
    Train RandomForestRegressor to predict next-day close from technical indicators.

    Uses an 80/20 temporal split (shuffle=False) to respect time ordering.
    Returns trained model, evaluation metrics, and feature importance DataFrame.
    """
    data = _build_feature_matrix(df)

    if len(data) < 30:
        raise ValueError(
            f"Insufficient data for training ({len(data)} rows). Need at least 30."
        )

    X = data[FEATURE_COLUMNS]
    y = data["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    mape = float(np.mean(np.abs((y_test - y_pred) / y_test.replace(0, np.nan))) * 100)

    metrics = ModelMetrics(
        mae=mae,
        rmse=rmse,
        r2=r2,
        mape=mape if not np.isnan(mape) else 0.0,
        train_samples=len(X_train),
        test_samples=len(X_test),
    )

    importance = pd.DataFrame(
        {"Feature": FEATURE_COLUMNS, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False)

    return model, metrics, importance


def predict_future_prices(
    model: RandomForestRegressor,
    df: pd.DataFrame,
    days_ahead: int = 7,
) -> pd.DataFrame:
    """
    Iteratively forecast future closing prices.

    Each step uses the latest known features; predicted close feeds into
    rolling calculations for subsequent days (simplified autoregressive loop).
    """
    if days_ahead < 1 or days_ahead > 30:
        raise ValueError("days_ahead must be between 1 and 30.")

    working = df.copy()
    predictions: list[dict] = []
    last_date = working.index[-1]

    for day in range(1, days_ahead + 1):
        latest_row = working.iloc[-1]
        feature_vector = latest_row[FEATURE_COLUMNS].to_frame().T

        if feature_vector.isna().any().any():
            raise ValueError("Cannot predict: latest features contain NaN values.")

        predicted_close = float(model.predict(feature_vector)[0])
        next_date = last_date + pd.Timedelta(days=day)

        predictions.append(
            {
                "Date": next_date,
                "Predicted_Close": predicted_close,
                "Day": day,
            }
        )

        # Append synthetic row to propagate features for multi-day forecast
        new_row = latest_row.copy()
        new_row["Close"] = predicted_close
        new_row["Open"] = predicted_close
        new_row["High"] = predicted_close * 1.005
        new_row["Low"] = predicted_close * 0.995

        # Update derived features approximately for next iteration
        closes = working["Close"].tolist() + [predicted_close]
        new_row["MA_7"] = np.mean(closes[-7:])
        new_row["MA_20"] = np.mean(closes[-20:]) if len(closes) >= 20 else np.mean(closes)
        new_row["MA_50"] = np.mean(closes[-50:]) if len(closes) >= 50 else np.mean(closes)
        new_row["Price_MA_Ratio"] = (predicted_close / new_row["MA_20"]) * 100 if new_row["MA_20"] else 100
        new_row["Return_1d"] = (predicted_close - working["Close"].iloc[-1]) / working["Close"].iloc[-1]
        new_row["Return_5d"] = latest_row.get("Return_5d", 0)

        working = pd.concat(
            [working, pd.DataFrame([new_row], index=[next_date])]
        )

    return pd.DataFrame(predictions)


def run_prediction_pipeline(
    df: pd.DataFrame,
    days_ahead: int = 7,
) -> PredictionResult:
    """End-to-end: train model and generate forward price predictions."""
    model, metrics, importance = train_random_forest(df)
    predictions = predict_future_prices(model, df, days_ahead=days_ahead)

    return PredictionResult(
        model=model,
        metrics=metrics,
        predictions=predictions,
        feature_importance=importance,
    )
