# AI Market Intelligence Dashboard

A production-ready **Streamlit** dashboard for real-time cryptocurrency and stock market analysis, powered by **Random Forest** machine learning and interactive **Plotly** visualizations.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

This dashboard provides a unified interface to explore market data, technical indicators, and AI-driven price forecasts. It fetches live OHLCV data from **Yahoo Finance** and applies a Random Forest regressor trained on engineered technical features.

### Key Features

- **Price Analysis** — Candlestick charts with 7/20/50-day moving averages and volume
- **AI Predictions** — Random Forest model with accuracy metrics (R², MAE, RMSE, MAPE)
- **Technical Indicators** — RSI, volatility, volume ratio, and price/MA ratio
- **Market Overview** — Normalized multi-asset comparison across crypto and stocks
- **Market Sentiment** — Composite sentiment gauge from RSI, trend, and volume signals
- **Auto-Refresh** — Configurable data refresh (60s – 5 min)
- **Dark Theme UI** — Professional, responsive layout with metric cards

---

## Supported Assets

| Category       | Symbols                          |
|----------------|----------------------------------|
| Cryptocurrency | BTC, ETH, BNB, SOL, XRP          |
| Stocks         | AAPL, GOOGL, MSFT, AMZN, TSLA    |

**Time periods:** 1 Day · 5 Days · 1 Month · 3 Months · 6 Months · 1 Year · 2 Years

---

## Project Structure

```
AI-Market-Intelligence/
├── app.py               # Main Streamlit application
├── data_fetcher.py      # Yahoo Finance data with caching & retries
├── ml_predictor.py      # Random Forest training & forecasting
├── visualizations.py    # Plotly chart builders
├── utils.py             # Helpers, indicators & theme constants
├── requirements.txt     # Python dependencies
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.10 or higher
- Internet connection (Yahoo Finance API)

### Installation

```bash
git clone https://github.com/GitwithHaseeb/AI-Market-Intelligence.git
cd AI-Market-Intelligence
pip install -r requirements.txt
```

### Run the Dashboard

```bash
streamlit run app.py
```

Or if `streamlit` is not on your PATH:

```bash
python -m streamlit run app.py
```

Open the URL shown in the terminal (default: `http://localhost:8501`).

---

## Usage

1. Select **Asset Class** (Cryptocurrency or Stocks) and a **Symbol** from the sidebar.
2. Choose a **Time Period** for historical data.
3. Explore tabs:
   - **Price Analysis** — OHLC candlestick chart and sentiment gauge
   - **AI Predictions** — Click **Train Model**, set horizon (1–30 days), view forecast
   - **Technical Indicators** — RSI, volatility, volume, and MA ratios
   - **Market Overview** — Compare multiple assets side-by-side
4. Enable **Auto-refresh** for live updates, or click **Refresh Now** to clear cache.

---

## Machine Learning

The prediction pipeline uses **RandomForestRegressor** with the following features:

| Feature          | Description                              |
|------------------|------------------------------------------|
| MA 7 / 20 / 50   | Simple moving averages                   |
| RSI (14)         | Relative Strength Index                  |
| Volatility       | Rolling std of daily returns (annualized)|
| Volume Ratio     | Current volume vs 20-day average         |
| Price/MA Ratio   | Close price relative to MA 20            |
| Return 1d / 5d   | Short-term price returns                 |

The model uses an 80/20 temporal train/test split and iteratively forecasts up to 30 days ahead.

> **Disclaimer:** Predictions are for educational purposes only. Not financial advice.

---

## Tech Stack

| Library        | Purpose                        |
|----------------|--------------------------------|
| Streamlit      | Web UI framework               |
| yfinance       | Market data from Yahoo Finance |
| Plotly         | Interactive charts             |
| pandas / numpy | Data processing                |
| scikit-learn   | Random Forest ML model         |
| ta             | Technical analysis indicators  |

---

## Troubleshooting

| Issue                        | Solution                                              |
|------------------------------|-------------------------------------------------------|
| No data returned             | Check internet; try a longer time period; click Refresh |
| `streamlit` not recognized   | Use `python -m streamlit run app.py`                  |
| Slow first load              | Data is cached for 5 minutes after initial fetch      |
| ML training fails            | Select a longer period (e.g. 3 Months) for more rows  |

---

## Author

**Haseeb** — [GitwithHaseeb](https://github.com/GitwithHaseeb)

---

## License

This project is open source and available under the [MIT License](LICENSE).
