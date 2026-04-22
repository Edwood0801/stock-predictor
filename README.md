# 📈 Stock Market Predictor — LSTM Time-Series Forecasting

A deep learning project that uses **Long Short-Term Memory (LSTM)** neural networks to forecast stock prices using historical data from **Yahoo Finance**.  
Charts are rendered with both **Matplotlib** (static) and **Plotly** (interactive).

---

## 🗂️ Project Structure

```
stock-predictor/
├── main.py                  ← End-to-end pipeline (run this)
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── __init__.py
│   └── data_loader.py       ← Yahoo Finance fetch + technical indicators + sequence builder
│
├── models/
│   ├── __init__.py
│   └── lstm_model.py        ← LSTM architecture, training, evaluation, future forecast
│
├── utils/
│   ├── __init__.py
│   └── visualizer.py        ← All Matplotlib & Plotly charts
│
└── plots/                   ← Auto-created; saved chart outputs
```

---

## ⚙️ Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/stock-predictor.git
cd stock-predictor

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Default run — AAPL, 2018–2024, forecast 30 days
python main.py

# Custom ticker and date range
python main.py --ticker TSLA --start 2019-01-01 --end 2024-06-01 --future 14

# All available flags
python main.py \
  --ticker     MSFT          \   # Any Yahoo Finance ticker
  --start      2018-01-01    \   # Historical start date
  --end        2024-01-01    \   # Historical end date
  --seq_len    60            \   # Look-back window in trading days
  --future     30            \   # Days to forecast beyond the dataset
  --epochs     100           \   # Maximum training epochs (early stopping applies)
  --batch_size 32            \   # Mini-batch size
  --units      128           \   # LSTM units in the first layer
  --dropout    0.2           \   # Dropout regularisation rate
  --lr         0.001         \   # Initial Adam learning rate
  --bidir                    \   # Enable Bidirectional LSTM
  --no_plots                     # Skip chart generation
```

---

## 🧠 Model Architecture

```
Input  (seq_len × n_features)
  └─ LSTM(128, return_sequences=True)   ← long-range pattern capture
  └─ Dropout(0.2)
  └─ BatchNormalization
  └─ LSTM(64)                           ← context distillation
  └─ Dropout(0.2)
  └─ BatchNormalization
  └─ Dense(32, ReLU)
  └─ Dense(1)                           ← next-day close price
```

**Optimiser:** Adam  
**Loss:** Mean Squared Error  
**Regularisation:** Dropout + BatchNorm + EarlyStopping + ReduceLROnPlateau

---

## 📊 Features Used

| Feature     | Description                        |
|-------------|------------------------------------|
| Close       | Adjusted closing price (target)    |
| Open/High/Low | OHLC price data                  |
| Volume      | Daily trading volume               |
| SMA 20/50   | Simple Moving Averages             |
| EMA 12      | Exponential Moving Average         |
| MACD        | EMA12 − EMA26 trend signal         |
| RSI 14      | Relative Strength Index            |
| BB Upper/Lower | Bollinger Bands (±2σ)           |

---

## 📉 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **RMSE** | Root Mean Squared Error — average price deviation in $ |
| **MAPE** | Mean Absolute Percentage Error — relative accuracy (%) |

---

## 🖼️ Generated Charts

| File | Description |
|------|-------------|
| `plots/<TICKER>_overview.png`          | Price + SMAs + Bollinger Bands + Volume + RSI |
| `plots/<TICKER>_predictions.png`       | Actual vs Predicted on test set + residuals   |
| `plots/<TICKER>_training_history.png`  | Train/Val loss and MAE curves                 |
| `plots/<TICKER>_interactive_forecast.html` | Full interactive Plotly chart with forecast |

---

## 📌 Notes

- **Short-term only:** LSTM predictions are most reliable for 5–15 day horizons. Uncertainty compounds over longer forecasts.
- **Not financial advice:** This is a machine learning portfolio project. Do not use it for actual investment decisions.
- **No API key needed:** Data is fetched via `yfinance`, which scrapes Yahoo Finance publicly.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **TensorFlow / Keras** — LSTM model
- **yfinance** — historical OHLCV data
- **scikit-learn** — preprocessing & RMSE
- **Matplotlib** — static charts
- **Plotly** — interactive charts
- **NumPy / Pandas** — data manipulation

---

## 📄 License

MIT — free to use, modify, and distribute.
