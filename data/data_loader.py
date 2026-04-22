"""
data_loader.py
--------------
Handles fetching and preprocessing stock data from Yahoo Finance.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


def fetch_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download historical OHLCV data for a given ticker from Yahoo Finance.

    Args:
        ticker: Stock symbol, e.g. 'AAPL'
        start:  Start date string 'YYYY-MM-DD'
        end:    End date string   'YYYY-MM-DD'

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume, Adj Close]
    """
    print(f"[DataLoader] Fetching {ticker} from {start} to {end} ...")
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol and date range.")
    df.dropna(inplace=True)
    print(f"[DataLoader] {len(df)} trading days loaded.")
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append common technical indicators used as auxiliary features.
      - SMA_20  : 20-day simple moving average
      - SMA_50  : 50-day simple moving average
      - EMA_12  : 12-day exponential moving average
      - RSI_14  : 14-day Relative Strength Index
      - MACD    : MACD line (EMA12 − EMA26)
      - BB_upper/BB_lower : Bollinger Bands (20-day, ±2σ)
    """
    close = df["Close"].squeeze()

    # Moving averages
    df["SMA_20"]   = close.rolling(window=20).mean()
    df["SMA_50"]   = close.rolling(window=50).mean()
    df["EMA_12"]   = close.ewm(span=12, adjust=False).mean()

    # MACD
    ema26          = close.ewm(span=26, adjust=False).mean()
    df["MACD"]     = df["EMA_12"] - ema26

    # RSI
    delta          = close.diff()
    gain           = delta.clip(lower=0).rolling(14).mean()
    loss           = (-delta.clip(upper=0)).rolling(14).mean()
    rs             = gain / (loss + 1e-9)
    df["RSI_14"]   = 100 - (100 / (1 + rs))

    # Bollinger Bands
    sma20          = close.rolling(20).mean()
    std20          = close.rolling(20).std()
    df["BB_upper"] = sma20 + 2 * std20
    df["BB_lower"] = sma20 - 2 * std20

    df.dropna(inplace=True)
    return df


def prepare_sequences(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "Close",
    seq_length: int = 60,
    train_ratio: float = 0.80,
):
    """
    Scale features, build sliding-window sequences, and split into train/test.

    Returns:
        X_train, y_train  : training arrays  (samples, seq_length, features)
        X_test,  y_test   : test arrays
        scaler            : fitted MinMaxScaler (needed to inverse-transform predictions)
        split_idx         : integer index where the test set begins in df
    """
    data = df[feature_cols].values.astype(np.float32)

    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)

    target_idx = feature_cols.index(target_col)

    X, y = [], []
    for i in range(seq_length, len(data_scaled)):
        X.append(data_scaled[i - seq_length : i])
        y.append(data_scaled[i, target_idx])

    X, y = np.array(X), np.array(y)

    split = int(len(X) * train_ratio)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    split_idx = split + seq_length  # position in original df

    print(f"[DataLoader] Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    return X_train, y_train, X_test, y_test, scaler, split_idx
