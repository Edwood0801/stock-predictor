"""
main.py
-------
End-to-end pipeline:
  1. Download & enrich stock data
  2. Build & train LSTM model
  3. Evaluate on test set (RMSE, MAPE)
  4. Forecast N trading days into the future
  5. Generate Matplotlib + Plotly charts

Usage:
    python main.py --ticker AAPL --start 2018-01-01 --end 2024-01-01 --future 30
"""

import argparse
import numpy as np
import sys
import os

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from data.data_loader   import fetch_stock_data, add_technical_indicators, prepare_sequences
from models.lstm_model  import build_model, train_model, evaluate_model, predict_future, save_model
from utils.visualizer   import (
    plot_price_overview,
    plot_predictions,
    plot_training_history,
    plot_interactive_forecast,
)


# ── Feature columns used as LSTM inputs ──────────────────────────────────────
FEATURE_COLS = [
    "Close", "Open", "High", "Low", "Volume",
    "SMA_20", "SMA_50", "EMA_12", "MACD",
    "RSI_14", "BB_upper", "BB_lower",
]
TARGET_COL   = "Close"
TARGET_IDX   = FEATURE_COLS.index(TARGET_COL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LSTM Stock Price Predictor")
    parser.add_argument("--ticker",     type=str,   default="AAPL",       help="Stock ticker symbol")
    parser.add_argument("--start",      type=str,   default="2018-01-01", help="Historical start date YYYY-MM-DD")
    parser.add_argument("--end",        type=str,   default="2024-01-01", help="Historical end date   YYYY-MM-DD")
    parser.add_argument("--seq_len",    type=int,   default=60,           help="Look-back window (trading days)")
    parser.add_argument("--future",     type=int,   default=30,           help="Future days to forecast")
    parser.add_argument("--epochs",     type=int,   default=100,          help="Max training epochs")
    parser.add_argument("--batch_size", type=int,   default=32,           help="Mini-batch size")
    parser.add_argument("--units",      type=int,   default=128,          help="LSTM units in first layer")
    parser.add_argument("--dropout",    type=float, default=0.2,          help="Dropout rate")
    parser.add_argument("--lr",         type=float, default=1e-3,         help="Initial learning rate")
    parser.add_argument("--bidir",      action="store_true",              help="Use Bidirectional LSTM")
    parser.add_argument("--no_plots",   action="store_true",              help="Skip generating plots")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print(f"  LSTM Stock Predictor  |  {args.ticker.upper()}")
    print("=" * 60 + "\n")

    # ── 1. Data ───────────────────────────────────────────────────────────────
    df = fetch_stock_data(args.ticker, args.start, args.end)
    df = add_technical_indicators(df)

    if not args.no_plots:
        plot_price_overview(df, ticker=args.ticker)

    # ── 2. Sequences ──────────────────────────────────────────────────────────
    X_train, y_train, X_test, y_test, scaler, split_idx = prepare_sequences(
        df,
        feature_cols=FEATURE_COLS,
        target_col=TARGET_COL,
        seq_length=args.seq_len,
        train_ratio=0.80,
    )

    # Use last 10 % of train as validation
    val_cut  = int(len(X_train) * 0.9)
    X_val, y_val = X_train[val_cut:], y_train[val_cut:]
    X_train, y_train = X_train[:val_cut], y_train[:val_cut]

    n_features = X_train.shape[2]
    print(f"\n[Main] Sequence length : {args.seq_len}")
    print(f"[Main] Features        : {n_features}")

    # ── 3. Model ──────────────────────────────────────────────────────────────
    model = build_model(
        seq_length=args.seq_len,
        n_features=n_features,
        units=args.units,
        dropout_rate=args.dropout,
        learning_rate=args.lr,
        bidirectional=args.bidir,
    )

    # ── 4. Training ───────────────────────────────────────────────────────────
    history = train_model(
        model, X_train, y_train, X_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        checkpoint_path=f"models/{args.ticker}_best.h5",
    )

    if not args.no_plots:
        plot_training_history(history, ticker=args.ticker)

    # ── 5. Evaluation ─────────────────────────────────────────────────────────
    y_pred, y_true, rmse, mape = evaluate_model(
        model, X_test, y_test,
        scaler=scaler,
        target_idx=TARGET_IDX,
        n_features=n_features,
    )

    if not args.no_plots:
        plot_predictions(df, y_true, y_pred, split_idx,
                         ticker=args.ticker, rmse=rmse, mape=mape)

    # ── 6. Future Forecast ────────────────────────────────────────────────────
    # Scale full dataset to build the final input window
    from sklearn.preprocessing import MinMaxScaler as _MMS
    last_seq = X_test[-1]   # already scaled; shape (seq_len, n_features)

    future_prices = predict_future(
        model, last_seq,
        n_steps=args.future,
        scaler=scaler,
        target_idx=TARGET_IDX,
        n_features=n_features,
    )

    print(f"\n[Forecast] Next {args.future} trading days for {args.ticker.upper()}:")
    print("-" * 40)
    for i, price in enumerate(future_prices, 1):
        print(f"  Day {i:>2d} → ${price:.2f}")

    if not args.no_plots:
        plot_interactive_forecast(
            df, y_true, y_pred, future_prices,
            split_idx=split_idx, ticker=args.ticker,
        )

    # ── 7. Save model ─────────────────────────────────────────────────────────
    save_model(model, f"models/{args.ticker}_lstm_final.h5")

    print("\n" + "=" * 60)
    print(f"  Done!  RMSE={rmse:.2f}  MAPE={mape:.2f}%")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
