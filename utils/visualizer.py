"""
visualizer.py
-------------
Static Matplotlib charts + interactive Plotly charts for the stock predictor.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Matplotlib global style ───────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linewidth":   0.6,
    "legend.framealpha": 0.3,
    "legend.edgecolor": "#30363d",
    "font.family":      "monospace",
})

ACCENT   = "#58a6ff"
POSITIVE = "#3fb950"
NEGATIVE = "#f85149"
NEUTRAL  = "#d29922"
PURPLE   = "#bc8cff"
SAVE_DIR = "plots"
os.makedirs(SAVE_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Price overview with moving averages & volume
# ─────────────────────────────────────────────────────────────────────────────
def plot_price_overview(df: pd.DataFrame, ticker: str, save: bool = True) -> None:
    """Candlestick-style overview: Close + SMAs + Bollinger Bands + Volume."""
    fig = plt.figure(figsize=(16, 10))
    gs  = GridSpec(3, 1, figure=fig, height_ratios=[3, 1, 1], hspace=0.08)

    ax_price  = fig.add_subplot(gs[0])
    ax_volume = fig.add_subplot(gs[1], sharex=ax_price)
    ax_rsi    = fig.add_subplot(gs[2], sharex=ax_price)

    dates = df.index
    close = df["Close"].squeeze()

    # Price + Bollinger Bands
    ax_price.fill_between(dates, df["BB_lower"], df["BB_upper"],
                          alpha=0.12, color=ACCENT, label="Bollinger Bands")
    ax_price.plot(dates, df["BB_upper"], lw=0.5, color=ACCENT, alpha=0.4)
    ax_price.plot(dates, df["BB_lower"], lw=0.5, color=ACCENT, alpha=0.4)
    ax_price.plot(dates, close,          lw=1.4, color=ACCENT,   label="Close")
    ax_price.plot(dates, df["SMA_20"],   lw=1.0, color=POSITIVE, label="SMA 20",  linestyle="--")
    ax_price.plot(dates, df["SMA_50"],   lw=1.0, color=NEUTRAL,  label="SMA 50",  linestyle="--")
    ax_price.set_ylabel("Price (USD)")
    ax_price.set_title(f"{ticker} – Price Overview", fontsize=14, pad=12)
    ax_price.legend(loc="upper left", fontsize=8)
    ax_price.grid(True, axis="y")

    # Volume bars
    colors = [POSITIVE if c >= o else NEGATIVE
              for c, o in zip(df["Close"].squeeze(), df["Open"].squeeze())]
    ax_volume.bar(dates, df["Volume"].squeeze(), color=colors, width=1, alpha=0.7)
    ax_volume.set_ylabel("Volume")
    ax_volume.grid(True, axis="y")

    # RSI
    rsi = df["RSI_14"]
    ax_rsi.plot(dates, rsi, lw=1.0, color=PURPLE)
    ax_rsi.axhline(70, color=NEGATIVE, lw=0.8, linestyle="--", alpha=0.7)
    ax_rsi.axhline(30, color=POSITIVE, lw=0.8, linestyle="--", alpha=0.7)
    ax_rsi.fill_between(dates, rsi, 70, where=(rsi >= 70), alpha=0.2, color=NEGATIVE)
    ax_rsi.fill_between(dates, rsi, 30, where=(rsi <= 30), alpha=0.2, color=POSITIVE)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI 14")
    ax_rsi.grid(True, axis="y")

    plt.setp(ax_price.get_xticklabels(),  visible=False)
    plt.setp(ax_volume.get_xticklabels(), visible=False)
    ax_rsi.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    fig.autofmt_xdate(rotation=30)

    plt.tight_layout()
    if save:
        path = os.path.join(SAVE_DIR, f"{ticker}_overview.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Prediction vs Actual
# ─────────────────────────────────────────────────────────────────────────────
def plot_predictions(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_idx: int,
    ticker: str,
    rmse: float,
    mape: float,
    save: bool = True,
) -> None:
    """Show full training history + predicted vs actual on the test set."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [3, 1]})
    ax_main, ax_err = axes

    test_dates = df.index[split_idx : split_idx + len(y_true)]

    # Full historical close
    ax_main.plot(df.index, df["Close"].squeeze(),
                 lw=0.8, color="#4a5568", alpha=0.6, label="Historical Close")

    # Train region highlight
    ax_main.axvspan(df.index[0], df.index[split_idx],
                    alpha=0.05, color=POSITIVE, label="Train period")

    # Predictions
    ax_main.plot(test_dates, y_true, lw=1.5, color=ACCENT,   label="Actual (test)")
    ax_main.plot(test_dates, y_pred, lw=1.5, color=NEGATIVE, label="Predicted",
                 linestyle="--")

    ax_main.set_title(
        f"{ticker} – LSTM Prediction   |   RMSE: ${rmse:.2f}   MAPE: {mape:.2f}%",
        fontsize=13, pad=12,
    )
    ax_main.set_ylabel("Price (USD)")
    ax_main.legend(fontsize=9)
    ax_main.grid(True)

    # Residuals
    residuals = y_true - y_pred
    ax_err.bar(test_dates, residuals,
               color=[POSITIVE if r >= 0 else NEGATIVE for r in residuals],
               width=1, alpha=0.7)
    ax_err.axhline(0, color="#c9d1d9", lw=0.8)
    ax_err.set_ylabel("Residual ($)")
    ax_err.set_xlabel("Date")
    ax_err.grid(True, axis="y")

    plt.tight_layout()
    if save:
        path = os.path.join(SAVE_DIR, f"{ticker}_predictions.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Training loss curves
# ─────────────────────────────────────────────────────────────────────────────
def plot_training_history(history, ticker: str, save: bool = True) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history.history["loss"]) + 1)

    ax1.plot(epochs, history.history["loss"],     lw=1.5, color=ACCENT,   label="Train Loss")
    ax1.plot(epochs, history.history["val_loss"], lw=1.5, color=NEGATIVE, label="Val Loss")
    ax1.set_title("MSE Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, history.history["mae"],     lw=1.5, color=ACCENT,   label="Train MAE")
    ax2.plot(epochs, history.history["val_mae"], lw=1.5, color=NEGATIVE, label="Val MAE")
    ax2.set_title("Mean Absolute Error")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True)

    fig.suptitle(f"{ticker} – Training History", fontsize=13)
    plt.tight_layout()
    if save:
        path = os.path.join(SAVE_DIR, f"{ticker}_training_history.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Interactive Plotly – future forecast
# ─────────────────────────────────────────────────────────────────────────────
def plot_interactive_forecast(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    future_prices: np.ndarray,
    split_idx: int,
    ticker: str,
    save: bool = True,
) -> go.Figure:
    """Full interactive chart: historical | predictions | future forecast."""
    test_dates   = df.index[split_idx : split_idx + len(y_true)]

    # Build future date range (skip weekends approximately)
    last_date    = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1),
                                  periods=len(future_prices))

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.04,
        subplot_titles=(f"{ticker} — Price Prediction & Forecast", "Volume"),
    )

    # Historical close
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Close"].squeeze(),
            name="Historical Close",
            line=dict(color="#4a5568", width=1),
            opacity=0.6,
        ), row=1, col=1,
    )

    # Actual test prices
    fig.add_trace(
        go.Scatter(
            x=test_dates, y=y_true,
            name="Actual (test)",
            line=dict(color="#58a6ff", width=2),
        ), row=1, col=1,
    )

    # Predicted test prices
    fig.add_trace(
        go.Scatter(
            x=test_dates, y=y_pred,
            name="Predicted",
            line=dict(color="#f85149", width=2, dash="dash"),
        ), row=1, col=1,
    )

    # Future forecast with uncertainty band (simple ±% spread that widens)
    spread = np.linspace(0, y_pred[-1] * 0.04, len(future_prices))
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([future_dates, future_dates[::-1]]),
            y=np.concatenate([future_prices + spread, (future_prices - spread)[::-1]]),
            fill="toself",
            fillcolor="rgba(188, 140, 255, 0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Forecast band",
            showlegend=True,
        ), row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates, y=future_prices,
            name="Forecast",
            line=dict(color="#bc8cff", width=2.5),
            mode="lines+markers",
            marker=dict(size=4),
        ), row=1, col=1,
    )

    # Volume bars
    colors = ["#3fb950" if c >= o else "#f85149"
              for c, o in zip(df["Close"].squeeze(), df["Open"].squeeze())]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"].squeeze(),
               name="Volume", marker_color=colors, opacity=0.6),
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="monospace", color="#c9d1d9"),
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
        hovermode="x unified",
        height=720,
    )
    fig.update_xaxes(gridcolor="#21262d", showgrid=True)
    fig.update_yaxes(gridcolor="#21262d", showgrid=True)

    if save:
        path = os.path.join(SAVE_DIR, f"{ticker}_interactive_forecast.html")
        fig.write_html(path)
        print(f"[Plot] Saved → {path}")

    fig.show()
    return fig
