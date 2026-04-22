"""
lstm_model.py
-------------
Defines, trains, and evaluates the LSTM-based price prediction model.
"""

import os
import numpy as np
from sklearn.metrics import mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Bidirectional, BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam


# ── Reproducibility ──────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)


def build_model(
    seq_length: int,
    n_features: int,
    units: int = 128,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
    bidirectional: bool = False,
) -> tf.keras.Model:
    """
    Build a stacked LSTM model.

    Architecture:
        LSTM(units, return_sequences=True)  ← captures long-range patterns
        Dropout
        BatchNorm
        LSTM(units // 2)                    ← distils into a single context vector
        Dropout
        BatchNorm
        Dense(32, relu)
        Dense(1)                            ← single-step price prediction

    Args:
        seq_length    : number of time-steps fed as input
        n_features    : number of input features per time-step
        units         : base number of LSTM units
        dropout_rate  : fraction of units to drop for regularisation
        learning_rate : Adam learning rate
        bidirectional : wrap first LSTM in Bidirectional wrapper

    Returns:
        Compiled Keras model
    """
    model = Sequential(name="StockLSTM")

    first_layer = LSTM(units, return_sequences=True, input_shape=(seq_length, n_features))
    if bidirectional:
        first_layer = Bidirectional(first_layer)

    model.add(first_layer)
    model.add(Dropout(dropout_rate))
    model.add(BatchNormalization())

    model.add(LSTM(units // 2, return_sequences=False))
    model.add(Dropout(dropout_rate))
    model.add(BatchNormalization())

    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=["mae"],
    )

    model.summary()
    return model


def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    checkpoint_path: str = "models/best_model.h5",
) -> tf.keras.callbacks.History:
    """
    Train the model with early stopping and learning-rate reduction.

    Returns:
        Keras History object (training & validation loss curves)
    """
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
        shuffle=False,   # preserve temporal order
    )

    print(f"\n[Model] Training complete. Best val_loss: {min(history.history['val_loss']):.6f}")
    return history


def evaluate_model(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler,
    target_idx: int = 0,
    n_features: int = 1,
) -> tuple:
    """
    Generate predictions, inverse-transform to original price scale,
    and compute RMSE / MAPE.

    Returns:
        y_pred_prices : np.ndarray  predicted prices
        y_true_prices : np.ndarray  actual prices
        rmse          : float
        mape          : float
    """
    y_pred_scaled = model.predict(X_test, verbose=0)

    def inverse(arr_1d):
        """Inverse-transform a 1-D prediction array back to price space."""
        dummy = np.zeros((len(arr_1d), n_features), dtype=np.float32)
        dummy[:, target_idx] = arr_1d.flatten()
        return scaler.inverse_transform(dummy)[:, target_idx]

    y_pred_prices = inverse(y_pred_scaled)
    y_true_prices = inverse(y_test)

    rmse = np.sqrt(mean_squared_error(y_true_prices, y_pred_prices))
    mape = np.mean(np.abs((y_true_prices - y_pred_prices) / (y_true_prices + 1e-9))) * 100

    print(f"\n[Evaluation] RMSE : {rmse:.4f}")
    print(f"[Evaluation] MAPE : {mape:.2f}%")

    return y_pred_prices, y_true_prices, rmse, mape


def predict_future(
    model: tf.keras.Model,
    last_sequence: np.ndarray,
    n_steps: int,
    scaler,
    target_idx: int = 0,
    n_features: int = 1,
) -> np.ndarray:
    """
    Autoregressively predict `n_steps` days into the future.

    The model's own output is fed back as the next input (teacher-forcing off),
    so uncertainty compounds over the horizon – keep n_steps small (≤ 30).

    Args:
        last_sequence : (seq_length, n_features) scaled array – last window from test set
        n_steps       : number of future trading days to forecast
        scaler        : the same scaler used during preprocessing

    Returns:
        np.ndarray of shape (n_steps,) with predicted prices in original scale
    """
    sequence = last_sequence.copy()  # (seq_length, n_features)
    predictions = []

    for _ in range(n_steps):
        x_input = sequence[np.newaxis, :, :]           # (1, seq_len, features)
        pred_scaled = model.predict(x_input, verbose=0)[0, 0]
        predictions.append(pred_scaled)

        # Roll the window: drop oldest step, append new prediction
        new_step = sequence[-1].copy()
        new_step[target_idx] = pred_scaled
        sequence = np.vstack([sequence[1:], new_step])

    # Inverse transform
    dummy = np.zeros((len(predictions), n_features), dtype=np.float32)
    dummy[:, target_idx] = predictions
    future_prices = scaler.inverse_transform(dummy)[:, target_idx]

    return future_prices


def save_model(model: tf.keras.Model, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    print(f"[Model] Saved → {path}")


def load_saved_model(path: str) -> tf.keras.Model:
    model = load_model(path)
    print(f"[Model] Loaded ← {path}")
    return model
