"""
02_model_and_utils.py
=====================
The "toolbox" of the project. Scripts 03, 04 and 05 import everything from here.
This file does not train anything by itself.

Contents
--------
1. Data helpers      : load a city CSV, scale features, build sliding windows
2. Models            : the 1D-CNN, an MLP baseline, Ridge and Persistence baselines
3. Training          : one simple PyTorch training loop used by every neural model
4. Metrics           : RMSE, MAE and R^2
5. run_experiment()  : one function that runs a whole experiment end to end

How other scripts import this file
----------------------------------
A Python module name cannot start with a digit in a normal "import" line, so
the other scripts load it with:
    utils = importlib.import_module("02_model_and_utils")
"""

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Print symbols such as "±" and "Δ" correctly in any Windows terminal.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# ---------------------------------------------------------------------------
# Project-wide settings (change them here and every script follows)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

ALL_FEATURES = ["temperature_max", "humidity", "wind_speed", "pressure", "precipitation"]
TARGET = "temperature_max"   # we predict TOMORROW's maximum temperature
WINDOW = 7                   # look back at the past 7 days
TEST_START = "2025-01-01"    # train on 2021-2024 (4 years), test on 2025 (1 year)
SEEDS = [42, 101, 202, 303, 404]

MAX_EPOCHS = 100             # upper limit; early stopping usually stops much sooner
PATIENCE = 10                # stop if validation loss has not improved for 10 epochs
VALIDATION_FRACTION = 0.15   # last 15% of the training windows are used for early stopping
BATCH_SIZE = 32
LEARNING_RATE = 1e-3


# ===========================================================================
# 1. DATA HELPERS
# ===========================================================================
def load_city(name):
    """Read data/<name>.csv (created by 01_fetch_data.py) into a DataFrame."""
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run 01_fetch_data.py first.")
    return pd.read_csv(path, parse_dates=["date"])


def fit_scaler(train_values):
    """Compute the mean and standard deviation of every column of the TRAINING data.

    Why scale? Pressure is around 1000 hPa and rain is around 0-50 mm. Without
    scaling, the big numbers would dominate learning. After scaling, every
    feature has mean 0 and standard deviation 1.

    Why only the training data? The test set must stay "unseen". Using its
    mean/std would leak information about the future into training.
    """
    mean = train_values.mean(axis=0)
    std = train_values.std(axis=0) + 1e-8  # tiny number avoids dividing by zero
    return mean, std


def scale(values, mean, std):
    """z-score: (x - mean) / std"""
    return (values - mean) / std


def create_sequences(features, target, window):
    """Turn a daily table into (input window, next-day target) pairs.

    Sliding-window example with window = 3:
        days 0,1,2  ->  predict day 3
        days 1,2,3  ->  predict day 4
        days 2,3,4  ->  predict day 5   ... and so on

    Parameters
    ----------
    features : array of shape (n_days, n_features)
    target   : array of shape (n_days,)
    window   : number of past days the model can see

    Returns
    -------
    X : shape (n_samples, window, n_features)  - the past `window` days
    y : shape (n_samples,)                     - the value on the next day
    target_day : shape (n_samples,)            - row index of the predicted day
    """
    X, y, target_day = [], [], []
    for day in range(window, len(features)):
        X.append(features[day - window:day])  # rows day-window ... day-1 (the past)
        y.append(target[day])                 # row `day` (the future we predict)
        target_day.append(day)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(target_day)


def prepare_data(df, features=ALL_FEATURES, window=WINDOW, scaler=None):
    """Scale the inputs, build sliding windows and split chronologically.

    Chronological split
    -------------------
    The split is by DATE, not random: models learn from the past (2021-2024)
    and are tested on the future (2025), exactly like a real forecast. A
    random split would let the model peek at days next to the test days.
    A sample is a test sample if the day it PREDICTS is in 2025, so the test
    days are identical for every window length and feature set, which keeps
    every comparison fair.

    What the models learn: the CHANGE in temperature (residual learning)
    -------------------------------------------------------------------
    Instead of predicting tomorrow's temperature directly (e.g. 31.2 C), the
    models predict how much it will CHANGE from today (e.g. +0.8 C):
        prediction = today's temperature + predicted change
    Tomorrow is usually close to today, so the model only has to learn the
    small correction. This makes training more stable and means every model
    starts from the Persistence forecast and tries to improve on it.

    scaler : None -> fit the input mean/std on this city's training days.
             (x_mean, x_std) -> reuse another city's statistics
             (used for zero-shot transfer in script 05).
    """
    is_test_day = (df["date"] >= TEST_START).to_numpy()
    first_test_row = int(np.argmax(is_test_day))
    x_raw = df[features].to_numpy(dtype=np.float32)
    temp = df[TARGET].to_numpy(dtype=np.float32)

    if scaler is None:
        x_mean, x_std = fit_scaler(x_raw[:first_test_row])  # training days only
    else:
        x_mean, x_std = scaler

    # Target for each day = temperature change from the previous day (in deg C).
    change = np.zeros_like(temp)
    change[1:] = temp[1:] - temp[:-1]

    X, y_change, target_day = create_sequences(scale(x_raw, x_mean, x_std), change, window)
    train = target_day < first_test_row
    test = ~train

    return {
        "X_train": X[train], "y_train": y_change[train],   # inputs and target CHANGE
        "X_test": X[test],
        "today_temp_train": temp[target_day[train] - 1],
        "today_temp_test": temp[target_day[test] - 1],     # also = the Persistence forecast
        "y_test_true": temp[target_day[test]],             # real tomorrow temperature (deg C)
        "test_dates": df["date"].to_numpy()[target_day[test]],
        "scaler": (x_mean, x_std),
        "features": list(features),
        "window": window,
    }


# ===========================================================================
# 2. MODELS
# ===========================================================================
class CNN1D(nn.Module):
    """A small 1-dimensional Convolutional Neural Network.

    The convolution slides a small filter (kernel_size = 3 days) ALONG TIME.
    Each filter learns a short pattern, e.g. "temperature rising for 3 days"
    or "pressure dropping while humidity rises" (often a sign of rain).

    Shapes below use B = batch size, W = window (7), F = number of features (5).

        input                      (B, W, F)      = (B, 7, 5)
        permute                    (B, F, W)      = (B, 5, 7)   Conv1d wants channels first
        Conv1d(F->32, k=3, pad=1)  (B, 32, W)     = (B, 32, 7)  padding=1 keeps length 7
        ReLU                       (B, 32, 7)
        Conv1d(32->64, k=3, pad=1) (B, 64, 7)                   [skipped if n_conv_layers=1]
        ReLU                       (B, 64, 7)
        MaxPool1d(2)               (B, 64, 3)     = floor(7/2)  keeps the strongest signals
        Flatten                    (B, 192)       = 64 * 3
        Linear(192->32) + ReLU     (B, 32)
        Linear(32->1)              (B, 1)         = predicted temperature CHANGE (deg C)
    """

    def __init__(self, n_features, window, n_conv_layers=2):
        super().__init__()
        layers = [nn.Conv1d(n_features, 32, kernel_size=3, padding=1), nn.ReLU()]
        channels = 32
        if n_conv_layers == 2:
            layers += [nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU()]
            channels = 64
        layers += [nn.MaxPool1d(kernel_size=2)]
        self.conv = nn.Sequential(*layers)

        pooled_length = window // 2  # MaxPool1d(2) halves the time length (rounding down)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * pooled_length, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)       # (B, W, F) -> (B, F, W)
        x = self.conv(x)             # convolution + pooling
        return self.head(x).squeeze(1)  # (B, 1) -> (B,)


class MLPBaseline(nn.Module):
    """Baseline neural network WITHOUT convolution.

    It flattens the 7 x 5 window into one long vector of 35 numbers, so it has
    no built-in idea that the days are in order. Comparing it with the CNN
    shows whether convolution over time actually helps.

        input   (B, W, F) = (B, 7, 5)
        Flatten (B, 35)
        Linear(35->64) + ReLU  (B, 64)
        Linear(64->1)          (B, 1)
    """

    def __init__(self, n_features, window):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_features * window, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def ridge_baseline(data):
    """Linear regression with a small penalty (Ridge) on the flattened window.

    It answers: "Is a straight-line formula over the last 7 days already enough?"
    Like the neural models, it predicts the change and adds it to today's value.
    Returns predictions in deg C on the test set.
    """
    X_train = data["X_train"].reshape(len(data["X_train"]), -1)  # (n, 7, 5) -> (n, 35)
    X_test = data["X_test"].reshape(len(data["X_test"]), -1)
    model = Ridge(alpha=1.0).fit(X_train, data["y_train"])
    return data["today_temp_test"] + model.predict(X_test)


def persistence_baseline(data):
    """The simplest possible forecast: tomorrow's max temperature = today's.

    Any useful model must beat this.
    """
    return data["today_temp_test"]


# ===========================================================================
# 3. TRAINING
# ===========================================================================
def set_seed(seed):
    """Fix every source of randomness so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(model, X_train, y_train, seed):
    """PyTorch training loop: Adam optimiser, Mean Squared Error loss, early stopping.

    Early stopping: the most recent 15% of the training windows are kept aside
    as a VALIDATION set (they are never used to update the weights). After
    every epoch we measure the loss on them. When the validation loss stops
    improving for PATIENCE epochs, training stops and the weights from the
    best epoch are restored. This prevents OVERFITTING (memorising the
    training data instead of learning patterns that generalise).
    The test set (2025) is never touched during training.
    """
    n_val = int(len(X_train) * VALIDATION_FRACTION)
    X_fit, y_fit = torch.tensor(X_train[:-n_val]), torch.tensor(y_train[:-n_val])
    X_val, y_val = torch.tensor(X_train[-n_val:]), torch.tensor(y_train[-n_val:])

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)  # controls the shuffling order

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):
        # ---- training: shuffle, then go through mini-batches ----
        model.train()
        order = torch.randperm(len(X_fit), generator=generator)
        for start in range(0, len(X_fit), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()                             # 1. clear old gradients
            loss = loss_fn(model(X_fit[batch]), y_fit[batch])  # 2. forward pass + loss
            loss.backward()                                   # 3. backpropagation
            optimizer.step()                                  # 4. update the weights

        # ---- validation: how well does it do on data it did not train on? ----
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.load_state_dict(best_weights)  # go back to the best epoch
    return model


def predict(model, X, today_temp):
    """Predicted temperature (deg C) = today's temperature + predicted change."""
    model.eval()
    with torch.no_grad():                 # no gradients needed for prediction
        change = model(torch.tensor(X)).numpy()
    return today_temp + change


# ===========================================================================
# 4. METRICS
# ===========================================================================
def evaluate(y_true, y_pred):
    """RMSE, MAE (both in deg C, lower is better) and R^2 (1.0 = perfect)."""
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


# ===========================================================================
# 5. ONE COMPLETE EXPERIMENT
# ===========================================================================
def run_experiment(data, model_type="cnn", seed=42, n_conv_layers=2):
    """Build a fresh model, train it on data["X_train"], test it on data["X_test"].

    model_type : "cnn" or "mlp"
    Returns (trained model, test predictions in deg C, metrics dict).
    """
    set_seed(seed)  # set BEFORE building the model so the initial weights are repeatable
    n_features = data["X_train"].shape[2]
    if model_type == "cnn":
        model = CNN1D(n_features, data["window"], n_conv_layers)
    else:
        model = MLPBaseline(n_features, data["window"])

    train_model(model, data["X_train"], data["y_train"], seed)
    y_pred = predict(model, data["X_test"], data["today_temp_test"])
    return model, y_pred, evaluate(data["y_test_true"], y_pred)


def save_model(model, data, path):
    """Save the weights plus everything needed to reuse the model later
    (feature list, window length and the TRAINING city's scaling statistics)."""
    x_mean, x_std = data["scaler"]
    torch.save({
        "state_dict": model.state_dict(),
        "features": data["features"],
        "window": data["window"],
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
    }, path)


def save_json(obj, path):
    """Save results to a JSON file (read later by 06_build_dashboard.py).
    numpy arrays and numbers are converted to plain Python lists/floats."""
    def convert(value):
        if isinstance(value, np.ndarray):
            return np.round(value.astype(float), 3).tolist()
        if isinstance(value, (np.floating, np.integer)):
            return float(value)
        raise TypeError(f"cannot save {type(value)} as JSON")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=convert)


def load_model(path):
    """Load a model saved by save_model(). Returns (model, scaler, checkpoint dict)."""
    ckpt = torch.load(path, weights_only=True)  # weights_only=True = safe loading
    model = CNN1D(len(ckpt["features"]), ckpt["window"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = (np.array(ckpt["x_mean"], dtype=np.float32), np.array(ckpt["x_std"], dtype=np.float32))
    return model, scaler, ckpt


if __name__ == "__main__":
    # Quick self-test: shows the tensor shape after every layer.
    print("Self-test of 02_model_and_utils.py")
    data = prepare_data(load_city("patiala"))
    print(f"X_train {data['X_train'].shape}  X_test {data['X_test'].shape}  "
          f"test period {str(data['test_dates'][0])[:10]} to {str(data['test_dates'][-1])[:10]}")
    model = CNN1D(n_features=5, window=7)
    x = torch.tensor(data["X_train"][:4])
    print(f"input            {tuple(x.shape)}")
    x = x.permute(0, 2, 1)
    print(f"after permute    {tuple(x.shape)}")
    for layer in list(model.conv) + list(model.head):
        x = layer(x)
        print(f"after {layer.__class__.__name__:<10} {tuple(x.shape)}")
    print(f"trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
