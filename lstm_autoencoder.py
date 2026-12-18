"""LSTM autoencoder for anomaly detection on one NASA SMAP telemetry channel.

The model is trained on normal data only. A window is flagged when its reconstruction error is
above a threshold. The threshold comes from held-out training data.
The result is compared with the labelled anomalies and with a simple rolling z-score baseline.

"""

import argparse
import ast
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, the plot is saved to a file
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

SEQ_LEN = 30  # timesteps per window
HIDDEN_SIZE = 64
VAL_FRACTION = 0.2  # last part of the training series, used only to set the threshold
THRESHOLD_PERCENTILE = 99  # of the validation scores
BASELINE_WINDOW = 100  # points used for the rolling mean and standard deviation
SEED = 0


# data

def load_channel(data_dir: Path, channel: str):
    """Return the first feature (the telemetry value) of the train and test series.

    A telemanom file has several columns: column 0 is the telemetry value, the others are
    command flags. Only column 0 is used here.
    """
    train = np.load(Path(data_dir) / "train" / f"{channel}.npy")[:, 0].astype(np.float32)
    test = np.load(Path(data_dir) / "test" / f"{channel}.npy")[:, 0].astype(np.float32)
    return train, test


def load_labels(csv_path: Path, channel: str, n_points: int):
    """Point labels (1 = anomaly) and the list of anomaly intervals for one channel."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["chan_id"] == channel:
                intervals = [tuple(i) for i in ast.literal_eval(row["anomaly_sequences"])]
                labels = np.zeros(n_points, dtype=int)
                for start, end in intervals:  # both ends are inclusive
                    labels[start : end + 1] = 1
                return labels, intervals
    raise ValueError(f"channel {channel} not found in {csv_path}")


def make_windows(series: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """All overlapping windows, shape (n - seq_len + 1, seq_len)."""
    return sliding_window_view(series, seq_len)


def window_labels(point_labels: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """A window is anomalous if it contains at least one anomalous point."""
    return sliding_window_view(point_labels, seq_len).max(axis=1)


# model

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        _, (h, _) = self.encoder(x)  # last hidden state summarises the window
        repeated = h.permute(1, 0, 2).repeat(1, x.size(1), 1)  # one copy per timestep
        out, _ = self.decoder(repeated)
        return self.output(out)


def to_tensor(windows: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(windows)).float().unsqueeze(-1)


def train_model(windows: np.ndarray, epochs: int, lr: float) -> LSTMAutoencoder:
    model = LSTMAutoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(to_tensor(windows)), batch_size=64, shuffle=True)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{epochs}  train loss {total / len(loader):.6f}")
    return model


def reconstruction_errors(model: LSTMAutoencoder, windows: np.ndarray) -> np.ndarray:
    """Mean squared reconstruction error of every window."""
    model.eval()
    x = to_tensor(windows)
    errors = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            batch = x[i : i + 1024]
            errors.append(((batch - model(batch)) ** 2).mean(dim=(1, 2)))
    return torch.cat(errors).numpy()


# baseline

def rolling_zscore(series: np.ndarray, window: int = BASELINE_WINDOW) -> np.ndarray:
    """|x_t - mean| / std, with mean and std from the `window` points before t.

    The first `window` points get 0, because there is not enough history yet.
    """
    z = np.zeros(len(series))
    past = sliding_window_view(series, window)[: len(series) - window]  # points t-window .. t-1
    mean = past.mean(axis=1)
    std = past.std(axis=1)
    z[window:] = np.abs(series[window:] - mean) / (std + 1e-6)
    return z


def baseline_window_scores(z: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Score of a window = the largest z value inside it."""
    return sliding_window_view(z, seq_len).max(axis=1)


# evaluation

def flagged_runs(flagged: np.ndarray):
    """Start and end index (inclusive) of every run of consecutive flagged windows."""
    runs, start = [], None
    for i, value in enumerate(flagged):
        if value and start is None:
            start = i
        if not value and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(flagged) - 1))
    return runs


def evaluate(scores, threshold, y_win, intervals, seq_len: int = SEQ_LEN) -> dict:
    flagged = scores > threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_win, flagged, average="binary", zero_division=0
    )
    # Events: an anomaly interval counts as found if any flagged window touches it.
    found = 0
    for start, end in intervals:
        low, high = max(0, start - seq_len + 1), min(end, len(flagged) - 1)
        if flagged[low : high + 1].any():
            found += 1
    # A flagged run is a false alarm if none of its windows contains an anomalous point.
    false_alarms = sum(1 for a, b in flagged_runs(flagged) if not y_win[a : b + 1].any())
    return {
        "threshold": float(threshold),
        "windows_flagged": int(flagged.sum()),
        "window_precision": float(precision),
        "window_recall": float(recall),
        "window_f1": float(f1),
        "average_precision": float(average_precision_score(y_win, scores)),
        "events_found": found,
        "events_total": len(intervals),
        "false_alarm_runs": false_alarms,
    }


def plot_results(test, intervals, errors, threshold, flagged, path: Path) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    top.plot(test, lw=0.6)
    for i, (start, end) in enumerate(intervals):
        top.axvspan(start, end, color="orange", alpha=0.3, label="labelled anomaly" if i == 0 else None)
    top.set_ylabel("telemetry value")
    top.legend(loc="upper right")
    bottom.plot(errors, lw=0.6, label="reconstruction error")
    bottom.axhline(threshold, color="r", ls="--", label="threshold (from validation data)")
    bottom.fill_between(range(len(errors)), errors, threshold, where=flagged, color="red", alpha=0.3)
    bottom.set_xlabel("time step (window start)")
    bottom.set_ylabel("error")
    bottom.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="folder that contains train/ and test/")
    parser.add_argument("--labels", type=Path, required=True, help="labeled_anomalies.csv from telemanom")
    parser.add_argument("--channel", default="P-1")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=Path("."), help="where to write results.json and the plot")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train, test = load_channel(args.data_dir, args.channel)
    point_labels, intervals = load_labels(args.labels, args.channel, len(test))
    y_win = window_labels(point_labels)

    split = int(len(train) * (1 - VAL_FRACTION))  # split the series, so fit and validation windows never overlap
    fit_series, val_series = train[:split], train[split:]
    fit_windows = make_windows(fit_series)
    val_windows = make_windows(val_series)
    test_windows = make_windows(test)
    print(f"fit windows {len(fit_windows)}, validation windows {len(val_windows)}, test windows {len(test_windows)}")
    print(f"labelled anomaly intervals: {len(intervals)}, anomalous test windows: {int(y_win.sum())} "
          f"({y_win.mean():.1%})")

    # LSTM autoencoder
    model = train_model(fit_windows, args.epochs, args.lr)
    lstm_val = reconstruction_errors(model, val_windows)
    lstm_test = reconstruction_errors(model, test_windows)
    lstm_threshold = np.percentile(lstm_val, THRESHOLD_PERCENTILE)

    # Baseline: rolling z-score on the raw signal, threshold from the same validation part
    z_train = rolling_zscore(train)
    base_val = baseline_window_scores(z_train[split:])
    base_test = baseline_window_scores(rolling_zscore(test))
    base_threshold = np.percentile(base_val, THRESHOLD_PERCENTILE)

    results = {
        "channel": args.channel,
        "settings": {
            "seq_len": SEQ_LEN, "hidden_size": HIDDEN_SIZE, "epochs": args.epochs, "lr": args.lr,
            "threshold_percentile_of_validation": THRESHOLD_PERCENTILE, "seed": SEED,
        },
        "test_windows": int(len(test_windows)),
        "anomalous_test_windows": int(y_win.sum()),
        "share_anomalous": float(y_win.mean()),  # average precision of a random guess
        "lstm_autoencoder": evaluate(lstm_test, lstm_threshold, y_win, intervals),
        "rolling_zscore_baseline": evaluate(base_test, base_threshold, y_win, intervals),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_results(test, intervals, lstm_test, lstm_threshold, lstm_test > lstm_threshold,
                 args.out / "anomaly_results.png")

    print(f"\nShare of anomalous test windows (a random guess scores this average precision): "
          f"{results['share_anomalous']:.3f}")
    print(f"{'':26}{'LSTM':>10}{'baseline':>10}")
    for key in ["window_precision", "window_recall", "window_f1", "average_precision"]:
        print(f"{key:26}{results['lstm_autoencoder'][key]:>10.3f}{results['rolling_zscore_baseline'][key]:>10.3f}")
    for name, res in [("lstm_autoencoder", "LSTM"), ("rolling_zscore_baseline", "baseline")]:
        r = results[name]
        print(f"{res}: events found {r['events_found']}/{r['events_total']}, "
              f"false alarm runs {r['false_alarm_runs']}, windows flagged {r['windows_flagged']}")


if __name__ == "__main__":
    main()
