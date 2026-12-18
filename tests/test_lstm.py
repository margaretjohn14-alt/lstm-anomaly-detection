import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lstm_autoencoder import evaluate, flagged_runs, make_windows, rolling_zscore, window_labels  # noqa: E402


def test_windows_and_window_labels():
    assert make_windows(np.arange(10.0), 4).shape == (7, 4)
    points = np.zeros(10, dtype=int)
    points[5] = 1
    # window i covers points i..i+3, so windows 2, 3, 4 and 5 contain point 5
    assert window_labels(points, 4).tolist() == [0, 0, 1, 1, 1, 1, 0]


def test_flagged_runs():
    flagged = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=bool)
    assert flagged_runs(flagged) == [(1, 2), (4, 4), (7, 7)]


def test_event_found_and_false_alarm_are_counted():
    seq_len = 4
    points = np.zeros(23, dtype=int)
    points[10:13] = 1  # one anomaly interval, points 10 to 12
    y_win = window_labels(points, seq_len)  # 20 windows
    scores = np.zeros(len(y_win))
    scores[9] = 1.0  # window 9 covers points 9..12, it touches the anomaly
    scores[2] = 1.0  # window 2 covers points 2..5, no anomaly there
    result = evaluate(scores, 0.5, y_win, [(10, 12)], seq_len)
    assert result["events_found"] == 1 and result["events_total"] == 1
    assert result["false_alarm_runs"] == 1
    assert result["windows_flagged"] == 2


def test_rolling_zscore_spots_a_spike_and_starts_at_zero():
    rng = np.random.default_rng(0)
    series = rng.normal(0, 0.1, 300)
    series[200] += 3.0
    z = rolling_zscore(series, window=50)
    assert (z[:50] == 0).all()
    assert z[200] > 10 and z[100] < 6
