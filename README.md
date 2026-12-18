# LSTM Autoencoder for Anomaly Detection (NASA SMAP, channel P-1)

An LSTM autoencoder learns what normal telemetry looks like. Windows that it reconstructs badly are flagged as anomalies. The result is compared with the labelled anomalies and with a simple rolling z-score baseline.

## Data

[NASA SMAP & MSL anomaly dataset (telemanom)](https://github.com/khundman/telemanom): real spacecraft telemetry with labelled anomalies. See the telemanom README for the data download.

- Each channel file has 25 columns. Column 0 is the telemetry value, the other 24 are command flags.
- **This project uses column 0 of channel P-1 only.**
- `labeled_anomalies.csv` (from telemanom) gives the start and end of each labelled anomaly in the test series.

## Method

1. **Windows:** overlapping windows of 30 time steps.
2. **Model:** LSTM encoder (hidden size 64) compresses a window into one vector. An LSTM decoder rebuilds the window from it. The loss is the mean squared error.
3. **Training:** the first 80% of the training series is used to fit the model. The last 20% is kept as a validation part.
4. **Threshold:** the 99th percentile of the reconstruction errors on the validation part. The test data is never used to set the threshold.
5. **Baseline:** rolling z-score of the raw signal (distance from the mean of the previous 100 points, in standard deviations). A window scores as its largest z value. Its threshold comes from the same validation part.

## How it is evaluated

- **Window level:** a test window is anomalous if it contains at least one labelled anomalous point. Precision, recall and F1 are computed for the flagged windows. Average precision uses the scores without any threshold. A random guess scores the share of anomalous windows.
- **Event level:** a labelled anomaly counts as found if at least one flagged window touches it. A run of flagged windows that touches no labelled anomaly counts as a false alarm.

## Results

Channel P-1. The test series has 8,476 windows and 3 labelled anomalies. 9.9% of the windows touch an anomaly, so a random guess scores an average precision of 0.099.

| | LSTM run 1 | LSTM run 2 | Rolling z-score |
|---|---|---|---|
| Setup | decoder hidden size 1, lr 1e-4, 20 epochs | decoder hidden size 64 + linear layer, lr 1e-3, 50 epochs | window of 100 points |
| Window precision | 0.000 | 0.191 | 0.290 |
| Window recall | 0.000 | 0.011 | 0.240 |
| Window F1 | 0.000 | 0.020 | 0.263 |
| Average precision | 0.085 | 0.080 | 0.181 |
| Labelled anomalies found | 0 of 3 | 1 of 3 | 3 of 3 |
| False alarm runs | 4 | 10 | 15 |
| Windows flagged | 22 | 47 | 692 |

Run 1 used the first version of the script (see the git history). Its decoder was too small to rebuild the signal, and the training loss stayed at 0.134. For run 2 I changed the decoder and the training settings. I tried two setups in total, and I did not change anything after seeing the test results.

**What this shows:** on this channel the LSTM autoencoder did not rank anomalous windows better than chance (average precision 0.080 against 0.099). The rolling z-score baseline did better (0.181) and found all three anomalies, but it flagged 8% of the series to do so, so its precision is only 0.29. A learned model is not automatically better than a simple rule.


![Anomaly detection results](run2/anomaly_results.png)

## Limitations

- One channel and one trained model. The result may not hold for the other channels.
- The test series has only a few labelled anomalies, so every number above is noisy.
- The threshold rule (99th percentile of validation errors) is a choice, not a tuned value. Average precision shows how much the result depends on it.
- No hyperparameter tuning.

## Usage

```bash
pip install -r requirements.txt
python lstm_autoencoder.py --data-dir <path to telemanom data folder that contains train/ and test/> \
    --labels <path to labeled_anomalies.csv> --channel P-1
pytest
```

## Project structure

## Project structure

```
├── lstm_autoencoder.py    # data loading, model, baseline, evaluation
├── tests/test_lstm.py     # tests for windows, labels, events and the baseline
├── requirements.txt
├── run1/                  # first run (old decoder): results.json and plot
├── run2/                  # second run (final setup): results.json and plot
└── README.md
```
