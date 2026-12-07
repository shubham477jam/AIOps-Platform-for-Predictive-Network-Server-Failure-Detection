import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from aiops.config import FEATURES, WINDOW
from aiops.models.baselines import isolation_forest_predict, threshold_predict
from aiops.models.lstm_autoencoder import make_windows, anomaly_scores
from aiops.models.train import train_model


def report(name, y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    print(f"{name:18s} precision={p:.3f} recall={r:.3f} f1={f:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV: features + label (1=anomaly)")
    ap.add_argument("--train_frac", type=float, default=0.5)
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    split = int(len(df) * a.train_frac)
    train_df, test_df = df.iloc[:split], df.iloc[split:]
    train_df = train_df[train_df["label"] == 0]            # train on normal data only
    mu, sd = train_df[FEATURES].mean(), train_df[FEATURES].std().replace(0, 1)
    tr = ((train_df[FEATURES] - mu) / sd).values.astype("float32")
    te = ((test_df[FEATURES] - mu) / sd).values.astype("float32")
    y = test_df["label"].values

    report("Threshold", y, threshold_predict(tr, te))
    report("Isolation Forest", y, isolation_forest_predict(tr, te))

    model = train_model(tr)
    thr = np.percentile(anomaly_scores(model, make_windows(tr, WINDOW)), 99)
    scores = anomaly_scores(model, make_windows(te, WINDOW))
    y_win = np.array([y[i:i + WINDOW].max() for i in range(len(y) - WINDOW + 1)])
    report("LSTM Autoencoder", y_win, (scores > thr).astype(int))
