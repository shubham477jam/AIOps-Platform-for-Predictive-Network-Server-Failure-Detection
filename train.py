import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from aiops.config import FEATURES, WINDOW
from aiops.models.lstm_autoencoder import LSTMAutoencoder, make_windows, anomaly_scores


def train_model(values: np.ndarray, epochs=30, lr=1e-3, batch=64):
    w = torch.from_numpy(make_windows(values, WINDOW))
    model = LSTMAutoencoder(values.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(w))
        total = 0.0
        for i in range(0, len(w), batch):
            xb = w[perm[i:i + batch]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        print(f"epoch {ep + 1}/{epochs} loss={total / len(w):.5f}")
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="models/lstm_ae.pt")
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()

    df = pd.read_csv(a.data)[FEATURES]
    mean, std = df.mean().values, df.std().replace(0, 1).values
    values = ((df.values - mean) / std).astype("float32")
    model = train_model(values, a.epochs)

    scores = anomaly_scores(model, make_windows(values, WINDOW))
    threshold = float(np.percentile(scores, 99))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({"state": model.state_dict(), "n_features": values.shape[1],
                "mean": mean.tolist(), "std": std.tolist(), "threshold": threshold}, a.out)
    print(f"saved {a.out}, threshold={threshold:.5f}")
