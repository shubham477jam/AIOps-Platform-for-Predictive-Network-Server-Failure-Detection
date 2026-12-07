import numpy as np
import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, latent: int = 16):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        d = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        y, _ = self.decoder(d)
        return self.out(y)


def make_windows(arr: np.ndarray, window: int) -> np.ndarray:
    return np.stack([arr[i:i + window] for i in range(len(arr) - window + 1)]).astype("float32")


@torch.no_grad()
def anomaly_scores(model, windows: np.ndarray) -> np.ndarray:
    """Mean squared reconstruction error per window."""
    model.eval()
    x = torch.from_numpy(windows)
    rec = model(x)
    return ((rec - x) ** 2).mean(dim=(1, 2)).numpy()
