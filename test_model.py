import numpy as np
from aiops.models.lstm_autoencoder import LSTMAutoencoder, make_windows, anomaly_scores


def test_scores_shape():
    x = np.random.randn(100, 4).astype("float32")
    w = make_windows(x, 30)
    assert anomaly_scores(LSTMAutoencoder(4), w).shape == (71,)
