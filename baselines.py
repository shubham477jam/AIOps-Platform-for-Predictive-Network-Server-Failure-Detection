import numpy as np
from sklearn.ensemble import IsolationForest


def isolation_forest_predict(train: np.ndarray, test: np.ndarray, contamination=0.01):
    clf = IsolationForest(contamination=contamination, random_state=42).fit(train)
    return (clf.predict(test) == -1).astype(int)


def threshold_predict(train: np.ndarray, test: np.ndarray, k=3.0):
    """Flag a point if any feature is more than k std from the training mean."""
    mu, sd = train.mean(0), train.std(0) + 1e-9
    return (np.abs((test - mu) / sd) > k).any(axis=1).astype(int)
