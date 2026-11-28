import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(X, y, lr=0.1, epochs=500):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(epochs):
        w -= lr / len(Xb) * (Xb.T @ (sigmoid(Xb @ w) - y))
    return w


def predict_proba(X, weights):
    X = np.asarray(X, float)
    return sigmoid(np.column_stack([np.ones(len(X)), X]) @ weights)
