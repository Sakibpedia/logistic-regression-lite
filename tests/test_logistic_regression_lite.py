import numpy as np
from logistic_regression_lite.logistic_regression_lite import fit, predict_proba


def test_separable_classes():
    X = np.array([[0], [1], [4], [5]])
    y = np.array([0, 0, 1, 1])
    w = fit(X, y)
    p = predict_proba(X, w)
    assert p[0] < 0.3 and p[-1] > 0.7
