"""Smoke tests that do not depend on the project dataset."""

import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score


def test_sklearn_imports():
    assert sklearn.__version__


def test_random_forest_trains_and_predicts():
    X, y = make_classification(
        n_samples=100,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    predictions = model.predict(X)
    assert predictions.shape == y.shape
    assert set(predictions).issubset({0, 1})


def test_recall_calculation():
    y_true = [1, 1, 1, 0, 0]
    y_pred = [1, 1, 0, 0, 1]
    # 2 of the 3 actual positives are captured.
    assert recall_score(y_true, y_pred) == 2 / 3
