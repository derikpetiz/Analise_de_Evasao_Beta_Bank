"""Metric regression tests based on documented and synthetic results.

The documented values below are copied from README.md (Random Forest,
2,000 held-out test customers): 67% recall, 59% precision, F1 0.63 and
AUC-ROC 0.86. They are stored here only to check structure and internal
consistency within rounding tolerance; no new model metrics are
introduced.
"""

from pathlib import Path

import pytest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

DOCUMENTED_METRICS = {
    "recall": 0.67,
    "precision": 0.59,
    "f1": 0.63,
    "auc_roc": 0.86,
}
EXPECTED_KEYS = {"recall", "precision", "f1", "auc_roc"}
# README.md reports these values rounded to two decimal places.
ROUNDING_TOLERANCE = 0.01


def test_documented_metrics_structure_and_range():
    assert set(DOCUMENTED_METRICS) == EXPECTED_KEYS
    for value in DOCUMENTED_METRICS.values():
        assert isinstance(value, float)
        assert 0.0 <= value <= 1.0


def test_documented_f1_is_consistent_with_precision_and_recall():
    precision = DOCUMENTED_METRICS["precision"]
    recall = DOCUMENTED_METRICS["recall"]
    expected_f1 = 2 * precision * recall / (precision + recall)
    assert DOCUMENTED_METRICS["f1"] == pytest.approx(
        expected_f1, abs=ROUNDING_TOLERANCE
    )


def test_documented_metrics_are_still_in_readme():
    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    # Tokens as documented in README.md; update both places together.
    for token in ("67% of customers who would leave (recall)", "0.86 AUC-ROC", "F1 0.63", "59% precision"):
        assert token in readme


def test_synthetic_metrics_match_hand_computed_values():
    # TP=3, FN=1, FP=1, TN=3, so precision, recall and F1 are all 3/4.
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0]
    # 15 of the 16 positive/negative score pairs are ranked correctly.
    y_score = [0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1]
    metrics = {
        "recall": float(recall_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "auc_roc": float(roc_auc_score(y_true, y_score)),
    }
    expected = {
        "recall": 0.75,
        "precision": 0.75,
        "f1": 0.75,
        "auc_roc": 15 / 16,
    }
    assert set(metrics) == EXPECTED_KEYS
    for key, expected_value in expected.items():
        assert metrics[key] == pytest.approx(expected_value, abs=1e-9)
        assert 0.0 <= metrics[key] <= 1.0
