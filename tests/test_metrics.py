import numpy as np
import pandas as pd

from phishing_analysis.metrics import (
    artifact_slug,
    classification_metrics,
    confusion_counts,
)


def test_phishing_label_zero_is_positive_class():
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    probability = np.array([0.9, 0.4, 0.7, 0.1])
    metrics = classification_metrics(y_true, y_pred, probability)
    assert metrics["precision_phishing"] == 0.5
    assert metrics["recall_phishing"] == 0.5
    assert metrics["f1_phishing"] == 0.5
    assert metrics["specificity"] == 0.5


def test_confusion_cells_have_unambiguous_meaning():
    counts = confusion_counts(
        pd.Series([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    )
    assert counts == {
        "phishing_detected": 1,
        "phishing_missed": 1,
        "legitimate_blocked": 1,
        "legitimate_accepted": 1,
    }


def test_artifact_slug_is_ascii():
    assert artifact_slug("Regressão Logística") == "regressao_logistica"
