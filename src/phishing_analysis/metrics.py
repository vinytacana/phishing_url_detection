"""Métricas orientadas à detecção da classe phishing."""

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import PHISHING_LABEL


def phishing_probability(model, X: pd.DataFrame) -> np.ndarray:
    """Obtém P(phishing), sem pressupor a ordem interna das classes."""
    class_positions = np.flatnonzero(model.classes_ == PHISHING_LABEL)
    if len(class_positions) != 1:
        raise ValueError("O modelo não contém exatamente uma classe phishing.")
    return model.predict_proba(X)[:, int(class_positions[0])]


def classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    probability_phishing: np.ndarray,
) -> dict[str, float]:
    """Calcula métricas com phishing (label 0) como classe positiva."""
    binary_true = (np.asarray(y_true) == PHISHING_LABEL).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    legitimate_total = matrix[1].sum()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_phishing": precision_score(
            y_true, y_pred, pos_label=PHISHING_LABEL, zero_division=0
        ),
        "recall_phishing": recall_score(
            y_true, y_pred, pos_label=PHISHING_LABEL, zero_division=0
        ),
        "f1_phishing": f1_score(
            y_true, y_pred, pos_label=PHISHING_LABEL, zero_division=0
        ),
        "roc_auc_phishing": roc_auc_score(
            binary_true, probability_phishing
        ),
        "average_precision_phishing": average_precision_score(
            binary_true, probability_phishing
        ),
        "specificity": (
            float(matrix[1, 1] / legitimate_total)
            if legitimate_total
            else 0.0
        ),
    }


def confusion_counts(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, int]:
    """Nomeia as quatro células da matriz na ordem phishing/legítimo."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "phishing_detected": int(matrix[0, 0]),
        "phishing_missed": int(matrix[0, 1]),
        "legitimate_blocked": int(matrix[1, 0]),
        "legitimate_accepted": int(matrix[1, 1]),
    }


def artifact_slug(value: str) -> str:
    """Cria nomes ASCII portáveis para arquivos gerados."""
    ascii_value = (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_value.lower()).strip("_")
    if not slug:
        raise ValueError("Não foi possível formar um nome de arquivo.")
    return slug
