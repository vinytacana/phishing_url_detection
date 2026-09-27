"""Fábrica central dos classificadores avaliados."""

from collections import OrderedDict

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE


def build_random_forest() -> RandomForestClassifier:
    """Constrói o modelo usado na análise de ablação."""
    return RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=2,
    )


def build_models(*, include_baseline: bool = True) -> OrderedDict:
    """Retorna instâncias novas dos sete modelos, em ordem estável."""
    models = OrderedDict(
        {
            "Naive baseline": DummyClassifier(strategy="prior"),
            "Gaussian Naive Bayes": GaussianNB(),
            "Logistic Regression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=RANDOM_STATE,
                min_samples_leaf=2,
            ),
            "Random Forest": build_random_forest(),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                min_samples_leaf=2,
            ),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=200,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            ),
        }
    )
    if not include_baseline:
        models.pop("Naive baseline")
    return models
