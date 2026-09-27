"""Seleção de atributos sem acesso às partições de validação ou teste."""

import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from .config import RANDOM_STATE, TOP_K


def rank_mutual_information(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Ranqueia atributos usando exclusivamente os dados fornecidos."""
    values = mutual_info_classif(
        X_train,
        y_train,
        random_state=random_state,
    )
    ranking = (
        pd.DataFrame(
            {"feature": X_train.columns, "mutual_information": values}
        )
        .sort_values("mutual_information", ascending=False)
        .reset_index(drop=True)
    )
    ranking.index += 1
    ranking.index.name = "position"
    return ranking


def select_top_features(
    ranking: pd.DataFrame,
    *,
    k: int = TOP_K,
) -> list[str]:
    """Extrai os nomes dos k primeiros atributos do ranking."""
    return ranking.head(k)["feature"].tolist()
