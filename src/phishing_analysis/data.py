"""Carregamento, validação e particionamento do PhiUSIIL."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import (
    DATA_PATH,
    LEGITIMATE_LABEL,
    PHISHING_LABEL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


@dataclass(frozen=True)
class DataSplit:
    """Partições de desenvolvimento e teste."""

    X_development: pd.DataFrame
    X_test: pd.DataFrame
    y_development: pd.Series
    y_test: pd.Series


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Carrega o CSV e valida o contrato mínimo do dataset."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset não encontrado em {path}. Consulte o README para baixá-lo."
        )

    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {TARGET_COLUMN, "URL", "Domain"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing)}")

    labels = set(df[TARGET_COLUMN].dropna().unique())
    expected = {PHISHING_LABEL, LEGITIMATE_LABEL}
    if labels != expected:
        raise ValueError(
            f"Rótulos esperados {sorted(expected)}, encontrados {sorted(labels)}."
        )
    if df.isna().any().any():
        raise ValueError("O dataset contém valores ausentes.")
    return df


def numeric_feature_names(df: pd.DataFrame) -> list[str]:
    """Retorna preditores numéricos, excluindo a variável alvo."""
    return (
        df.drop(columns=TARGET_COLUMN)
        .select_dtypes(include="number")
        .columns.tolist()
    )


def split_development_test(
    df: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DataSplit:
    """Cria holdout estratificado que permanecerá intocado até o final."""
    features = numeric_feature_names(df)
    X = df[features]
    y = df[TARGET_COLUMN]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return DataSplit(X_dev, X_test, y_dev, y_test)


def split_by_domain(
    df: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[DataSplit, dict[str, int]]:
    """Separa grupos por domínio e comprova ausência de sobreposição."""
    features = numeric_feature_names(df)
    X = df[features]
    y = df[TARGET_COLUMN]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=df["Domain"]))
    train_domains = set(df.iloc[train_idx]["Domain"])
    test_domains = set(df.iloc[test_idx]["Domain"])
    train_urls = set(df.iloc[train_idx]["URL"])
    test_urls = set(df.iloc[test_idx]["URL"])
    audit = {
        "development_records": len(train_idx),
        "test_records": len(test_idx),
        "shared_domains": len(train_domains & test_domains),
        "shared_urls": len(train_urls & test_urls),
    }
    if audit["shared_domains"] or audit["shared_urls"]:
        raise AssertionError("A separação por domínio produziu sobreposição.")
    return (
        DataSplit(
            X.iloc[train_idx],
            X.iloc[test_idx],
            y.iloc[train_idx],
            y.iloc[test_idx],
        ),
        audit,
    )


def dataset_sha256(path: Path = DATA_PATH) -> str:
    """Calcula SHA-256 do dataset sem carregá-lo inteiro na memória."""
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Produz indicadores básicos para o relatório de execução."""
    return pd.DataFrame(
        {
            "indicator": [
                "records",
                "columns",
                "numeric_features",
                "missing_values",
                "duplicated_rows",
                "phishing_records",
                "legitimate_records",
            ],
            "value": [
                len(df),
                df.shape[1],
                len(numeric_feature_names(df)),
                int(df.isna().sum().sum()),
                int(df.duplicated().sum()),
                int((df[TARGET_COLUMN] == PHISHING_LABEL).sum()),
                int((df[TARGET_COLUMN] == LEGITIMATE_LABEL).sum()),
            ],
        }
    )
