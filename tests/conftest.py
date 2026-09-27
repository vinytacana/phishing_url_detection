import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    records = 240
    labels = np.tile([0, 1], records // 2)
    groups = np.repeat(np.arange(40), 6)
    rng.shuffle(labels)
    return pd.DataFrame(
        {
            "FILENAME": [f"file-{i}" for i in range(records)],
            "URL": [f"https://domain-{g}.test/page-{i}" for i, g in enumerate(groups)],
            "Domain": [f"domain-{g}.test" for g in groups],
            "TLD": ["test"] * records,
            "Title": [f"title-{i}" for i in range(records)],
            "URLSimilarityIndex": np.where(labels == 1, 100.0, 10.0) + rng.normal(0, 1, records),
            "LineOfCode": np.where(labels == 1, 200.0, 800.0) + rng.normal(0, 20, records),
            "NoiseFeature": rng.normal(0, 1, records),
            "label": labels,
        }
    )
