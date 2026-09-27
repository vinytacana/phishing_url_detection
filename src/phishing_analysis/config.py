"""Configuração central dos experimentos."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
RESULTS_PATH = PROJECT_ROOT / "resultados"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
TOP_K = 5

TEXT_COLUMNS = ["FILENAME", "URL", "Domain", "TLD", "Title"]
TARGET_COLUMN = "label"
PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1
