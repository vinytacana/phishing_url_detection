"""Persistência dos artefatos e proveniência da execução."""

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .config import DATA_PATH, RANDOM_STATE, RESULTS_PATH
from .data import dataset_sha256


def ensure_results_path(path: Path = RESULTS_PATH) -> Path:
    """Cria e retorna o diretório de resultados."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def current_commit() -> str:
    """Retorna o commit atual ou um marcador quando ainda não existe commit."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=RESULTS_PATH.parent,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "sem-commit"


def build_manifest(
    *,
    experiment: str,
    extra: dict | None = None,
) -> dict:
    """Monta metadados suficientes para identificar uma execução."""
    manifest = {
        "experiment": experiment,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": current_commit(),
        "dataset_path": str(DATA_PATH.relative_to(RESULTS_PATH.parent)),
        "dataset_sha256": dataset_sha256(),
        "random_state": RANDOM_STATE,
        "python": platform.python_version(),
        "dependencies": {
            package: version(package)
            for package in [
                "matplotlib",
                "numpy",
                "pandas",
                "scikit-learn",
            ]
        },
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(
    name: str,
    *,
    experiment: str,
    extra: dict | None = None,
    path: Path = RESULTS_PATH,
) -> Path:
    """Grava um manifesto JSON estável e legível."""
    ensure_results_path(path)
    destination = path / name
    destination.write_text(
        json.dumps(
            build_manifest(experiment=experiment, extra=extra),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination
