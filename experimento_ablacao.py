"""Run the Random Forest feature-set ablation experiment."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_analysis.experiments import run_ablation


def main() -> None:
    results = run_ablation()
    print("\nRANDOM FOREST ABLATION\n", results.to_string(index=False))
    print(f"\nArtifact saved under {(PROJECT_ROOT / 'resultados' / 'tabelas').resolve()}")


if __name__ == "__main__":
    main()
