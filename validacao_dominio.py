"""Run the holdout experiment with no shared domains."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_analysis.experiments import run_domain_validation


def main() -> None:
    results, audit = run_domain_validation()
    print("\nDOMAIN SPLIT AUDIT\n", audit.to_string(index=False))
    print("\nDOMAIN HOLDOUT\n", results.to_string(index=False))
    print(f"\nArtifacts saved under {(PROJECT_ROOT / 'resultados' / 'tabelas').resolve()}")


if __name__ == "__main__":
    main()
