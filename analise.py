"""Run the complete stratified phishing-detection experiment."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_analysis.experiments import run_main_analysis


def main() -> None:
    outputs = run_main_analysis()
    print("\nFINAL TEST\n", outputs["test"].to_string(index=False))
    print("\nCROSS-VALIDATION\n", outputs["cv"].to_string(index=False))
    print("\nWITHOUT URLSimilarityIndex\n", outputs["without_similarity"].to_string(index=False))
    print("\nMCNEMAR\n", outputs["mcnemar"].to_string(index=False))
    print(f"\nArtifacts saved under {(PROJECT_ROOT / 'resultados').resolve()}")


if __name__ == "__main__":
    main()
