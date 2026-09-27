# Phishing URL Detection

Machine learning project for phishing URL detection using feature selection,
multiple classifiers, ablation experiments, and domain-based validation on the
PhiUSIIL dataset. The focus is reproducible evaluation, not only the largest
possible score. In every binary metric, **phishing is the positive class even
though its numeric label is `0`**.

## Dataset

The project uses the [PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
dataset from the UCI Machine Learning Repository.

| Item | Value |
|---|---:|
| Records | 235,795 |
| Columns | 56 |
| Numeric predictors | 50 |
| Text fields | 5 |
| Phishing (`label=0`) | 100,945 (42.8105%) |
| Legitimate (`label=1`) | 134,850 (57.1895%) |
| Missing values / duplicate rows | 0 / 0 |

The CSV is not committed. Download it and place it at:

```text
data/PhiUSIIL_Phishing_URL_Dataset.csv
```

The five text fields (`FILENAME`, `URL`, `Domain`, `TLD`, and `Title`) are not
used as predictors.

## Methodology

The main experiment uses a reproducible 80/20 stratified split
(`random_state=42`). The development partition is used for feature selection and
five-fold cross-validation; all models are then compared on the same fixed test
partition.

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

Mutual Information is recalculated only on the training portion of every fold,
preventing validation-fold information from influencing the Top 5. For the final
comparison, the ranking is fitted once on the complete development partition.
Logistic Regression scaling is contained in a pipeline fitted only on training
data.

The evaluated models are a naive majority-class baseline, Gaussian Naive Bayes,
Logistic Regression, Decision Tree, Random Forest, Extra Trees, and
HistGradientBoosting. Additional experiments cover ROC and Precision–Recall
curves, two feature-importance methods, removal of `URLSimilarityIndex`, six
Random Forest ablations, paired McNemar tests, and a domain-disjoint holdout.

Permutation importance comes from a separate Random Forest trained on all 50
numeric predictors. It uses five repeats, F1 for phishing, and a reproducible 25%
sample of the test partition per repeat. It is not used to select the Top 5.

## Results

All numbers below come from the tracked execution manifests generated on
2026-09-27. Metrics use a 0–1 scale. Full metrics, error counts, and timings are
in `resultados/tabelas/`.

### Final stratified holdout

The Top 5 were `URLSimilarityIndex`, `LineOfCode`, `NoOfExternalRef`,
`NoOfImage`, and `NoOfSelfRef`. All five CV folds independently selected the
same set.

| Model | Accuracy | F1 phishing | ROC-AUC | PR-AUC/AP | Missed phishing | Legitimate blocked |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.999915 | 0.999901 | 1.000000 | 1.000000 | 4 | 0 |
| HistGradientBoosting | 0.999873 | 0.999851 | 1.000000 | 1.000000 | 6 | 0 |
| Decision Tree | 0.999830 | 0.999802 | 0.999907 | 0.999865 | 3 | 5 |
| Extra Trees | 0.999788 | 0.999752 | 1.000000 | 1.000000 | 10 | 0 |
| Logistic Regression | 0.996268 | 0.995622 | 0.999962 | 0.999975 | 176 | 0 |
| Gaussian Naive Bayes | 0.988613 | 0.986875 | 0.999998 | 0.999997 | 0 | 537 |
| Naive baseline | 0.571895 | 0.000000 | 0.500000 | 0.428105 | 20,189 | 0 |

Rounded AUC values displayed as `1.000000` are not claims of real-world
perfection; the CSV files preserve ten decimal places.

### Five-fold cross-validation

| Model | F1 phishing (mean ± SD) | ROC-AUC (mean ± SD) |
|---|---:|---:|
| Random Forest | 0.999889 ± 0.000017 | 0.999980 ± 0.000029 |
| HistGradientBoosting | 0.999882 ± 0.000046 | 0.999989 ± 0.000016 |
| Decision Tree | 0.999808 ± 0.000026 | 0.999913 ± 0.000045 |
| Extra Trees | 0.999783 ± 0.000049 | 0.999997 ± 0.000002 |
| Logistic Regression | 0.996140 ± 0.000266 | 0.999973 ± 0.000038 |
| Gaussian Naive Bayes | 0.986683 ± 0.001138 | 0.999995 ± 0.000005 |
| Naive baseline | 0.000000 ± 0.000000 | 0.500000 ± 0.000000 |

### Removing `URLSimilarityIndex`

This isolates the variable by comparing all 50 numeric predictors with the same
set after removing only `URLSimilarityIndex`.

| Model | F1 with | F1 without | Difference (without − with) | ROC-AUC difference |
|---|---:|---:|---:|---:|
| Random Forest | 1.000000 | 0.999876 | -0.000124 | -0.0000002 |
| HistGradientBoosting | 1.000000 | 0.999901 | -0.000099 | -0.0000000 |
| Decision Tree | 1.000000 | 0.998639 | -0.001361 | -0.0009283 |
| Extra Trees | 0.999950 | 0.999430 | -0.000520 | -0.0000021 |
| Logistic Regression | 0.999851 | 0.999009 | -0.000842 | -0.0000068 |
| Gaussian Naive Bayes | 0.983097 | 0.967649 | -0.015448 | -0.0013958 |

Every model loses F1, but the remaining predictors still separate this internal
test partition unusually well. This suggests broad redundancy among dataset
features, not independence from dataset construction.

### Random Forest ablation

| Feature set | Features | F1 phishing | ROC-AUC | Missed phishing | Legitimate blocked |
|---|---:|---:|---:|---:|---:|
| All numeric | 50 | 1.000000 | 1.000000 | 0 | 0 |
| Top 5 | 5 | 0.999901 | 1.000000 | 4 | 0 |
| Top 10 | 10 | 0.999901 | 1.000000 | 4 | 0 |
| All numeric without similarity | 49 | 0.999876 | 1.000000 | 5 | 0 |
| Only `URLSimilarityIndex` | 1 | 0.995647 | 0.995666 | 175 | 0 |
| Top 5 without similarity | 4 | 0.992346 | 0.999483 | 158 | 151 |

The perfect internal result with all numeric attributes may reflect high
separability, correlated features, or collection artifacts. It does not
establish perfect phishing detection outside PhiUSIIL.

### McNemar tests

Every pair had fewer than 25 discordant predictions, so the code used an exact
two-sided binomial McNemar test rather than a chi-square approximation.

| Pair (A vs B) | b: A correct/B wrong | c: A wrong/B correct | p-value |
|---|---:|---:|---:|
| Random Forest vs HistGradientBoosting | 2 | 0 | 0.50000 |
| Random Forest vs Extra Trees | 6 | 0 | 0.03125 |
| Random Forest vs Decision Tree | 5 | 1 | 0.21875 |

The Random Forest/Extra Trees result is evidence that their error distributions
differ on this holdout. It is not a general claim that one algorithm is always
better.

### Domain-based holdout

The split contains 189,074 development records and 46,721 test records, with
176,068 and 44,018 unique domains respectively. There are **zero shared domains
and zero shared URLs**.

| Model | F1 phishing | ROC-AUC | Missed phishing | Legitimate blocked |
|---|---:|---:|---:|---:|
| Random Forest | 0.999874 | 1.000000 | 5 | 0 |
| HistGradientBoosting | 0.999823 | 0.999992 | 7 | 0 |
| Decision Tree | 0.999798 | 0.999899 | 4 | 4 |
| Extra Trees | 0.999747 | 1.000000 | 10 | 0 |
| Logistic Regression | 0.996070 | 0.999986 | 155 | 0 |
| Gaussian Naive Bayes | 0.986054 | 0.999997 | 0 | 560 |

## Project structure

```text
project-root/
├── .github/workflows/tests.yml
├── data/PhiUSIIL_Phishing_URL_Dataset.csv  # local, ignored
├── resultados/
│   ├── tabelas/                           # final CSV tables
│   ├── graficos/                          # PNG figures
│   └── manifesto_*.json                   # provenance and dataset hash
├── src/phishing_analysis/                 # reusable modules
├── tests/                                 # synthetic-data tests
├── analise.py
├── experimento_ablacao.py
├── validacao_dominio.py
├── pyproject.toml
└── requirements.txt
```

## Installation and execution

Python 3.11 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python analise.py
python experimento_ablacao.py
python validacao_dominio.py
python -m pytest
```

On Windows PowerShell, activate the environment with
`.venv\\Scripts\\Activate.ps1`. Scripts run from the repository root and use
`pathlib`; no absolute machine-specific paths are embedded.

Each run overwrites its own final artifacts. No model is serialized. The dataset,
virtual environment, caches, temporary files, and common serialized-model
formats are excluded by `.gitignore`.

## Reproducibility

All supported random components use `random_state=42`. Each manifest records the
dataset SHA-256, dependency and Python versions, source commit at execution time,
experiment settings, and UTC timestamp. Ensemble fitting may use multiple CPU
cores, but the estimators are seeded. Wall-clock timings remain hardware- and
load-dependent.

## Limitations

- `URLSimilarityIndex` is extremely discriminative and legitimate samples in
  this dataset exhibit a highly specific pattern for it.
- Impurity and permutation importance are not causal; correlated predictors can
  distribute or mask importance.
- The fixed holdout is reused across the requested final, ablation, and removal
  analyses. Repeated inspection can create implicit test-set adaptation.
- A domain-disjoint random holdout is not temporal or external validation.
- Deployment claims require independently collected, temporally separated data
  and evaluation under distribution shift.

## Reference

A. Prasad and S. Chandra, “PhiUSIIL: A diverse security profile empowered
phishing URL detection framework based on similarity index and incremental
learning,” *Computers & Security*, vol. 136, 2024.
[DOI](https://doi.org/10.1016/j.cose.2023.103545)
