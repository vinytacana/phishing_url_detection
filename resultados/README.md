# Generated results

This directory intentionally tracks the final experimental evidence while the
source dataset remains ignored.

- `tabelas/` contains the final metrics, fold-level records, selected features,
  confusion matrices, feature importance, McNemar results, ablation results,
  and domain-split audit.
- `graficos/` contains publication-ready PNG plots and clearly labelled
  confusion matrices.
- `manifesto_*.json` records the dataset SHA-256, Python and library versions,
  source commit, random seed, and experiment-specific settings.

The canonical commands that regenerate these files are:

```bash
python analise.py
python experimento_ablacao.py
python validacao_dominio.py
```

Timing columns depend on the host and current system load. Metric columns are
deterministic for the recorded software versions and seed. `URLSimilarityIndex`
must not be interpreted as causal merely because it dominates permutation
importance on this dataset.

The CSV dataset, virtual environment, caches, and serialized models must not be
placed in this directory or committed to Git.
