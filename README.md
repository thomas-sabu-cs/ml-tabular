# ml-tabular

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Code style: PEP 8](https://img.shields.io/badge/code%20style-PEP%208-blue.svg)](https://peps.python.org/pep-0008/)

End-to-end **tabular classification** with [scikit-learn](https://scikit-learn.org/): a single `Pipeline` combines preprocessing (`ColumnTransformer` with scaling and one-hot encoding), a classifier (logistic regression or random forest), and **joblib** serialization. Training is driven by **`configs/config.yaml`**, with optional CLI overrides, structured **logging**, and **stratified cross-validation** for honest performance estimates on the training split.

---

## Features

| Area | Details |
|------|---------|
| **Preprocessing** | `StandardScaler` for numeric columns; `OneHotEncoder(handle_unknown="ignore")` for categorical |
| **Split** | Train/validation split with optional stratification |
| **Cross-validation** | Optional stratified *K*-fold on the training portion (`cv_folds` ≥ 2 in config) |
| **Metrics** | Accuracy; weighted precision, recall, F1; ROC-AUC (OvR weighted for multiclass) |
| **Reproducibility** | Global seed + estimator `random_state` |
| **Config** | YAML-first workflow; CLI overrides when you need ad-hoc runs |
| **Quality** | `flake8` linting, `unittest` suite, GitHub Actions CI |

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: flake8 for local lint
```

Train and evaluate using the **default config** (paths and hyperparameters in `configs/config.yaml`):

```bash
python -m src.train --config configs/config.yaml
python -m src.evaluate --config configs/config.yaml
```

Or use **Make** (GNU Make: Git Bash, WSL, macOS, Linux):

```bash
make train
make evaluate
```

---

## Configuration

`configs/config.yaml` is the **source of truth** for training: dataset paths, target column, model name, split ratio, random seed, optional CV fold count, output artifact path, and logging level. The `evaluation` block sets defaults for `python -m src.evaluate` (typically the saved `model_path`).

**CLI flags override** YAML when you pass them (non-null CLI values win). If the config file is missing, you must supply at least `--data_path` and `--target_column` for training (and the equivalent for evaluation).

Example overrides:

```bash
python -m src.train --config configs/config.yaml --model_name random_forest --cv_folds 5
python -m src.evaluate --config configs/config.yaml --model_path artifacts/model.joblib
```

---

## Project layout

```text
├── src/
│   ├── config_loader.py   # YAML + CLI merge
│   ├── data.py            # CSV loading (errors → DataLoadError)
│   ├── evaluate.py        # Metrics + evaluation CLI
│   ├── exceptions.py      # ConfigurationError, DataLoadError
│   ├── features.py        # ColumnTransformer builders
│   ├── logging_config.py  # logging.basicConfig helper
│   ├── model.py           # Classifier factory
│   ├── train.py           # Training CLI (exit codes 0/1)
│   └── utils.py           # Seeds, directories
├── configs/config.yaml
├── artifacts/             # model.joblib (gitignored)
├── data/sample.csv
├── tests/
├── Makefile
├── requirements.txt
├── requirements-dev.txt   # flake8
├── .flake8
└── .github/workflows/ci.yml
```

---

## Development

| Command | Purpose |
|---------|---------|
| `make test` | Run `unittest` |
| `make lint` | Run `flake8` on `src/` and `tests/` |
| `make ci` | Lint + tests (same as CI job locally) |

---

## Continuous integration

GitHub Actions (`.github/workflows/ci.yml`) runs **flake8** and the **unit tests** on Python **3.10**, **3.11**, and **3.12** for pushes and pull requests to `main` / `master`.

To add a status badge for your fork, replace `OWNER` and `REPO` in:

`https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg`

---

## License

This template is provided as-is for learning and portfolio use. Add a `LICENSE` file if you redistribute.
