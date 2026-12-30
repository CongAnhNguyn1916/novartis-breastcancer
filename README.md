# Novartis Breast Cancer Survival Pipeline (V2 Foundation)

This repository implements the Week 1 foundation tickets (`H01`–`H05`, `H10`) from `Novartis_Development_V2_V3.md`, keeping all existing `kaggle_manager` modules intact.

## Structure

- `configs/`: competition and training YAML configurations.
- `kaggle_manager/`: quota checker, runtime checker, submission validator, candidate selector, and approval-gated submission manager.
- `src/data/`: portable path/hash utilities (`paths.py`) and data contracts (`contracts.py`).
- `src/features/`: feature matrix builder with explicit `feature_mode` and train-only `TabularPreprocessor`.
- `src/models/`: `RidgeSurvivalRiskModel` (legacy baseline) and `CoxRidgeModel` (Breslow partial likelihood with L2 regularization).
- `src/validation/`: strict `harrell_c_index`, `domain_stratified_c_index`, `registry_only_c_index`, immutable `fixed_v2` splits (`splits.py`), and repeated CV runner (`cv.py`).
- `src/tracking/`: `ExperimentTracker` writing metadata to `experiments/registry.json`, summary rows to `experiments/cv_results.csv`, and private fold/OOF artifacts to `experiments/private/`.
- `scripts/run_experiment.py`: reproducible CLI experiment runner.
- `tests/`: unit and integration test suite.

## Setup and Running

```bash
export NOVARTIS_DATA_DIR=/path/to/novartis-breastcancer
PYTHONPATH=. pytest -v tests
```

Synthetic unit tests run without competition data; integration tests skip cleanly when data files are absent.

Run a single experiment on the locked `fixed_v2` splits:

```bash
python scripts/run_experiment.py \
  --run-id V2-H10-cox-l2-0p1 \
  --model cox_l2 \
  --feature-mode main \
  --alpha 0.1 \
  --threads 2
```

## Locked Benchmark (`fixed_v2`, 5 folds x seeds 17, 43, 71)

Stratification: `event_x_4_time_bins`. Metric: `harrell_c_index_breslow_v1`. `STUDYTYPE` is excluded from `X`. Because labeled Trial (`STUDYTYPE=1`) data is unavailable, `c_trial` and `official_score` are `null`.

| run_id | model | alpha/l2 | feature_mode | n_features | c_registry | std (ddof=0) | c_trial | official_score | runtime_sec |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| `V2-H03-ridge-main` | `ridge_baseline` | 10.0 | `main` | 291 | 0.582763 | 0.030106 | null | null | 1.3154 |
| `V2-H03-ridge-aux` | `ridge_baseline` | 10.0 | `main_plus_aux` | 439 | 0.581994 | 0.024052 | null | null | 1.7567 |
| `V2-H10-cox-l2-0p1` | `cox_l2` | 0.1 | `main` | 291 | 0.591599 | 0.038780 | null | null | 1.8313 |
| `V2-H10-cox-l2-1p0` | `cox_l2` | 1.0 | `main` | 291 | 0.589482 | 0.039905 | null | null | 1.4343 |
| `V2-H10-cox-l2-10p0` | `cox_l2` | 10.0 | `main` | 291 | 0.580967 | 0.034815 | null | null | 0.9994 |
| `V2-H10-cox-l2-100p0` | `cox_l2` | 100.0 | `main` | 291 | 0.576049 | 0.031784 | null | null | 1.0275 |

## Privacy and Reproducibility

- Raw competition CSVs, patient IDs, split files, and OOF arrays are excluded from Git via `.gitignore` (`experiments/private/`).
- Split artifacts store only 0-based row indices and `dataset_hash`.
- Next planned tickets: `H06` (feature schema/dictionary), `H07`–`H09` (clinical longitudinal & prior-therapy features with day sorting/slope/delta), and `H11`–`H14` (XGB Cox/AFT, RSF, stress testing).
