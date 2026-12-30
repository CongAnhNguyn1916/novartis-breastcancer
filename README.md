# Novartis Breast Cancer Survival Pipeline

This repository implements the modular survival pipeline, feature engineering, model zoo, domain-shift stress suite, and data governance modules from `Novartis_Development_V2_V3.md` and `Novartis_KeHoach_ThuThap_LamSach.md`, keeping all existing `kaggle_manager` modules intact.

## Structure

- `configs/`: `competition.yaml`, `training.yaml`, `feature_schema.yaml`, and `source_manifest.csv` (external sources blocked until verified).
- `kaggle_manager/`: quota checker, runtime checker, submission validator, candidate selector, and approval-gated submission manager.
- `src/data/`:
  - `paths.py`: portable path/hash utilities (`NOVARTIS_DATA_DIR` + relative defaults).
  - `contracts.py`: ID, domain, target, merge, and `day <= 99` contracts.
  - `clean.py`: non-destructive auxiliary cleaner flagging inverted dates without `abs()`.
  - `environment.py`: linkage-gated, day-weighted environmental exposure join blocking future leakage.
- `src/features/`:
  - `schema.py`: schema-aware train-only preprocessing (keeps `__unknown__` and `__missing__` separate, collapses rare levels into `__other__`).
  - `longitudinal.py`: shuffle-invariant sorted daily aggregations for `VS`, `ECOG`, `ECG` (categorical `QTINTERCAT` indicators), and `QS1`/`QS2`, separating clinical vs visit-process features.
  - `prior_therapy.py`: shuffle-invariant categorical counts and valid-duration statistics for `PriorMED`, `PriorRAD`, `PriorSUR`.
  - `history.py`: `MH*` hierarchy selector (`detailed`/`parent`/`both`), presence indicator, and rare binary fold-coverage audit.
  - `pipeline.py`: legacy `build_feature_matrix` plus modular `build_v2_feature_matrix`.
- `src/models/`:
  - `baseline.py`: `RidgeSurvivalRiskModel` (legacy baseline).
  - `cox_ridge.py`: `CoxRidgeModel` (Breslow partial likelihood with L2 regularization).
  - `xgb_cox.py`: `XGBCoxModel` (uses `xgboost` when installed; otherwise offline `GradientBoostedCoxModel` fallback).
  - `xgb_aft.py`: `XGBAFTModel` (uses `xgboost` when installed; otherwise offline `LogNormalAFTModel` fallback).
  - `survival_forest.py`: `RandomSurvivalForestModel` (uses `sksurv` when installed; otherwise offline Nelson-Aalen survival forest fallback).
- `src/validation/`: strict `harrell_c_index`, `domain_stratified_c_index`, `registry_only_c_index`, `splits.py` (`fixed_v2` and internal `60/20/20` holdout), `cv.py`, and `stress.py` (missing-block, selection-slice, and continuous measurement-noise stress tests).
- `src/tracking/`: `ExperimentTracker` writing metadata to `experiments/registry.json`, summary rows to `experiments/cv_results.csv`, and private fold/OOF artifacts to `experiments/private/`.
- `scripts/`: `run_experiment.py` and `audit_tables.py`.
- `tests/`: unit and integration test suite.

## Setup and Running

```bash
export NOVARTIS_DATA_DIR=/path/to/novartis-breastcancer
PYTHONPATH=. pytest -v tests
```

Synthetic unit tests run without competition data; integration tests skip cleanly when data files are absent.

Reproduce the 9-table / 338-column inventory audit:

```bash
python scripts/audit_tables.py
```

Run an experiment with stress testing on the locked `fixed_v2` splits:

```bash
python scripts/run_experiment.py \
  --run-id V2-H11-gbcox-selected \
  --model xgb_cox \
  --blocks main,ecog,prior \
  --drop-ae-block \
  --use-schema-preprocessor \
  --alpha 2.0 \
  --run-stress \
  --threads 2
```

## Locked Benchmark (`fixed_v2`, 5 folds x seeds 17, 43, 71)

Stratification: `event_x_4_time_bins`. Metric: `harrell_c_index_breslow_v1`. `STUDYTYPE` is excluded from `X`. Because labeled Trial (`STUDYTYPE=1`) data is unavailable, `c_trial` and `official_score` are `null`. Note: CV and proxy stress metrics do not establish clinical significance or `c_trial` performance.

### Baseline vs Breslow Cox L2

| run_id | model | alpha/l2 | feature_set | n_features | c_registry | std (ddof=0) | c_trial | official_score | runtime_sec |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| `V2-H03-ridge-main` | `ridge_baseline` | 10.0 | `main` | 291 | 0.582763 | 0.030106 | null | null | 1.3154 |
| `V2-H03-ridge-aux` | `ridge_baseline` | 10.0 | `main_plus_aux` | 439 | 0.581994 | 0.024052 | null | null | 1.7567 |
| `V2-H10-cox-l2-0p1` | `cox_l2` | 0.1 | `main` | 291 | 0.591599 | 0.038780 | null | null | 1.8313 |
| `V2-H10-cox-l2-1p0` | `cox_l2` | 1.0 | `main` | 291 | 0.589482 | 0.039905 | null | null | 1.4343 |
| `V2-H10-cox-l2-10p0` | `cox_l2` | 10.0 | `main` | 291 | 0.580967 | 0.034815 | null | null | 0.9994 |
| `V2-H10-cox-l2-100p0` | `cox_l2` | 100.0 | `main` | 291 | 0.576049 | 0.031784 | null | null | 1.0275 |

### Feature Block Ablation (`cox_l2`, schema-aware preprocessor)

Paired fold deltas computed against `V2-H06-cox-main-schema` across the 15 locked folds (`5 folds x 3 seeds`).

| run_id | l2 | feature_set | n_features | c_registry | std | delta vs H06 | wins |
|---|---:|---|---:|---:|---:|---:|---:|
| `V2-H10-cox-l2-0p1` | 0.1 | `main` (naive numeric) | 291 | 0.591599 | 0.038780 | -0.006193 | 1/15 |
| `V2-H06-cox-main-schema` | 0.1 | `main` | 291 | 0.597793 | 0.038860 | +0.000000 | — |
| `V2-H07-cox-main-vs` | 0.1 | `main,vs` | 341 | 0.590674 | 0.039052 | -0.007119 | 2/15 |
| `V2-H07-cox-main-ecog` | 0.1 | `main,ecog` | 302 | 0.601390 | 0.041788 | +0.003597 | 11/15 |
| `V2-H08-cox-main-ecg` | 0.1 | `main,ecg` | 321 | 0.591236 | 0.038620 | -0.006557 | 4/15 |
| `V2-H08-cox-main-qs` | 0.1 | `main,qs` | 316 | 0.595102 | 0.035238 | -0.002691 | 5/15 |
| `V2-H09-cox-main-prior` | 0.1 | `main,prior` | 342 | 0.610713 | 0.038349 | +0.012921 | 13/15 |
| `V2-S02-cox-main-no-ae` | 0.1 | `main-ae` | 190 | 0.598527 | 0.037145 | +0.000734 | 7/15 |
| `V2-S02-cox-all-blocks` | 0.1 | `main,vs,ecog,ecg,qs,prior` | 458 | 0.600301 | 0.036668 | +0.002509 | 9/15 |
| `V2-S02-cox-all-blocks-proc` | 0.1 | `main,vs,ecog,ecg,qs,prior+proc` | 490 | 0.598729 | 0.036833 | +0.000936 | 9/15 |
| `V2-S02-cox-selected-0p1` | 0.1 | `main,ecog,prior` | 353 | 0.615094 | 0.039401 | +0.017301 | 14/15 |
| `V2-S02-cox-selected-proc` | 0.1 | `main,ecog,prior+proc` | 361 | 0.611000 | 0.039581 | +0.013208 | 13/15 |
| `V2-S02-cox-selected-0p5` | 0.5 | `main,ecog,prior` | 353 | 0.622961 | 0.042079 | +0.025169 | 15/15 |
| `V2-S02-cox-selected-1p0` | 1.0 | `main,ecog,prior` | 353 | 0.625324 | 0.041749 | +0.027532 | 15/15 |
| `V2-S02-cox-selected-no-ae` | 0.1 | `main,ecog,prior-ae` | 252 | 0.619078 | 0.040531 | +0.021286 | 14/15 |
| `V2-S02-cox-selected-no-ae-0p5` | 0.5 | `main,ecog,prior-ae` | 252 | 0.626222 | 0.041532 | +0.028429 | 15/15 |

### Model Zoo & Domain-Shift Stress Profile (`main,ecog,prior-ae`, 252 features)

Stress metrics computed on seed 17 (5 folds): missing-block masking (`ecog`, `prior`), 20% random drop, and continuous noise (`sigma = 0.15, 0.30`). Because `xgboost` and `sksurv` are not installed in this environment, offline CPU fallback backends are recorded explicitly.

| run_id | model | backend | c_registry | std | stress_mean_c | worst_drop | runtime_sec |
|---|---|---|---:|---:|---:|---:|---:|
| `V2-H11-gbcox-selected` | `xgb_cox` | `sklearn_gb_cox_fallback` | **0.635115** | 0.032380 | **0.625430** | 0.032614 | 27.5214 |
| `V2-H12-aft-selected-1p0` | `xgb_aft` | `scipy_lognormal_aft_fallback` | 0.627268 | 0.038791 | 0.618031 | 0.032252 | 5.7119 |
| `V2-H14-cox-selected-stress` | `cox_l2` | `cox_l2` | 0.626222 | 0.041532 | 0.616426 | 0.030888 | 6.2301 |
| `V2-H12-aft-selected-0p5` | `xgb_aft` | `scipy_lognormal_aft_fallback` | 0.625418 | 0.039600 | 0.615538 | 0.030262 | 8.0319 |
| `V2-H13-rsf-selected` | `rsf` | `nelson_aalen_forest_fallback` | 0.623536 | **0.026644** | 0.619702 | **0.023184** | 27.9661 |

## Privacy and Reproducibility

- Raw competition CSVs, patient IDs, split files, table audit CSVs, and OOF arrays are excluded from Git via `.gitignore` (`experiments/private/`).
- Split artifacts store only 0-based row indices and `dataset_hash`.
- Next planned modules: Dual Experts & Domain Router (`H15`–`H16`), Nested CV / Blend Optimizer / Bootstrap uncertainty (`H18`–`H19`), offline submission notebook builder (`H20`), and upgraded `candidate_selector` (`H21`).
