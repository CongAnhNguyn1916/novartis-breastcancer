# Novartis Breast Cancer Survival Pipeline

A modular, offline-reproducible survival modeling pipeline for right-censored progression risk ranking after landmark day 99 (`PROGRESS`, `PROGRESSDAY`). It combines leakage-safe clinical feature engineering, multiple survival model families, domain-routed rank ensembling, proxy covariate-shift stress testing, and approval-gated Kaggle submission governance.

## System Architecture

```mermaid
flowchart TD
    A["Clinical and Longitudinal Tables (train.csv + 8 Aux CSVs)"] --> B["Data Contracts and Cleaning (Day 99 Cutoff, ID and Merge Invariants)"]
    B --> C["Feature Pipeline (Schema Encoding, Sorted Longitudinal and Prior Therapy)"]
    C --> D["Locked Stratified Splits (event x time quartiles)"]
    D --> E["V5 Survival Model Zoo (Smooth C-Index, XGB Cox, LGBM Cox, CatBoost Cox, Log-Normal AFT, Cox L2, RSF)"]
    E --> F["V5 Registry Expert (Multi-View Full + Compact + Plus Oncology + Smooth C-Index)"]
    E --> G["V5 Trial Expert (Domain-Invariant Views + Transductive Covariate-Shift Weighting)"]
    F --> H["Domain Router and Within-Domain Rank Normalization"]
    G --> H
    H --> I["Offline Notebook and Submission Governance (Quota, Runtime, Schema, Approval)"]
```

## Use Cases

```mermaid
flowchart LR
    eng["ML Engineer"]
    rev["Reviewer"]
    off["Offline Runtime"]

    uc1["Audit Tables and Enforce Data Contracts"]
    uc2["Run Controlled CV and Feature Ablations"]
    uc3["Evaluate Stress Suites and Nested CV"]
    uc4["Generate and Run Offline Inference Notebook"]
    uc5["Select Candidates and Gate Submissions"]

    eng --> uc1
    eng --> uc2
    eng --> uc3
    eng --> uc4
    off --> uc4
    rev --> uc5
    eng --> uc5
```

## Inference & Submission Gate Sequence

```mermaid
sequenceDiagram
    participant R as DomainRouter
    participant V as SubmissionValidator
    participant T as RuntimeChecker
    participant Q as QuotaChecker
    participant M as SubmissionManager

    R->>V: Predictions CSV (per-domain normalized risk)
    V->>M: Schema, unique ID, completeness, finite checks
    T->>M: Elapsed runtime check (7h target, 9h max)
    Q->>M: Daily CLI quota status (unknown blocks auto-submit)
    M->>M: Require explicit approval and approver before submit
```

## System Specification

### Functional Specification

| Capability | Module(s) | Description |
|---|---|---|
| Data Contracts & Cleaning | `src/data/contracts.py`, `src/data/clean.py`, `scripts/audit_tables.py` | Enforces unique patient keys, disjoint train/test IDs, `STUDYTYPE` domain validity, `day <= 99` landmark bound, many-to-one merge invariants, and non-destructive flagging of inverted date intervals (`end < start`). |
| Clinical Feature Engineering | `src/features/schema.py`, `longitudinal.py`, `prior_therapy.py`, `history.py`, `clinical_views.py`, `pipeline.py` | Separates `__unknown__` and `__missing__` tokens on train fold only; builds shuffle-invariant sorted daily aggregations (`VS`, `ECOG`, `ECG`, `QS1`/`QS2`), valid-duration prior therapy counts, `MH*` hierarchy controls, and V5 multi-view oncology panels (`v1_full`, `compact`, domain-invariant `plus_oncology`). |
| Survival Model Zoo | `src/models/baseline.py`, `cox_ridge.py`, `smooth_cindex.py`, `xgb_cox.py`, `lgbm_cox.py`, `catboost_cox.py`, `xgb_aft.py`, `survival_forest.py` | Implements legacy Ridge baseline, Breslow Cox L2, direct smooth pairwise logistic Harrell C-index L2, gradient-boosted Cox (`xgboost`, `lightgbm`, `catboost`, or offline fallbacks), right-censored Log-Normal AFT (`xgboost` or SciPy fallback), and Nelson-Aalen random survival forest (`sksurv` or offline fallback). |
| Dual-Expert & Domain Alignment | `src/models/v5_experts.py`, `domain_shift.py`, `registry.py`, `trial.py`, `router.py`, `src/ensemble/blender.py` | Routes `STUDYTYPE=2` to `V5RegistryExpertModel` and `STUDYTYPE=1` to `V5TrialExpertModel` (with transductive missing-collapse screening and OOF covariate-shift importance weighting on hidden trial features); applies strict within-domain rank normalization. |
| Nested CV & Uncertainty | `src/validation/metrics.py`, `splits.py`, `cv.py`, `stress.py`, `bootstrap.py`, `src/ensemble/optimize.py` | Strict pre-cast `harrell_c_index`, domain-stratified scoring, immutable index-only `fixed_v2` splits, internal `60/20/20` holdout, inner 3-fold simplex weight search, missing-block/slice/noise stress tests, and paired within-fold OOF bootstrap. |
| External Data Gate | `configs/source_manifest.csv`, `src/data/external.py`, `src/data/environment.py` | Enforces `blocked_external` on unverified external cohorts until licensing and endpoint compatibility are confirmed; supports day-weighted environmental joins that reject future leakage. |
| Submission Governance | `kaggle_manager/*` | Checks Kaggle CLI quota (`unknown` blocks auto-submit), monitors 7h/9h runtime budgets, validates CSV schema against `sample_submission.csv`, ranks candidates by CV/stability/stress, and gates execution on explicit approval (`auto_submit: false`). |

### Technical & Operational Constraints

| Constraint | Value / Guarantee |
|---|---|
| Landmark Cutoff | All feature and auxiliary `*DAY` columns verified `<= 99.0` (negative historical days and `.5` fractions preserved). |
| Domain Isolation | `STUDYTYPE` excluded from `X`; ranking and blending execute independently within each domain. |
| Determinism | Splits store 0-based integer indices with SHA-256 dataset hashing (`experiments/private/splits/fixed_v2.json`). |
| Privacy Boundary | Raw CSVs, patient IDs, table audits, split files, and OOF arrays are gitignored under `experiments/private/`. |
| Runtime Budget | Offline CPU-only execution (`OMP_NUM_THREADS=2`); 7h internal target, 9h competition limit. |
| Portability & Testing | Data path resolved via `NOVARTIS_DATA_DIR` with relative fallback; 102 automated tests pass with zero warnings (integration tests skip cleanly when data is absent). |

## Repository Layout

```text
novartis/
├── configs/                        # Competition rules, feature schema, and external data manifest
│   ├── competition.yaml            # Quota limits, runtime budgets, and approval policy
│   ├── training.yaml               # Default CV folds, seeds, and baseline model settings
│   ├── feature_schema.yaml         # Categorical codebooks, sentinel values, and block prefixes
│   └── source_manifest.csv         # External dataset licensing and eligibility registry
├── kaggle_manager/                 # Submission safety, quota checks, and candidate selection
│   ├── candidate_selector.py       # Multi-role candidate ranking (CV, stability, stress, runtime)
│   ├── quota_checker.py            # Kaggle CLI daily quota parser (unknown blocks auto-submit)
│   ├── runtime_checker.py          # Elapsed runtime tracker against 7h target / 9h limit
│   ├── submission_manager.py       # Approval-gated submission orchestrator and audit logger
│   └── submission_validator.py     # Schema, ID uniqueness/completeness, and finite value checks
├── src/                            # Core survival modeling, feature, and validation library
│   ├── data/                       # Data contracts, non-destructive cleaning, and governance
│   │   ├── cbioportal.py           # Open cBioPortal REST clinical fetcher and multi-cohort harmonizer
│   │   ├── clean.py                # Standardized auxiliary cleaner and inverted-date flagging
│   │   ├── contracts.py            # Day <= 99 landmark, key, domain, and merge validators
│   │   ├── environment.py          # Day-weighted environmental linkage with future-leakage block
│   │   ├── external.py             # External cohort eligibility gate and schema mapping checks
│   │   └── paths.py                # Portable NOVARTIS_DATA_DIR resolver and SHA-256 dataset hash
│   ├── features/                   # Leakage-safe clinical and longitudinal feature extractors
│   │   ├── clinical_views.py       # V5 multi-view oncology panels (full, compact, domain-invariant plus)
│   │   ├── history.py              # Medical history hierarchy selector and rare-code fold audit
│   │   ├── interactions.py         # Clinical interaction terms across history, ECOG, prior therapy, and exposure
│   │   ├── longitudinal.py         # Shuffle-invariant sorted daily aggregations (VS, ECOG, ECG, QS)
│   │   ├── pipeline.py             # Modular V2 block builder and numeric preprocessor
│   │   ├── prior_therapy.py        # Categorical counts and valid durations (PriorMED/RAD/SUR)
│   │   └── schema.py               # Train-fold categorical encoder (__unknown__, __missing__, __other__)
│   ├── models/                     # Survival estimators, dual experts, and domain routing
│   │   ├── baseline.py             # Legacy Ridge survival proxy baseline
│   │   ├── catboost_cox.py         # CatBoost Cox wrapper with smooth C-index offline fallback
│   │   ├── cox_ridge.py            # Exact Breslow partial-likelihood Cox L2 (L-BFGS-B)
│   │   ├── domain_shift.py         # Transductive STUDYTYPE=1 shift screening and OOF importance weights
│   │   ├── external_transfer.py    # Out-of-domain ExternalPrognosticPrior meta-feature transfer
│   │   ├── lgbm_cox.py             # LightGBM custom Breslow Cox booster with subsampled tree fallback
│   │   ├── smooth_cindex.py        # Direct smooth pairwise logistic Harrell C-index L2 optimizer
│   │   ├── xgb_cox.py              # Gradient-boosted Cox trees (xgboost or offline fallback)
│   │   ├── xgb_aft.py              # Right-censored Log-Normal AFT (xgboost or SciPy fallback)
│   │   ├── survival_forest.py      # Nelson-Aalen random survival forest (sksurv or offline fallback)
│   │   ├── registry.py             # V3 RegistryExpertModel (GB Cox + Log-Normal AFT + Cox L2)
│   │   ├── trial.py                # V3 RobustExpertModel (RSF + missingness-augmented Cox L2)
│   │   ├── v5_experts.py           # V5RegistryExpertModel and transductive V5TrialExpertModel
│   │   └── router.py               # Per-domain inference router with shared-model rollback
│   ├── ensemble/                   # Rank blending and simplex weight optimization
│   │   ├── blender.py              # Global and strictly within-domain percentile rank blenders
│   │   └── optimize.py             # Inner-CV simplex grid search and Spearman correlation matrix
│   ├── validation/                 # Survival metrics, immutable splits, stress, and bootstrap
│   │   ├── metrics.py              # Strict pre-cast Harrell C-index and domain-stratified scorer
│   │   ├── splits.py               # Immutable index-only fixed_v2 and 60/20/20 holdout splits
│   │   ├── cv.py                   # Repeated CV and leak-free inner/outer nested CV runners
│   │   ├── stress.py               # Missing-block, covariate-slice, and Gaussian noise stress suite
│   │   └── bootstrap.py            # Conditional within-fold paired OOF bootstrap confidence intervals
│   └── tracking/                   # Structured experiment logging
│       └── registry.py             # ExperimentTracker writing public summaries and private OOF/folds
├── scripts/                        # Reproducible CLI entrypoints
│   ├── audit_tables.py             # 9-table / 338-column / 97-MH inventory audit
│   ├── build_collection_notebook.py # Generator for notebooks/01_Kaggle_Data_Collection.ipynb
│   ├── build_notebook.py           # Programmatic generator for notebooks/Novartis.ipynb
│   ├── collect_kaggle_external_data.py # Builds ready-to-upload Kaggle Dataset ZIP (10,135 BRCA patients)
│   ├── run_a0_a4_experiments.py    # 60/20/20 holdout A0-A4, external cohort, and WHO E0-E3 benchmark runner
│   ├── run_experiment.py           # Single-model CV, block ablation, and stress runner
│   ├── run_nested_benchmark.py     # Full nested CV, bootstrap, dual-expert, and extra-seed suite
│   └── run_v5_benchmark.py         # V5 30-fold, protocol-shift stress, and 60/20/20 holdout benchmark
├── notebooks/                      # Cloud collector and offline Kaggle inference artifacts
│   ├── 01_Kaggle_Data_Collection.ipynb # Cloud collector pulling cBioPortal cohorts onto Kaggle Datasets
│   └── Novartis.ipynb              # 100% standalone V5 offline CPU notebook (auto-attaches external priors)
├── experiments/                    # Tracked experiment metadata (private/ is gitignored)
│   ├── cv_results.csv              # Summary table of cross-validation runs
│   ├── leaderboard.csv             # Public/private leaderboard tracking log
│   ├── registry.json               # Full structured experiment registry
│   └── submission_history.csv      # Approval and submission audit trail
└── tests/                          # 102 unit, determinism, and integration tests
```

## Quickstart

```bash
export NOVARTIS_DATA_DIR=/path/to/novartis-breastcancer

PYTHONPATH=. pytest -v tests
python scripts/audit_tables.py
python scripts/build_notebook.py
python scripts/run_nested_benchmark.py
```

Run a single experiment with proxy stress evaluation on the locked `fixed_v2` splits:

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

## Benchmark Results

Evaluated on `fixed_v2` (`event_x_4_time_bins`, 5 folds x seeds `17, 43, 71`) using `harrell_c_index_breslow_v1` with `STUDYTYPE` excluded from `X`. Because `train.csv` contains only `STUDYTYPE=2`, `c_trial` and `official_score` are `null`.

### Baseline vs Breslow Cox L2

| run_id | model | alpha/l2 | feature_set | n_features | c_registry | std (ddof=0) | runtime_sec |
|---|---|---:|---|---:|---:|---:|---:|
| `V2-H03-ridge-main` | `ridge_baseline` | 10.0 | `main` | 291 | 0.582763 | 0.030106 | 1.3154 |
| `V2-H03-ridge-aux` | `ridge_baseline` | 10.0 | `main_plus_aux` | 439 | 0.581994 | 0.024052 | 1.7567 |
| `V2-H10-cox-l2-0p1` | `cox_l2` | 0.1 | `main` | 291 | 0.591599 | 0.038780 | 1.8313 |
| `V2-H10-cox-l2-1p0` | `cox_l2` | 1.0 | `main` | 291 | 0.589482 | 0.039905 | 1.4343 |
| `V2-H10-cox-l2-10p0` | `cox_l2` | 10.0 | `main` | 291 | 0.580967 | 0.034815 | 0.9994 |
| `V2-H10-cox-l2-100p0` | `cox_l2` | 100.0 | `main` | 291 | 0.576049 | 0.031784 | 1.0275 |

### Feature Block Ablation (`cox_l2`, Schema-Aware Preprocessor)

Paired fold deltas computed against `V2-H06-cox-main-schema` across 15 folds.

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

### Model Zoo & Covariate-Shift Stress (`main,ecog,prior-ae`, 252 features)

Stress evaluated on seed 17 (5 folds): missing-block masking (`ecog`, `prior`), 20% random drop, and continuous Gaussian noise (`sigma = 0.15, 0.30`). Offline CPU fallback backends are recorded explicitly where optional libraries (`xgboost`, `sksurv`) are absent.

| run_id | model | backend | c_registry | std | stress_mean_c | worst_drop | runtime_sec |
|---|---|---|---:|---:|---:|---:|---:|
| `V2-H11-gbcox-selected` | `xgb_cox` | `sklearn_gb_cox_fallback` | **0.635115** | 0.032380 | **0.625430** | 0.032614 | 27.5214 |
| `V2-H12-aft-selected-1p0` | `xgb_aft` | `scipy_lognormal_aft_fallback` | 0.627268 | 0.038791 | 0.618031 | 0.032252 | 5.7119 |
| `V2-H14-cox-selected-stress` | `cox_l2` | `scipy_cox_breslow_l2` (legacy label: `cox_l2`) | 0.626222 | 0.041532 | 0.616426 | 0.030888 | 6.2301 |
| `V2-H12-aft-selected-0p5` | `xgb_aft` | `scipy_lognormal_aft_fallback` | 0.625418 | 0.039600 | 0.615538 | 0.030262 | 8.0319 |
| `V2-H13-rsf-selected` | `rsf` | `nelson_aalen_forest_fallback` | 0.623536 | **0.026644** | 0.619702 | **0.023184** | 27.9661 |

### Nested CV & Paired OOF Bootstrap (`fixed_v2`)

| model / blend | c_registry_mean | std (ddof=0) |
|---|---:|---:|
| `gbcox` (single) | 0.635115 | 0.032380 |
| `aft` (single) | 0.627268 | 0.038791 |
| `rsf` (single, 60 trees) | 0.623404 | 0.026021 |
| `equal_blend` (`gbcox + aft + rsf`) | **0.637193** | 0.033595 |
| `nested_opt_blend` (inner 3-fold simplex) | 0.635233 | 0.035280 |

Conditional within-fold paired OOF bootstrap (250 resamples):
- `equal_blend` vs `gbcox`: `mean_diff = +0.001932`, 95% CI `[-0.003015, +0.006592]`, `P(diff > 0) = 0.748`.
- `nested_opt_blend` vs `gbcox`: `mean_diff = +0.000022`, 95% CI `[-0.004816, +0.004426]`, `P(diff > 0) = 0.500`.

### Dual-Expert Stress & Held-Out Seeds (`101, 211, 307`)

| expert / blend | composition | fixed_v2 (15f) | std | stress base (s17) | stress mean | worst_drop | seeds 101/211/307 | std |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `RegistryExpertModel` | `0.5 gbcox + 0.3 aft + 0.2 cox_l2` | **0.639119** | 0.037682 | **0.641675** | **0.630633** | 0.031563 | **0.641004** | **0.023139** |
| `equal_blend` | `gbcox + aft + rsf` | 0.637193 | 0.033595 | — | — | — | 0.638148 | 0.024468 |
| `gbcox` | single | 0.635115 | 0.032380 | — | — | — | 0.636166 | 0.025643 |
| `RobustExpertModel` | `0.6 rsf + 0.4 cox_l2` (15% missing aug) | 0.633703 | 0.032647 | 0.636531 | 0.628139 | **0.025089** | 0.634443 | 0.023256 |
| `aft` | single | 0.627268 | 0.038791 | — | — | — | 0.627410 | 0.020878 |
| `cox_l2` | single | 0.626222 | 0.041532 | — | — | — | 0.626191 | 0.021328 |
| `rsf` | single | 0.623404 | 0.026021 | — | — | — | 0.623779 | 0.027099 |

### Internal 60/20/20 Holdout Ablation (A0–A4)

Evaluated on `internal_holdout_60_20_20_seed_17` (`train = 687` / `363` events, `val = 229` / `121` events, `test = 230` / `122` events; inner 5-fold CV on train only, test partition locked until single winner unlock). Rare medical history preservation retained all `12` `MH*` columns with `<= 10` positive patients.

| experiment | n_features | cox_train_cv | cox_val_c | gbcox_train_cv | gbcox_val_c |
|---|---:|---:|---:|---:|---:|
| `A0_core` | 23 | 0.629311 | 0.600298 | 0.626499 | 0.615222 |
| `A1_core_mh` | 120 | 0.608449 | 0.578791 | 0.619238 | 0.615013 |
| `A2_core_long` | 139 | 0.601371 | 0.587787 | 0.584641 | 0.601162 |
| `A3_selected` | 252 | 0.624268 | 0.604349 | **0.641099** | 0.632231 |
| `A3_interact` | 256 | 0.621640 | 0.599940 | 0.638965 | **0.633691** |
| `A4_proc_miss` | 260 | 0.620938 | **0.604826** | 0.641228 | 0.624337 |

Backends executed: `scipy_cox_breslow_l2` (Cox L2) and `sklearn_gb_cox_fallback` (GB Cox).

Single unlocked frozen winner (`A3_selected`, `gbcox`, backend `sklearn_gb_cox_fallback`):
- `train_cv_mean = 0.641099`, `val_c_registry = 0.632231`, `holdout_test_c_registry = 0.608469` (`is_internal_holdout: true`, `c_trial: null`, `official_score: null`).
- Note: These 230 patients participated in earlier `fixed_v2` CV development, so this partition serves as an internal consistency check rather than a fully untouched external test set.

### External Reference Pack & WHO Linkage Fixture

Audited local staging pack (`Novartis_Data_Pack`, outside Git): `is_valid: true`, `n_files = 10`, `breast_cancer_rows = 6,787`, `who_rows = 55,214`, `total_rows = 62,001`, `uci15_duplicates_verified: true`, `mismatches = []`. All external cohorts have `allow_naive_merge_with_novartis: false` because their endpoints (`RFS`, `OS`, diagnosis) differ from Novartis `PROGRESS`/`PROGRESSDAY`.

Standalone `60/20/20` benchmarks (endpoint-isolated `RFS` cohorts, GB Cox backend `sklearn_gb_cox_fallback`):

| cohort | endpoint | split (train/val/test) | cox_val_c | cox_test_c | gbcox_val_c | gbcox_test_c |
|---|---|---|---:|---:|---:|---:|
| `gbsg_rfs` | `RFS` | `411 / 137 / 138` | 0.622124 | 0.698413 | 0.661421 | 0.732466 |
| `rotterdam_rfs` | `RFS` | `1788 / 597 / 597` | 0.672625 | 0.688222 | 0.685562 | 0.695740 |

Synthetic `WHO.xlsx` partial-interval linkage fixture (`status: synthetic_who_linkage_verified`, 6 regions, `novartis_env_status: blocked_missing_geo_time_keys`):

| configuration | train_cv_mean | val_c |
|---|---:|---:|
| `E0_base` | 0.611118 | 0.679325 |
| `E1_presence_flag` | 0.684100 | 0.681435 |
| `E2_pm25` | 0.646822 | 0.757384 |
| `E3_interaction` | 0.650135 | 0.770042 |

`delta_E2_minus_E0_val = +0.078059` (synthetic linkage test only; Novartis patient records lack residence geography and calendar years required to join WHO air quality windows).

### V5 Multi-View & Transductive Domain-Aligned Benchmark

V5 combines multi-view oncology panels (`v1_full` 252 features, `compact_core` 42 features, and domain-invariant `plus_oncology` 71 features excluding all 69 ATC-shifted `CMATC_*` and `SAESOC_*/CTCSOC_*` columns while restoring `SAECOUNT`, `CTCCOUNT`, `AEACNRIB`, `CMCOUNT`, `VS_PULSE_PRESSURE_mean`, `VS_SYSBP_mean`, `VS_WEIGHT_rel_change`, `QS1/QS2`, and `ECG`), direct smooth pairwise logistic Harrell C-index optimization (`SmoothCIndexModel`), multi-family GBDT Cox/AFT (`XGBoost`, `LightGBM`, `CatBoost` with offline CPU fallbacks), and transductive `STUDYTYPE=1` missing-collapse screening + OOF covariate-shift importance weighting.

| model | fixed_v2 (15f) | std | delta vs V3 | seeds 101/211/307 | std | holdout val (20%) | holdout test (20%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V5RegistryExpertModel` (`STUDYTYPE=2`) | **0.648359** | 0.035592 | **+0.009240** | **0.649061** | 0.025659 | **0.637176** | **0.620533** |
| `V5TrialExpertModel` (`STUDYTYPE=1`) | **0.646786** | 0.034661 | **+0.013083** | **0.648096** | 0.026501 | — | — |
| `RegistryExpertModel` (V3 baseline) | 0.639119 | 0.037682 | +0.000000 | 0.641004 | 0.023139 | 0.626452 | 0.611124 |
| `RobustExpertModel` (V3 baseline) | 0.633703 | 0.032647 | +0.000000 | 0.634443 | 0.023256 | — | — |

Simulated `STUDYTYPE=1` protocol-shift stress suite on seed 17 (all `CMATC_*` zeroed, `SAESOC_*/CTCSOC_*` and `ECG` masked to `NaN`, 20% random `VS/QS/ECG` missingness):
- V3 `RobustExpertModel`: `0.634508`
- `V5TrialExpertModel` (static domain-invariant): **`0.648105`** (`+0.013597`)
- `V5TrialExpertModel` (transductive screening + importance weighting): **`0.647413`** (`+0.012904`)

### Kaggle Public Leaderboard Tracking

| submission_id | pipeline | kaggle_cv_s17 | public_lb (35%) | runtime_sec | notes |
|---|---|---:|---:|---:|---|
| `V3-kaggle-v1-baseline` | V3 (`notebook99e9aadc47` v1) | 0.644233 | **0.69** | 8.90 | Native `xgboost` Cox+AFT (`STUDYTYPE=2`), `RSF+CoxL2` fallback (`STUDYTYPE=1`) |
| `V5-multiview-domain-aligned` | V5 (`notebooks/Novartis.ipynb`) | **0.653236** (local fallback + 10,135 external priors) | *pending* | ~25–50 (est.) | Multi-view + `SmoothCIndex` + `XGB/LGBM/CatBoost` + transductive `STUDYTYPE=1` IW + 8-cohort priors |

## External Data Governance & Kaggle Dataset Transfer

- `configs/source_manifest.csv` and `src/data/external.py` audit staged external reference datasets (`verified_local` and `verified_cbioportal_api`, `train_allowed=false`, `competition_allowed=false`, `endpoint_compatible=false`) and strictly block naive merging of incompatible endpoints (`OS`, `RFS`, `DFS`, diagnosis) into Novartis `PROGRESS`/`PROGRESSDAY`, while pending/non-commercial cohorts (`nci_seer_census`, `msk_chord`, `genie_bpc_brca`, `esme_mbc`) remain `blocked_external`.
- `scripts/collect_kaggle_external_data.py` and `notebooks/01_Kaggle_Data_Collection.ipynb` collect and harmonize **10,135** open clinical breast cancer survival records across 8 cohorts (`brca_tcga_pan_can_atlas_2018` PFS, `brca_mapk_hp_msk_2021` PFS, `brca_fuscc_2020` PFS, `brca_metabric` RFS, `breast_msk_2018` DFS, `rotterdam_tumor_bank` RFS, `gbsg_trial` RFS, `women_brca_cohort` RFS) into a 109 KB Kaggle Dataset bundle (`standardized_external_brca.csv`).
- Rather than merging incompatible survival endpoints into `PROGRESSDAY`, `ExternalPrognosticPrior` (`src/models/external_transfer.py`) trains out-of-domain survival rankers on the harmonized 9-feature clinical schema (**zero-shot Novartis C-index = `0.5558`** without seeing any Novartis labels) and injects `fe_ext_rfs_prior` and `fe_ext_multi_cohort_prior` automatically whenever the Kaggle Dataset is attached to `notebooks/Novartis.ipynb`.
- `src/data/environment.py` supports partial-interval day-weighted environmental exposure linkage with strict future-leakage blocking.
