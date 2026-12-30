from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd


AUX_TABLES = (
    "ECG.csv",
    "ECOG.csv",
    "PriorMED.csv",
    "PriorRAD.csv",
    "PriorSUR.csv",
    "QS1.csv",
    "QS2.csv",
    "VS.csv",
)


@dataclass(frozen=True)
class DataContractReport:
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


def _check_day_columns(
    df: pd.DataFrame,
    landmark_day: float,
    exclude_cols: Set[str],
    prefix: str,
    errors: List[str],
) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        if col in exclude_cols or "DAY" not in col.upper():
            continue
        raw = df[col].dropna()
        if raw.empty:
            stats[col] = {"count": 0, "min": None, "max": None, "violations": 0}
            continue
        numeric = pd.to_numeric(raw, errors="coerce")
        non_numeric = int(numeric.isna().sum())
        if non_numeric > 0:
            errors.append(f"{prefix}: day column {col} has {non_numeric} non-numeric value(s)")
            continue
        vals = numeric.to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            errors.append(f"{prefix}: day column {col} has non-finite value(s)")
            continue
        violations = int(np.sum(vals > landmark_day))
        stats[col] = {
            "count": int(vals.size),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "violations": violations,
        }
        if violations > 0:
            errors.append(
                f"{prefix}: day column {col} has {violations} value(s) > landmark day {landmark_day}"
            )
    return stats


def _check_ids(
    df: pd.DataFrame,
    id_col: str,
    prefix: str,
    errors: List[str],
    require_unique: bool,
) -> Optional[Set[str]]:
    if id_col not in df.columns:
        errors.append(f"{prefix}: missing ID column {id_col}")
        return None
    null_count = int(df[id_col].isna().sum())
    if null_count > 0:
        errors.append(f"{prefix}: ID column {id_col} contains {null_count} null value(s)")
    non_null = df[id_col].dropna().astype(str)
    if require_unique:
        dup_count = int(non_null.duplicated().sum())
        if dup_count > 0:
            errors.append(f"{prefix}: ID column {id_col} contains {dup_count} duplicate value(s)")
    return set(non_null.tolist())


def _check_domain_column(
    df: pd.DataFrame,
    domain_col: str,
    allowed_domains: Sequence[int],
    prefix: str,
    errors: List[str],
) -> None:
    if domain_col not in df.columns:
        errors.append(f"{prefix}: missing domain column {domain_col}")
        return
    null_count = int(df[domain_col].isna().sum())
    if null_count > 0:
        errors.append(f"{prefix}: domain column {domain_col} contains {null_count} null value(s)")
    non_null = df[domain_col].dropna()
    if non_null.empty:
        return
    numeric = pd.to_numeric(non_null, errors="coerce")
    if numeric.isna().any():
        errors.append(f"{prefix}: domain column {domain_col} contains non-numeric value(s)")
        return
    allowed_set = set(int(d) for d in allowed_domains)
    invalid = [v for v in numeric.to_numpy(dtype=float) if not (np.isfinite(v) and v.is_integer() and int(v) in allowed_set)]
    if invalid:
        errors.append(
            f"{prefix}: domain column {domain_col} has invalid domain value(s): {sorted(set(invalid))[:5]}"
        )


def validate_main_tables(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    id_col: str = "USUBJID",
    domain_col: str = "STUDYTYPE",
    event_col: str = "PROGRESS",
    time_col: str = "PROGRESSDAY",
    landmark_day: float = 99.0,
    allowed_domains: Sequence[int] = (1, 2),
) -> DataContractReport:
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {}

    train_ids = _check_ids(train_df, id_col, "train", errors, require_unique=True)
    _check_domain_column(train_df, domain_col, allowed_domains, "train", errors)

    if event_col not in train_df.columns:
        errors.append(f"train: missing event column {event_col}")
    else:
        raw_ev = train_df[event_col]
        if raw_ev.isna().any():
            errors.append(f"train: event column {event_col} contains null value(s)")
        else:
            ev_num = pd.to_numeric(raw_ev, errors="coerce")
            if ev_num.isna().any():
                errors.append(f"train: event column {event_col} contains non-numeric value(s)")
            else:
                ev_vals = ev_num.to_numpy(dtype=float)
                if not np.all((ev_vals == 0.0) | (ev_vals == 1.0)):
                    errors.append(f"train: event column {event_col} must contain only 0 or 1")
                else:
                    details["train_events"] = int(np.sum(ev_vals == 1.0))
                    details["train_censored"] = int(np.sum(ev_vals == 0.0))

    if time_col not in train_df.columns:
        errors.append(f"train: missing time column {time_col}")
    else:
        raw_t = train_df[time_col]
        if raw_t.isna().any():
            errors.append(f"train: time column {time_col} contains null value(s)")
        else:
            t_num = pd.to_numeric(raw_t, errors="coerce")
            if t_num.isna().any():
                errors.append(f"train: time column {time_col} contains non-numeric value(s)")
            else:
                t_vals = t_num.to_numpy(dtype=float)
                if not np.all(np.isfinite(t_vals)):
                    errors.append(f"train: time column {time_col} contains non-finite value(s)")
                elif not np.all(t_vals > landmark_day):
                    bad_count = int(np.sum(t_vals <= landmark_day))
                    errors.append(
                        f"train: time column {time_col} has {bad_count} value(s) <= landmark day {landmark_day}"
                    )
                else:
                    details["train_time_min"] = float(np.min(t_vals))
                    details["train_time_max"] = float(np.max(t_vals))

    details["train_day_stats"] = _check_day_columns(
        train_df,
        landmark_day=landmark_day,
        exclude_cols={time_col},
        prefix="train",
        errors=errors,
    )

    if test_df is not None:
        test_ids = _check_ids(test_df, id_col, "test", errors, require_unique=True)
        _check_domain_column(test_df, domain_col, allowed_domains, "test", errors)
        if train_ids is not None and test_ids is not None:
            overlap = sorted(train_ids & test_ids)
            if overlap:
                errors.append(
                    f"train/test ID overlap detected: {len(overlap)} shared ID(s)"
                )
        for target_col in (event_col, time_col):
            if target_col in test_df.columns:
                errors.append(f"test: forbidden target column {target_col} present")
        details["test_day_stats"] = _check_day_columns(
            test_df,
            landmark_day=landmark_day,
            exclude_cols=set(),
            prefix="test",
            errors=errors,
        )

    return DataContractReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        details=details,
    )


def validate_aux_table(
    aux_df: pd.DataFrame,
    table_name: str,
    valid_ids: Optional[Iterable[str]] = None,
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> DataContractReport:
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"rows": int(len(aux_df))}

    ids = _check_ids(aux_df, id_col, table_name, errors, require_unique=False)
    if aux_df.empty:
        warnings.append(f"{table_name}: table is empty")
        return DataContractReport(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            details=details,
        )

    if valid_ids is not None and ids is not None:
        valid_set = {str(x) for x in valid_ids}
        unknown_ids = ids - valid_set
        if unknown_ids:
            warnings.append(
                f"{table_name}: {len(unknown_ids)} ID(s) not present in main table"
            )

    details["day_stats"] = _check_day_columns(
        aux_df,
        landmark_day=landmark_day,
        exclude_cols=set(),
        prefix=table_name,
        errors=errors,
    )
    return DataContractReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        details=details,
    )


def validate_aux_directory(
    aux_dir: Union[str, Path],
    expected_tables: Sequence[str] = AUX_TABLES,
    valid_ids: Optional[Iterable[str]] = None,
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> DataContractReport:
    root = Path(aux_dir)
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"tables": {}}

    if not root.is_dir():
        return DataContractReport(
            is_valid=False,
            errors=[f"auxiliary directory not found: {root}"],
            warnings=warnings,
            details=details,
        )

    for table_name in expected_tables:
        table_path = root / table_name
        if not table_path.is_file():
            errors.append(f"{table_name}: required file missing from {root}")
            continue
        try:
            df = pd.read_csv(table_path)
        except Exception as exc:
            errors.append(f"{table_name}: failed to read CSV: {exc}")
            continue
        report = validate_aux_table(
            aux_df=df,
            table_name=table_name,
            valid_ids=valid_ids,
            id_col=id_col,
            landmark_day=landmark_day,
        )
        errors.extend(report.errors)
        warnings.extend(report.warnings)
        details["tables"][table_name] = report.details

    return DataContractReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        details=details,
    )


def validate_merged_table(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    id_col: str = "USUBJID",
) -> DataContractReport:
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {
        "rows_before": int(len(before_df)),
        "rows_after": int(len(after_df)),
    }

    if len(before_df) != len(after_df):
        errors.append(
            f"merge changed row count: before={len(before_df)}, after={len(after_df)}"
        )

    before_ids = _check_ids(before_df, id_col, "before_merge", errors, require_unique=True)
    after_ids = _check_ids(after_df, id_col, "after_merge", errors, require_unique=True)
    if before_ids is not None and after_ids is not None and before_ids != after_ids:
        errors.append("merge changed the set of patient IDs")

    return DataContractReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        details=details,
    )


def validate_feature_columns(
    feature_cols: Sequence[str],
    id_col: str = "USUBJID",
    domain_col: str = "STUDYTYPE",
    target_cols: Sequence[str] = ("PROGRESS", "PROGRESSDAY"),
) -> DataContractReport:
    forbidden = {id_col, domain_col} | set(target_cols)
    leaked = [col for col in feature_cols if col in forbidden]
    errors: List[str] = []
    if leaked:
        errors.append(f"forbidden column(s) found in feature matrix: {leaked}")
    return DataContractReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=[],
        details={"n_features": len(feature_cols), "leaked": leaked},
    )
