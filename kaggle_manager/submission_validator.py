from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    row_count: int = 0
    expected_row_count: int = 0


def validate_submission(
    submission_path: Union[str, Path],
    sample_submission_path: Union[str, Path],
    id_col: Optional[str] = None,
    pred_col: Optional[str] = None,
    check_order: bool = False,
) -> ValidationResult:
    sub_path = Path(submission_path)
    sample_path = Path(sample_submission_path)
    errors: List[str] = []
    warnings: List[str] = []

    if not sample_path.exists():
        return ValidationResult(
            is_valid=False,
            errors=[f"sample submission not found: {sample_path}"],
        )
    if not sub_path.exists():
        return ValidationResult(
            is_valid=False,
            errors=[f"submission file not found: {sub_path}"],
        )

    try:
        sample_df = pd.read_csv(sample_path)
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            errors=[f"failed to read sample submission: {exc}"],
        )

    try:
        sub_df = pd.read_csv(sub_path)
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            errors=[f"failed to read submission file: {exc}"],
            expected_row_count=len(sample_df),
        )

    expected_cols = list(sample_df.columns)
    actual_cols = list(sub_df.columns)
    expected_rows = len(sample_df)
    actual_rows = len(sub_df)

    if len(expected_cols) < 2:
        return ValidationResult(
            is_valid=False,
            errors=["sample submission must contain at least 2 columns"],
            row_count=actual_rows,
            expected_row_count=expected_rows,
        )

    resolved_id_col = id_col or expected_cols[0]
    resolved_pred_col = pred_col or expected_cols[1]

    if actual_cols != expected_cols:
        errors.append(
            f"column mismatch: expected {expected_cols}, got {actual_cols}"
        )

    if resolved_id_col not in sub_df.columns:
        errors.append(f"missing ID column: {resolved_id_col}")
    elif resolved_id_col not in sample_df.columns:
        errors.append(f"missing ID column in sample submission: {resolved_id_col}")
    else:
        sub_ids = sub_df[resolved_id_col]
        sample_ids = sample_df[resolved_id_col]

        null_id_count = int(sub_ids.isna().sum())
        if null_id_count > 0:
            errors.append(f"submission contains {null_id_count} null ID(s)")

        sub_id_str = sub_ids.dropna().astype(str)
        sample_id_str = sample_ids.dropna().astype(str)

        dup_mask = sub_id_str.duplicated()
        dup_count = int(dup_mask.sum())
        if dup_count > 0:
            sample_dups = sorted(sub_id_str[dup_mask].unique().tolist())[:5]
            errors.append(
                f"submission contains {dup_count} duplicate ID(s): {sample_dups}"
            )

        sample_id_set = set(sample_id_str.tolist())
        sub_id_set = set(sub_id_str.tolist())
        missing_ids = sorted(sample_id_set - sub_id_set)
        extra_ids = sorted(sub_id_set - sample_id_set)

        if missing_ids:
            errors.append(
                f"submission missing {len(missing_ids)} ID(s): {missing_ids[:5]}"
            )
        if extra_ids:
            errors.append(
                f"submission has {len(extra_ids)} unexpected ID(s): {extra_ids[:5]}"
            )

        if actual_rows != expected_rows:
            errors.append(
                f"row count mismatch: expected {expected_rows}, got {actual_rows}"
            )

        if (
            not missing_ids
            and not extra_ids
            and dup_count == 0
            and null_id_count == 0
            and actual_rows == expected_rows
        ):
            if sub_ids.astype(str).tolist() != sample_ids.astype(str).tolist():
                if check_order:
                    errors.append("ID ordering does not match sample submission")
                else:
                    warnings.append("ID ordering differs from sample submission")

    if resolved_pred_col not in sub_df.columns:
        errors.append(f"missing prediction column: {resolved_pred_col}")
    else:
        raw_preds = sub_df[resolved_pred_col]
        numeric_preds = pd.to_numeric(raw_preds, errors="coerce")
        non_numeric_mask = raw_preds.notna() & numeric_preds.isna()
        non_numeric_count = int(non_numeric_mask.sum())
        if non_numeric_count > 0:
            errors.append(
                f"prediction column contains {non_numeric_count} non-numeric value(s)"
            )

        values = numeric_preds.to_numpy(dtype=float)
        nan_count = int(np.isnan(values).sum())
        inf_count = int(np.isinf(values).sum())
        if nan_count > 0:
            errors.append(f"prediction column contains {nan_count} NaN value(s)")
        if inf_count > 0:
            errors.append(
                f"prediction column contains {inf_count} infinite value(s)"
            )

        finite_values = values[np.isfinite(values)]
        if finite_values.size > 1 and np.allclose(finite_values, finite_values[0]):
            warnings.append("all finite predictions are constant")

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        row_count=actual_rows,
        expected_row_count=expected_rows,
    )
