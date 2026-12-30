from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def clean_auxiliary_table(
    df: pd.DataFrame,
    table_name: str,
    start_col: Optional[str] = None,
    end_col: Optional[str] = None,
    id_col: str = "USUBJID",
    landmark_day: float = 99.0,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]]]:
    cleaned = df.copy()
    review_queue: List[Dict[str, Any]] = []
    audit_log: List[Dict[str, Any]] = []

    day_cols = [col for col in cleaned.columns if "DAY" in col.upper()]
    for col in day_cols:
        non_null = cleaned[col].dropna()
        if non_null.empty:
            continue
        numeric = pd.to_numeric(non_null, errors="coerce")
        if numeric.isna().any():
            raise ValueError(f"{table_name}: non-numeric values in day column {col}")
        vals = numeric.to_numpy(dtype=np.float64)
        if np.any(vals > landmark_day):
            bad_cnt = int(np.sum(vals > landmark_day))
            raise ValueError(
                f"{table_name}: {bad_cnt} value(s) exceed landmark day {landmark_day} in {col}"
            )

    if start_col and end_col and start_col in cleaned.columns and end_col in cleaned.columns:
        st_num = pd.to_numeric(cleaned[start_col], errors="coerce")
        en_num = pd.to_numeric(cleaned[end_col], errors="coerce")
        inv_mask = st_num.notna() & en_num.notna() & (en_num < st_num)
        inv_count = int(inv_mask.sum())
        if inv_count > 0:
            cleaned.loc[inv_mask, end_col] = np.nan
            review_queue.append(
                {
                    "table": table_name,
                    "rule_id": "inverted_date_range",
                    "columns": f"{start_col},{end_col}",
                    "affected_rows": inv_count,
                    "action": f"set_{end_col}_to_nan_preserved_{start_col}",
                }
            )
            audit_log.append(
                {
                    "table": table_name,
                    "rule_id": "inverted_date_range",
                    "affected_rows": inv_count,
                    "reversible": True,
                    "reason": f"{end_col} earlier than {start_col}; no abs() applied",
                }
            )

    sort_cols = [c for c in (id_col, start_col, end_col) if c and c in cleaned.columns]
    if not sort_cols:
        sort_cols = [c for c in ([id_col] + day_cols) if c in cleaned.columns]
    if sort_cols:
        cleaned = cleaned.sort_values(sort_cols, kind="mergesort", na_position="last").reset_index(drop=True)

    return cleaned, review_queue, audit_log
