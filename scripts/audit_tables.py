import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.contracts import AUX_TABLES
from src.data.paths import resolve_data_dir


def _infer_policy(table_name: str, col: str) -> str:
    if col == "USUBJID":
        return "key_excluded_from_X"
    if col == "STUDYTYPE":
        return "domain_metadata_excluded_from_X"
    if table_name == "train.csv" and col in ("PROGRESS", "PROGRESSDAY"):
        return "target_excluded_from_X"
    if "DAY" in col.upper():
        return "day_check_le_99"
    return "keep_raw_verify_dictionary"


def audit_tables(data_dir: Path, id_col: str = "USUBJID", landmark_day: float = 99.0) -> Dict[str, Any]:
    tables: List[tuple] = [("train.csv", data_dir / "train.csv")]
    for aux_name in AUX_TABLES:
        tables.append((f"train/{aux_name}", data_dir / "train" / aux_name))

    inventory_rows: List[Dict[str, Any]] = []
    table_summaries: List[Dict[str, Any]] = []
    mh_cols_count = 0

    for label, path in tables:
        if not path.is_file():
            raise FileNotFoundError(f"missing required table: {path}")
        df = pd.read_csv(path)
        n_rows = int(len(df))
        n_uniq_ids = int(df[id_col].nunique(dropna=True)) if id_col in df.columns else 0
        dup_rows = int(df.duplicated().sum())
        table_summaries.append(
            {
                "table": label,
                "rows": n_rows,
                "cols": int(df.shape[1]),
                "unique_ids": n_uniq_ids,
                "exact_duplicate_rows": dup_rows,
            }
        )
        for col in df.columns:
            if label == "train.csv" and col.startswith("MH"):
                mh_cols_count += 1
            s = df[col]
            n_miss = int(s.isna().sum())
            miss_pct = round((100.0 * n_miss / n_rows), 2) if n_rows > 0 else 0.0
            n_uniq = int(s.nunique(dropna=True))
            ids_with_val = int(df.loc[s.notna(), id_col].nunique()) if id_col in df.columns else 0
            bin_pos = None
            if n_uniq == 2 and pd.api.types.is_numeric_dtype(s):
                vals = set(s.dropna().unique().tolist())
                if vals.issubset({0, 1, 0.0, 1.0}):
                    bin_pos = int(df.loc[s == 1, id_col].nunique()) if id_col in df.columns else int((s == 1).sum())
            day_violations = 0
            if "DAY" in col.upper() and not (label == "train.csv" and col == "PROGRESSDAY"):
                num = pd.to_numeric(s.dropna(), errors="coerce")
                day_violations = int((num > landmark_day).sum())
            inventory_rows.append(
                {
                    "table": label,
                    "column": col,
                    "rows": n_rows,
                    "unique_ids_in_table": n_uniq_ids,
                    "nunique_non_na": n_uniq,
                    "missing_count": n_miss,
                    "missing_pct": miss_pct,
                    "ids_with_value": ids_with_val,
                    "binary_ids_eq_1": "" if bin_pos is None else bin_pos,
                    "day_gt_99_violations": day_violations,
                    "policy": _infer_policy(label, col),
                }
            )

    return {
        "n_tables": len(tables),
        "n_inventory_rows": len(inventory_rows),
        "n_mh_columns": mh_cols_count,
        "total_day_gt_99_violations": sum(r["day_gt_99_violations"] for r in inventory_rows),
        "total_exact_duplicate_rows": sum(t["exact_duplicate_rows"] for t in table_summaries),
        "tables": table_summaries,
        "inventory": inventory_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    result = audit_tables(data_dir)
    out_path = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT / "experiments" / "private" / "table_audit.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["inventory"]).to_csv(out_path, index=False)

    summary = {k: v for k, v in result.items() if k != "inventory"}
    summary["output_csv"] = str(out_path)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
