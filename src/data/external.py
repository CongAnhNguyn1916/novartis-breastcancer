import csv
import hashlib
import io
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from src.data.paths import resolve_config_path


REQUIRED_MAPPING_FIELDS = (
    "source",
    "table",
    "source_field",
    "canonical_field",
    "unit_in",
    "unit_out",
    "status",
)

UCI_MAIN_FILES = {
    "UCI14": ("breast-cancer.data", 0),
    "UCI15": ("breast-cancer-wisconsin.data", 0),
    "UCI16": ("wpbc.data", 0),
    "UCI17": ("wdbc.data", 0),
    "UCI451": ("dataR2.csv", 1),
}

EXTERNAL_COHORT_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "gbsg_rfs": {
        "file": "gbsg.csv",
        "endpoint_type": "RFS",
        "time_unit_raw": "days",
        "description": "German Breast Cancer Study Group recurrence-free survival",
        "novartis_pfs_compatible": False,
        "allow_naive_merge_with_novartis": False,
    },
    "rotterdam_rfs": {
        "file": "rotterdam.csv",
        "endpoint_type": "RFS",
        "time_unit_raw": "days",
        "description": "Rotterdam Tumor Bank recurrence-free survival",
        "novartis_pfs_compatible": False,
        "allow_naive_merge_with_novartis": False,
    },
    "rotterdam_os": {
        "file": "rotterdam.csv",
        "endpoint_type": "OS",
        "time_unit_raw": "days",
        "description": "Rotterdam Tumor Bank overall survival",
        "novartis_pfs_compatible": False,
        "allow_naive_merge_with_novartis": False,
    },
    "wpbc_recurrence": {
        "file": "UCI16.zip",
        "endpoint_type": "TTR",
        "time_unit_raw": "months",
        "description": "Wisconsin Prognostic Breast Cancer time to recurrence",
        "novartis_pfs_compatible": False,
        "allow_naive_merge_with_novartis": False,
    },
    "mastectomy_os": {
        "file": "mastectomy.csv",
        "endpoint_type": "OS",
        "time_unit_raw": "months",
        "description": "HSAUR post-mastectomy overall survival",
        "novartis_pfs_compatible": False,
        "allow_naive_merge_with_novartis": False,
    },
}

_CELL_COL_RE = re.compile(r"^([A-Z]+)")


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _load_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings: List[str] = []
    with zf.open("xl/sharedStrings.xml") as handle:
        for _, elem in ET.iterparse(handle, events=("end",)):
            if _strip_ns(elem.tag) == "si":
                parts: List[str] = []
                for child in elem.iter():
                    if _strip_ns(child.tag) == "t" and child.text is not None:
                        parts.append(child.text)
                strings.append("".join(parts))
                elem.clear()
    return strings


def read_xlsx_sheet_stdlib(
    xlsx_path: Union[str, Path],
    sheet_entry: str = "xl/worksheets/sheet1.xml",
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    path = Path(xlsx_path)
    with zipfile.ZipFile(path, "r") as zf:
        if sheet_entry not in zf.namelist():
            raise FileNotFoundError(f"{sheet_entry} not found in {path}")
        shared = _load_shared_strings(zf)

        header: Optional[List[str]] = None
        rows: List[List[Any]] = []
        n_cols = 0

        with zf.open(sheet_entry) as handle:
            for _, elem in ET.iterparse(handle, events=("end",)):
                if _strip_ns(elem.tag) != "row":
                    continue
                row_map: Dict[int, Any] = {}
                max_idx = -1
                for cell in elem:
                    if _strip_ns(cell.tag) != "c":
                        continue
                    ref = cell.attrib.get("r", "")
                    match = _CELL_COL_RE.match(ref)
                    if match:
                        col_idx = _col_letters_to_index(match.group(1))
                    else:
                        col_idx = max_idx + 1
                    if col_idx > max_idx:
                        max_idx = col_idx

                    cell_type = cell.attrib.get("t", "")
                    value: Any = None
                    if cell_type == "s":
                        v_elem = next((ch for ch in cell if _strip_ns(ch.tag) == "v"), None)
                        if v_elem is not None and v_elem.text is not None:
                            s_idx = int(v_elem.text)
                            value = shared[s_idx] if 0 <= s_idx < len(shared) else None
                    elif cell_type == "inlineStr":
                        parts = [
                            ch.text
                            for ch in cell.iter()
                            if _strip_ns(ch.tag) == "t" and ch.text is not None
                        ]
                        value = "".join(parts) if parts else None
                    elif cell_type in ("str", "b"):
                        v_elem = next((ch for ch in cell if _strip_ns(ch.tag) == "v"), None)
                        value = v_elem.text if v_elem is not None else None
                    else:
                        v_elem = next((ch for ch in cell if _strip_ns(ch.tag) == "v"), None)
                        if v_elem is not None and v_elem.text is not None:
                            raw_txt = v_elem.text.strip()
                            try:
                                value = float(raw_txt)
                            except ValueError:
                                value = raw_txt
                    row_map[col_idx] = value

                elem.clear()
                if header is None:
                    n_cols = max_idx + 1
                    header = [
                        str(row_map.get(i)) if row_map.get(i) is not None else f"col_{i}"
                        for i in range(n_cols)
                    ]
                    continue

                if max_idx + 1 > n_cols:
                    n_cols = max_idx + 1
                    while len(header) < n_cols:
                        header.append(f"col_{len(header)}")
                rows.append([row_map.get(i) for i in range(n_cols)])
                if max_rows is not None and len(rows) >= int(max_rows):
                    break

    if header is None:
        return pd.DataFrame()
    padded = [r + [None] * (len(header) - len(r)) for r in rows]
    return pd.DataFrame(padded, columns=header)


def audit_external_data_pack(pack_dir: Union[str, Path]) -> Dict[str, Any]:
    root = Path(pack_dir).resolve()
    inv_path = root / "inventory.csv"
    if not inv_path.is_file():
        raise FileNotFoundError(f"inventory.csv not found in {root}")
    inventory = pd.read_csv(inv_path)

    file_reports: List[Dict[str, Any]] = []
    breast_cancer_rows = 0
    who_rows = 0
    mismatches: List[str] = []
    uci15_dups_confirmed = False

    for _, inv_row in inventory.iterrows():
        fname = str(inv_row["file"])
        expected_rows = int(inv_row["rows_main_table"])
        expected_cols = int(inv_row["columns"])
        expected_sha = str(inv_row["sha256"])
        fpath = root / fname
        if not fpath.is_file():
            mismatches.append(f"{fname}: missing")
            continue

        raw_bytes = fpath.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_sha:
            mismatches.append(f"{fname}: sha256 mismatch")

        if fpath.suffix == ".zip":
            stem = fpath.stem
            inner_name, has_header = UCI_MAIN_FILES[stem]
            with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
                if zf.testzip() is not None:
                    mismatches.append(f"{fname}: corrupted zip")
                if stem == "UCI15":
                    with zipfile.ZipFile(root / "UCI16.zip", "r") as z16, zipfile.ZipFile(
                        root / "UCI17.zip", "r"
                    ) as z17:
                        dup_wpbc = zf.read("wpbc.data").splitlines() == z16.read("wpbc.data").splitlines()
                        dup_wdbc = zf.read("wdbc.data").splitlines() == z17.read("wdbc.data").splitlines()
                        uci15_dups_confirmed = bool(dup_wpbc and dup_wdbc)
                with zf.open(inner_name) as s:
                    df = pd.read_csv(s, header=0 if has_header else None, na_values=["?"])
            breast_cancer_rows += int(len(df))
        elif fpath.suffix == ".xlsx":
            df = read_xlsx_sheet_stdlib(fpath)
            who_rows += int(len(df))
        else:
            df = pd.read_csv(io.BytesIO(raw_bytes))
            breast_cancer_rows += int(len(df))

        actual_rows = int(len(df))
        actual_cols = int(df.shape[1])
        if actual_rows != expected_rows or actual_cols != expected_cols:
            mismatches.append(
                f"{fname}: shape mismatch expected=({expected_rows},{expected_cols}) actual=({actual_rows},{actual_cols})"
            )
        file_reports.append(
            {
                "file": fname,
                "rows": actual_rows,
                "cols": actual_cols,
                "sha256_match": actual_sha == expected_sha,
            }
        )

    return {
        "is_valid": len(mismatches) == 0,
        "mismatches": mismatches,
        "n_files": len(file_reports),
        "breast_cancer_rows": breast_cancer_rows,
        "who_rows": who_rows,
        "total_rows": breast_cancer_rows + who_rows,
        "uci15_duplicates_verified": uci15_dups_confirmed,
        "files": file_reports,
    }


def load_standardized_external_cohort(
    pack_dir: Union[str, Path],
    cohort_name: str,
) -> Dict[str, Any]:
    if cohort_name not in EXTERNAL_COHORT_TAXONOMY:
        raise ValueError(f"unsupported external cohort: {cohort_name}")
    meta = dict(EXTERNAL_COHORT_TAXONOMY[cohort_name])
    root = Path(pack_dir).resolve()
    fpath = root / meta["file"]
    if not fpath.is_file():
        raise FileNotFoundError(f"external cohort file not found: {fpath}")

    if cohort_name == "gbsg_rfs":
        raw = pd.read_csv(fpath)
        feat_cols = ["age", "meno", "size", "grade", "nodes", "pgr", "er", "hormon"]
        df = raw.loc[:, feat_cols].copy()
        df["TIME_DAYS"] = pd.to_numeric(raw["rfstime"], errors="coerce")
        df["EVENT"] = pd.to_numeric(raw["status"], errors="coerce").astype(int)
    elif cohort_name in ("rotterdam_rfs", "rotterdam_os"):
        raw = pd.read_csv(fpath)
        size_map = {"<=20": 0.0, "20-50": 1.0, ">50": 2.0}
        df = pd.DataFrame(
            {
                "year": pd.to_numeric(raw["year"], errors="coerce"),
                "age": pd.to_numeric(raw["age"], errors="coerce"),
                "meno": pd.to_numeric(raw["meno"], errors="coerce"),
                "size_cat": raw["size"].map(size_map),
                "grade": pd.to_numeric(raw["grade"], errors="coerce"),
                "nodes": pd.to_numeric(raw["nodes"], errors="coerce"),
                "pgr": pd.to_numeric(raw["pgr"], errors="coerce"),
                "er": pd.to_numeric(raw["er"], errors="coerce"),
                "hormon": pd.to_numeric(raw["hormon"], errors="coerce"),
                "chemo": pd.to_numeric(raw["chemo"], errors="coerce"),
            }
        )
        feat_cols = list(df.columns)
        if cohort_name == "rotterdam_rfs":
            df["TIME_DAYS"] = pd.to_numeric(raw["rtime"], errors="coerce")
            df["EVENT"] = pd.to_numeric(raw["recur"], errors="coerce").astype(int)
        else:
            df["TIME_DAYS"] = pd.to_numeric(raw["dtime"], errors="coerce")
            df["EVENT"] = pd.to_numeric(raw["death"], errors="coerce").astype(int)
    elif cohort_name == "wpbc_recurrence":
        with zipfile.ZipFile(fpath, "r") as zf:
            with zf.open("wpbc.data") as s:
                raw = pd.read_csv(s, header=None, na_values=["?"])
        event = (raw[1].astype(str).str.strip().str.upper() == "R").astype(int)
        time_days = pd.to_numeric(raw[2], errors="coerce") * 30.4375
        feat_df = raw.iloc[:, 3:].copy()
        feat_cols = [f"wpbc_f{i}" for i in range(feat_df.shape[1])]
        feat_df.columns = feat_cols
        df = feat_df.copy()
        df["TIME_DAYS"] = time_days
        df["EVENT"] = event
    else:
        raw = pd.read_csv(fpath)
        df = pd.DataFrame(
            {
                "metastized": (raw["metastized"].astype(str).str.strip().str.lower() == "yes").astype(float),
            }
        )
        feat_cols = ["metastized"]
        df["TIME_DAYS"] = pd.to_numeric(raw["time"], errors="coerce") * 30.4375
        df["EVENT"] = raw["event"].astype(bool).astype(int)

    df = df.dropna(subset=["TIME_DAYS", "EVENT"]).copy()
    df = df[df["TIME_DAYS"] > 0.0].reset_index(drop=True)

    return {
        "cohort_name": cohort_name,
        "df": df,
        "feature_cols": feat_cols,
        "time_col": "TIME_DAYS",
        "event_col": "EVENT",
        "endpoint_type": meta["endpoint_type"],
        "novartis_pfs_compatible": False,
        "allow_naive_merge_with_novartis": False,
        "n_rows": int(len(df)),
        "n_events": int(df["EVENT"].sum()),
    }


def load_source_manifest(
    path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, str]]:
    manifest_path = Path(path) if path is not None else resolve_config_path("source_manifest.csv")
    if not manifest_path.is_file():
        return []
    with manifest_path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_external_cohort_eligibility(
    source_id: str,
    manifest_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    rows = load_source_manifest(manifest_path)
    match = next((r for r in rows if r.get("source_id") == source_id), None)
    if match is None:
        return {
            "source_id": source_id,
            "status": "blocked_external",
            "eligible": False,
            "reasons": ["source_id not present in source_manifest.csv"],
        }

    reasons: List[str] = []
    if match.get("permission_status") not in ("verified_local", "verified"):
        reasons.append(f"permission_status={match.get('permission_status')}")
    if str(match.get("download_allowed", "")).lower() != "true":
        reasons.append("download_allowed is not true")
    if str(match.get("train_allowed", "")).lower() != "true":
        reasons.append("train_allowed is not true")
    if str(match.get("endpoint_compatible", "")).lower() != "true":
        reasons.append("endpoint_compatible is not true")

    eligible = len(reasons) == 0
    return {
        "source_id": source_id,
        "status": "eligible" if eligible else "blocked_external",
        "eligible": eligible,
        "reasons": reasons,
    }


def validate_external_schema_mapping(
    mapping_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    errors: List[str] = []
    usable: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for idx, row in enumerate(mapping_rows):
        missing = [f for f in REQUIRED_MAPPING_FIELDS if f not in row]
        if missing:
            errors.append(f"row {idx}: missing mapping field(s) {missing}")
            continue
        if str(row.get("status", "")).strip().lower() == "verified":
            usable.append(dict(row))
        else:
            rejected.append(dict(row))

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "verified_mappings": usable,
        "rejected_mappings": rejected,
    }
