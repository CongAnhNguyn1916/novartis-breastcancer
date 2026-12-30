import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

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
