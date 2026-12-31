import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.cbioportal import (
    NC_RESEARCH_ONLY_STUDIES,
    OPEN_CBIOPORTAL_BRCA_STUDIES,
    fetch_cbioportal_clinical_table,
    harmonize_cbioportal_study,
    harmonize_local_pack_cohorts,
)
from src.data.paths import resolve_data_dir, resolve_external_pack_dir


def collect_and_package(
    output_dir: Path,
    kaggle_username: str = "your-kaggle-username",
    dataset_slug: str = "novartis-brca-external-clinical-priors",
    include_nc_research: bool = False,
    make_zip: bool = True,
) -> dict:
    t0 = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    provenance = []

    ext_pack = resolve_external_pack_dir()
    if ext_pack.is_dir():
        for local_df in harmonize_local_pack_cohorts(ext_pack):
            sid = str(local_df["SOURCE_STUDY"].iloc[0])
            ep = str(local_df["ENDPOINT_TYPE"].iloc[0])
            frames.append(local_df)
            provenance.append(
                {
                    "source_study": sid,
                    "origin": "local_verified_pack",
                    "endpoint_type": ep,
                    "n_patients": int(len(local_df)),
                    "n_events": int(local_df["EVENT"].sum()),
                    "license": str(local_df["LICENSE"].iloc[0]),
                    "competition_allowed": bool(local_df["COMPETITION_ALLOWED"].iloc[0]),
                }
            )

    studies = list(OPEN_CBIOPORTAL_BRCA_STUDIES)
    if include_nc_research:
        studies.extend(NC_RESEARCH_ONLY_STUDIES)

    for entry in studies:
        sid = entry["study_id"]
        try:
            pat_df = fetch_cbioportal_clinical_table(sid, "PATIENT")
            smp_df = fetch_cbioportal_clinical_table(sid, "SAMPLE")
            harm_df = harmonize_cbioportal_study(
                study_id=sid,
                patient_df=pat_df,
                sample_df=smp_df,
                license_tag=entry["license"],
                competition_allowed=entry["competition_allowed"],
            )
            if not harm_df.empty:
                frames.append(harm_df)
                provenance.append(
                    {
                        "source_study": sid,
                        "origin": "cbioportal_rest_api",
                        "endpoint_type": str(harm_df["ENDPOINT_TYPE"].iloc[0]),
                        "n_patients": int(len(harm_df)),
                        "n_events": int(harm_df["EVENT"].sum()),
                        "license": entry["license"],
                        "competition_allowed": bool(entry["competition_allowed"]),
                    }
                )
        except Exception as exc:
            provenance.append(
                {
                    "source_study": sid,
                    "origin": "cbioportal_rest_api",
                    "status": f"fetch_failed:{type(exc).__name__}",
                    "n_patients": 0,
                }
            )

    if not frames:
        raise RuntimeError("No external breast cancer cohorts could be collected")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["PATIENT_ID"]).reset_index(drop=True)

    csv_path = output_dir / "standardized_external_brca.csv"
    combined.to_csv(csv_path, index=False)

    kaggle_meta = {
        "title": "Novartis BRCA External Clinical Survival Priors",
        "id": f"{kaggle_username}/{dataset_slug}",
        "licenses": [{"name": "CC-BY-4.0"}],
        "description": (
            "Harmonized multi-cohort breast cancer survival table (PFS, RFS, DFS) "
            "from open clinical repositories (TCGA PanCancer Atlas, METABRIC, MSK 2018/2021, "
            "FUSCC 2020, Rotterdam, GBSG, Women BRCA) for out-of-domain prognostic transfer."
        ),
    }
    (output_dir / "dataset-metadata.json").write_text(
        json.dumps(kaggle_meta, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_patients": int(len(combined)),
        "competition_allowed_patients": int(combined["COMPETITION_ALLOWED"].astype(bool).sum()),
        "by_endpoint": {
            str(k): int(v) for k, v in combined["ENDPOINT_TYPE"].value_counts().to_dict().items()
        },
        "cohorts": provenance,
        "elapsed_sec": round(float(time.monotonic() - t0), 2),
    }
    (output_dir / "external_provenance.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    zip_path = None
    if make_zip:
        zip_path = output_dir.parent / "Novartis_External_Kaggle_Dataset.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fname in ("standardized_external_brca.csv", "dataset-metadata.json", "external_provenance.json"):
                zf.write(output_dir / fname, arcname=fname)
        manifest["zip_bundle_path"] = str(zip_path)

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    default_out = resolve_data_dir() / "kaggle_dataset_upload"
    parser.add_argument("--output-dir", type=Path, default=default_out)
    parser.add_argument("--kaggle-username", type=str, default="your-kaggle-username")
    parser.add_argument("--dataset-slug", type=str, default="novartis-brca-external-clinical-priors")
    parser.add_argument("--include-nc-research", action="store_true")
    args = parser.parse_args()

    manifest = collect_and_package(
        output_dir=args.output_dir,
        kaggle_username=args.kaggle_username,
        dataset_slug=args.dataset_slug,
        include_nc_research=args.include_nc_research,
        make_zip=True,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
