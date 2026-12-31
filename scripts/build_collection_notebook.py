import ast
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _strip_internal_imports(source: str) -> str:
    tree = ast.parse(source)
    lines = source.splitlines()
    drop_lines = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod.startswith(("src", "kaggle_manager")):
                for i in range(node.lineno - 1, node.end_lineno):
                    drop_lines.add(i)
    return "\n".join(line for idx, line in enumerate(lines) if idx not in drop_lines).strip() + "\n"


def _md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def build_collection_notebook(output_path: Path) -> Path:
    cbio_src = _strip_internal_imports((PROJECT_ROOT / "src" / "data" / "cbioportal.py").read_text(encoding="utf-8"))
    cells = [
        _md_cell(
            chr(35) + " Novartis Cloud Data Collector — cBioPortal Breast Cancer Survival Priors\n\n"
            "Run on Kaggle with **Internet = ON** to collect and harmonize open clinical breast cancer survival cohorts "
            "directly into `/kaggle/working/standardized_external_brca.csv`, then click **New Dataset** from the Notebook Output."
        ),
        _code_cell(cbio_src),
        _code_cell(
            "from datetime import datetime, timezone\n"
            "out_dir = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else (Path.cwd() / 'cloud_collected')\n"
            "out_dir.mkdir(parents=True, exist_ok=True)\n\n"
            "frames = []\n"
            "provenance = []\n"
            "for entry in OPEN_CBIOPORTAL_BRCA_STUDIES:\n"
            "    sid = entry['study_id']\n"
            "    pat_df = fetch_cbioportal_clinical_table(sid, 'PATIENT')\n"
            "    smp_df = fetch_cbioportal_clinical_table(sid, 'SAMPLE')\n"
            "    harm = harmonize_cbioportal_study(\n"
            "        study_id=sid,\n"
            "        patient_df=pat_df,\n"
            "        sample_df=smp_df,\n"
            "        license_tag=entry['license'],\n"
            "        competition_allowed=entry['competition_allowed'],\n"
            "    )\n"
            "    if not harm.empty:\n"
            "        frames.append(harm)\n"
            "        provenance.append({'source_study': sid, 'endpoint_type': str(harm['ENDPOINT_TYPE'].iloc[0]), 'n_patients': int(len(harm)), 'n_events': int(harm['EVENT'].sum())})\n\n"
            "for candidate_pack in (Path('/kaggle/input'), Path.cwd(), Path.cwd().parent):\n"
            "    if candidate_pack.is_dir():\n"
            "        for rot_file in candidate_pack.rglob('rotterdam.csv'):\n"
            "            for local_df in harmonize_local_pack_cohorts(rot_file.parent):\n"
            "                frames.append(local_df)\n"
            "                provenance.append({'source_study': str(local_df['SOURCE_STUDY'].iloc[0]), 'endpoint_type': str(local_df['ENDPOINT_TYPE'].iloc[0]), 'n_patients': int(len(local_df)), 'n_events': int(local_df['EVENT'].sum())})\n"
            "            break\n\n"
            "combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=['PATIENT_ID']).reset_index(drop=True)\n"
            "csv_out = out_dir / 'standardized_external_brca.csv'\n"
            "combined.to_csv(csv_out, index=False)\n"
            "report = {'generated_at_utc': datetime.now(timezone.utc).isoformat(), 'total_patients': int(len(combined)), 'by_endpoint': {str(k): int(v) for k, v in combined['ENDPOINT_TYPE'].value_counts().to_dict().items()}, 'cohorts': provenance, 'csv_path': str(csv_out)}\n"
            "(out_dir / 'external_provenance.json').write_text(json.dumps(report, indent=2), encoding='utf-8')\n"
            "print(json.dumps(report, indent=2))\n"
        ),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return output_path


def main() -> int:
    out = PROJECT_ROOT / "notebooks" / "01_Kaggle_Data_Collection.ipynb"
    build_collection_notebook(out)
    print(f"Generated cloud collection notebook: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
