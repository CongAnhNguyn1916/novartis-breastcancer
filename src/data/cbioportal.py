import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import urllib.request

import numpy as np
import pandas as pd


CBIOPORTAL_API_BASE = "https://www.cbioportal.org/api"

OPEN_CBIOPORTAL_BRCA_STUDIES: Sequence[Dict[str, Any]] = (
    {
        "study_id": "brca_tcga_pan_can_atlas_2018",
        "license": "NIH_GDC_Public_Domain",
        "competition_allowed": True,
        "primary_endpoint": "PFS",
    },
    {
        "study_id": "brca_mapk_hp_msk_2021",
        "license": "cBioPortal_Open_Academic",
        "competition_allowed": True,
        "primary_endpoint": "PFS",
    },
    {
        "study_id": "brca_fuscc_2020",
        "license": "cBioPortal_Open_Academic",
        "competition_allowed": True,
        "primary_endpoint": "PFS",
    },
    {
        "study_id": "brca_metabric",
        "license": "cBioPortal_Open_Academic",
        "competition_allowed": True,
        "primary_endpoint": "RFS",
    },
    {
        "study_id": "breast_msk_2018",
        "license": "cBioPortal_Open_Academic",
        "competition_allowed": True,
        "primary_endpoint": "DFS",
    },
)

NC_RESEARCH_ONLY_STUDIES: Sequence[Dict[str, Any]] = (
    {
        "study_id": "msk_chord_2024",
        "license": "CC-BY-NC-ND-4.0",
        "competition_allowed": False,
        "primary_endpoint": "OS",
    },
)


def fetch_cbioportal_clinical_table(
    study_id: str,
    clinical_data_type: str = "PATIENT",
    timeout_sec: int = 45,
) -> pd.DataFrame:
    url = (
        f"{CBIOPORTAL_API_BASE}/studies/{study_id}/clinical-data"
        f"?clinicalDataType={clinical_data_type}&projection=SUMMARY"
    )
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        rows = json.loads(resp.read().decode("utf-8"))
    if not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows)
    id_field = "patientId" if "patientId" in raw.columns else "sampleId"
    pivoted = raw.pivot_table(
        index=id_field,
        columns="clinicalAttributeId",
        values="value",
        aggfunc="first",
    ).reset_index()
    pivoted.columns = [str(c) for c in pivoted.columns]
    return pivoted


def _parse_event_flag(series: pd.Series) -> pd.Series:
    def _conv(val: Any) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        s = str(val).strip().upper()
        if not s or s in ("NA", "NAN", "NONE", "NULL"):
            return np.nan
        if s.startswith("1") or "PROGRESSED" in s or "RECURRED" in s or "DECEASED" in s or s in ("YES", "TRUE", "EVENT"):
            if s.startswith("0"):
                return 0.0
            return 1.0
        if s.startswith("0") or "CENSORED" in s or "LIVING" in s or "DISEASEFREE" in s or "FREE" in s or s in ("NO", "FALSE"):
            return 0.0
        try:
            f = float(s)
            if f in (0.0, 1.0):
                return f
        except ValueError:
            pass
        return np.nan

    return series.map(_conv)


def _parse_pos_neg(series: pd.Series) -> pd.Series:
    def _conv(val: Any) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        s = str(val).strip().upper()
        if any(tok in s for tok in ("POS", "+", "1", "AMP", "EQUIV")):
            if "NEG" in s or s.startswith("0"):
                return 0.0
            return 1.0
        if any(tok in s for tok in ("NEG", "-", "0", "NORMAL")):
            return 0.0
        return np.nan

    return series.map(_conv)


def _age_to_novartis_group(age_series: pd.Series) -> pd.Series:
    age = pd.to_numeric(age_series, errors="coerce")
    out = pd.Series(np.nan, index=age.index, dtype=np.float64)
    out = out.mask(age < 45.0, 1.0)
    out = out.mask((age >= 45.0) & (age < 60.0), 2.0)
    out = out.mask((age >= 60.0) & (age < 75.0), 3.0)
    out = out.mask(age >= 75.0, 4.0)
    return out


def _parse_stage_numeric(series: pd.Series) -> pd.Series:
    def _conv(val: Any) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        s = str(val).strip().upper()
        if "IV" in s or s in ("4", "4.0", "8", "8.0") or "MET" in s:
            return 8.0
        if "III" in s or s in ("3", "3.0"):
            return 6.0
        if "II" in s or s in ("2", "2.0"):
            return 3.0
        if "I" in s or s in ("1", "1.0"):
            return 1.0
        return np.nan

    return series.map(_conv)


def harmonize_cbioportal_study(
    study_id: str,
    patient_df: pd.DataFrame,
    sample_df: Optional[pd.DataFrame] = None,
    license_tag: str = "cBioPortal_Open_Academic",
    competition_allowed: bool = True,
) -> pd.DataFrame:
    if patient_df.empty:
        return pd.DataFrame()
    df = patient_df.copy()
    if sample_df is not None and not sample_df.empty and "patientId" in sample_df.columns:
        sample_first = sample_df.groupby("patientId").first().reset_index()
        overlap = [c for c in sample_first.columns if c in df.columns and c != "patientId"]
        sample_clean = sample_first.drop(columns=overlap)
        df = df.merge(sample_clean, on="patientId", how="left")

    if "CANCER_TYPE" in df.columns:
        mask_brca = df["CANCER_TYPE"].astype(str).str.lower().str.contains("breast", na=True)
        df = df.loc[mask_brca].copy()
        if df.empty:
            return pd.DataFrame()

    endpoint_candidates = (
        ("PFS", "PFS_MONTHS", "PFS_STATUS"),
        ("RFS", "RFS_MONTHS", "RFS_STATUS"),
        ("DFS", "DFS_MONTHS", "DFS_STATUS"),
        ("DFS", "DFS_MONTHS", "DFS_EVENT"),
        ("OS", "OS_MONTHS", "OS_STATUS"),
    )
    ep_name = None
    t_days = None
    ev_bin = None
    for cand_ep, t_col, e_col in endpoint_candidates:
        if t_col in df.columns and e_col in df.columns:
            t_mo = pd.to_numeric(df[t_col], errors="coerce")
            ev = _parse_event_flag(df[e_col])
            valid = t_mo.notna() & (t_mo > 0.0) & ev.notna()
            if int(valid.sum()) >= 25:
                ep_name = cand_ep
                t_days = t_mo * 30.4375
                ev_bin = ev
                break

    if ep_name is None or t_days is None or ev_bin is None:
        return pd.DataFrame()

    age_col = next(
        (c for c in ("AGE", "AGE_AT_DIAGNOSIS", "INVASIVE_CARCINOMA_DX_AGE", "CURRENT_AGE_DEID") if c in df.columns),
        None,
    )
    age_grp = _age_to_novartis_group(df[age_col]) if age_col else pd.Series(np.nan, index=df.index)

    meno_col = next(
        (c for c in ("INFERRED_MENOPAUSAL_STATE", "MENOPAUSAL_STATUS_AT_DIAGNOSIS") if c in df.columns),
        None,
    )
    if meno_col:
        meno_str = df[meno_col].astype(str).str.upper()
        menostat = pd.Series(np.nan, index=df.index, dtype=np.float64)
        menostat = menostat.mask(meno_str.str.contains("PRE|PERI", na=False), 1.0)
        menostat = menostat.mask(meno_str.str.contains("POST", na=False), 2.0)
    elif age_col:
        age_num = pd.to_numeric(df[age_col], errors="coerce")
        menostat = pd.Series(np.where(age_num >= 51.0, 2.0, 1.0), index=df.index, dtype=np.float64).where(age_num.notna())
    else:
        menostat = pd.Series(np.nan, index=df.index, dtype=np.float64)

    grade_col = next(
        (c for c in ("GRADE", "OVERALL_TUMOR_GRADE", "PRIMARY_NUCLEAR_GRADE") if c in df.columns),
        None,
    )
    if grade_col:
        g_str = df[grade_col].astype(str)
        histgrad = pd.to_numeric(g_str.str.extract(r"([123])", expand=False), errors="coerce")
    else:
        histgrad = pd.Series(np.nan, index=df.index, dtype=np.float64)

    stage_col = next(
        (c for c in ("TUMOR_STAGE", "STAGE_AT_DIAGNOSIS", "AJCC_PATHOLOGIC_TUMOR_STAGE", "STAGE_HIGHEST_RECORDED") if c in df.columns),
        None,
    )
    stage_num = _parse_stage_numeric(df[stage_col]) if stage_col else pd.Series(np.nan, index=df.index, dtype=np.float64)

    er_col = next((c for c in ("ER_STATUS", "ER_STATUS_PRIMARY", "ER_IHC", "HR") if c in df.columns), None)
    pr_col = next((c for c in ("PR_STATUS", "PR_STATUS_PRIMARY", "HR") if c in df.columns), None)
    her2_col = next((c for c in ("HER2_STATUS", "OVERALL_HER2_STATUS_PATIENT", "OVERALL_HER2_STATUS", "HER2") if c in df.columns), None)

    er_pos = _parse_pos_neg(df[er_col]) if er_col else pd.Series(np.nan, index=df.index, dtype=np.float64)
    pr_pos = _parse_pos_neg(df[pr_col]) if pr_col else pd.Series(np.nan, index=df.index, dtype=np.float64)
    her2_pos = _parse_pos_neg(df[her2_col]) if her2_col else pd.Series(np.nan, index=df.index, dtype=np.float64)

    prior_tx = pd.Series(0.0, index=df.index, dtype=np.float64)
    for tx_col in ("HORMONE_THERAPY", "CHEMOTHERAPY", "RADIO_THERAPY", "RADIATION_THERAPY", "PRIOR_MED_TO_MSK"):
        if tx_col in df.columns:
            flag = _parse_pos_neg(df[tx_col]).fillna(0.0)
            yes_flag = df[tx_col].astype(str).str.upper().str.contains("YES|PRIOR|TRUE|1", na=False).astype(np.float64)
            prior_tx = np.maximum(prior_tx, np.maximum(flag, yes_flag))

    burden = (stage_num == 8.0).astype(np.float64)
    for m_col in ("LIVER", "BONE", "LUNG", "CNS_BRAIN", "PLEURA", "LYMPH_NODES"):
        if m_col in df.columns:
            burden = burden + df[m_col].astype(str).str.upper().str.contains("YES|1|TRUE", na=False).astype(np.float64)

    out = pd.DataFrame(
        {
            "SOURCE_STUDY": study_id,
            "PATIENT_ID": study_id + "::" + df["patientId"].astype(str),
            "ENDPOINT_TYPE": ep_name,
            "TIME_DAYS": t_days,
            "EVENT": ev_bin,
            "AGEGROUP": age_grp,
            "MENOSTAT": menostat,
            "HISTGRAD": histgrad,
            "STAGE_NUM": stage_num,
            "ER_POS": er_pos,
            "PR_POS": pr_pos,
            "HER2_POS": her2_pos,
            "PRIOR_THERAPY_ANY": prior_tx,
            "DISEASE_BURDEN": burden,
            "LICENSE": license_tag,
            "COMPETITION_ALLOWED": bool(competition_allowed),
        }
    )
    valid_mask = (
        out["TIME_DAYS"].notna()
        & np.isfinite(out["TIME_DAYS"])
        & (out["TIME_DAYS"] > 1.0)
        & out["EVENT"].isin([0.0, 1.0])
    )
    out = out.loc[valid_mask].drop_duplicates(subset=["PATIENT_ID"]).reset_index(drop=True)
    out["EVENT"] = out["EVENT"].astype(int)
    return out


def harmonize_local_pack_cohorts(ext_pack_dir: Path) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    rot_path = ext_pack_dir / "rotterdam.csv"
    if rot_path.is_file():
        rot = pd.read_csv(rot_path)
        frames.append(
            pd.DataFrame(
                {
                    "SOURCE_STUDY": "rotterdam_tumor_bank",
                    "PATIENT_ID": "rotterdam::" + rot["pid"].astype(str),
                    "ENDPOINT_TYPE": "RFS",
                    "TIME_DAYS": pd.to_numeric(rot["rtime"], errors="coerce"),
                    "EVENT": pd.to_numeric(rot["recur"], errors="coerce").fillna(0).astype(int),
                    "AGEGROUP": _age_to_novartis_group(rot["age"]),
                    "MENOSTAT": np.where(pd.to_numeric(rot["meno"], errors="coerce") == 1, 2.0, 1.0),
                    "HISTGRAD": pd.to_numeric(rot["grade"], errors="coerce"),
                    "STAGE_NUM": np.where(pd.to_numeric(rot["nodes"], errors="coerce") >= 4, 6.0, 3.0),
                    "ER_POS": (pd.to_numeric(rot["er"], errors="coerce") >= 10.0).astype(np.float64),
                    "PR_POS": (pd.to_numeric(rot["pgr"], errors="coerce") >= 10.0).astype(np.float64),
                    "HER2_POS": np.nan,
                    "PRIOR_THERAPY_ANY": (
                        (pd.to_numeric(rot["hormon"], errors="coerce") > 0)
                        | (pd.to_numeric(rot["chemo"], errors="coerce") > 0)
                    ).astype(np.float64),
                    "DISEASE_BURDEN": np.log1p(pd.to_numeric(rot["nodes"], errors="coerce").clip(lower=0.0)),
                    "LICENSE": "GPL_Survival_Package_Academic",
                    "COMPETITION_ALLOWED": True,
                }
            ).query("TIME_DAYS > 1.0")
        )

    gbsg_path = ext_pack_dir / "gbsg.csv"
    if gbsg_path.is_file():
        gb = pd.read_csv(gbsg_path)
        frames.append(
            pd.DataFrame(
                {
                    "SOURCE_STUDY": "gbsg_trial",
                    "PATIENT_ID": "gbsg::" + gb["pid"].astype(str),
                    "ENDPOINT_TYPE": "RFS",
                    "TIME_DAYS": pd.to_numeric(gb["rfstime"], errors="coerce"),
                    "EVENT": pd.to_numeric(gb["status"], errors="coerce").fillna(0).astype(int),
                    "AGEGROUP": _age_to_novartis_group(gb["age"]),
                    "MENOSTAT": np.where(pd.to_numeric(gb["meno"], errors="coerce") == 1, 2.0, 1.0),
                    "HISTGRAD": pd.to_numeric(gb["grade"], errors="coerce"),
                    "STAGE_NUM": np.where(pd.to_numeric(gb["nodes"], errors="coerce") >= 4, 6.0, 3.0),
                    "ER_POS": (pd.to_numeric(gb["er"], errors="coerce") >= 10.0).astype(np.float64),
                    "PR_POS": (pd.to_numeric(gb["pgr"], errors="coerce") >= 10.0).astype(np.float64),
                    "HER2_POS": np.nan,
                    "PRIOR_THERAPY_ANY": (pd.to_numeric(gb["hormon"], errors="coerce") > 0).astype(np.float64),
                    "DISEASE_BURDEN": np.log1p(pd.to_numeric(gb["nodes"], errors="coerce").clip(lower=0.0)),
                    "LICENSE": "GPL_Survival_Package_Academic",
                    "COMPETITION_ALLOWED": True,
                }
            ).query("TIME_DAYS > 1.0")
        )

    women_path = ext_pack_dir / "women.csv"
    if women_path.is_file():
        wm = pd.read_csv(women_path)
        frames.append(
            pd.DataFrame(
                {
                    "SOURCE_STUDY": "women_brca_cohort",
                    "PATIENT_ID": "women::" + wm["id"].astype(str),
                    "ENDPOINT_TYPE": "RFS",
                    "TIME_DAYS": pd.to_numeric(wm["time"], errors="coerce") * 365.25,
                    "EVENT": pd.to_numeric(wm["status"], errors="coerce").fillna(0).astype(int),
                    "AGEGROUP": _age_to_novartis_group(wm["age"]),
                    "MENOSTAT": np.where(pd.to_numeric(wm["age"], errors="coerce") >= 51.0, 2.0, 1.0),
                    "HISTGRAD": pd.to_numeric(wm["histgrad"], errors="coerce"),
                    "STAGE_NUM": np.where(pd.to_numeric(wm["ln_yesno"], errors="coerce") > 0, 6.0, 2.0),
                    "ER_POS": (pd.to_numeric(wm["er"], errors="coerce") > 0).astype(np.float64),
                    "PR_POS": (pd.to_numeric(wm["pr"], errors="coerce") > 0).astype(np.float64),
                    "HER2_POS": np.nan,
                    "PRIOR_THERAPY_ANY": 0.0,
                    "DISEASE_BURDEN": pd.to_numeric(wm["ln_yesno"], errors="coerce").fillna(0.0),
                    "LICENSE": "Academic_Open",
                    "COMPETITION_ALLOWED": True,
                }
            ).query("TIME_DAYS > 1.0")
        )

    return [f.reset_index(drop=True) for f in frames if not f.empty]
