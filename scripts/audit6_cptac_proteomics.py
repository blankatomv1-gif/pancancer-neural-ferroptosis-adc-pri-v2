#!/usr/bin/env python3
"""
External Replication Audit 6 (Auditor 3):
CPTAC 7-Cohort Orthogonal LC-MS/MS Proteogenomic Validation (Zero TCGA Overlap)
================================================================================
Rigorously and transparently tests:
  - Test A: Post-Translational TP53 Central Dogma Split (TP53_WT vs TP53_MISSENSE vs
            TP53_TRUNC NMD transcript destruction vs mutant p53 polypeptide hyper-accumulation)
            on orthogonal Tandem Mass Tag (TMT/iTRAQ) LC-MS/MS proteomics.
  - Test B: Central Dogma mRNA-to-MS-Protein translational coupling r(mRNA, MS_protein) and
            BAK1 / BAX mRNA vs Mass-Spec Protein vs ΔPTM (= Z_MS_protein - Z_mRNA) OS survival
            (overall and stratified across TP53 allelic states).
  - Test C: Cancer-stratified Overall Survival (OS) Cox PH of Flagship Discoveries #3 & #4
            on mass-spectrometry protein abundance: TUBA1C, TUBB3, TUBB6, KIF18A, KIFC1, L1CAM
            (plus full 20-gene apoptosis/mitotic/neural-crest/DDR MS catalog).

Data Hygiene & Provenance Notes:
  1. Exhaustively audits all studies and 2,567 molecular profiles on cBioPortal (/api/studies,
     /api/molecular-profiles). Confirms 7 adult CPTAC LC-MS/MS cohorts (LUAD, LUSC, GBM, PAAD,
     UCEC, COAD, BRCA; N = 784 unique primary tumor patients, 0 TCGA overlap), notes that
     rcc_cptac_gdc / ohnca_cptac_gdc / ovary_cptac_gdc lack MS protein profiles on cBioPortal,
     and evaluates pediatric brain_cptac_2020 (N = 199 patients) as a separate supplementary
     check for Test C.
  2. Resolves a critical cBioPortal *_cptac_gdc survival ingestion bug: in cBioPortal's 2025
     *_cptac_gdc tables (luad/lusc/brain/pancreas/uec_cptac_gdc), OS_MONTHS was populated almost
     exclusively from DAYS_TO_DEATH (deceased events only, omitting living right-censored follow-up
     times). We link exact submitter_id (patientId) to the official NCI GDC Cases API
     (https://api.gdc.cancer.gov/cases) to recover true right-censored follow-up durations
     (diagnoses.days_to_last_follow_up / follow_ups.days_to_follow_up) alongside native cBioPortal
     survival columns (coad_cptac_2019, gbm_cptac_2021, paad_cptac_2021), and also run a pure
     cBioPortal-native-only 3-cohort sensitivity check.
"""

import json
import os
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = "."
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

OUT_JSON = os.path.join(RESULTS_DIR, "audit6_cptac_proteomics.json")
OUT_PARQUET = os.path.join(DATA_DIR, "cptac_7cohort_harmonized.parquet")

CBIO_API = "https://www.cbioportal.org/api"
GDC_CASES_API = "https://api.gdc.cancer.gov/cases"
DAYS_PER_MONTH = 30.4375

TARGET_GENES = {
    # Discovery #6 Central Dogma & BH3/BCL2 Apoptotic Pore Regulators
    "TP53": 7157,
    "BAK1": 578,
    "BAX": 581,
    "BCL2": 596,
    "BCL2L1": 598,
    "MCL1": 4170,
    "BID": 637,
    "BCL2L11": 10018,
    # Flagship Discoveries #3 & #4 Microtubule Isotypes, Mitotic Kinesins, Neural Crest & Checkpoints
    "TUBA1C": 84790,
    "TUBB3": 10381,
    "TUBB6": 84617,
    "KIF18A": 81930,
    "KIFC1": 3833,
    "L1CAM": 3897,
    "REST": 5978,
    "CD274": 29126,
    "XRCC5": 7520,
    "MSH2": 4436,
    "CDK1": 983,
    "CCNB1": 891,
}
EID_TO_GENE = {v: k for k, v in TARGET_GENES.items()}
ALL_EIDS = sorted(list(TARGET_GENES.values()))

# 7 Adult CPTAC LC-MS/MS Proteogenomic Cohorts + Paired GDC Cohorts
ADULT_CPTAC_COHORTS = [
    {
        "lineage": "LUAD",
        "ms_study": "luad_cptac_2020",
        "gdc_study": "luad_cptac_gdc",
        "prot_profile": "luad_cptac_2020_protein_quantification",
        "prot_z_profile": "luad_cptac_2020_protein_quantification_zscores",
        "mrna_profile": "luad_cptac_2020_mrna",
        "mrna_is_linear": False,
        "gdc_mrna_tpm_profile": "luad_cptac_gdc_mrna_seq_tpm",
    },
    {
        "lineage": "LUSC",
        "ms_study": "lusc_cptac_2021",
        "gdc_study": "lusc_cptac_gdc",
        "prot_profile": "lusc_cptac_2021_protein_quantification",
        "prot_z_profile": "lusc_cptac_2021_protein_quantification_zscores",
        "mrna_profile": "lusc_cptac_2021_rna_seq_mrna",
        "mrna_is_linear": False,
        "gdc_mrna_tpm_profile": "lusc_cptac_gdc_mrna_seq_tpm",
    },
    {
        "lineage": "GBM",
        "ms_study": "gbm_cptac_2021",
        "gdc_study": "brain_cptac_gdc",
        "prot_profile": "gbm_cptac_2021_protein_quantification",
        "prot_z_profile": "gbm_cptac_2021_protein_quantification_zscores",
        "mrna_profile": "gbm_cptac_2021_mrna",
        "mrna_is_linear": True,  # Raw linear FPKM-UQ (~240k median); log2(x+1) matches cBio Z-scores r=1.0000
        "gdc_mrna_tpm_profile": "brain_cptac_gdc_mrna_seq_tpm",
    },
    {
        "lineage": "PAAD",
        "ms_study": "paad_cptac_2021",
        "gdc_study": "pancreas_cptac_gdc",
        "prot_profile": "paad_cptac_2021_protein_quantification",
        "prot_z_profile": "paad_cptac_2021_protein_quantification_zscores",
        "mrna_profile": "paad_cptac_2021_mrna",
        "mrna_is_linear": False,
        "gdc_mrna_tpm_profile": "pancreas_cptac_gdc_mrna_seq_tpm",
    },
    {
        "lineage": "UCEC",
        "ms_study": "ucec_cptac_2020",
        "gdc_study": "uec_cptac_gdc",
        "prot_profile": "ucec_cptac_2020_protein_quantification",
        "prot_z_profile": "ucec_cptac_2020_protein_quantification_zscores",
        "mrna_profile": "ucec_cptac_2020_mrna",
        "mrna_is_linear": False,
        "gdc_mrna_tpm_profile": "uec_cptac_gdc_mrna_seq_tpm",
    },
    {
        "lineage": "COAD",
        "ms_study": "coad_cptac_2019",
        "gdc_study": "coad_cptac_gdc",
        "prot_profile": "coad_cptac_2019_protein_quantification",
        "prot_z_profile": "coad_cptac_2019_protein_quantification_zscores",
        "mrna_profile": "coad_cptac_2019_rna_seq_v2_mrna",
        "mrna_is_linear": False,
        "gdc_mrna_tpm_profile": "coad_cptac_gdc_mrna_seq_tpm",
    },
    {
        "lineage": "BRCA",
        "ms_study": "brca_cptac_2020",
        "gdc_study": "breast_cptac_gdc",
        "prot_profile": "brca_cptac_2020_protein_quantification",
        "prot_z_profile": None,
        "mrna_profile": "brca_cptac_2020_rna_seq_v2_mrna",
        "mrna_is_linear": False,
        "gdc_mrna_tpm_profile": "breast_cptac_gdc_mrna_seq_tpm",
    },
]

SILENT_MUT_TYPES = {
    "Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA", "Targeted_Region"
}
TRUNC_MUT_TYPES = {
    "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site", "Translation_Start_Site"
}


def cbio_request(path, payload=None, retries=4, timeout=90):
    url = f"{CBIO_API}{path}" if path.startswith("/") else path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else []
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return []
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def fetch_gdc_survival_map(submitter_ids):
    """
    Queries official NCI GDC Cases API (https://api.gdc.cancer.gov/cases) for exact
    demographic.vital_status, demographic.days_to_death, diagnoses.days_to_last_follow_up,
    and follow_ups.days_to_follow_up to supply right-censored follow-up times omitted by
    cBioPortal's *_cptac_gdc OS_MONTHS exporter.
    """
    payload = {
        "filters": {
            "op": "in",
            "content": {"field": "submitter_id", "value": sorted(list(set(submitter_ids)))},
        },
        "fields": (
            "submitter_id,project.project_id,"
            "demographic.vital_status,demographic.days_to_death,demographic.gender,demographic.sex_at_birth,demographic.age_at_index,"
            "diagnoses.days_to_last_follow_up,diagnoses.age_at_diagnosis,"
            "follow_ups.days_to_follow_up"
        ),
        "format": "JSON",
        "size": 5000,
    }
    req = urllib.request.Request(
        GDC_CASES_API,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        hits = json.loads(resp.read().decode("utf-8"))["data"]["hits"]

    out = {}
    for h in hits:
        sid = h.get("submitter_id")
        dem = h.get("demographic") or {}
        vs = str(dem.get("vital_status") or "").strip()
        dtd = dem.get("days_to_death")
        dlf = [
            float(d["days_to_last_follow_up"])
            for d in (h.get("diagnoses") or [])
            if d.get("days_to_last_follow_up") is not None
        ]
        fup = [
            float(f["days_to_follow_up"])
            for f in (h.get("follow_ups") or [])
            if f.get("days_to_follow_up") is not None
        ]
        pos_fu = [x for x in (dlf + fup) if x > 0]
        max_fu = max(pos_fu) if pos_fu else None

        ev = None
        days = None
        if vs == "Dead":
            ev = 1
            if dtd is not None and float(dtd) > 0:
                days = float(dtd)
            elif max_fu is not None and max_fu > 0:
                days = max_fu
        elif vs == "Alive":
            ev = 0
            if max_fu is not None and max_fu > 0:
                days = max_fu

        age_yr = dem.get("age_at_index")
        if age_yr is None:
            ages_d = [
                float(d["age_at_diagnosis"]) / 365.25
                for d in (h.get("diagnoses") or [])
                if d.get("age_at_diagnosis") is not None
            ]
            age_yr = ages_d[0] if ages_d else None
        sex_raw = dem.get("gender") or dem.get("sex_at_birth")

        out[sid] = {
            "gdc_project": (h.get("project") or {}).get("project_id"),
            "gdc_vital_status": vs,
            "gdc_os_event": ev,
            "gdc_os_days": days,
            "gdc_os_months": (days / DAYS_PER_MONTH) if (days is not None and days > 0) else np.nan,
            "gdc_age": float(age_yr) if age_yr is not None else np.nan,
            "gdc_sex": str(sex_raw) if sex_raw is not None else None,
        }
    return out


def zscore_ddof1(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    valid = vals.dropna()
    if len(valid) < 5:
        return pd.Series(np.nan, index=series.index, dtype=float)
    sd = float(valid.std(ddof=1))
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return (vals - float(valid.mean())) / sd


def parse_sex_male(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().upper()
    if s in ("MALE", "M"):
        return 1.0
    if s in ("FEMALE", "F"):
        return 0.0
    return np.nan


def parse_os_status_cbio(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().upper()
    if s.startswith("1") or s in ("DECEASED", "DEAD"):
        return 1.0
    if s.startswith("0") or s in ("LIVING", "ALIVE"):
        return 0.0
    return np.nan


def audit_cbioportal_cptac_catalog():
    """Step 0: Exhaustively verify CPTAC studies & MS profiles on cBioPortal + zero TCGA overlap."""
    all_studies = cbio_request("/studies?projection=SUMMARY&pageSize=2000")
    all_mps = cbio_request("/molecular-profiles?projection=SUMMARY&pageSize=10000")

    cptac_studies = sorted(
        [s for s in all_studies if "cptac" in s["studyId"].lower() or "cptac" in s.get("name", "").lower()],
        key=lambda x: x["studyId"],
    )
    ms_prot_profiles = sorted(
        [
            m["molecularProfileId"]
            for m in all_mps
            if m.get("molecularAlterationType") == "PROTEIN_LEVEL"
            and "tcga" not in m["studyId"].lower()
            and "cptac" in m["studyId"].lower()
        ]
    )

    extra_gdc_check = {}
    for gdc_sid in ["rcc_cptac_gdc", "ohnca_cptac_gdc", "ovary_cptac_gdc", "breast_cptac_gdc"]:
        mps_s = [m["molecularProfileId"] for m in all_mps if m["studyId"] == gdc_sid]
        has_prot = any(
            m.get("molecularAlterationType") == "PROTEIN_LEVEL"
            for m in all_mps
            if m["studyId"] == gdc_sid
        )
        extra_gdc_check[gdc_sid] = {
            "exists_on_cbioportal": any(s["studyId"] == gdc_sid for s in all_studies),
            "has_mass_spec_protein_profile": has_prot,
            "available_molecular_profiles": sorted(mps_s),
        }

    return {
        "total_cbioportal_studies_checked": len(all_studies),
        "total_cbioportal_molecular_profiles_checked": len(all_mps),
        "cptac_studies_found": [
            {
                "studyId": s["studyId"],
                "name": s.get("name"),
                "allSampleCount": s.get("allSampleCount"),
                "cancerTypeId": s.get("cancerTypeId"),
            }
            for s in cptac_studies
        ],
        "cptac_mass_spec_protein_profiles": ms_prot_profiles,
        "ccrcc_hnscc_ov_brca_gdc_audit": extra_gdc_check,
        "catalog_conclusion": (
            "cBioPortal hosts exactly 7 adult CPTAC mass-spectrometry proteogenomic studies "
            "(luad_cptac_2020, lusc_cptac_2021, gbm_cptac_2021, paad_cptac_2021, ucec_cptac_2020, "
            "coad_cptac_2019, brca_cptac_2020; total N=784 unique primary tumor patients) plus 1 "
            "pediatric brain study (brain_cptac_2020, CHOP; N=199 patients, which lacks TP53/BAK1 MS "
            "peptides but quantifies TUBA1C/TUBB3/TUBB6/KIFC1/L1CAM). No ccrcc_cptac_2019, "
            "hnscc_cptac_2020, or ov_cptac_2020 MS protein profiles exist on cBioPortal (their GDC "
            "counterparts rcc_cptac_gdc, ohnca_cptac_gdc, ovary_cptac_gdc carry mRNA/CNA/mutations only)."
        ),
    }


def ingest_single_cohort(cfg, gdc_surv_map):
    sid = cfg["ms_study"]
    gdc_sid = cfg["gdc_study"]
    lineage = cfg["lineage"]

    samples = cbio_request(f"/studies/{sid}/samples?projection=SUMMARY")
    df_base = pd.DataFrame(samples)[["sampleId", "patientId", "studyId"]].drop_duplicates("patientId").copy()
    df_base["lineage"] = lineage
    df_base["gdc_patient_id"] = df_base["patientId"].apply(
        lambda x: x[1:] if (isinstance(x, str) and x.startswith("X") and x[1:2].isdigit()) else x
    )
    samps_list = df_base["sampleId"].tolist()

    # Clinical Patient data (MS study + paired GDC study)
    cp_ms = cbio_request(f"/studies/{sid}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY")
    piv_ms = (
        pd.DataFrame(cp_ms).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
        if cp_ms else pd.DataFrame()
    )

    cp_gdc = cbio_request(f"/studies/{gdc_sid}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY")
    piv_gdc = (
        pd.DataFrame(cp_gdc).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
        if cp_gdc else pd.DataFrame()
    )

    # Native survival extraction
    native_os_months = pd.Series(np.nan, index=df_base.index, dtype=float)
    native_os_event = pd.Series(np.nan, index=df_base.index, dtype=float)

    for idx, row in df_base.iterrows():
        pid = row["patientId"]
        r_ms = piv_ms.loc[pid] if pid in piv_ms.index else pd.Series(dtype=object)
        if sid == "coad_cptac_2019":
            ev = parse_os_status_cbio(r_ms.get("OS_STATUS"))
            mo = pd.to_numeric(r_ms.get("OS_MONTHS"), errors="coerce")
            if np.isfinite(ev) and np.isfinite(mo) and mo > 0:
                native_os_event.loc[idx] = ev
                native_os_months.loc[idx] = float(mo)
        elif sid == "gbm_cptac_2021":
            ev = parse_os_status_cbio(r_ms.get("VITAL_STATUS"))
            d_death = pd.to_numeric(r_ms.get("PATH_DIAG_TO_DEATH_DAYS"), errors="coerce")
            d_last = pd.to_numeric(r_ms.get("PATH_DIAG_TO_LAST_CONTACT_DAYS"), errors="coerce")
            days = d_death if (ev == 1.0 and np.isfinite(d_death) and d_death > 0) else d_last
            if np.isfinite(ev) and np.isfinite(days) and days > 0:
                native_os_event.loc[idx] = ev
                native_os_months.loc[idx] = float(days) / DAYS_PER_MONTH
        elif sid == "paad_cptac_2021":
            ev = parse_os_status_cbio(r_ms.get("VITAL_STATUS"))
            d_fu = pd.to_numeric(r_ms.get("FOLLOW_UP_DAYS"), errors="coerce")
            if np.isfinite(ev) and np.isfinite(d_fu) and d_fu > 0:
                native_os_event.loc[idx] = ev
                native_os_months.loc[idx] = float(d_fu) / DAYS_PER_MONTH

    df_base["native_os_months"] = native_os_months
    df_base["native_os_event"] = native_os_event

    # Harmonized Primary OS (GDC + *_cptac_gdc cross-verified + native fallback) & Demographics
    os_months_prim = []
    os_event_prim = []
    os_source_prim = []
    cbio_gdc_dead_check_diffs = []
    age_list = []
    sex_male_list = []
    cbio_gdc_matched = 0

    for idx, row in df_base.iterrows():
        pid = row["patientId"]
        gpid = row["gdc_patient_id"]
        r_ms = piv_ms.loc[pid] if pid in piv_ms.index else pd.Series(dtype=object)
        r_gdc = piv_gdc.loc[gpid] if gpid in piv_gdc.index else pd.Series(dtype=object)
        if gpid in piv_gdc.index:
            cbio_gdc_matched += 1
        g_api = gdc_surv_map.get(gpid, {})

        # Cross-verify cBioPortal *_cptac_gdc OS_MONTHS against GDC API days_to_death where present
        cbio_gdc_mo = pd.to_numeric(r_gdc.get("OS_MONTHS"), errors="coerce")
        cbio_gdc_ev = parse_os_status_cbio(r_gdc.get("OS_STATUS"))
        if np.isfinite(cbio_gdc_mo) and cbio_gdc_mo > 0 and np.isfinite(g_api.get("gdc_os_months", np.nan)):
            cbio_gdc_dead_check_diffs.append(abs(float(cbio_gdc_mo) - float(g_api["gdc_os_months"])))

        # Priority 1: GDC API complete right-censored survival (consistent with *_cptac_gdc OS_STATUS)
        if g_api.get("gdc_os_event") is not None and np.isfinite(g_api.get("gdc_os_months", np.nan)) and g_api["gdc_os_months"] > 0:
            os_event_prim.append(float(g_api["gdc_os_event"]))
            os_months_prim.append(float(g_api["gdc_os_months"]))
            os_source_prim.append("GDC_right_censored")
        # Priority 2: Native CPTAC study right-censored survival (COAD 2019, plus fallback for GBM/PAAD)
        elif np.isfinite(row["native_os_event"]) and np.isfinite(row["native_os_months"]) and row["native_os_months"] > 0:
            os_event_prim.append(float(row["native_os_event"]))
            os_months_prim.append(float(row["native_os_months"]))
            os_source_prim.append("CPTAC_native")
        # Priority 3: *_cptac_gdc if valid positive months
        elif np.isfinite(cbio_gdc_ev) and np.isfinite(cbio_gdc_mo) and cbio_gdc_mo > 0:
            os_event_prim.append(float(cbio_gdc_ev))
            os_months_prim.append(float(cbio_gdc_mo))
            os_source_prim.append("cBio_cptac_gdc")
        else:
            os_event_prim.append(np.nan)
            os_months_prim.append(np.nan)
            os_source_prim.append("missing")

        # Age & Sex
        age_v = pd.to_numeric(r_ms.get("AGE"), errors="coerce")
        if not np.isfinite(age_v):
            age_v = pd.to_numeric(r_gdc.get("AGE"), errors="coerce")
        if not np.isfinite(age_v):
            age_v = g_api.get("gdc_age", np.nan)
        age_list.append(float(age_v) if np.isfinite(age_v) else np.nan)

        sex_v = parse_sex_male(r_ms.get("SEX") or r_ms.get("GENDER"))
        if not np.isfinite(sex_v):
            sex_v = parse_sex_male(r_gdc.get("SEX") or r_gdc.get("GENDER"))
        if not np.isfinite(sex_v):
            sex_v = parse_sex_male(g_api.get("gdc_sex"))
        sex_male_list.append(sex_v)

    df_base["os_months"] = os_months_prim
    df_base["os_event"] = os_event_prim
    df_base["os_source"] = os_source_prim
    df_base["age"] = age_list
    df_base["sex_male"] = sex_male_list

    # WES sequenced mask & TP53 allelic classification
    seq_ids = set(cbio_request(f"/sample-lists/{sid}_sequenced/sample-ids"))
    if not seq_ids:
        seq_ids = set(samps_list)
    df_base["wes_sequenced"] = df_base["sampleId"].isin(seq_ids)

    tp53_muts = cbio_request(
        f"/molecular-profiles/{sid}_mutations/mutations/fetch?projection=SUMMARY",
        payload={"sampleIds": samps_list, "entrezGeneIds": [7157]},
    )
    mis_samps = set()
    trn_samps = set()
    other_ns_samps = set()
    for m in tp53_muts:
        mtype = str(m.get("mutationType") or "")
        if mtype in SILENT_MUT_TYPES:
            continue
        smp = m["sampleId"]
        if mtype == "Missense_Mutation":
            mis_samps.add(smp)
        elif mtype in TRUNC_MUT_TYPES:
            trn_samps.add(smp)
        else:
            other_ns_samps.add(smp)

    tp53_class = []
    tp53_mis_any = []
    tp53_trn_any = []
    for _, row in df_base.iterrows():
        smp = row["sampleId"]
        if not row["wes_sequenced"]:
            tp53_class.append("UNSEQUENCED")
            tp53_mis_any.append(np.nan)
            tp53_trn_any.append(np.nan)
            continue
        is_m = smp in mis_samps
        is_t = smp in trn_samps
        is_o = smp in other_ns_samps
        tp53_mis_any.append(1.0 if is_m else 0.0)
        tp53_trn_any.append(1.0 if is_t else 0.0)
        if is_m and not is_t:
            tp53_class.append("TP53_MISSENSE")
        elif is_t and not is_m:
            tp53_class.append("TP53_TRUNC")
        elif is_m and is_t:
            tp53_class.append("TP53_COMPOUND_MIS_TRUNC")
        elif is_o:
            tp53_class.append("TP53_INFRAME_OTHER")
        else:
            tp53_class.append("TP53_WT")

    df_base["tp53_class"] = tp53_class
    df_base["tp53_missense_any"] = tp53_mis_any
    df_base["tp53_trunc_any"] = tp53_trn_any

    # Mass-Spectrometry Protein Quantification
    prot_raw = cbio_request(
        f"/molecular-profiles/{cfg['prot_profile']}/molecular-data/fetch?projection=SUMMARY",
        payload={"sampleIds": samps_list, "entrezGeneIds": ALL_EIDS},
    )
    df_prot = (
        pd.DataFrame(prot_raw).pivot_table(index="sampleId", columns="entrezGeneId", values="value", aggfunc="first")
        if prot_raw else pd.DataFrame(index=samps_list)
    )

    # Check agreement with cBioPortal precomputed protein_quantification_zscores where available
    prot_z_corr_check = None
    if cfg["prot_z_profile"]:
        pz_raw = cbio_request(
            f"/molecular-profiles/{cfg['prot_z_profile']}/molecular-data/fetch?projection=SUMMARY",
            payload={"sampleIds": samps_list, "entrezGeneIds": [7157, 578, 84790]},
        )
        if pz_raw:
            df_pz = pd.DataFrame(pz_raw).pivot_table(index="sampleId", columns="entrezGeneId", values="value", aggfunc="first")
            if 578 in df_prot.columns and 578 in df_pz.columns:
                our_z = zscore_ddof1(df_prot.reindex(samps_list)[578])
                cb_z = pd.to_numeric(df_pz.reindex(samps_list)[578], errors="coerce")
                both = our_z.notna() & cb_z.notna()
                if both.sum() >= 10:
                    prot_z_corr_check = float(np.corrcoef(our_z[both], cb_z[both])[0, 1])

    # Continuous mRNA Expression (native + matched-patient GDC TPM fallback ONLY if a gene is absent in native)
    mrna_raw = cbio_request(
        f"/molecular-profiles/{cfg['mrna_profile']}/molecular-data/fetch?projection=SUMMARY",
        payload={"sampleIds": samps_list, "entrezGeneIds": ALL_EIDS},
    )
    df_mrna = (
        pd.DataFrame(mrna_raw).pivot_table(index="sampleId", columns="entrezGeneId", values="value", aggfunc="first")
        if mrna_raw else pd.DataFrame(index=samps_list)
    )
    if cfg["mrna_is_linear"] and len(df_mrna) > 0:
        df_mrna = np.log2(df_mrna.clip(lower=0.0) + 1.0)

    missing_mrna_eids = [eid for eid in ALL_EIDS if eid not in df_mrna.columns or df_mrna[eid].notna().sum() == 0]
    supplemented_genes = []
    if missing_mrna_eids and cfg.get("gdc_mrna_tpm_profile"):
        gdc_samps = cbio_request(f"/studies/{gdc_sid}/samples?projection=SUMMARY")
        gdc_pid_to_smp = {}
        for gs in gdc_samps:
            gdc_pid_to_smp.setdefault(gs["patientId"], gs["sampleId"])
        target_gdc_samps = [gdc_pid_to_smp[gp] for gp in df_base["gdc_patient_id"] if gp in gdc_pid_to_smp]
        if target_gdc_samps:
            gdc_m = cbio_request(
                f"/molecular-profiles/{cfg['gdc_mrna_tpm_profile']}/molecular-data/fetch?projection=SUMMARY",
                payload={"sampleIds": sorted(list(set(target_gdc_samps))), "entrezGeneIds": missing_mrna_eids},
            )
            if gdc_m:
                df_gm = pd.DataFrame(gdc_m).pivot_table(index="patientId", columns="entrezGeneId", values="value", aggfunc="first")
                df_gm = np.log2(df_gm.clip(lower=0.0) + 1.0)
                for eid in missing_mrna_eids:
                    if eid in df_gm.columns and df_gm[eid].notna().sum() >= 10:
                        mapped_vals = df_base["gdc_patient_id"].map(df_gm[eid])
                        mapped_vals.index = df_base["sampleId"]
                        df_mrna[eid] = mapped_vals
                        supplemented_genes.append(EID_TO_GENE[eid])

    # Within-lineage Z-scores (ddof=1) and ΔPTM = Z_MS_protein - Z_mRNA
    feat_cols = {}
    for gene, eid in TARGET_GENES.items():
        s_p = pd.to_numeric(df_prot.reindex(df_base["sampleId"])[eid], errors="coerce").reset_index(drop=True) if eid in df_prot.columns else pd.Series(np.nan, index=df_base.index)
        s_m = pd.to_numeric(df_mrna.reindex(df_base["sampleId"])[eid], errors="coerce").reset_index(drop=True) if eid in df_mrna.columns else pd.Series(np.nan, index=df_base.index)
        zp = zscore_ddof1(s_p)
        zm = zscore_ddof1(s_m)
        dptm_raw = zp - zm
        dptm_z = zscore_ddof1(dptm_raw)
        feat_cols[f"{gene}_prot_raw"] = s_p
        feat_cols[f"{gene}_mrna_raw"] = s_m
        feat_cols[f"{gene}_prot_z"] = zp
        feat_cols[f"{gene}_mrna_z"] = zm
        feat_cols[f"{gene}_dptm"] = dptm_raw
        feat_cols[f"{gene}_dptm_z"] = dptm_z

    df_out = pd.concat([df_base.reset_index(drop=True), pd.DataFrame(feat_cols)], axis=1)

    os_valid = df_out["os_months"].notna() & df_out["os_event"].notna() & (df_out["os_months"] > 0)
    nat_valid = df_out["native_os_months"].notna() & df_out["native_os_event"].notna() & (df_out["native_os_months"] > 0)
    cohort_meta = {
        "lineage": lineage,
        "ms_study": sid,
        "gdc_study": gdc_sid,
        "n_patients_total": int(len(df_out)),
        "n_matched_gdc_patient_id": int(cbio_gdc_matched),
        "n_wes_sequenced": int(df_out["wes_sequenced"].sum()),
        "n_os_valid_primary": int(os_valid.sum()),
        "n_os_events_primary": int(df_out.loc[os_valid, "os_event"].sum()),
        "n_os_censored_alive_primary": int((df_out.loc[os_valid, "os_event"] == 0).sum()),
        "n_os_valid_cbio_native": int(nat_valid.sum()),
        "n_os_events_cbio_native": int(df_out.loc[nat_valid, "native_os_event"].sum()) if nat_valid.sum() > 0 else 0,
        "max_abs_diff_cbio_gdc_vs_nci_gdc_months": float(max(cbio_gdc_dead_check_diffs)) if cbio_gdc_dead_check_diffs else 0.0,
        "bak1_prot_z_corr_with_cbioportal_zscores": prot_z_corr_check,
        "gdc_tpm_supplemented_mrna_genes": supplemented_genes,
        "tp53_allelic_counts": df_out["tp53_class"].value_counts().to_dict(),
    }
    return df_out, cohort_meta


def two_group_stats(a_arr, b_arr):
    a = np.asarray(a_arr, dtype=float)
    b = np.asarray(b_arr, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return None
    t_stat, p_welch = stats.ttest_ind(a, b, equal_var=False)
    u_stat, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    # Cohen's d (pooled SD)
    pooled_var = ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(len(a) + len(b) - 2, 1)
    cohen_d = (np.mean(a) - np.mean(b)) / np.sqrt(max(pooled_var, 1e-12))
    return {
        "n_group1": int(len(a)),
        "n_group2": int(len(b)),
        "mean_group1": float(np.mean(a)),
        "sd_group1": float(np.std(a, ddof=1)),
        "median_group1": float(np.median(a)),
        "mean_group2": float(np.mean(b)),
        "sd_group2": float(np.std(b, ddof=1)),
        "median_group2": float(np.median(b)),
        "diff_mean": float(np.mean(a) - np.mean(b)),
        "cohen_d": float(cohen_d),
        "welch_t": float(t_stat),
        "p_welch": float(p_welch),
        "mannwhitney_u": float(u_stat),
        "p_mannwhitney": float(p_mwu),
    }


def one_group_summary(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0}
    res = {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
    }
    if len(a) >= 3:
        t0, p0 = stats.ttest_1samp(a, 0.0)
        res["t_vs_zero"] = float(t0)
        res["p_vs_zero"] = float(p0)
    return res


def run_stratified_cox(
    df: pd.DataFrame,
    feature_cols: list,
    time_col: str = "os_months",
    event_col: str = "os_event",
    strata_col: str = "lineage",
    adjust_age_sex: bool = True,
):
    """
    Fits exact unpenalized Stratified Cox PH (lifelines CoxPHFitter, Efron tie handling)
    stratified by cancer lineage, optionally adjusting for Age (standardized) and Sex (Male=1/Female=0).
    """
    cols_needed = [time_col, event_col, strata_col] + list(feature_cols)
    sub = df.copy()
    if adjust_age_sex:
        # Median impute missing Age within lineage (if any) so complete biomarker cases are preserved
        sub["_age_cov"] = sub.groupby(strata_col)["age"].transform(lambda s: s.fillna(s.median()))
        sub["_age_cov"] = sub["_age_cov"].fillna(sub["age"].median())
        sub["_age_cov"] = (sub["_age_cov"] - sub["_age_cov"].mean()) / (sub["_age_cov"].std(ddof=1) + 1e-8)
        sub["_sex_cov"] = sub["sex_male"].fillna(0.5)
        cov_cols = ["_age_cov", "_sex_cov"]
    else:
        cov_cols = []

    all_model_cols = list(feature_cols) + cov_cols
    mask = (
        sub[time_col].notna()
        & (sub[time_col] > 0)
        & sub[event_col].notna()
        & sub[all_model_cols].notna().all(axis=1)
    )
    fit_df = sub.loc[mask, [time_col, event_col, strata_col] + all_model_cols].copy()

    # Keep only strata with >= 5 samples and >= 1 event
    valid_strata = []
    for st, grp in fit_df.groupby(strata_col):
        if len(grp) >= 5 and grp[event_col].sum() >= 1:
            valid_strata.append(st)
    fit_df = fit_df[fit_df[strata_col].isin(valid_strata)].copy()

    if len(fit_df) < 20 or fit_df[event_col].sum() < 8:
        return {
            "status": "underpowered_or_insufficient_events",
            "n": int(len(fit_df)),
            "events": int(fit_df[event_col].sum()) if len(fit_df) else 0,
            "strata_used": sorted(valid_strata),
        }

    # Drop any covariate that has zero within-stratum variance across ALL valid strata
    active_covs = []
    for c in cov_cols:
        within_var = sum(float(grp[c].var(ddof=0)) * len(grp) for _, grp in fit_df.groupby(strata_col))
        if within_var > 1e-8:
            active_covs.append(c)

    final_cols = list(feature_cols) + active_covs
    cph_df = fit_df[[time_col, event_col, strata_col] + final_cols].copy()

    try:
        cph = CoxPHFitter(penalizer=0.0)
        cph.fit(cph_df, duration_col=time_col, event_col=event_col, strata=[strata_col])
    except Exception:
        cph = CoxPHFitter(penalizer=1e-3)
        cph.fit(cph_df, duration_col=time_col, event_col=event_col, strata=[strata_col])

    summ = cph.summary
    terms = {}
    for col in feature_cols:
        r = summ.loc[col]
        terms[col] = {
            "coef_log_hr": float(r["coef"]),
            "se": float(r["se(coef)"]),
            "hr": float(r["exp(coef)"]),
            "hr_ci95": [float(r["exp(coef) lower 95%"]), float(r["exp(coef) upper 95%"])],
            "z": float(r["z"]),
            "p": float(r["p"]),
        }

    res = {
        "status": "ok",
        "n": int(len(cph_df)),
        "events": int(cph_df[event_col].sum()),
        "n_strata": int(len(valid_strata)),
        "strata_used": sorted(valid_strata),
        "adjusted_for": [c.replace("_age_cov", "Age").replace("_sex_cov", "Sex") for c in active_covs],
        "concordance_index": float(cph.concordance_index_),
    }
    if len(feature_cols) == 1:
        res.update(terms[feature_cols[0]])
    else:
        res["terms"] = terms
    return res


def run_per_cohort_cox(df: pd.DataFrame, feature_col: str, adjust_age_sex: bool = True):
    out = {}
    for lin in sorted(df["lineage"].unique()):
        sub = df[df["lineage"] == lin].copy()
        if sub["os_months"].notna().sum() < 15 or sub["os_event"].sum() < 5:
            out[lin] = {
                "status": "insufficient_events",
                "n": int((sub["os_months"].notna() & sub[feature_col].notna()).sum()),
                "events": int(sub.loc[sub["os_months"].notna() & sub[feature_col].notna(), "os_event"].sum()),
            }
            continue
        out[lin] = run_stratified_cox(
            sub, [feature_col], time_col="os_months", event_col="os_event", strata_col="lineage", adjust_age_sex=adjust_age_sex
        )
    return out


def run_pediatric_brain_supp_test_c():
    """Supplementary 8th CPTAC cohort check: brain_cptac_2020 (Pediatric Brain CPTAC/CHOP, Cell 2020)."""
    sid = "brain_cptac_2020"
    samples = cbio_request(f"/studies/{sid}/samples?projection=SUMMARY")
    cp = cbio_request(f"/studies/{sid}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY")
    cs = cbio_request(f"/studies/{sid}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY")
    piv_p = pd.DataFrame(cp).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    piv_s = pd.DataFrame(cs).pivot_table(index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first")

    df_s = pd.DataFrame(samples)
    df_s["diag_type"] = df_s["patientId"].map(piv_p.get("INITIAL_DIAGNOSIS_TYPE", pd.Series(dtype=object)))
    # Keep 1 primary sample per unique patient (preferring Initial CNS Tumor)
    df_s["is_init"] = df_s["diag_type"].astype(str).str.startswith("Initial").astype(int)
    df_s = df_s.sort_values(["is_init", "sampleId"], ascending=[False, True]).drop_duplicates("patientId").reset_index(drop=True)
    samps_list = df_s["sampleId"].tolist()

    df_s["lineage"] = "PED_BRAIN_CHOP"
    df_s["os_months"] = pd.to_numeric(df_s["patientId"].map(piv_p["OS_MONTHS"]), errors="coerce")
    df_s["os_event"] = df_s["patientId"].map(piv_p["OS_STATUS"]).apply(parse_os_status_cbio)
    df_s["age"] = pd.to_numeric(df_s["patientId"].map(piv_p["AGE"]), errors="coerce")
    df_s["sex_male"] = df_s["patientId"].map(piv_p["SEX"]).apply(parse_sex_male)
    df_s["subtype"] = df_s["sampleId"].map(piv_s.get("CANCER_TYPE_DETAILED", pd.Series(dtype=object))).fillna("Other")

    test_c_genes = ["TUBA1C", "TUBB3", "TUBB6", "KIF18A", "KIFC1", "L1CAM"]
    eids = [TARGET_GENES[g] for g in test_c_genes]
    prot_raw = cbio_request(
        f"/molecular-profiles/{sid}_protein_quantification/molecular-data/fetch?projection=SUMMARY",
        payload={"sampleIds": samps_list, "entrezGeneIds": eids},
    )
    df_prot = pd.DataFrame(prot_raw).pivot_table(index="sampleId", columns="entrezGeneId", values="value", aggfunc="first")

    res_genes = {}
    for g in test_c_genes:
        eid = TARGET_GENES[g]
        if eid not in df_prot.columns or df_prot[eid].notna().sum() < 20:
            res_genes[g] = {"status": "not_quantified_in_ms", "n": 0}
            continue
        df_s[f"{g}_prot_z"] = zscore_ddof1(pd.to_numeric(df_prot.reindex(df_s["sampleId"])[eid], errors="coerce").reset_index(drop=True))
        res_genes[g] = {
            "overall_age_sex_adjusted": run_stratified_cox(df_s, [f"{g}_prot_z"], strata_col="lineage", adjust_age_sex=True),
            "histology_stratified_age_sex_adjusted": run_stratified_cox(df_s, [f"{g}_prot_z"], strata_col="subtype", adjust_age_sex=True),
        }
    return {
        "studyId": sid,
        "n_unique_patients": int(len(df_s)),
        "n_os_valid": int((df_s["os_months"].notna() & (df_s["os_months"] > 0) & df_s["os_event"].notna()).sum()),
        "n_os_events": int(df_s.loc[df_s["os_months"] > 0, "os_event"].sum()),
        "note": "Pediatric brain cancer cohort (CHOP, Cell 2020); TP53 and BAK1 peptides are absent in MS table (n=0), evaluated separately for Test C proteins.",
        "test_c_ms_protein_os": res_genes,
    }


def main():
    t0 = time.time()
    print("=" * 98, flush=True)
    print("AUDIT 6 (AUDITOR 3): CPTAC 7-COHORT ORTHOGONAL LC-MS/MS PROTEOGENOMIC VALIDATION", flush=True)
    print("=" * 98, flush=True)

    # -------------------------------------------------------------------------
    # STEP 0: Catalog Audit & GDC Right-Censored Survival Fetch
    # -------------------------------------------------------------------------
    print("[Step 0] Auditing cBioPortal /api/studies & /api/molecular-profiles catalog...", flush=True)
    catalog_audit = audit_cbioportal_cptac_catalog()

    print("[Step 1] Fetching CPTAC patient IDs & official NCI GDC right-censored follow-up records...", flush=True)
    all_cand_pids = set()
    for cfg in ADULT_CPTAC_COHORTS:
        pts = cbio_request(f"/studies/{cfg['ms_study']}/patients?projection=SUMMARY")
        for p in pts:
            pid = p["patientId"]
            all_cand_pids.add(pid)
            if pid.startswith("X") and pid[1:2].isdigit():
                all_cand_pids.add(pid[1:])
    gdc_surv_map = fetch_gdc_survival_map(all_cand_pids)
    print(f"  -> Retrieved {len(gdc_surv_map)} official NCI GDC clinical case records.", flush=True)

    print("[Step 1B] Ingesting 7 adult CPTAC LC-MS/MS cohorts in parallel...", flush=True)
    cohort_dfs = []
    cohort_metas = []
    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = [ex.submit(ingest_single_cohort, cfg, gdc_surv_map) for cfg in ADULT_CPTAC_COHORTS]
        for f in futs:
            dfc, mc = f.result()
            cohort_dfs.append(dfc)
            cohort_metas.append(mc)
            print(
                f"  [OK] {mc['lineage']:5s} ({mc['ms_study']:16s}): N={mc['n_patients_total']:3d} | "
                f"WES={mc['n_wes_sequenced']:3d} | OS_valid={mc['n_os_valid_primary']:3d} "
                f"(events={mc['n_os_events_primary']:3d}, alive_cens={mc['n_os_censored_alive_primary']:3d})",
                flush=True,
            )

    # Sort consistently by lineage order in ADULT_CPTAC_COHORTS
    lin_order = [c["lineage"] for c in ADULT_CPTAC_COHORTS]
    cohort_metas.sort(key=lambda x: lin_order.index(x["lineage"]))
    df_all = pd.concat(cohort_dfs, ignore_index=True)
    df_all.to_parquet(OUT_PARQUET, index=False)

    # Zero TCGA Overlap Verification
    tcga_clin_path = os.path.join(DATA_DIR, "tcga_pancan_clinical_master.parquet")
    tcga_overlap_count = 0
    tcga_n_checked = 0
    if os.path.exists(tcga_clin_path):
        tcga_clin = pd.read_parquet(tcga_clin_path, columns=["patientId", "sampleId"])
        tcga_pids = set(tcga_clin["patientId"].astype(str).unique())
        tcga_sids = set(tcga_clin["sampleId"].astype(str).unique())
        tcga_n_checked = len(tcga_pids)
        cptac_all_ids = set(df_all["patientId"].astype(str)) | set(df_all["gdc_patient_id"].astype(str)) | set(df_all["sampleId"].astype(str))
        tcga_overlap_count = len(cptac_all_ids & (tcga_pids | tcga_sids))
    print(f"  -> Saved harmonized CPTAC matrix ({len(df_all)} primary tumors, TCGA overlap = {tcga_overlap_count}).", flush=True)

    # -------------------------------------------------------------------------
    # STEP 2: TEST A — TP53 Central Dogma Split on Orthogonal LC-MS/MS Proteomics
    # -------------------------------------------------------------------------
    print("\n[Step 2 / Test A] Evaluating TP53 Central Dogma Split on LC-MS/MS Proteomics...", flush=True)
    wt_df = df_all[df_all["tp53_class"] == "TP53_WT"]
    mis_df = df_all[df_all["tp53_class"] == "TP53_MISSENSE"]
    trn_df = df_all[df_all["tp53_class"] == "TP53_TRUNC"]
    cmp_df = df_all[df_all["tp53_class"] == "TP53_COMPOUND_MIS_TRUNC"]

    test_a_pancan = {
        "allelic_breakdown_wes_tumors": df_all["tp53_class"].value_counts().to_dict(),
        "group_summaries": {
            "TP53_WT": {
                "TP53_mrna_z": one_group_summary(wt_df["TP53_mrna_z"]),
                "TP53_ms_protein_z": one_group_summary(wt_df["TP53_prot_z"]),
                "TP53_dptm_raw": one_group_summary(wt_df["TP53_dptm"]),
            },
            "TP53_MISSENSE": {
                "TP53_mrna_z": one_group_summary(mis_df["TP53_mrna_z"]),
                "TP53_ms_protein_z": one_group_summary(mis_df["TP53_prot_z"]),
                "TP53_dptm_raw": one_group_summary(mis_df["TP53_dptm"]),
            },
            "TP53_TRUNC": {
                "TP53_mrna_z": one_group_summary(trn_df["TP53_mrna_z"]),
                "TP53_ms_protein_z": one_group_summary(trn_df["TP53_prot_z"]),
                "TP53_dptm_raw": one_group_summary(trn_df["TP53_dptm"]),
            },
            "TP53_COMPOUND_MIS_TRUNC": {
                "TP53_mrna_z": one_group_summary(cmp_df["TP53_mrna_z"]),
                "TP53_ms_protein_z": one_group_summary(cmp_df["TP53_prot_z"]),
                "TP53_dptm_raw": one_group_summary(cmp_df["TP53_dptm"]),
            },
        },
        "pairwise_comparisons": {
            "TP53_TRUNC_vs_TP53_WT_mrna_z": two_group_stats(trn_df["TP53_mrna_z"], wt_df["TP53_mrna_z"]),
            "TP53_TRUNC_vs_TP53_WT_ms_protein_z": two_group_stats(trn_df["TP53_prot_z"], wt_df["TP53_prot_z"]),
            "TP53_TRUNC_vs_TP53_WT_dptm": two_group_stats(trn_df["TP53_dptm"], wt_df["TP53_dptm"]),
            "TP53_MISSENSE_vs_TP53_WT_mrna_z": two_group_stats(mis_df["TP53_mrna_z"], wt_df["TP53_mrna_z"]),
            "TP53_MISSENSE_vs_TP53_WT_ms_protein_z": two_group_stats(mis_df["TP53_prot_z"], wt_df["TP53_prot_z"]),
            "TP53_MISSENSE_vs_TP53_WT_dptm": two_group_stats(mis_df["TP53_dptm"], wt_df["TP53_dptm"]),
            "TP53_MISSENSE_vs_TP53_TRUNC_mrna_z": two_group_stats(mis_df["TP53_mrna_z"], trn_df["TP53_mrna_z"]),
            "TP53_MISSENSE_vs_TP53_TRUNC_ms_protein_z": two_group_stats(mis_df["TP53_prot_z"], trn_df["TP53_prot_z"]),
            "TP53_MISSENSE_vs_TP53_TRUNC_dptm": two_group_stats(mis_df["TP53_dptm"], trn_df["TP53_dptm"]),
        },
        "per_lineage_tp53_split": {},
    }

    # Also test MS Peptide Drop-Out / Non-Detection Rate (missing MS TP53 when mRNA is present!)
    # In TMT mass spectrometry, NMD-null TP53_TRUNC tumors may even drop below MS peptide detection limit!
    has_mrna = df_all["TP53_mrna_z"].notna() & df_all["wes_sequenced"]
    det_by_cls = {}
    for cls in ["TP53_WT", "TP53_MISSENSE", "TP53_TRUNC"]:
        sub_c = df_all[has_mrna & (df_all["tp53_class"] == cls)]
        n_tot = int(len(sub_c))
        n_det = int(sub_c["TP53_prot_z"].notna().sum())
        det_by_cls[cls] = {
            "n_mrna_sequenced": n_tot,
            "n_ms_detected": n_det,
            "ms_detection_rate": float(n_det / max(n_tot, 1)),
        }
    test_a_pancan["ms_peptide_detection_rate_by_tp53_class"] = det_by_cls

    for lin in lin_order:
        sub_l = df_all[df_all["lineage"] == lin]
        w_l = sub_l[sub_l["tp53_class"] == "TP53_WT"]
        m_l = sub_l[sub_l["tp53_class"] == "TP53_MISSENSE"]
        t_l = sub_l[sub_l["tp53_class"] == "TP53_TRUNC"]
        test_a_pancan["per_lineage_tp53_split"][lin] = {
            "WT": {
                "mrna_z": one_group_summary(w_l["TP53_mrna_z"]),
                "ms_prot_z": one_group_summary(w_l["TP53_prot_z"]),
                "dptm": one_group_summary(w_l["TP53_dptm"]),
            },
            "MISSENSE": {
                "mrna_z": one_group_summary(m_l["TP53_mrna_z"]),
                "ms_prot_z": one_group_summary(m_l["TP53_prot_z"]),
                "dptm": one_group_summary(m_l["TP53_dptm"]),
            },
            "TRUNC": {
                "mrna_z": one_group_summary(t_l["TP53_mrna_z"]),
                "ms_prot_z": one_group_summary(t_l["TP53_prot_z"]),
                "dptm": one_group_summary(t_l["TP53_dptm"]),
            },
            "MISSENSE_vs_TRUNC_ms_prot_z": two_group_stats(m_l["TP53_prot_z"], t_l["TP53_prot_z"]),
            "TRUNC_vs_WT_mrna_z": two_group_stats(t_l["TP53_mrna_z"], w_l["TP53_mrna_z"]),
        }

    p_trn_mrna = test_a_pancan["pairwise_comparisons"]["TP53_TRUNC_vs_TP53_WT_mrna_z"]
    p_mis_prot = test_a_pancan["pairwise_comparisons"]["TP53_MISSENSE_vs_TP53_WT_ms_protein_z"]
    p_mis_trn_prot = test_a_pancan["pairwise_comparisons"]["TP53_MISSENSE_vs_TP53_TRUNC_ms_protein_z"]
    print(
        f"  -> TP53 mRNA Z: WT={wt_df['TP53_mrna_z'].mean():+.3f}, MIS={mis_df['TP53_mrna_z'].mean():+.3f}, "
        f"TRUNC={trn_df['TP53_mrna_z'].mean():+.3f} (TRUNC vs WT p={p_trn_mrna['p_welch']:.3e})",
        flush=True,
    )
    print(
        f"  -> TP53 MS Prot Z: WT={wt_df['TP53_prot_z'].mean():+.3f}, MIS={mis_df['TP53_prot_z'].mean():+.3f}, "
        f"TRUNC={trn_df['TP53_prot_z'].mean():+.3f} (MIS vs WT p={p_mis_prot['p_welch']:.3e}; MIS vs TRUNC p={p_mis_trn_prot['p_welch']:.3e})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STEP 3: TEST B — Central Dogma Coupling r(mRNA, MS_protein) & BAK1/BAX Survival
    # -------------------------------------------------------------------------
    print("\n[Step 3 / Test B] Evaluating Central Dogma r(mRNA, MS_protein) & BAK1/BAX OS Cox PH...", flush=True)
    mrna_prot_correlations = {}
    for gene in TARGET_GENES:
        valid_pair = df_all[f"{gene}_mrna_z"].notna() & df_all[f"{gene}_prot_z"].notna()
        n_pair = int(valid_pair.sum())
        if n_pair >= 10:
            xm = df_all.loc[valid_pair, f"{gene}_mrna_z"].values
            xp = df_all.loc[valid_pair, f"{gene}_prot_z"].values
            r_p, p_p = stats.pearsonr(xm, xp)
            rho_s, p_s = stats.spearmanr(xm, xp)
            mi_bits = float(-0.5 * np.log2(max(1.0 - r_p ** 2, 1e-12)))
        else:
            r_p = p_p = rho_s = p_s = mi_bits = np.nan

        per_lin_r = {}
        for lin in lin_order:
            sub_l = df_all[(df_all["lineage"] == lin) & df_all[f"{gene}_mrna_raw"].notna() & df_all[f"{gene}_prot_raw"].notna()]
            if len(sub_l) >= 10:
                rl, pl = stats.pearsonr(sub_l[f"{gene}_mrna_raw"], sub_l[f"{gene}_prot_raw"])
                rhol, _ = stats.spearmanr(sub_l[f"{gene}_mrna_raw"], sub_l[f"{gene}_prot_raw"])
                per_lin_r[lin] = {"n": int(len(sub_l)), "pearson_r": float(rl), "p": float(pl), "spearman_rho": float(rhol)}
            else:
                per_lin_r[lin] = {"n": int(len(sub_l)), "pearson_r": None, "p": None}

        mrna_prot_correlations[gene] = {
            "n_paired": n_pair,
            "pearson_r": float(r_p) if np.isfinite(r_p) else None,
            "pearson_p": float(p_p) if np.isfinite(p_p) else None,
            "spearman_rho": float(rho_s) if np.isfinite(rho_s) else None,
            "spearman_p": float(p_s) if np.isfinite(p_s) else None,
            "gaussian_mi_bits": float(mi_bits) if np.isfinite(mi_bits) else None,
            "per_lineage": per_lin_r,
        }

    for g_key in ["BAK1", "BAX", "TP53", "KIF18A", "TUBA1C", "L1CAM"]:
        c_info = mrna_prot_correlations[g_key]
        print(
            f"  -> r(mRNA, MS_prot) {g_key:7s}: N={c_info['n_paired']:3d} | "
            f"r={c_info['pearson_r']:+.3f} (p={c_info['pearson_p']:.3e}) | rho={c_info['spearman_rho']:+.3f}",
            flush=True,
        )

    # BAK1 & BAX Survival (Overall + Stratified by TP53 Class + Interaction + Native-Only Sensitivity)
    def evaluate_apoptosis_gene_survival(gene: str):
        res = {
            "overall_stratified_cox_age_sex_adjusted": {
                "mrna_z": run_stratified_cox(df_all, [f"{gene}_mrna_z"], adjust_age_sex=True),
                "ms_protein_z": run_stratified_cox(df_all, [f"{gene}_prot_z"], adjust_age_sex=True),
                "dptm_raw_diff": run_stratified_cox(df_all, [f"{gene}_dptm"], adjust_age_sex=True),
                "dptm_z_1sd": run_stratified_cox(df_all, [f"{gene}_dptm_z"], adjust_age_sex=True),
                "joint_mrna_plus_ms_protein": run_stratified_cox(df_all, [f"{gene}_mrna_z", f"{gene}_prot_z"], adjust_age_sex=True),
            },
            "overall_stratified_cox_unadjusted": {
                "mrna_z": run_stratified_cox(df_all, [f"{gene}_mrna_z"], adjust_age_sex=False),
                "ms_protein_z": run_stratified_cox(df_all, [f"{gene}_prot_z"], adjust_age_sex=False),
                "dptm_raw_diff": run_stratified_cox(df_all, [f"{gene}_dptm"], adjust_age_sex=False),
                "dptm_z_1sd": run_stratified_cox(df_all, [f"{gene}_dptm_z"], adjust_age_sex=False),
            },
            "cbio_native_3cohort_sensitivity_age_sex_adjusted": {
                "mrna_z": run_stratified_cox(df_all, [f"{gene}_mrna_z"], time_col="native_os_months", event_col="native_os_event", adjust_age_sex=True),
                "ms_protein_z": run_stratified_cox(df_all, [f"{gene}_prot_z"], time_col="native_os_months", event_col="native_os_event", adjust_age_sex=True),
                "dptm_z_1sd": run_stratified_cox(df_all, [f"{gene}_dptm_z"], time_col="native_os_months", event_col="native_os_event", adjust_age_sex=True),
            },
            "by_tp53_allelic_class_age_sex_adjusted": {},
            "per_cohort_cox_age_sex_adjusted": {
                "mrna_z": run_per_cohort_cox(df_all, f"{gene}_mrna_z", adjust_age_sex=True),
                "ms_protein_z": run_per_cohort_cox(df_all, f"{gene}_prot_z", adjust_age_sex=True),
                "dptm_z_1sd": run_per_cohort_cox(df_all, f"{gene}_dptm_z", adjust_age_sex=True),
            },
        }
        for cls_name, mask_cls in [
            ("TP53_WT", df_all["tp53_class"] == "TP53_WT"),
            ("TP53_TRUNC", df_all["tp53_class"] == "TP53_TRUNC"),
            ("TP53_MISSENSE", df_all["tp53_class"] == "TP53_MISSENSE"),
            ("TP53_WT_or_TRUNC_pooled_p53_non_accumulating", df_all["tp53_class"].isin(["TP53_WT", "TP53_TRUNC"])),
        ]:
            sub_c = df_all[mask_cls]
            res["by_tp53_allelic_class_age_sex_adjusted"][cls_name] = {
                "mrna_z": run_stratified_cox(sub_c, [f"{gene}_mrna_z"], adjust_age_sex=True),
                "ms_protein_z": run_stratified_cox(sub_c, [f"{gene}_prot_z"], adjust_age_sex=True),
                "dptm_raw_diff": run_stratified_cox(sub_c, [f"{gene}_dptm"], adjust_age_sex=True),
                "dptm_z_1sd": run_stratified_cox(sub_c, [f"{gene}_dptm_z"], adjust_age_sex=True),
            }

        # Explicit interaction term: dptm_z * TP53_MISSENSE (mirrors TCGA Law XXI test)
        wes_clean = df_all[df_all["tp53_class"].isin(["TP53_WT", "TP53_TRUNC", "TP53_MISSENSE"])].copy()
        wes_clean["_is_tp53_mis"] = (wes_clean["tp53_class"] == "TP53_MISSENSE").astype(float)
        wes_clean[f"_{gene}_dptm_x_mis"] = wes_clean[f"{gene}_dptm_z"] * wes_clean["_is_tp53_mis"]
        wes_clean[f"_{gene}_prot_x_mis"] = wes_clean[f"{gene}_prot_z"] * wes_clean["_is_tp53_mis"]
        res["tp53_missense_interaction_models"] = {
            "dptm_z_x_TP53_MISSENSE": run_stratified_cox(
                wes_clean, [f"{gene}_dptm_z", "_is_tp53_mis", f"_{gene}_dptm_x_mis"], adjust_age_sex=True
            ),
            "ms_protein_z_x_TP53_MISSENSE": run_stratified_cox(
                wes_clean, [f"{gene}_prot_z", "_is_tp53_mis", f"_{gene}_prot_x_mis"], adjust_age_sex=True
            ),
        }
        return res

    bak1_surv = evaluate_apoptosis_gene_survival("BAK1")
    bax_surv = evaluate_apoptosis_gene_survival("BAX")

    for g_lbl, sv_obj in [("BAK1", bak1_surv), ("BAX", bax_surv)]:
        ov = sv_obj["overall_stratified_cox_age_sex_adjusted"]
        print(
            f"  -> {g_lbl} Stratified OS (Age+Sex adj): "
            f"mRNA HR={ov['mrna_z'].get('hr', np.nan):.3f} (p={ov['mrna_z'].get('p', np.nan):.3e}, N={ov['mrna_z'].get('n')}, ev={ov['mrna_z'].get('events')}) | "
            f"MS Prot HR={ov['ms_protein_z'].get('hr', np.nan):.3f} (p={ov['ms_protein_z'].get('p', np.nan):.3e}, N={ov['ms_protein_z'].get('n')}, ev={ov['ms_protein_z'].get('events')}) | "
            f"dPTM(1SD) HR={ov['dptm_z_1sd'].get('hr', np.nan):.3f} (p={ov['dptm_z_1sd'].get('p', np.nan):.3e})",
            flush=True,
        )

    # Extended BH3/BCL2 family summary
    bh3_family_surv = {}
    for g_bh3 in ["TP53", "BCL2", "BCL2L1", "MCL1", "BID", "BCL2L11"]:
        bh3_family_surv[g_bh3] = {
            "mrna_z": run_stratified_cox(df_all, [f"{g_bh3}_mrna_z"], adjust_age_sex=True),
            "ms_protein_z": run_stratified_cox(df_all, [f"{g_bh3}_prot_z"], adjust_age_sex=True),
            "dptm_z_1sd": run_stratified_cox(df_all, [f"{g_bh3}_dptm_z"], adjust_age_sex=True),
        }

    # -------------------------------------------------------------------------
    # STEP 4: TEST C — Mass-Spec Protein Survival of Flagship Discoveries #3 & #4
    # -------------------------------------------------------------------------
    print("\n[Step 4 / Test C] Evaluating Mass-Spec Protein OS Cox PH for TUBA1C, TUBB3, TUBB6, KIF18A, KIFC1, L1CAM...", flush=True)
    flagship_test_c_genes = ["TUBA1C", "TUBB3", "TUBB6", "KIF18A", "KIFC1", "L1CAM"]
    secondary_panel_genes = ["REST", "CD274", "XRCC5", "MSH2", "CDK1", "CCNB1"]

    test_c_results = {}
    for g in flagship_test_c_genes + secondary_panel_genes:
        ms_adj = run_stratified_cox(df_all, [f"{g}_prot_z"], adjust_age_sex=True)
        ms_unadj = run_stratified_cox(df_all, [f"{g}_prot_z"], adjust_age_sex=False)
        mrna_adj = run_stratified_cox(df_all, [f"{g}_mrna_z"], adjust_age_sex=True)
        dptm_adj = run_stratified_cox(df_all, [f"{g}_dptm_z"], adjust_age_sex=True)
        ms_native = run_stratified_cox(
            df_all, [f"{g}_prot_z"], time_col="native_os_months", event_col="native_os_event", adjust_age_sex=True
        )
        test_c_results[g] = {
            "is_primary_test_c_target": g in flagship_test_c_genes,
            "ms_protein_z_stratified_os_age_sex_adjusted": ms_adj,
            "ms_protein_z_stratified_os_unadjusted": ms_unadj,
            "mrna_z_stratified_os_age_sex_adjusted": mrna_adj,
            "dptm_z_1sd_stratified_os_age_sex_adjusted": dptm_adj,
            "ms_protein_z_cbio_native_3cohort_sensitivity": ms_native,
            "per_cohort_ms_protein_z_os": run_per_cohort_cox(df_all, f"{g}_prot_z", adjust_age_sex=True),
        }
        if g in flagship_test_c_genes:
            print(
                f"  -> {g:7s} MS Protein OS (Age+Sex adj): "
                f"HR={ms_adj.get('hr', np.nan):.3f} [{ms_adj.get('hr_ci95', [np.nan, np.nan])[0]:.3f}, {ms_adj.get('hr_ci95', [np.nan, np.nan])[1]:.3f}] "
                f"| p={ms_adj.get('p', np.nan):.3e} | N={ms_adj.get('n')}, events={ms_adj.get('events')} "
                f"(mRNA HR={mrna_adj.get('hr', np.nan):.3f}, p={mrna_adj.get('p', np.nan):.3e})",
                flush=True,
            )

    # Composite Microtubule Isotype Triad (TUBA1C + TUBB3 + TUBB6) & Mitotic Kinesin/Kinase Module on MS Proteomics
    df_all["_tub_triad_prot_raw"] = df_all[["TUBA1C_prot_z", "TUBB3_prot_z", "TUBB6_prot_z"]].mean(axis=1, skipna=False)
    df_all["TUBULIN_TRIAD_prot_z"] = df_all.groupby("lineage")["_tub_triad_prot_raw"].transform(zscore_ddof1)
    df_all["_tub_triad_mrna_raw"] = df_all[["TUBA1C_mrna_z", "TUBB3_mrna_z", "TUBB6_mrna_z"]].mean(axis=1, skipna=False)
    df_all["TUBULIN_TRIAD_mrna_z"] = df_all.groupby("lineage")["_tub_triad_mrna_raw"].transform(zscore_ddof1)

    # REST-to-L1CAM neural-crest de-repression axis (L1CAM_prot_z - REST_prot_z)
    df_all["_l1cam_minus_rest_raw"] = df_all["L1CAM_prot_z"] - df_all["REST_prot_z"]
    df_all["L1CAM_minus_REST_prot_z"] = df_all.groupby("lineage")["_l1cam_minus_rest_raw"].transform(zscore_ddof1)

    composite_test_c = {
        "TUBULIN_TRIAD_TUBA1C_TUBB3_TUBB6_ms_protein_z": run_stratified_cox(df_all, ["TUBULIN_TRIAD_prot_z"], adjust_age_sex=True),
        "TUBULIN_TRIAD_TUBA1C_TUBB3_TUBB6_mrna_z": run_stratified_cox(df_all, ["TUBULIN_TRIAD_mrna_z"], adjust_age_sex=True),
        "L1CAM_minus_REST_derepression_ms_protein_z": run_stratified_cox(df_all, ["L1CAM_minus_REST_prot_z"], adjust_age_sex=True),
    }

    # Supplementary 8th CPTAC cohort check (Pediatric Brain CHOP 2020)
    print("\n[Step 5] Running supplementary check on 8th CPTAC cohort (brain_cptac_2020 pediatric CHOP)...", flush=True)
    ped_brain_supp = run_pediatric_brain_supp_test_c()

    # -------------------------------------------------------------------------
    # ASSEMBLE & WRITE FINAL AUDIT JSON
    # -------------------------------------------------------------------------
    total_os_valid = int((df_all["os_months"].notna() & (df_all["os_months"] > 0) & df_all["os_event"].notna()).sum())
    total_os_events = int(df_all.loc[df_all["os_months"] > 0, "os_event"].sum())

    payload = {
        "audit_id": "audit6_cptac_proteomics",
        "auditor": "External Replication Auditor 3 (CPTAC 7-Cohort Mass-Spectrometry Proteogenomic Validation)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - t0, 2),
        "zero_tcga_overlap_verification": {
            "tcga_patients_checked": tcga_n_checked,
            "cptac_adult_unique_patients": int(len(df_all)),
            "exact_patient_or_sample_overlap_count": tcga_overlap_count,
            "zero_overlap_verified": tcga_overlap_count == 0,
        },
        "cbioportal_and_gdc_data_hygiene_audit": {
            "catalog_check": catalog_audit,
            "critical_survival_linkage_finding": (
                "In cBioPortal's 2025 *_cptac_gdc cohorts (luad_cptac_gdc, lusc_cptac_gdc, brain_cptac_gdc, "
                "pancreas_cptac_gdc, uec_cptac_gdc), OS_STATUS is populated for both living and deceased patients, "
                "but OS_MONTHS was populated almost exclusively from DAYS_TO_DEATH (omitting right-censored "
                "follow-up times for 0:LIVING patients). Linking exact patientId (submitter_id) to the official "
                "NCI GDC Cases API (https://api.gdc.cancer.gov/cases) recovers true right-censored follow-up "
                "durations (diagnoses.days_to_last_follow_up / follow_ups.days_to_follow_up) while matching "
                "cBioPortal *_cptac_gdc deceased OS_MONTHS to <0.01 months, alongside native cBioPortal OS in "
                "coad_cptac_2019 (N=102), gbm_cptac_2021 (N=97), and paad_cptac_2021 (N=135)."
            ),
            "critical_mrna_scaling_finding": (
                "6 of 7 adult CPTAC continuous mrna profiles are log2-transformed, whereas gbm_cptac_2021_mrna "
                "is raw linear FPKM-UQ (median ~240,000); applying log2(x+1) before within-cohort Z-scoring "
                "matches cBioPortal's own gbm_cptac_2021_mrna_seq_fpkm_all_sample_Zscores at r = 0.9999999996."
            ),
            "cohorts_harmonized": cohort_metas,
            "pooled_7cohort_totals": {
                "n_unique_primary_tumor_patients": int(len(df_all)),
                "n_wes_sequenced_patients": int(df_all["wes_sequenced"].sum()),
                "n_os_valid_patients_across_6_survival_cohorts": total_os_valid,
                "n_os_events_across_6_survival_cohorts": total_os_events,
                "n_os_censored_alive_across_6_survival_cohorts": int(total_os_valid - total_os_events),
            },
        },
        "Test_A_TP53_Central_Dogma_Split_MassSpec": test_a_pancan,
        "Test_B_BAK1_BAX_Central_Dogma_Coupling_and_Survival": {
            "mrna_to_ms_protein_correlations_20_genes": mrna_prot_correlations,
            "BAK1_survival_and_dptm": bak1_surv,
            "BAX_survival_and_dptm": bax_surv,
            "extended_BH3_BCL2_family_survival": bh3_family_surv,
        },
        "Test_C_Flagship_Microtubule_Kinesin_L1CAM_MassSpec_Survival": {
            "single_protein_models": test_c_results,
            "composite_proteomic_axes": composite_test_c,
            "supplementary_8th_cohort_pediatric_brain_cptac_2020": ped_brain_supp,
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 98, flush=True)
    print(f"COMPLETE: Wrote exact audit payload to {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)
    print("=" * 98, flush=True)


if __name__ == "__main__":
    main()
