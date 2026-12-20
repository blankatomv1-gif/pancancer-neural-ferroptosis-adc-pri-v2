#!/usr/bin/env python3
"""
Causal Experimental Perturbation Audit 6:
Broad DepMap 24Q4 Genome-Wide CRISPR-Cas9 Knockout Viability (DOI: 10.25452/figshare.plus.27993248)
+ cBioPortal CCLE Broad 2025 & 2019 Multi-Omics, Mass-Spec Proteomics, and Drug Pharmacology
+ Broad CCLE NP24 Pharmacological Profiling (Paclitaxel, Topotecan, Irinotecan).

Tests observational TCGA survival laws directly against wet-lab causal CRISPR-Cas9 gene knockout
lethality (Chronos scores) and pharmacological dose-response + TMT mass-spec proteomics across
>1,000 human cancer cell lines, using both unadjusted non-parametric/parametric tests and
OncoTree Lineage fixed-effects OLS models.
"""

import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import warnings
from scipy import stats
import statsmodels.api as sm

BASE_DIR = "."
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CRISPR_CACHE_CSV = os.path.join(DATA_DIR, "depmap_24q4_selected_crispr.csv")
MUT_CACHE_CSV = os.path.join(DATA_DIR, "depmap_24q4_selected_mutations.csv")
OUT_JSON = os.path.join(RESULTS_DIR, "audit6_depmap_causal_crispr.json")

# Broad DepMap 24Q4 Figshare URLs (Article 27993248)
FIGSHARE_URLS = {
    "model": "https://ndownloader.figshare.com/files/51065297",
    "signatures": "https://ndownloader.figshare.com/files/51065726",
    "growth_rate": "https://ndownloader.figshare.com/files/51065027",
    "hotspot_mut": "https://ndownloader.figshare.com/files/51065750",
    "damaging_mut": "https://ndownloader.figshare.com/files/51065747",
    "crispr_effect": "https://ndownloader.figshare.com/files/51064667",
}

CCLE_NP24_URL = (
    "https://data.broadinstitute.org/ccle_legacy_data/"
    "pharmacological_profiling/CCLE_NP24.2009_Drug_data_2015.02.24.csv"
)
CBIO_API = "https://www.cbioportal.org/api"

# Target genes for DepMap 24Q4 CRISPRGeneEffect streaming extraction
CRISPR_TARGET_GENES = [
    "KIF18A", "KIFC1", "PLK1", "AURKA", "TTK", "PKMYT1", "WEE1", "CHEK1",
    "POLQ", "WRN", "PRMT5", "MAT2A", "GPX4", "SLC7A11", "AIFM2", "ACSL4",
    "BAK1", "BAX", "BCL2", "BCL2L1", "MCL1", "TP53", "MDM2", "MDM4",
    "REST", "SRRM4", "L1CAM", "TUBA1C", "TUBB3", "TUBB6", "ERBB2", "TTLL12",
    "ATG5", "ATG7", "RPS6", "CREBBP", "EP300", "JAK1", "XRCC1", "EZH2",
    "INSM1", "SYP", "CHGA", "ZEB1", "VIM", "CDH1", "NFE2L2", "KEAP1", "DHODH",
]

MUT_MATRIX_TARGET_GENES = [
    "TP53", "KRAS", "BRAF", "PIK3CA", "APC", "RB1", "PTEN", "CDKN2A",
    "ARID1A", "KMT2D", "SETD2", "CREBBP", "SMARCA4", "KEAP1", "NFE2L2",
    "ERBB2", "STK11", "ATRX",
]

CBIO_TARGET_GENES = sorted(list(set([
    "REST", "SRRM4", "L1CAM", "SYP", "CHGA", "INSM1",
    "TUBA1C", "TUBB3", "TUBB6", "ABCB1", "CDKN2A", "MTAP",
    "TERT", "APC", "WRN", "MYC", "KMT2D", "SETD2", "ARID1A",
    "TP53", "MDM2", "MDM4", "BCL2", "BCL2L1", "MCL1", "BAK1", "BAX",
    "GPX4", "SLC7A11", "AIFM2", "ACSL4", "ZEB1", "VIM", "CDH1",
    "ERBB2", "TTLL12", "KIF18A", "KIFC1", "JAK1", "ATG5", "RPS6", "CREBBP",
])))

NON_CANCER_LINEAGES = {"Normal", "Fibroblast", "B lymphoblast", ""}
HEME_LINEAGES = {"Lymphoid", "Myeloid", "B lymphoblast"}
NEURAL_CREST_AND_CNS_LINEAGES = {"CNS/Brain", "Peripheral Nervous System", "Eye"}

PURE_EPITHELIAL_CARCINOMA_LINEAGES = {
    "Lung", "Esophagus/Stomach", "Bowel", "Breast", "Head and Neck",
    "Ovary/Fallopian Tube", "Kidney", "Pancreas", "Biliary Tract",
    "Uterus", "Bladder/Urinary Tract", "Liver", "Cervix", "Thyroid",
    "Prostate", "Ampulla of Vater", "Vulva/Vagina",
}


def cbio_request(path, payload=None, retries=3, timeout=60):
    url = f"{CBIO_API}{path}" if path.startswith("/") else path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "TCGA-Causal-Audit/1.0",
    }
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else []
        except Exception as e:
            if attempt == retries - 1:
                print(f"  [WARN] cBioPortal request failed for {path}: {e}", flush=True)
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def stream_selected_columns_from_csv(url, target_symbols, prefix="", retries=3):
    """
    Streams a large DepMap CSV line-by-line over HTTP, reading the header first and
    retaining ONLY column indices matching `target_symbols` (format: 'GENE (ENTREZ)').
    Uses <5 MB RAM even for 430 MB matrices.
    """
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                header_line = resp.readline().decode("utf-8").rstrip("\r\n")
                header = next(csv.reader([header_line]))
                selected_indices = []
                selected_names = []
                target_set = set(target_symbols)
                for idx, col in enumerate(header):
                    if idx == 0:
                        continue
                    sym = col.split(" (")[0].strip()
                    if sym in target_set:
                        selected_indices.append(idx)
                        selected_names.append(f"{prefix}{sym}" if prefix else sym)

                rows = []
                for raw_line in resp:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if not line:
                        continue
                    parts = next(csv.reader([line]))
                    model_id = parts[0].strip()
                    row_dict = {"ModelID": model_id}
                    for col_idx, col_name in zip(selected_indices, selected_names):
                        val_str = parts[col_idx].strip() if col_idx < len(parts) else ""
                        row_dict[col_name] = float(val_str) if val_str != "" else np.nan
                    rows.append(row_dict)
                return pd.DataFrame(rows)
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed streaming {url}: {e}") from e
            time.sleep(2.0 * (attempt + 1))
    return pd.DataFrame()


def fetch_depmap_24q4():
    print("[1/5] Fetching Broad DepMap 24Q4 metadata, signatures, mutations & CRISPRGeneEffect...", flush=True)
    t0 = time.time()

    # 1. Model.csv
    with urllib.request.urlopen(FIGSHARE_URLS["model"], timeout=60) as resp:
        model_df = pd.read_csv(io.BytesIO(resp.read()), low_memory=False)
    keep_model_cols = [
        "ModelID", "CellLineName", "StrippedCellLineName", "CCLEName",
        "DepmapModelType", "OncotreeLineage", "OncotreePrimaryDisease",
        "OncotreeSubtype", "OncotreeCode", "GrowthPattern", "EngineeredModel", "Sex",
    ]
    model_df = model_df[[c for c in keep_model_cols if c in model_df.columns]].copy()
    print(f"  Model.csv loaded: {len(model_df)} models ({time.time() - t0:.1f}s)", flush=True)

    # 2. OmicsSignatures.csv
    with urllib.request.urlopen(FIGSHARE_URLS["signatures"], timeout=60) as resp:
        sig_df = pd.read_csv(io.BytesIO(resp.read()))
    sig_df = sig_df.rename(columns={sig_df.columns[0]: "ModelID"})
    sig_df = sig_df.rename(columns={
        "MSIScore": "depmap_MSIScore",
        "Ploidy": "depmap_Ploidy",
        "LoHFraction": "depmap_LoHFraction",
        "WGD": "depmap_WGD",
        "CIN": "depmap_CIN",
        "Aneuploidy": "depmap_Aneuploidy",
    })
    print(f"  OmicsSignatures.csv loaded: {len(sig_df)} models", flush=True)

    # 3. CRISPRInferredModelGrowthRate.csv
    with urllib.request.urlopen(FIGSHARE_URLS["growth_rate"], timeout=60) as resp:
        gr_df = pd.read_csv(io.BytesIO(resp.read()))
    gr_cols = [c for c in gr_df.columns if c != "ModelID"]
    gr_df["depmap_GrowthRate"] = gr_df[gr_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    gr_df = gr_df[["ModelID", "depmap_GrowthRate"]]
    print(f"  CRISPRInferredModelGrowthRate.csv loaded: {len(gr_df)} models", flush=True)

    # 4. Stream Hotspot & Damaging Somatic Mutation Matrices (with local reproducible cache)
    need_mut_stream = True
    if os.path.exists(MUT_CACHE_CSV):
        mut_cached = pd.read_csv(MUT_CACHE_CSV)
        expected_mut_cols = {f"hotspot_{g}" for g in ["TP53", "KRAS", "BRAF", "PIK3CA"]} | {f"damaging_{g}" for g in ["TP53", "APC", "RB1", "PTEN"]}
        if expected_mut_cols.issubset(set(mut_cached.columns)) and len(mut_cached) > 1500:
            mut_merged = mut_cached
            need_mut_stream = False
            print(f"  Loaded cached Hotspot+Damaging mutation subset ({mut_merged.shape}) from {MUT_CACHE_CSV}", flush=True)
    if need_mut_stream:
        t_mut = time.time()
        hotspot_df = stream_selected_columns_from_csv(
            FIGSHARE_URLS["hotspot_mut"], MUT_MATRIX_TARGET_GENES, prefix="hotspot_"
        )
        damaging_df = stream_selected_columns_from_csv(
            FIGSHARE_URLS["damaging_mut"], MUT_MATRIX_TARGET_GENES, prefix="damaging_"
        )
        mut_merged = hotspot_df.merge(damaging_df, on="ModelID", how="outer")
        mut_merged.to_csv(MUT_CACHE_CSV, index=False)
        print(
            f"  Hotspot ({len(hotspot_df)} rows) & Damaging ({len(damaging_df)} rows) streamed in {time.time() - t_mut:.1f}s -> saved {MUT_CACHE_CSV}",
            flush=True,
        )

    # 5. Stream CRISPRGeneEffect.csv (or load cache if all columns already cached)
    need_stream = True
    if os.path.exists(CRISPR_CACHE_CSV):
        cached = pd.read_csv(CRISPR_CACHE_CSV)
        if set(CRISPR_TARGET_GENES).issubset(set(cached.columns)) and len(cached) > 1000:
            crispr_df = cached
            need_stream = False
            print(f"  Loaded cached CRISPRGeneEffect subset ({crispr_df.shape}) from {CRISPR_CACHE_CSV}", flush=True)

    if need_stream:
        t_cr = time.time()
        crispr_df = stream_selected_columns_from_csv(
            FIGSHARE_URLS["crispr_effect"], CRISPR_TARGET_GENES, prefix=""
        )
        crispr_df.to_csv(CRISPR_CACHE_CSV, index=False)
        print(
            f"  Streamed CRISPRGeneEffect.csv ({crispr_df.shape}) in {time.time() - t_cr:.1f}s -> saved {CRISPR_CACHE_CSV}",
            flush=True,
        )

    crispr_renamed = crispr_df.rename(
        columns={c: f"crispr_{c}" for c in crispr_df.columns if c != "ModelID"}
    )

    df = (
        model_df
        .merge(sig_df, on="ModelID", how="left")
        .merge(gr_df, on="ModelID", how="left")
        .merge(mut_merged, on="ModelID", how="left")
        .merge(crispr_renamed, on="ModelID", how="left")
    )
    return df, crispr_df.shape


def fetch_cbioportal_and_np24():
    print("[2/5] Fetching cBioPortal ccle_broad_2025, ccle_broad_2019 & Broad CCLE NP24...", flush=True)
    t0 = time.time()

    # Map HUGO -> Entrez
    gene_info = cbio_request("/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", CBIO_TARGET_GENES)
    entrez_to_hugo = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in gene_info}
    hugo_to_entrez = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in gene_info}
    entrez_ids = sorted(list(entrez_to_hugo.keys()))

    # --- ccle_broad_2025 clinical attributes ---
    clin25_raw = cbio_request("/studies/ccle_broad_2025/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY")
    c25_rows = defaultdict(dict)
    for item in clin25_raw:
        sid = item["sampleId"]
        c25_rows[sid]["c25_sampleId"] = sid
        c25_rows[sid][f"c25_{item['clinicalAttributeId']}"] = item["value"]
    c25_clin = pd.DataFrame(list(c25_rows.values()))
    for num_col in ["c25_ANEUPLOIDY", "c25_PLOIDY", "c25_CIN", "c25_LOH", "c25_TMB_NONSYNONYMOUS", "c25_FRACTION_GENOME_ALTERED"]:
        if num_col in c25_clin.columns:
            c25_clin[num_col] = pd.to_numeric(c25_clin[num_col], errors="coerce")
    if "c25_WGD" in c25_clin.columns:
        c25_clin["c25_WGD_bin"] = c25_clin["c25_WGD"].map({"Present": 1.0, "Absent": 0.0})

    # --- ccle_broad_2025 mRNA Z-scores ---
    mrna25_raw = cbio_request(
        "/molecular-profiles/ccle_broad_2025_mrna_seq_tpm_all_sample_Zscores/molecular-data/fetch?projection=SUMMARY",
        {"sampleListId": "ccle_broad_2025_tpm", "entrezGeneIds": entrez_ids},
    )
    mrna25_df = pd.DataFrame([
        {
            "c25_sampleId": d["sampleId"],
            "gene": f"mrna_{entrez_to_hugo[d['entrezGeneId']]}",
            "val": float(d["value"]),
        }
        for d in mrna25_raw
        if d.get("value") is not None and d["entrezGeneId"] in entrez_to_hugo
    ])
    mrna25_piv = mrna25_df.pivot_table(index="c25_sampleId", columns="gene", values="val", aggfunc="first").reset_index()

    # --- ccle_broad_2025 log2CNA (note scale is log2(relative_CN + 1), diploid ~ 1.0, homdel ~ 0.0) ---
    cna25_raw = cbio_request(
        "/molecular-profiles/ccle_broad_2025_log2CNA/molecular-data/fetch?projection=SUMMARY",
        {"sampleListId": "ccle_broad_2025_log2CNA", "entrezGeneIds": entrez_ids},
    )
    cna25_df = pd.DataFrame([
        {
            "c25_sampleId": d["sampleId"],
            "gene": f"cna_{entrez_to_hugo[d['entrezGeneId']]}",
            "val": float(d["value"]),
        }
        for d in cna25_raw
        if d.get("value") is not None and d["entrezGeneId"] in entrez_to_hugo
    ])
    cna25_piv = cna25_df.pivot_table(index="c25_sampleId", columns="gene", values="val", aggfunc="first").reset_index()

    # --- ccle_broad_2025 sequenced sample list & exact TP53 somatic mutations ---
    seq25_info = cbio_request("/sample-lists/ccle_broad_2025_sequenced")
    seq25_samples = set(seq25_info.get("sampleIds", []))
    tp53_mut25 = cbio_request(
        "/molecular-profiles/ccle_broad_2025_mutations/mutations/fetch?projection=SUMMARY",
        {"sampleListId": "ccle_broad_2025_sequenced", "entrezGeneIds": [hugo_to_entrez["TP53"]]},
    )
    tp53_by_sample = defaultdict(list)
    for m in tp53_mut25:
        tp53_by_sample[m["sampleId"]].append(m)

    trunc_types = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}
    tp53_records = []
    for sid in seq25_samples:
        muts = tp53_by_sample.get(sid, [])
        mtypes = {m.get("mutationType", "") for m in muts}
        has_mis = "Missense_Mutation" in mtypes
        has_trn = bool(mtypes & trunc_types)
        has_inframe = bool(mtypes & {"In_Frame_Del", "In_Frame_Ins"})
        has_other = bool(mtypes - {"Missense_Mutation"} - trunc_types - {"In_Frame_Del", "In_Frame_Ins", "Silent"})
        if len(muts) == 0:
            cls = "TP53_WT"
        elif has_trn and not has_mis and not has_inframe:
            cls = "TP53_TRUNC"
        elif has_mis and not has_trn:
            cls = "TP53_MISSENSE"
        elif has_trn and has_mis:
            cls = "TP53_COMPOUND_MIS_TRUNC"
        else:
            cls = "TP53_OTHER_INFRAME_OR_SPLICE_REGION"
        tp53_records.append({
            "c25_sampleId": sid,
            "c25_tp53_maf_class": cls,
            "c25_tp53_protein_changes": ";".join(sorted({str(m.get("proteinChange", "")) for m in muts if m.get("proteinChange")})),
        })
    tp53_maf_df = pd.DataFrame(tp53_records)

    c25_full = (
        c25_clin
        .merge(mrna25_piv, on="c25_sampleId", how="left")
        .merge(cna25_piv, on="c25_sampleId", how="left")
        .merge(tp53_maf_df, on="c25_sampleId", how="left")
    )
    print(f"  ccle_broad_2025 assembled: {c25_full.shape} ({time.time() - t0:.1f}s)", flush=True)

    # --- ccle_broad_2019 clinical, mass-spec proteomics, discrete CNA & drug AUC/IC50 ---
    t19 = time.time()
    clin19_raw = cbio_request("/studies/ccle_broad_2019/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY")
    c19_rows = defaultdict(dict)
    for item in clin19_raw:
        sid = item["sampleId"]
        c19_rows[sid]["c19_sampleId"] = sid
        c19_rows[sid][f"c19_{item['clinicalAttributeId']}"] = item["value"]
    c19_clin = pd.DataFrame(list(c19_rows.values()))
    if "c19_DOUBLING_TIME" in c19_clin.columns:
        c19_clin["c19_DOUBLING_TIME"] = pd.to_numeric(c19_clin["c19_DOUBLING_TIME"], errors="coerce")

    prot19_raw = cbio_request(
        "/molecular-profiles/ccle_broad_2019_protein_quantification_zscores/molecular-data/fetch?projection=SUMMARY",
        {"sampleListId": "ccle_broad_2019_protein_quantification", "entrezGeneIds": entrez_ids},
    )
    prot19_df = pd.DataFrame([
        {
            "c19_sampleId": d["sampleId"],
            "gene": f"prot_{entrez_to_hugo[d['entrezGeneId']]}",
            "val": float(d["value"]),
        }
        for d in prot19_raw
        if d.get("value") is not None and d["entrezGeneId"] in entrez_to_hugo
    ])
    prot19_piv = prot19_df.pivot_table(index="c19_sampleId", columns="gene", values="val", aggfunc="first").reset_index()

    # Also fetch ccle_broad_2019 mRNA Z-scores for exact same-study protein-mRNA comparison
    mrna19_raw = cbio_request(
        "/molecular-profiles/ccle_broad_2019_rna_seq_mrna_median_all_sample_Zscores/molecular-data/fetch?projection=SUMMARY",
        {
            "sampleListId": "ccle_broad_2019_rna_seq_mrna",
            "entrezGeneIds": [hugo_to_entrez[g] for g in ["TP53", "BAK1", "BAX", "TUBB3", "TUBB6", "L1CAM", "GPX4", "ABCB1"]],
        },
    )
    mrna19_df = pd.DataFrame([
        {
            "c19_sampleId": d["sampleId"],
            "gene": f"mrna19_{entrez_to_hugo[d['entrezGeneId']]}",
            "val": float(d["value"]),
        }
        for d in mrna19_raw
        if d.get("value") is not None and d["entrezGeneId"] in entrez_to_hugo
    ])
    mrna19_piv = mrna19_df.pivot_table(index="c19_sampleId", columns="gene", values="val", aggfunc="first").reset_index()

    # Discrete GISTIC CNA in ccle_broad_2019 for MTAP & CDKN2A
    cna19_raw = cbio_request(
        "/molecular-profiles/ccle_broad_2019_cna/molecular-data/fetch?projection=SUMMARY",
        {
            "sampleListId": "ccle_broad_2019_cna",
            "entrezGeneIds": [hugo_to_entrez["MTAP"], hugo_to_entrez["CDKN2A"], hugo_to_entrez["ERBB2"]],
        },
    )
    cna19_df = pd.DataFrame([
        {
            "c19_sampleId": d["sampleId"],
            "gene": f"gistic19_{entrez_to_hugo[d['entrezGeneId']]}",
            "val": float(d["value"]),
        }
        for d in cna19_raw
        if d.get("value") is not None and d["entrezGeneId"] in entrez_to_hugo
    ])
    cna19_piv = cna19_df.pivot_table(index="c19_sampleId", columns="gene", values="val", aggfunc="first").reset_index()

    # Drug AUC and IC50 in ccle_broad_2019
    drug_ids = [
        "Paclitaxel", "Docetaxel", "EpothiloneB", "Vinblastine", "Vinorelbine",
        "SN-38", "Etoposide", "Doxorubicin", "Cisplatin",
        "Nutlin-3a-", "Serdemetan", "Navitoclax", "ObatoclaxMesylate", "TW37",
        "IspinesibMesylate", "S-Trityl-L-cysteine", "BI-2536", "Wee1Inhibitor",
    ]
    auc19_raw = cbio_request(
        "/generic_assay_data/ccle_broad_2019_CCLE_drug_treatment_AUC/fetch?projection=SUMMARY",
        {"genericAssayStableIds": drug_ids, "sampleListId": "ccle_broad_2019_all"},
    )
    auc19_df = pd.DataFrame([
        {
            "c19_sampleId": d["sampleId"],
            "drug": f"auc19_{d['genericAssayStableId']}",
            "val": float(str(d["value"]).lstrip("<>=")),
        }
        for d in auc19_raw
        if d.get("value") is not None
    ])
    auc19_piv = auc19_df.pivot_table(index="c19_sampleId", columns="drug", values="val", aggfunc="first").reset_index()

    ic50_19_raw = cbio_request(
        "/generic_assay_data/ccle_broad_2019_CCLE_drug_treatment_IC50/fetch?projection=SUMMARY",
        {"genericAssayStableIds": drug_ids, "sampleListId": "ccle_broad_2019_all"},
    )
    ic50_19_df = pd.DataFrame([
        {
            "c19_sampleId": d["sampleId"],
            "drug": f"ic50_19_{d['genericAssayStableId']}",
            "val": float(str(d["value"]).lstrip("<>=")),
        }
        for d in ic50_19_raw
        if d.get("value") is not None
    ])
    ic50_19_piv = ic50_19_df.pivot_table(index="c19_sampleId", columns="drug", values="val", aggfunc="first").reset_index()

    c19_full = (
        c19_clin
        .merge(prot19_piv, on="c19_sampleId", how="left")
        .merge(mrna19_piv, on="c19_sampleId", how="left")
        .merge(cna19_piv, on="c19_sampleId", how="left")
        .merge(auc19_piv, on="c19_sampleId", how="left")
        .merge(ic50_19_piv, on="c19_sampleId", how="left")
    )
    print(f"  ccle_broad_2019 assembled: {c19_full.shape} ({time.time() - t19:.1f}s)", flush=True)

    # --- Broad CCLE NP24 Pharmacological Profiling (Paclitaxel, Topotecan, Irinotecan, Nutlin-3) ---
    with urllib.request.urlopen(CCLE_NP24_URL, timeout=60) as resp:
        np24_raw = pd.read_csv(io.BytesIO(resp.read()))
    np24_sub = np24_raw[np24_raw["Compound"].isin(["Paclitaxel", "Topotecan", "Irinotecan", "Nutlin-3"])].copy()
    np24_sub["IC50_uM"] = pd.to_numeric(np24_sub["IC50 (uM)"], errors="coerce")
    np24_sub["log10_IC50_uM"] = np.log10(np.clip(np24_sub["IC50_uM"], 1e-6, None))
    np24_sub["ActArea"] = pd.to_numeric(np24_sub["ActArea"], errors="coerce")
    # Note: In CCLE NP24, higher IC50 = RESISTANCE; higher ActArea = SENSITIVITY (area above dose-response inhibition curve)
    np24_ic50 = np24_sub.pivot_table(
        index="CCLE Cell Line Name", columns="Compound", values="log10_IC50_uM", aggfunc="first"
    )
    np24_ic50.columns = [f"np24_log10IC50_{c}" for c in np24_ic50.columns]
    np24_act = np24_sub.pivot_table(
        index="CCLE Cell Line Name", columns="Compound", values="ActArea", aggfunc="first"
    )
    np24_act.columns = [f"np24_ActArea_{c}" for c in np24_act.columns]
    np24_piv = pd.concat([np24_ic50, np24_act], axis=1).reset_index().rename(
        columns={"CCLE Cell Line Name": "np24_CCLEName"}
    )
    print(f"  Broad CCLE NP24 assembled: {np24_piv.shape}", flush=True)

    return c25_full, c19_full, np24_piv


def harmonize_master_table(depmap_df, c25_df, c19_df, np24_df):
    print("[3/5] Harmonizing DepMap 24Q4 + ccle_broad_2025 + ccle_broad_2019 + CCLE NP24...", flush=True)
    master = depmap_df.copy()

    # Link ccle_broad_2025 primarily by DEPMAP_ID -> ModelID, fallback CCLEName -> c25_sampleId
    c25_by_ach = c25_df[c25_df["c25_DEPMAP_ID"].notna()].drop_duplicates("c25_DEPMAP_ID")
    master = master.merge(c25_by_ach, left_on="ModelID", right_on="c25_DEPMAP_ID", how="left")

    # Link ccle_broad_2019 primarily by DEPMAPID -> ModelID, fallback CCLEName -> c19_sampleId
    c19_by_ach = c19_df[c19_df["c19_DEPMAPID"].notna()].drop_duplicates("c19_DEPMAPID")
    c19_no_ach = c19_df[c19_df["c19_DEPMAPID"].isna()].drop_duplicates("c19_sampleId")
    master = master.merge(c19_by_ach, left_on="ModelID", right_on="c19_DEPMAPID", how="left")
    if len(c19_no_ach) > 0:
        unmatched = master["c19_sampleId"].isna() & master["CCLEName"].isin(set(c19_no_ach["c19_sampleId"]))
        if unmatched.any():
            extra_map = c19_no_ach.set_index("c19_sampleId")
            for col in extra_map.columns:
                master.loc[unmatched, col] = master.loc[unmatched, "CCLEName"].map(extra_map[col])
            master.loc[unmatched, "c19_sampleId"] = master.loc[unmatched, "CCLEName"]

    # Link CCLE NP24 via CCLEName (fallback StrippedCellLineName)
    master = master.merge(np24_df, left_on="CCLEName", right_on="np24_CCLEName", how="left")

    # Unified covariates (prefer DepMap 24Q4 / ccle_broad_2025 exact match)
    master["Lineage"] = master["OncotreeLineage"].fillna(master.get("c25_ONCOTREE_LINEAGE", "")).fillna("")
    master["Aneuploidy_unified"] = master["c25_ANEUPLOIDY"].combine_first(master["depmap_Aneuploidy"])
    master["Ploidy_unified"] = master["c25_PLOIDY"].combine_first(master["depmap_Ploidy"])
    master["CIN_unified"] = master["c25_CIN"].combine_first(master["depmap_CIN"])
    master["WGD_unified"] = master["c25_WGD_bin"].combine_first(master["depmap_WGD"])

    # TP53 classification #1: DepMap 24Q4 Hotspot vs Damaging matrices
    # IMPORTANT EMPIRICAL NOTE: In Broad DepMap 24Q4 OmicsSomaticMutationsMatrixDamaging.csv,
    # 'Damaging' for tumor suppressors is a SUPERSET containing BOTH LoF truncating alleles AND
    # known pathogenic/hotspot missense alleles! Therefore:
    # - hotspot==0 & damaging==0 => DepMap WT / Non-damaging
    # - hotspot>0                => DepMap Hotspot (predominantly hotspot missense; verified below via MAF)
    # - damaging>0 & hotspot==0  => DepMap Non-Hotspot Damaging (predominantly truncating: nonsense/frameshift/splice)
    hs = master["hotspot_TP53"]
    dm = master["damaging_TP53"]
    depmap_tp53 = pd.Series(index=master.index, dtype="object")
    valid_mat = hs.notna() & dm.notna()
    depmap_tp53[valid_mat & (dm == 0) & (hs == 0)] = "DEPMAP_TP53_WT"
    depmap_tp53[valid_mat & (hs > 0)] = "DEPMAP_TP53_HOTSPOT"
    depmap_tp53[valid_mat & (dm > 0) & (hs == 0)] = "DEPMAP_TP53_DAMAGING_NONHOTSPOT"
    master["depmap_tp53_matrix_class"] = depmap_tp53

    # TP53 classification #2 (Gold-standard sequence-verified MAF from ccle_broad_2025_mutations):
    # - Pure TP53_WT: sequenced in ccle_broad_2025 with ZERO TP53 mutations (and hotspot==0 & damaging==0)
    # - Pure TP53_MISSENSE: exact Missense_Mutation in TP53 with ZERO truncating/nonsense/frameshift/splice alleles
    #   (also stratified into TP53_MISSENSE_HOTSPOT [hotspot_TP53 > 0] vs TP53_MISSENSE_NONHOTSPOT [hotspot_TP53 == 0])
    # - Pure TP53_TRUNC: exact Nonsense_Mutation / Frame_Shift_Del / Frame_Shift_Ins / Splice_Site with ZERO missense alleles
    strict_tp53 = pd.Series(index=master.index, dtype="object")
    c25_cls = master["c25_tp53_maf_class"]
    strict_tp53[(c25_cls == "TP53_WT") & ((dm.isna()) | ((dm == 0) & (hs == 0)))] = "TP53_WT"
    strict_tp53[c25_cls == "TP53_MISSENSE"] = "TP53_MISSENSE"
    strict_tp53[c25_cls == "TP53_TRUNC"] = "TP53_TRUNC"
    master["tp53_strict_class"] = strict_tp53
    master["tp53_missense_hotspot"] = (c25_cls == "TP53_MISSENSE") & (hs > 0)
    master["tp53_any_mut"] = np.where(
        strict_tp53 == "TP53_WT", 0.0,
        np.where(
            strict_tp53.isin(["TP53_MISSENSE", "TP53_TRUNC"])
            | c25_cls.isin(["TP53_COMPOUND_MIS_TRUNC", "TP53_OTHER_INFRAME_OR_SPLICE_REGION"]),
            1.0,
            np.nan,
        ),
    )

    # Filter out non-cancer normal/fibroblast/lymphoblast lines & engineered models for primary cancer analyses
    eng = master["EngineeredModel"].fillna("").astype(str).str.strip()
    master["is_primary_cancer_line"] = (~master["Lineage"].isin(NON_CANCER_LINEAGES)) & (eng == "")
    master["is_solid_cancer_line"] = master["is_primary_cancer_line"] & (~master["Lineage"].isin(HEME_LINEAGES))
    master["is_nonneural_solid_line"] = master["is_solid_cancer_line"] & (~master["Lineage"].isin(NEURAL_CREST_AND_CNS_LINEAGES))
    master["is_strict_epithelial_carcinoma"] = (
        master["is_primary_cancer_line"] & master["Lineage"].isin(PURE_EPITHELIAL_CARCINOMA_LINEAGES)
    )
    master["is_strict_epithelial_non_sclc"] = (
        master["is_strict_epithelial_carcinoma"] & (master["OncotreeCode"].fillna("") != "SCLC")
    )

    print(
        f"  Harmonized master table: {len(master)} total models | "
        f"{int(master['is_primary_cancer_line'].sum())} primary cancer lines | "
        f"{int(master['crispr_KIF18A'].notna().sum())} with CRISPR | "
        f"{int(master['prot_TP53'].notna().sum())} with mass-spec proteomics | "
        f"{int(master['auc19_Paclitaxel'].notna().sum())} with cBio2019 drug AUC | "
        f"{int(master['np24_log10IC50_Paclitaxel'].notna().sum())} with CCLE NP24 drug IC50",
        flush=True,
    )
    return master


# ==============================================================================
# Statistical Helper Functions
# ==============================================================================

def zscore_series(s):
    v = pd.to_numeric(s, errors="coerce")
    mu = v.mean()
    sd = v.std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.nan, index=s.index)
    return (v - mu) / sd


def ols_lineage_fe(df, y_col, x_col, lineage_col="Lineage", extra_covs=None, min_lineage_n=3):
    """
    Exact OLS with OncoTree Lineage fixed effects:
      Y ~ X + extra_covs + C(Lineage)
    Returns classical OLS beta/SE/t/p, HC3 robust SE/p, and exact partial Pearson r
    via Frisch-Waugh-Lovell residualization.
    """
    cols = [y_col, x_col, lineage_col] + (extra_covs or [])
    sub = df[cols].dropna().copy()
    sub = sub[sub[lineage_col].astype(str).str.len() > 0]
    if len(sub) < 15:
        return {"n": int(len(sub)), "error": "insufficient_sample_size"}

    lin_counts = sub[lineage_col].value_counts()
    keep_lins = set(lin_counts[lin_counts >= min_lineage_n].index)
    sub = sub[sub[lineage_col].isin(keep_lins)].copy()
    if len(sub) < 15 or sub[x_col].std() < 1e-12:
        return {"n": int(len(sub)), "error": "insufficient_variation_after_lineage_filter"}

    dummies = pd.get_dummies(sub[lineage_col].astype(str), prefix="lin", drop_first=True, dtype=float)
    X_list = [sub[[x_col]].astype(float)]
    if extra_covs:
        X_list.append(sub[extra_covs].astype(float))
    if dummies.shape[1] > 0:
        X_list.append(dummies)
    X_mat = sm.add_constant(pd.concat(X_list, axis=1), has_constant="add")
    y_vec = sub[y_col].astype(float)

    fit_ols = sm.OLS(y_vec, X_mat).fit()
    fit_hc3 = fit_ols.get_robustcov_results(cov_type="HC3")
    x_idx = list(X_mat.columns).index(x_col)

    # Partial correlation via Frisch-Waugh-Lovell
    cov_only = X_mat.drop(columns=[x_col])
    ry = sm.OLS(y_vec, cov_only).fit().resid
    rx = sm.OLS(sub[x_col].astype(float), cov_only).fit().resid
    part_r, _ = stats.pearsonr(rx, ry)

    return {
        "n": int(len(sub)),
        "n_lineages": int(sub[lineage_col].nunique()),
        "beta": round(float(fit_ols.params.iloc[x_idx]), 6),
        "se_ols": round(float(fit_ols.bse.iloc[x_idx]), 6),
        "t_ols": round(float(fit_ols.tvalues.iloc[x_idx]), 4),
        "p_ols": float(fit_ols.pvalues.iloc[x_idx]),
        "se_hc3": round(float(fit_hc3.bse[x_idx]), 6),
        "t_hc3": round(float(fit_hc3.tvalues[x_idx]), 4),
        "p_hc3": float(fit_hc3.pvalues[x_idx]),
        "partial_r": round(float(part_r), 5),
    }


def continuous_association(df, y_col, x_col, lineage_col="Lineage", extra_covs=None):
    sub = df[[y_col, x_col]].dropna()
    n = len(sub)
    if n < 10 or sub[x_col].std() < 1e-12 or sub[y_col].std() < 1e-12:
        return {"n": int(n), "error": "insufficient_data"}
    pr, pp = stats.pearsonr(sub[x_col], sub[y_col])
    sr, sp = stats.spearmanr(sub[x_col], sub[y_col])
    out = {
        "n": int(n),
        "pearson_r": round(float(pr), 5),
        "pearson_p": float(pp),
        "spearman_rho": round(float(sr), 5),
        "spearman_p": float(sp),
        "lineage_fe_ols": ols_lineage_fe(df, y_col, x_col, lineage_col=lineage_col, extra_covs=extra_covs),
    }
    return out


def two_group_comparison(
    df, y_col, mask_g1, mask_g0, label_g1="group1", label_g0="group0",
    lineage_col="Lineage", extra_covs=None, crispr_thresholds=False
):
    sub = df.loc[(mask_g1 | mask_g0) & df[y_col].notna()].copy()
    sub["_grp"] = np.where(mask_g1.loc[sub.index], 1.0, 0.0)
    g1 = sub.loc[sub["_grp"] == 1.0, y_col].astype(float).values
    g0 = sub.loc[sub["_grp"] == 0.0, y_col].astype(float).values
    if len(g1) < 5 or len(g0) < 5:
        return {"n_g1": int(len(g1)), "n_g0": int(len(g0)), "error": "insufficient_group_sizes"}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t_stat, t_p = stats.ttest_ind(g1, g0, equal_var=False)
    if not np.isfinite(t_stat) or not np.isfinite(t_p):
        t_stat, t_p = 0.0, 1.0
    u_stat, mw_p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
    pooled_sd = np.sqrt(((len(g1) - 1) * np.var(g1, ddof=1) + (len(g0) - 1) * np.var(g0, ddof=1)) / (len(g1) + len(g0) - 2))
    cohen_d = (np.mean(g1) - np.mean(g0)) / max(pooled_sd, 1e-12) if pooled_sd > 1e-12 else 0.0

    res = {
        "group1_label": label_g1,
        "group0_label": label_g0,
        "n_group1": int(len(g1)),
        "n_group0": int(len(g0)),
        "mean_group1": round(float(np.mean(g1)), 5),
        "mean_group0": round(float(np.mean(g0)), 5),
        "median_group1": round(float(np.median(g1)), 5),
        "median_group0": round(float(np.median(g0)), 5),
        "delta_mean_g1_minus_g0": round(float(np.mean(g1) - np.mean(g0)), 5),
        "cohen_d": round(float(cohen_d), 4),
        "welch_t": round(float(t_stat), 4),
        "welch_p": float(t_p),
        "mannwhitney_p": float(mw_p),
        "lineage_fe_ols": ols_lineage_fe(sub, y_col, "_grp", lineage_col=lineage_col, extra_covs=extra_covs),
    }
    if crispr_thresholds:
        k50_1, k50_0 = int(np.sum(g1 < -0.5)), int(np.sum(g0 < -0.5))
        _, p_f50 = stats.fisher_exact([[k50_1, len(g1) - k50_1], [k50_0, len(g0) - k50_0]])
        k100_1, k100_0 = int(np.sum(g1 < -1.0)), int(np.sum(g0 < -1.0))
        _, p_f100 = stats.fisher_exact([[k100_1, len(g1) - k100_1], [k100_0, len(g0) - k100_0]])
        res["pct_chronos_lt_neg05_g1"] = round(100.0 * k50_1 / len(g1), 2)
        res["pct_chronos_lt_neg05_g0"] = round(100.0 * k50_0 / len(g0), 2)
        res["fisher_p_chronos_lt_neg05"] = float(p_f50)
        res["pct_chronos_lt_neg10_g1"] = round(100.0 * k100_1 / len(g1), 2)
        res["pct_chronos_lt_neg10_g0"] = round(100.0 * k100_0 / len(g0), 2)
        res["fisher_p_chronos_lt_neg10"] = float(p_f100)
    return res


# ==============================================================================
# 4 Causal Audit Tests
# ==============================================================================

def run_causal_test_1(master):
    """
    Causal Test #1:
    - Mitotic motor & spindle checkpoint CRISPR Chronos lethality (KIF18A, KIFC1, PLK1, PKMYT1,
      AURKA, TTK, WEE1, CHEK1, POLQ) vs Aneuploidy, WGD, CIN, Ploidy (overall, solid-only,
      OncoTree Lineage FE, and Lineage + GrowthRate FE).
    - KIF18A & mitotic regulators across TP53_WT, TP53_MISSENSE, and TP53_TRUNC (both sequence-exact
      MAF classes and DepMap Hotspot/Damaging matrices).
    - Law XXIV WGD predictions: ATG5, RPS6, CREBBP (plus ATG7, EP300) CRISPR lethality in WGD+ vs WGD-.
    - 9p21 / MTAP deletion collateral lethality: PRMT5 & MAT2A CRISPR lethality in MTAP-deleted lines,
      plus MSI-high WRN CRISPR benchmark control.
    """
    print("[4.1/5] Running Causal Test #1 (Aneuploidy/WGD/TP53 Mitotic Motor + Law XXIV + MTAP/PRMT5)...", flush=True)
    pc = master[master["is_primary_cancer_line"]].copy()
    sc = master[master["is_solid_cancer_line"]].copy()

    mitotic_genes = ["KIF18A", "KIFC1", "PLK1", "PKMYT1", "AURKA", "TTK", "WEE1", "CHEK1", "POLQ"]

    # 1A. Continuous Aneuploidy & CIN & Ploidy vs Mitotic Gene CRISPR Chronos
    aneuploidy_scan = {}
    for g in mitotic_genes:
        yc = f"crispr_{g}"
        aneuploidy_scan[g] = {
            "vs_Aneuploidy_all_cancers": continuous_association(pc, yc, "Aneuploidy_unified"),
            "vs_Aneuploidy_solid_only": continuous_association(sc, yc, "Aneuploidy_unified"),
            "vs_Aneuploidy_lineage_plus_growthrate_fe": ols_lineage_fe(
                pc, yc, "Aneuploidy_unified", extra_covs=["depmap_GrowthRate"]
            ),
            "vs_CIN_all_cancers": continuous_association(pc, yc, "CIN_unified"),
            "vs_Ploidy_all_cancers": continuous_association(pc, yc, "Ploidy_unified"),
        }

    # 1B. Whole-Genome Doubling (WGD+ vs WGD- diploid)
    wgd_mitotic = {}
    for g in mitotic_genes:
        yc = f"crispr_{g}"
        wgd_mitotic[g] = {
            "all_cancers": two_group_comparison(
                pc, yc, pc["WGD_unified"] == 1.0, pc["WGD_unified"] == 0.0,
                "WGD_plus", "WGD_minus_diploid", crispr_thresholds=True
            ),
            "solid_cancers_only": two_group_comparison(
                sc, yc, sc["WGD_unified"] == 1.0, sc["WGD_unified"] == 0.0,
                "WGD_plus", "WGD_minus_diploid", crispr_thresholds=True
            ),
            "lineage_plus_growthrate_fe": ols_lineage_fe(
                pc[pc["WGD_unified"].isin([0.0, 1.0])], yc, "WGD_unified", extra_covs=["depmap_GrowthRate"]
            ),
        }

    # 1C. TP53 Allelic Classes (Sequence-exact MAF AND DepMap Hotspot/Damaging Matrices)
    tp53_mitotic = {}
    for g in ["KIF18A", "KIFC1", "PLK1", "PKMYT1", "AURKA", "TTK", "WEE1"]:
        yc = f"crispr_{g}"
        wt = pc["tp53_strict_class"] == "TP53_WT"
        mis = pc["tp53_strict_class"] == "TP53_MISSENSE"
        mis_hs = pc["tp53_missense_hotspot"] == True
        trn = pc["tp53_strict_class"] == "TP53_TRUNC"
        any_m = pc["tp53_any_mut"] == 1.0

        # DepMap matrix definitions
        dm_wt = pc["depmap_tp53_matrix_class"] == "DEPMAP_TP53_WT"
        dm_hs = pc["depmap_tp53_matrix_class"] == "DEPMAP_TP53_HOTSPOT"
        dm_tr = pc["depmap_tp53_matrix_class"] == "DEPMAP_TP53_DAMAGING_NONHOTSPOT"

        tp53_mitotic[g] = {
            "TP53_ANY_MUT_vs_WT": two_group_comparison(
                pc, yc, any_m, wt, "TP53_MUT", "TP53_WT", crispr_thresholds=(g == "KIF18A")
            ),
            "TP53_MISSENSE_vs_WT": two_group_comparison(
                pc, yc, mis, wt, "TP53_MISSENSE", "TP53_WT", crispr_thresholds=(g == "KIF18A")
            ),
            "TP53_MISSENSE_HOTSPOT_vs_WT": two_group_comparison(
                pc, yc, mis_hs, wt, "TP53_MISSENSE_HOTSPOT", "TP53_WT", crispr_thresholds=(g == "KIF18A")
            ),
            "TP53_TRUNC_vs_WT": two_group_comparison(
                pc, yc, trn, wt, "TP53_TRUNC", "TP53_WT", crispr_thresholds=(g == "KIF18A")
            ),
            "TP53_TRUNC_vs_MISSENSE_head_to_head": two_group_comparison(
                pc, yc, trn, mis, "TP53_TRUNC", "TP53_MISSENSE", crispr_thresholds=(g == "KIF18A")
            ),
            "TP53_TRUNC_vs_MISSENSE_HOTSPOT_head_to_head": two_group_comparison(
                pc, yc, trn, mis_hs, "TP53_TRUNC", "TP53_MISSENSE_HOTSPOT", crispr_thresholds=(g == "KIF18A")
            ),
            "depmap_matrix_DAMAGING_NONHOTSPOT_vs_WT": two_group_comparison(
                pc, yc, dm_tr, dm_wt, "DepMap_TP53_DamagingNonHotspot", "DepMap_TP53_WT"
            ),
            "depmap_matrix_HOTSPOT_vs_WT": two_group_comparison(
                pc, yc, dm_hs, dm_wt, "DepMap_TP53_Hotspot", "DepMap_TP53_WT"
            ),
            "depmap_matrix_DAMAGING_NONHOTSPOT_vs_HOTSPOT": two_group_comparison(
                pc, yc, dm_tr, dm_hs, "DepMap_TP53_DamagingNonHotspot", "DepMap_TP53_Hotspot"
            ),
        }

    # Mediation check: KIF18A ~ TP53_MUT + Aneuploidy + WGD + Lineage FE
    pc_med = pc[pc["WGD_unified"].isin([0.0, 1.0]) & pc["tp53_any_mut"].isin([0.0, 1.0])].copy()
    kif18a_mediation = {
        "TP53_MUT_controlling_Lineage_only": ols_lineage_fe(pc_med, "crispr_KIF18A", "tp53_any_mut"),
        "TP53_MUT_controlling_Lineage_and_Aneuploidy_and_WGD": ols_lineage_fe(
            pc_med, "crispr_KIF18A", "tp53_any_mut", extra_covs=["Aneuploidy_unified", "WGD_unified"]
        ),
        "Aneuploidy_controlling_Lineage_and_TP53_MUT": ols_lineage_fe(
            pc_med, "crispr_KIF18A", "Aneuploidy_unified", extra_covs=["tp53_any_mut"]
        ),
        "WGD_controlling_Lineage_and_TP53_MUT": ols_lineage_fe(
            pc_med, "crispr_KIF18A", "WGD_unified", extra_covs=["tp53_any_mut"]
        ),
    }

    # 1D. Law XXIV WGD Predictions (ATG5, RPS6, CREBBP + ATG7, EP300)
    law_xxiv_wgd = {}
    for g in ["ATG5", "RPS6", "CREBBP", "ATG7", "EP300"]:
        yc = f"crispr_{g}"
        law_xxiv_wgd[g] = {
            "WGD_plus_vs_WGD_minus_all_cancers": two_group_comparison(
                pc, yc, pc["WGD_unified"] == 1.0, pc["WGD_unified"] == 0.0,
                "WGD_plus", "WGD_minus_diploid", crispr_thresholds=True
            ),
            "vs_Aneuploidy_all_cancers": continuous_association(pc, yc, "Aneuploidy_unified"),
        }

    # 1E. 9p21 / MTAP Loss Collateral Lethality (PRMT5, MAT2A) + MSI-High WRN Benchmark
    # Note: cna_MTAP is on log2(relative_CN + 1) scale: diploid ~ 1.0, deep homdel < 0.25;
    # gistic19_MTAP == -2 is discrete GISTIC deep deletion.
    mtap_homdel_c25 = pc["cna_MTAP"] < 0.25
    mtap_intact_c25 = pc["cna_MTAP"] >= 0.75
    mtap_gistic_del = pc["gistic19_MTAP"] == -2.0
    mtap_gistic_intact = pc["gistic19_MTAP"] >= 0.0

    mtap_9p21 = {}
    for g in ["PRMT5", "MAT2A", "WRN"]:
        yc = f"crispr_{g}"
        mtap_9p21[g] = {
            "MTAP_homdel_log2CNp1_lt025_vs_intact_ge075": two_group_comparison(
                pc, yc, mtap_homdel_c25, mtap_intact_c25,
                "MTAP_deep_loss", "MTAP_intact", crispr_thresholds=True
            ),
            "MTAP_GISTIC_neg2_vs_diploid_cBio2019": two_group_comparison(
                pc, yc, mtap_gistic_del, mtap_gistic_intact,
                "MTAP_GISTIC_neg2", "MTAP_GISTIC_ge0", crispr_thresholds=True
            ),
            "vs_continuous_MTAP_log2CNp1": continuous_association(pc, yc, "cna_MTAP"),
            "vs_continuous_MTAP_mRNA": continuous_association(pc, yc, "mrna_MTAP"),
        }

    # Positive pipeline benchmark: MSI-High (MSIScore > 10) vs WRN CRISPR Chronos
    msi_wrn_benchmark = two_group_comparison(
        pc, "crispr_WRN", pc["depmap_MSIScore"] > 10.0, pc["depmap_MSIScore"] <= 3.5,
        "MSI_High_gt10", "MSS_le3.5", crispr_thresholds=True
    )

    return {
        "aneuploidy_mitotic_motor_crispr": aneuploidy_scan,
        "wgd_mitotic_motor_crispr": wgd_mitotic,
        "tp53_allelic_mitotic_motor_crispr": tp53_mitotic,
        "kif18a_tp53_aneuploidy_wgd_mediation": kif18a_mediation,
        "law_xxiv_wgd_predictions_crispr": law_xxiv_wgd,
        "chr9p21_mtap_loss_prmt5_mat2a_crispr": mtap_9p21,
        "pipeline_positive_control_MSI_vs_WRN_crispr": msi_wrn_benchmark,
    }


def run_causal_test_2(master):
    """
    Causal Test #2 (Discovery #4 / Law XVI — Tubulin Isotypes TUBB3/TUBB6 vs Taxane vs Topo-I):
    Tests across solid-tumor cell lines (unadjusted + OncoTree Lineage FE):
    - TUBB3, TUBB6, TUBA1C, TUBB3+TUBB6 composite (and ABCB1 MDR1 positive control!) mRNA & mass-spec protein
    - Against:
      (1) ccle_broad_2019 drug dose-response (AUC & IC50, higher = resistance):
          Microtubule drugs: Paclitaxel, Docetaxel, Vinblastine, Vinorelbine, EpothiloneB
          Topoisomerase-I drug: SN-38 (active metabolite of Irinotecan & payload of Sacituzumab govitecan!)
          Topoisomerase-II drug: Etoposide
          Paired within-cell-line differential: Z(Paclitaxel) - Z(SN-38)
      (2) Broad CCLE NP24 drug dose-response (Paclitaxel vs Topotecan & Irinotecan):
          log10_IC50 (higher = resistance) and ActArea (lower = resistance / higher = sensitivity)
          Paired within-cell-line differential: Z(Paclitaxel_log10IC50) - Z(Topotecan_log10IC50)
          and Z(Paclitaxel_log10IC50) - Z(Irinotecan_log10IC50).
    """
    print("[4.2/5] Running Causal Test #2 (Tubulin Isotypes TUBB3/TUBB6 vs Taxanes vs Topotecan/Irinotecan/SN-38)...", flush=True)
    sc = master[master["is_solid_cancer_line"]].copy()
    sc["mrna_TUBB3_plus_TUBB6"] = zscore_series(sc["mrna_TUBB3"]) + zscore_series(sc["mrna_TUBB6"])
    sc["prot_TUBB3_plus_TUBB6"] = zscore_series(sc["prot_TUBB3"]) + zscore_series(sc["prot_TUBB6"])

    # Within-cell-line paired payload differential (Taxane resistance minus Topo-I resistance)
    sc["diff_auc19_Paclitaxel_minus_SN38"] = zscore_series(sc["auc19_Paclitaxel"]) - zscore_series(sc["auc19_SN-38"])
    sc["diff_ic50_19_Paclitaxel_minus_SN38"] = zscore_series(sc["ic50_19_Paclitaxel"]) - zscore_series(sc["ic50_19_SN-38"])
    sc["diff_np24_logIC50_Paclitaxel_minus_Topotecan"] = (
        zscore_series(sc["np24_log10IC50_Paclitaxel"]) - zscore_series(sc["np24_log10IC50_Topotecan"])
    )
    sc["diff_np24_logIC50_Paclitaxel_minus_Irinotecan"] = (
        zscore_series(sc["np24_log10IC50_Paclitaxel"]) - zscore_series(sc["np24_log10IC50_Irinotecan"])
    )
    # Negate NP24 ActArea so positive correlation consistently means RESISTANCE across all resistance metrics
    for cmpd in ["Paclitaxel", "Topotecan", "Irinotecan"]:
        sc[f"np24_negActArea_{cmpd}"] = -sc[f"np24_ActArea_{cmpd}"]

    predictors = [
        "mrna_TUBB3", "mrna_TUBB6", "mrna_TUBB3_plus_TUBB6", "mrna_TUBA1C",
        "prot_TUBB3", "prot_TUBB6", "prot_TUBB3_plus_TUBB6", "prot_TUBA1C",
        "mrna_ABCB1", "prot_ABCB1",  # Positive control for multidrug efflux taxane resistance
    ]

    cbio19_outcomes = [
        "auc19_Paclitaxel", "ic50_19_Paclitaxel",
        "auc19_Docetaxel", "ic50_19_Docetaxel",
        "auc19_Vinblastine", "auc19_Vinorelbine", "auc19_EpothiloneB",
        "auc19_SN-38", "ic50_19_SN-38",
        "auc19_Etoposide",
        "diff_auc19_Paclitaxel_minus_SN38",
        "diff_ic50_19_Paclitaxel_minus_SN38",
    ]

    np24_outcomes = [
        "np24_log10IC50_Paclitaxel", "np24_negActArea_Paclitaxel",
        "np24_log10IC50_Topotecan", "np24_negActArea_Topotecan",
        "np24_log10IC50_Irinotecan", "np24_negActArea_Irinotecan",
        "diff_np24_logIC50_Paclitaxel_minus_Topotecan",
        "diff_np24_logIC50_Paclitaxel_minus_Irinotecan",
    ]

    cbio19_matrix = {}
    for pred in predictors:
        cbio19_matrix[pred] = {}
        for out_col in cbio19_outcomes:
            cbio19_matrix[pred][out_col] = continuous_association(sc, out_col, pred)

    np24_matrix = {}
    for pred in predictors:
        np24_matrix[pred] = {}
        for out_col in np24_outcomes:
            np24_matrix[pred][out_col] = continuous_association(sc, out_col, pred)

    # Also test CRISPR knockout of TUBB3, TUBB6, TUBA1C & Law XXV TTLL12 x ERBB2
    sc["erbb2_amp"] = np.where(sc["cna_ERBB2"].notna(), (sc["cna_ERBB2"] > 1.6).astype(float), np.nan)
    ttll12_erbb2_crispr = {
        "TTLL12_crispr_in_ERBB2_amp_vs_nonamp": two_group_comparison(
            sc, "crispr_TTLL12", sc["cna_ERBB2"] > 1.6, sc["cna_ERBB2"] <= 1.2,
            "ERBB2_amplified", "ERBB2_non_amplified", crispr_thresholds=True
        ),
        "ERBB2_crispr_in_ERBB2_amp_vs_nonamp_positive_control": two_group_comparison(
            sc, "crispr_ERBB2", sc["cna_ERBB2"] > 1.6, sc["cna_ERBB2"] <= 1.2,
            "ERBB2_amplified", "ERBB2_non_amplified", crispr_thresholds=True
        ),
    }

    return {
        "sign_convention_note": (
            "In cBioPortal ccle_broad_2019 (AUC & IC50) and CCLE NP24 (log10_IC50 & negActArea), "
            "HIGHER values uniformly indicate DRUG RESISTANCE (less cell killing); positive r/beta means "
            "higher gene/protein expression is associated with GREATER drug resistance. "
            "Verified via ABCB1 (MDR1 P-gp) positive control on Paclitaxel."
        ),
        "cbio2019_paclitaxel_docetaxel_vs_sn38_top1": cbio19_matrix,
        "ccle_np24_paclitaxel_vs_topotecan_and_irinotecan": np24_matrix,
        "law_xxv_ttll12_erbb2_crispr_check": ttll12_erbb2_crispr,
    }


def run_causal_test_3(master):
    """
    Causal Test #3 (Discovery #3 — Neural Stem-Cell Mimicry / Neuroendocrine vs Mesenchymal-Axonal L1CAM
    & Ferroptosis GPX4 / SLC7A11 / AIFM2 / ACSL4 CRISPR Dependency):
    Strictly excludes CNS/Brain, Peripheral Nervous System (Autonomic Ganglia), Eye, and Hematopoietic lines.
    Tests across:
      1) Strictly Non-Neural Epithelial Carcinomas (all epithelial carcinomas, AND non-SCLC epithelial carcinomas)
      2) All Non-Neural Solid Tumors
    Separates:
      A) Canonical Neuroendocrine / Neural Splicing De-repression Axis:
         - REST mRNA & protein (lower REST = neural mimicry de-repression)
         - SRRM4, INSM1, SYP, CHGA mRNA
         - Composite NE_Mimicry_Score = Z(SRRM4) + Z(INSM1) + Z(SYP) + Z(CHGA) - Z(REST)
      B) Mesenchymal / Axonal Crest Persister Axis:
         - L1CAM mRNA & mass-spec protein
         - EMT_Mesenchymal_Score = Z(ZEB1) + Z(VIM) - Z(CDH1) (benchmarking Viswanathan et al. Nature 2017 GPX4 axis)
    """
    print("[4.3/5] Running Causal Test #3 (Neural/NE Mimicry vs L1CAM/Mesenchymal & GPX4/SLC7A11 Ferroptosis CRISPR)...", flush=True)

    cohorts = {
        "strict_nonneural_epithelial_carcinomas": master[master["is_strict_epithelial_carcinoma"]].copy(),
        "strict_nonneural_epithelial_excluding_SCLC": master[master["is_strict_epithelial_non_sclc"]].copy(),
        "all_nonneural_solid_tumors": master[master["is_nonneural_solid_line"]].copy(),
    }

    ferro_targets = ["crispr_GPX4", "crispr_SLC7A11", "crispr_AIFM2", "crispr_ACSL4"]
    out = {}

    for cname, df_c in cohorts.items():
        df_c["NE_Mimicry_Score"] = (
            zscore_series(df_c["mrna_SRRM4"])
            + zscore_series(df_c["mrna_INSM1"])
            + zscore_series(df_c["mrna_SYP"])
            + zscore_series(df_c["mrna_CHGA"])
            - zscore_series(df_c["mrna_REST"])
        )
        df_c["neg_mrna_REST"] = -df_c["mrna_REST"]
        df_c["EMT_Mesenchymal_Score"] = (
            zscore_series(df_c["mrna_ZEB1"]) + zscore_series(df_c["mrna_VIM"]) - zscore_series(df_c["mrna_CDH1"])
        )

        predictors = [
            "NE_Mimicry_Score", "neg_mrna_REST", "mrna_REST", "prot_REST",
            "mrna_SRRM4", "mrna_INSM1", "mrna_SYP", "mrna_CHGA",
            "mrna_L1CAM", "prot_L1CAM", "EMT_Mesenchymal_Score",
        ]

        cohort_res = {"n_cell_lines": int(len(df_c)), "continuous_tests": {}, "high_vs_low_quartile_tests": {}}
        for pred in predictors:
            cohort_res["continuous_tests"][pred] = {}
            for ft in ferro_targets:
                cohort_res["continuous_tests"][pred][ft] = continuous_association(df_c, ft, pred)

        # Quartile comparisons (Top 25% vs Bottom 75% for NE_Mimicry_Score and mrna_L1CAM)
        for pred in ["NE_Mimicry_Score", "mrna_L1CAM", "prot_L1CAM", "EMT_Mesenchymal_Score"]:
            s = df_c[pred].dropna()
            if len(s) >= 40:
                q75 = s.quantile(0.75)
                q25 = s.quantile(0.25)
                cohort_res["high_vs_low_quartile_tests"][pred] = {
                    "GPX4_top25_vs_bot25": two_group_comparison(
                        df_c, "crispr_GPX4", df_c[pred] >= q75, df_c[pred] <= q25,
                        f"{pred}_Top25pct", f"{pred}_Bot25pct", crispr_thresholds=True
                    ),
                    "SLC7A11_top25_vs_bot25": two_group_comparison(
                        df_c, "crispr_SLC7A11", df_c[pred] >= q75, df_c[pred] <= q25,
                        f"{pred}_Top25pct", f"{pred}_Bot25pct", crispr_thresholds=True
                    ),
                }

        # Check correlation between L1CAM and EMT vs NE_Mimicry_Score
        cohort_res["axis_orthogonality"] = {
            "L1CAM_vs_NE_Mimicry_Score": continuous_association(df_c, "mrna_L1CAM", "NE_Mimicry_Score"),
            "L1CAM_vs_EMT_Mesenchymal_Score": continuous_association(df_c, "mrna_L1CAM", "EMT_Mesenchymal_Score"),
        }
        out[cname] = cohort_res

    return out


def run_causal_test_4(master):
    """
    Causal Test #4 (Discovery #6 / Law XXI — TP53 Missense vs Truncating Mass-Spec Proteomics
    & Apoptotic BH3 / MDM2 CRISPR Dependency in CCLE/DepMap):
    - Compares TP53 mass-spec protein (prot_TP53), TP53 mRNA (mrna_TP53 & mrna19_TP53), and
      post-translational protein accumulation residual (prot_TP53 - mrna19_TP53), plus BAK1 & BAX
      protein/mRNA across TP53_WT, TP53_MISSENSE, and TP53_TRUNC.
    - Tests CRISPR Chronos dependencies of MDM2, MDM4, TP53, BCL2L1 (BCL-XL), MCL1, BCL2, BAK1, BAX, JAK1
      across TP53_WT, TP53_MISSENSE, and TP53_TRUNC (including direct head-to-head MISSENSE vs TRUNC!).
    - Tests pharmacological MDM2 inhibitors (Nutlin-3a-, Serdemetan, Nutlin-3) & BH3 mimetic (Navitoclax)
      across TP53_WT, TP53_MISSENSE, and TP53_TRUNC!
    """
    print("[4.4/5] Running Causal Test #4 (TP53 Missense vs Truncating Proteomics & MDM2/BH3 CRISPR/Drug)...", flush=True)
    pc = master[master["is_primary_cancer_line"]].copy()
    pc["prot_minus_mrna_TP53"] = pc["prot_TP53"] - pc["mrna19_TP53"]
    pc["prot_minus_mrna_BAK1"] = pc["prot_BAK1"] - pc["mrna19_BAK1"]
    pc["prot_minus_mrna_BAX"] = pc["prot_BAX"] - pc["mrna19_BAX"]

    wt = pc["tp53_strict_class"] == "TP53_WT"
    mis = pc["tp53_strict_class"] == "TP53_MISSENSE"
    trn = pc["tp53_strict_class"] == "TP53_TRUNC"

    # 4A. Proteomics & Transcriptomics across TP53 classes
    omics_features = [
        "prot_TP53", "mrna_TP53", "mrna19_TP53", "prot_minus_mrna_TP53",
        "prot_BAK1", "mrna_BAK1", "prot_minus_mrna_BAK1",
        "prot_BAX", "mrna_BAX", "prot_minus_mrna_BAX",
        "prot_BCL2L1", "prot_MCL1", "prot_MDM2",
    ]
    proteomics_summary = {}
    for feat in omics_features:
        proteomics_summary[feat] = {
            "MISSENSE_vs_WT": two_group_comparison(pc, feat, mis, wt, "TP53_MISSENSE", "TP53_WT"),
            "TRUNC_vs_WT": two_group_comparison(pc, feat, trn, wt, "TP53_TRUNC", "TP53_WT"),
            "MISSENSE_vs_TRUNC_head_to_head": two_group_comparison(pc, feat, mis, trn, "TP53_MISSENSE", "TP53_TRUNC"),
        }

    # Also verify using DepMap Hotspot vs Damaging matrix classes
    dm_wt = pc["depmap_tp53_matrix_class"] == "DEPMAP_TP53_WT"
    dm_hs = pc["depmap_tp53_matrix_class"] == "DEPMAP_TP53_HOTSPOT"
    dm_tr = pc["depmap_tp53_matrix_class"] == "DEPMAP_TP53_DAMAGING_NONHOTSPOT"
    depmap_matrix_prot_tp53 = {
        "HOTSPOT_vs_WT": two_group_comparison(pc, "prot_TP53", dm_hs, dm_wt, "DepMap_Hotspot", "DepMap_WT"),
        "DAMAGING_NONHOTSPOT_vs_WT": two_group_comparison(pc, "prot_TP53", dm_tr, dm_wt, "DepMap_DamagingNonHotspot", "DepMap_WT"),
        "HOTSPOT_vs_DAMAGING_NONHOTSPOT": two_group_comparison(pc, "prot_TP53", dm_hs, dm_tr, "DepMap_Hotspot", "DepMap_DamagingNonHotspot"),
    }

    # 4B. CRISPR Chronos dependencies across TP53 classes
    crispr_genes = ["MDM2", "MDM4", "TP53", "BCL2L1", "MCL1", "BCL2", "BAK1", "BAX", "JAK1"]
    crispr_tp53_classes = {}
    for g in crispr_genes:
        yc = f"crispr_{g}"
        crispr_tp53_classes[g] = {
            "MISSENSE_vs_WT": two_group_comparison(
                pc, yc, mis, wt, "TP53_MISSENSE", "TP53_WT", crispr_thresholds=True
            ),
            "TRUNC_vs_WT": two_group_comparison(
                pc, yc, trn, wt, "TP53_TRUNC", "TP53_WT", crispr_thresholds=True
            ),
            "MISSENSE_vs_TRUNC_head_to_head": two_group_comparison(
                pc, yc, mis, trn, "TP53_MISSENSE", "TP53_TRUNC", crispr_thresholds=True
            ),
        }

    # 4C. Wet-lab Drug Sensitivity (MDM2 inhibitors & BH3 mimetics) across TP53 classes
    drug_tp53_classes = {}
    for dcol in ["auc19_Nutlin-3a-", "auc19_Serdemetan", "np24_log10IC50_Nutlin-3", "auc19_Navitoclax", "auc19_TW37"]:
        if dcol in pc.columns:
            drug_tp53_classes[dcol] = {
                "MISSENSE_vs_WT": two_group_comparison(pc, dcol, mis, wt, "TP53_MISSENSE", "TP53_WT"),
                "TRUNC_vs_WT": two_group_comparison(pc, dcol, trn, wt, "TP53_TRUNC", "TP53_WT"),
                "MISSENSE_vs_TRUNC_head_to_head": two_group_comparison(pc, dcol, mis, trn, "TP53_MISSENSE", "TP53_TRUNC"),
            }

    return {
        "tp53_class_counts_primary_cancer_lines": {
            k: int(v) for k, v in pc["tp53_strict_class"].value_counts(dropna=False).items() if pd.notna(k)
        },
        "mass_spec_proteomics_and_mrna_by_tp53_class": proteomics_summary,
        "depmap_matrix_prot_tp53_verification": depmap_matrix_prot_tp53,
        "crispr_dependencies_by_tp53_class": crispr_tp53_classes,
        "mdm2_and_bh3_pharmacology_by_tp53_class": drug_tp53_classes,
    }


def main():
    t_start = time.time()
    depmap_df, crispr_shape = fetch_depmap_24q4()
    c25_df, c19_df, np24_df = fetch_cbioportal_and_np24()
    master = harmonize_master_table(depmap_df, c25_df, c19_df, np24_df)

    test1 = run_causal_test_1(master)
    test2 = run_causal_test_2(master)
    test3 = run_causal_test_3(master)
    test4 = run_causal_test_4(master)

    pc = master[master["is_primary_cancer_line"]]
    payload = {
        "audit_id": "Audit_6_Broad_DepMap_24Q4_CRISPR_and_CCLE_Pharmacology_Proteomics",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "data_sources": {
            "depmap_24q4_figshare_doi": "10.25452/figshare.plus.27993248",
            "depmap_crispr_cached_file": CRISPR_CACHE_CSV,
            "depmap_crispr_matrix_shape": [int(crispr_shape[0]), int(crispr_shape[1])],
            "cbioportal_studies": ["ccle_broad_2025 (N=1,981)", "ccle_broad_2019 (N=1,739)"],
            "broad_ccle_np24_pharmacology": CCLE_NP24_URL,
            "primary_cancer_cell_lines_harmonized": int(len(pc)),
            "primary_cancer_lines_with_crispr": int(pc["crispr_KIF18A"].notna().sum()),
            "primary_cancer_lines_with_mass_spec_proteomics": int(pc["prot_TP53"].notna().sum()),
            "primary_cancer_lines_with_cbio2019_drug_auc": int(pc["auc19_Paclitaxel"].notna().sum()),
            "primary_cancer_lines_with_np24_drug_ic50": int(pc["np24_log10IC50_Paclitaxel"].notna().sum()),
        },
        "causal_test_1_aneuploidy_wgd_tp53_mitotic_and_mtap": test1,
        "causal_test_2_tubulin_isotypes_taxane_vs_topo1_pharmacology": test2,
        "causal_test_3_neural_mimicry_vs_l1cam_ferroptosis_crispr": test3,
        "causal_test_4_tp53_allelic_proteomics_and_bh3_mdm2_crispr": test4,
    }

    print(f"[5/5] Writing complete JSON audit report to {OUT_JSON}...", flush=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"Audit 6 completed successfully in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
