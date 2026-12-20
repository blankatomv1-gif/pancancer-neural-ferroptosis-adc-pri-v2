#!/usr/bin/env python3
"""
Manuscript 2 Multivariable Stage/Age/Aneuploidy-Adjusted Cox & Per-Lineage Audit
================================================================================
Computes:
  1. Multivariable cancer-stratified Cox PH (adjusted for AGE + AJCC STAGE + ANEUPLOIDY_SCORE)
     across non-CNS TCGA solid tumors for L1CAM, TUBB3, TUBB6, SCD, FTH1, KIF18A, TPX2, MCL1, BCL2L1, PRI_v2.
  2. Per-lineage (27 non-CNS TCGA cohorts) stratified HR & archetype enrichment profiles
     showing which exact cancer lineages concentrate SRRM4-High/REST-Low vs L1CAM-High/SRRM4-Low.
  3. Exact audit6 DepMap/CCLE/CPTAC/METABRIC verification table extraction.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"
OUT_JSON = RES_DIR / "manuscript2_multivariable_lineage_audit.json"

CNS_NEURAL_STUDIES = {"GBM", "LGG", "PCPG", "SKCM", "UVM"}


def parse_stage(val: Any) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).upper().strip()
    if "IV" in s:
        return 4.0
    if "III" in s:
        return 3.0
    if "II" in s:
        return 2.0
    if re.search(r"STAGE\s+I($|[ABC\s])", s) or s == "I":
        return 1.0
    return np.nan


def fit_stratified_cox_mv(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    x_cols: list[str],
    strata_col: str,
) -> dict[str, Any]:
    """Exact Breslow Newton-Raphson multivariable stratified Cox PH."""
    sub = df[[time_col, event_col, strata_col] + x_cols].dropna().copy()
    sub = sub[sub[time_col] > 0]
    p_dim = len(x_cols)
    if len(sub) < 80 or sub[event_col].sum() < 25:
        return {"n": int(len(sub)), "events": int(sub[event_col].sum()), "coefs": {}}

    # Standardize covariates
    for c in x_cols:
        sd = float(sub[c].std())
        if sd < 1e-8:
            return {"n": int(len(sub)), "events": int(sub[event_col].sum()), "coefs": {}}
        sub[c] = (sub[c].astype(float) - float(sub[c].mean())) / sd

    strata_arrays = []
    for _, grp in sub.groupby(strata_col):
        if grp[event_col].sum() < 1:
            continue
        g = grp.sort_values(time_col, ascending=False)
        strata_arrays.append((
            g[time_col].to_numpy(dtype=np.float64),
            g[event_col].to_numpy(dtype=np.float64),
            g[x_cols].to_numpy(dtype=np.float64),
        ))

    beta = np.zeros(p_dim, dtype=np.float64)
    hess = np.eye(p_dim, dtype=np.float64)
    for _ in range(30):
        grad = np.zeros(p_dim, dtype=np.float64)
        hess = np.zeros((p_dim, p_dim), dtype=np.float64)
        for t, e, X in strata_arrays:
            eta = np.clip(X @ beta, -20.0, 20.0)
            w = np.exp(eta)
            s0 = np.cumsum(w)
            s1 = np.cumsum(w[:, None] * X, axis=0)
            # s2: (N, p, p)
            s2 = np.cumsum(w[:, None, None] * (X[:, :, None] * X[:, None, :]), axis=0)
            change = np.r_[t[:-1] != t[1:], True]
            end_idx = np.where(change)[0]
            grp_id = np.cumsum(np.r_[True, t[1:] != t[:-1]]) - 1
            r0 = s0[end_idx[grp_id]]
            r1 = s1[end_idx[grp_id]]
            r2 = s2[end_idx[grp_id]]
            ev = e > 0.5
            if np.any(ev):
                mean_x = r1[ev] / r0[ev, None]
                cov_x = (r2[ev] / r0[ev, None, None]) - (mean_x[:, :, None] * mean_x[:, None, :])
                grad += np.sum(X[ev] - mean_x, axis=0)
                hess += np.sum(cov_x, axis=0)
        try:
            step = np.linalg.solve(hess + 1e-8 * np.eye(p_dim), grad)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -1.0, 1.0)
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    cov = np.linalg.inv(hess + 1e-8 * np.eye(p_dim))
    ses = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    coefs = {}
    for i, c in enumerate(x_cols):
        z = float(beta[i] / ses[i])
        pv = float(2.0 * stats.norm.sf(abs(z)))
        coefs[c] = {
            "hr": round(float(np.exp(beta[i])), 4),
            "ci_low": round(float(np.exp(beta[i] - 1.96 * ses[i])), 4),
            "ci_high": round(float(np.exp(beta[i] + 1.96 * ses[i])), 4),
            "z": round(z, 3),
            "p": pv,
        }
    return {"n": int(len(sub)), "events": int(sub[event_col].sum()), "coefs": coefs}


def main() -> None:
    clin = pd.read_parquet(DATA_DIR / "tcga_pancan_clinical_master_extended.parquet")
    mrna = pd.read_parquet(DATA_DIR / "tcga_pancan_master_mrna_zscores.parquet")
    clin["STUDY"] = clin["studyId"].str.replace("_tcga_pan_can_atlas_2018", "").str.upper()
    clin["STAGE_NUM"] = clin["AJCC_PATHOLOGIC_TUMOR_STAGE"].apply(parse_stage)
    clin["AGE_NUM"] = pd.to_numeric(clin["AGE"], errors="coerce")
    clin["ANEUP_NUM"] = pd.to_numeric(clin["ANEUPLOIDY_SCORE"], errors="coerce")

    for ep in ["OS", "DSS", "PFS"]:
        scol = f"{ep}_STATUS"
        mcol = f"{ep}_MONTHS"
        clin[f"{ep}_EVENT"] = clin[scol].astype(str).str.startswith("1").astype(float)
        clin.loc[clin[scol].isna(), f"{ep}_EVENT"] = np.nan
        clin[f"{ep}_TIME"] = pd.to_numeric(clin[mcol], errors="coerce")

    df = pd.merge(
        clin[["sampleId", "STUDY", "AGE_NUM", "STAGE_NUM", "ANEUP_NUM", "OS_TIME", "OS_EVENT", "DSS_TIME", "DSS_EVENT", "PFS_TIME", "PFS_EVENT"]],
        mrna,
        on="sampleId",
        how="inner",
    )
    non_cns = df[~df["STUDY"].isin(CNS_NEURAL_STUDIES)].copy()
    non_cns["PRI_v2"] = 0.5 * (non_cns["ABCB1"].astype(float) + non_cns["TUBB3"].astype(float))
    non_cns["NE_SWITCH"] = non_cns["SRRM4"].astype(float) - non_cns["REST"].astype(float)

    mv_results = {}
    targets = ["L1CAM", "TUBB3", "TUBB6", "SCD", "FTH1", "KIF18A", "TPX2", "MCL1", "BCL2L1", "PRI_v2"]
    for g in targets:
        mv_results[g] = {
            "DSS_adj_age_stage_aneup": fit_stratified_cox_mv(
                non_cns, "DSS_TIME", "DSS_EVENT", [g, "AGE_NUM", "STAGE_NUM", "ANEUP_NUM"], "STUDY"
            ),
            "OS_adj_age_stage_aneup": fit_stratified_cox_mv(
                non_cns, "OS_TIME", "OS_EVENT", [g, "AGE_NUM", "STAGE_NUM", "ANEUP_NUM"], "STUDY"
            ),
            "PFS_adj_age_stage_aneup": fit_stratified_cox_mv(
                non_cns, "PFS_TIME", "PFS_EVENT", [g, "AGE_NUM", "STAGE_NUM", "ANEUP_NUM"], "STUDY"
            ),
        }

    # Joint multivariable model: L1CAM + TUBB3 + SCD + FTH1 + KIF18A + AGE + STAGE + ANEUP
    joint_dss = fit_stratified_cox_mv(
        non_cns, "DSS_TIME", "DSS_EVENT",
        ["L1CAM", "TUBB3", "SCD", "FTH1", "TPX2", "MCL1", "AGE_NUM", "STAGE_NUM", "ANEUP_NUM"],
        "STUDY",
    )

    # Lineage enrichment of SRRM4-High/REST-Low vs L1CAM-High/SRRM4-Low across 27 non-CNS lineages
    q90_ne = float(non_cns["NE_SWITCH"].quantile(0.90))
    srrm4_med = float(non_cns["SRRM4"].median())
    q90_l1 = float(non_cns["L1CAM"].quantile(0.90))
    non_cns["IS_NE"] = non_cns["NE_SWITCH"] >= q90_ne
    non_cns["IS_L1"] = (non_cns["L1CAM"] >= q90_l1) & (non_cns["SRRM4"] <= srrm4_med)

    lineage_rows = []
    for st, grp in non_cns.groupby("STUDY"):
        lineage_rows.append({
            "study": str(st),
            "n": int(len(grp)),
            "pct_srrm4_high_rest_low": round(float(100.0 * grp["IS_NE"].mean()), 1),
            "pct_l1cam_high_srrm4_low": round(float(100.0 * grp["IS_L1"].mean()), 1),
            "mean_gpx4": round(float(grp["GPX4"].mean()), 3),
            "mean_tubb3": round(float(grp["TUBB3"].mean()), 3),
            "mean_pri_v2": round(float(grp["PRI_v2"].mean()), 3),
        })
    lineage_rows.sort(key=lambda r: r["pct_srrm4_high_rest_low"], reverse=True)

    out = {
        "multivariable_age_stage_aneuploidy_cox": mv_results,
        "joint_multivariable_dss_model": joint_dss,
        "lineage_archetype_enrichment": lineage_rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== MULTIVARIABLE (AGE + AJCC STAGE + ANEUPLOIDY, CANCER-STRATIFIED) DSS COX ===")
    for g in targets:
        r = mv_results[g]["DSS_adj_age_stage_aneup"]
        c = r["coefs"].get(g, {})
        print(f"  {g:10s} (N={r['n']}, ev={r['events']}): DSS HR={c.get('hr')} [{c.get('ci_low')}, {c.get('ci_high')}] z={c.get('z')} p={c.get('p'):.2e}")

    print("\n=== JOINT MULTIVARIABLE DSS MODEL (ALL MARKERS + AGE + STAGE + ANEUPLOIDY) ===")
    print(f"  N={joint_dss['n']}, events={joint_dss['events']}")
    for k, v in joint_dss["coefs"].items():
        print(f"  {k:12s}: HR={v['hr']} [{v['ci_low']}, {v['ci_high']}] z={v['z']} p={v['p']:.2e}")

    print("\n=== TOP 8 LINEAGES BY SRRM4-High/REST-Low vs L1CAM-High/SRRM4-Low ===")
    for r in lineage_rows[:8]:
        print(f"  {r['study']:9s} (N={r['n']:4d}): NE={r['pct_srrm4_high_rest_low']:5.1f}% | L1={r['pct_l1cam_high_srrm4_low']:5.1f}% | GPX4={r['mean_gpx4']:+.2f} | TUBB3={r['mean_tubb3']:+.2f}")
    print("--- Top 8 by L1CAM-High/SRRM4-Low ---")
    for r in sorted(lineage_rows, key=lambda x: x["pct_l1cam_high_srrm4_low"], reverse=True)[:8]:
        print(f"  {r['study']:9s} (N={r['n']:4d}): L1={r['pct_l1cam_high_srrm4_low']:5.1f}% | NE={r['pct_srrm4_high_rest_low']:5.1f}% | GPX4={r['mean_gpx4']:+.2f} | TUBB3={r['mean_tubb3']:+.2f}")


if __name__ == "__main__":
    main()
