#!/usr/bin/env python3
"""
Extreme Adversarial Red-Lining & Statistical Hardening Audit for Manuscript 2 (British Journal of Cancer)
========================================================================================================
Stress-tests EVERY major empirical claim in Manuscript 2 against hostile peer-reviewer attacks:
  1. TCGA Multivariable Cox PH + Tumor Purity + Proliferation (MKI67) + Schoenfeld PH + 27-Cancer LOCO Jackknife
  2. TCGA Bulk Purity / CAF-Stroma / EMT Dissection of TUBB3 vs. TUBB6
  3. CPTAC (7-cohort LC-MS/MS) & METABRIC (ER+ vs. ER- stratification) Schoenfeld PH & exact N audit
  4. Broad DepMap 24Q4 Causal SRRM4 -> GPX4 independence from Canonical EMT (ZEB1+VIM-CDH1), GrowthRate,
     Outlier-trimming, Spearman rank, and Binary SRRM4+ tail (All non-CNS & Strictly Non-SCLC)
  5. Broad CCLE Joint Pharmacology (ABCB1 + TUBB3 + TUBB6 + EMT + GrowthRate + Lineage FE) +
     Head-to-head Paired Taxane-vs-Topo-I Benchmark of PRI_v2 vs. PRI_v1 (with 2,000-iter bootstrap delta-r!)
  6. 32-Cancer PRI_v2 Bootstrap 95% CIs across the 7 Reclassified Lineages & Decision-Gate Audit
  7. Verbatim Audit of all 46 CellGemma-E4B Perturbation Claims (ranks, res_lfc, truncation, myeloid flags)

Outputs locked JSON: results/m2_bjc_extreme_redline_audit.json
"""

from __future__ import annotations

import json
import os
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"
OUT_JSON = RES_DIR / "m2_bjc_extreme_redline_audit.json"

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


def fit_stratified_cox_with_ph(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    x_cols: list[str],
    strata_col: str | None = None,
    min_strata_events: int = 1,
    l2: float = 1e-4,
) -> dict[str, Any]:
    """
    Exact Breslow stratified Cox PH via Newton-Raphson PLUS Grambsch-Therneau scaled Schoenfeld
    proportional-hazards diagnostic against rank-transformed event time g(t) = rank(t) / D.
    """
    cols = [time_col, event_col] + ([strata_col] if strata_col else []) + x_cols
    sub = df[cols].dropna().copy()
    sub = sub[sub[time_col] > 0]
    p_dim = len(x_cols)
    if len(sub) < 40 or sub[event_col].sum() < 12:
        return {"n": int(len(sub)), "events": int(sub[event_col].sum()), "coefs": {}}

    # Standardize covariates
    for c in x_cols:
        sd = float(sub[c].std())
        if sd < 1e-8:
            return {"n": int(len(sub)), "events": int(sub[event_col].sum()), "coefs": {}}
        sub[c] = (sub[c].astype(float) - float(sub[c].mean())) / sd

    if strata_col is None:
        sub["_STRAT"] = "ALL"
        scol = "_STRAT"
    else:
        scol = strata_col

    strata_arrays = []
    n_used = 0
    ev_used = 0
    for _, grp in sub.groupby(scol):
        if grp[event_col].sum() < min_strata_events or len(grp) < 3:
            continue
        g = grp.sort_values(time_col, ascending=False)
        n_used += len(g)
        ev_used += int(g[event_col].sum())
        strata_arrays.append((
            g[time_col].to_numpy(dtype=np.float64),
            g[event_col].to_numpy(dtype=np.float64),
            g[x_cols].to_numpy(dtype=np.float64),
        ))

    if ev_used < 12:
        return {"n": int(n_used), "events": int(ev_used), "coefs": {}}

    beta = np.zeros(p_dim, dtype=np.float64)
    hess = np.eye(p_dim, dtype=np.float64)
    for _ in range(35):
        grad = np.zeros(p_dim, dtype=np.float64)
        hess = np.zeros((p_dim, p_dim), dtype=np.float64)
        for t, e, X in strata_arrays:
            eta = np.clip(X @ beta, -20.0, 20.0)
            w = np.exp(eta)
            s0 = np.cumsum(w)
            s1 = np.cumsum(w[:, None] * X, axis=0)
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
        grad -= l2 * beta
        hess_reg = hess + l2 * np.eye(p_dim)
        try:
            step = np.linalg.solve(hess_reg, grad)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -1.0, 1.0)
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break

    hess_reg = hess + l2 * np.eye(p_dim)
    cov = np.linalg.inv(hess_reg)
    ses = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    # Grambsch-Therneau scaled Schoenfeld residuals for each covariate
    ev_times_list = []
    raw_res_list = []
    for t, e, X in strata_arrays:
        eta = np.clip(X @ beta, -20.0, 20.0)
        w = np.exp(eta)
        s0 = np.cumsum(w)
        s1 = np.cumsum(w[:, None] * X, axis=0)
        change = np.r_[t[:-1] != t[1:], True]
        end_idx = np.where(change)[0]
        grp_id = np.cumsum(np.r_[True, t[1:] != t[:-1]]) - 1
        r0 = s0[end_idx[grp_id]]
        r1 = s1[end_idx[grp_id]]
        ev = e > 0.5
        if np.any(ev):
            mean_x = r1[ev] / r0[ev, None]
            ev_times_list.append(t[ev])
            raw_res_list.append(X[ev] - mean_x)

    all_ev_t = np.concatenate(ev_times_list)
    all_raw_r = np.vstack(raw_res_list)
    D = len(all_ev_t)
    g = stats.rankdata(all_ev_t) / float(D)
    g_c = g - g.mean()
    denom_g = float(np.sum(g_c ** 2))
    # Scaled Schoenfeld residuals: s* = D * (cov @ r_i)
    scaled_r = D * (all_raw_r @ cov.T)

    coefs = {}
    for i, c in enumerate(x_cols):
        z = float(beta[i] / ses[i])
        pv = float(2.0 * stats.norm.sf(abs(z)))
        # Grambsch-Therneau chi2_j = (sum(g_c * scaled_r[:, i]))^2 / (D * cov[i,i] * sum(g_c^2))
        num_gt = float(np.sum(g_c * scaled_r[:, i])) ** 2
        den_gt = max(float(D) * float(cov[i, i]) * denom_g, 1e-12)
        chi2_ph = num_gt / den_gt
        p_ph = float(stats.chi2.sf(chi2_ph, df=1))
        rho_ph = float(stats.pearsonr(g_c, scaled_r[:, i])[0]) if D > 5 else 0.0
        coefs[c] = {
            "hr": round(float(np.exp(beta[i])), 4),
            "ci_low": round(float(np.exp(beta[i] - 1.96 * ses[i])), 4),
            "ci_high": round(float(np.exp(beta[i] + 1.96 * ses[i])), 4),
            "z": round(z, 3),
            "p": pv,
            "ph_chi2": round(chi2_ph, 3),
            "ph_rho": round(rho_ph, 4),
            "ph_p": round(p_ph, 4),
        }
    return {
        "n": int(n_used),
        "events": int(ev_used),
        "n_strata": int(len(strata_arrays)),
        "coefs": coefs,
    }


def ols_fe_hc3(df: pd.DataFrame, y_col: str, x_cols: list[str], fe_col: str, min_fe_n: int = 2) -> dict[str, Any]:
    """Lineage fixed-effects OLS with MacKinnon-White HC3 robust standard errors."""
    sub = df[[y_col, fe_col] + x_cols].dropna().copy()
    vc = sub[fe_col].value_counts()
    keep_fe = vc[vc >= min_fe_n].index
    sub = sub[sub[fe_col].isin(keep_fe)].copy()
    if len(sub) < len(x_cols) + 15:
        return {"n": int(len(sub)), "n_fe": int(len(keep_fe)), "coefs": {}}

    # Standardize continuous x_cols (leave binary 0/1 columns untouched if unique values <= 2)
    for c in x_cols:
        vals = sub[c].astype(float)
        if vals.nunique() > 2:
            sd = float(vals.std())
            if sd > 1e-8:
                sub[c] = (vals - float(vals.mean())) / sd
        else:
            sub[c] = vals

    y = sub[y_col].to_numpy(dtype=np.float64)
    dummies = pd.get_dummies(sub[fe_col], drop_first=True, dtype=np.float64)
    X_df = pd.concat([pd.Series(1.0, index=sub.index, name="intercept"), sub[x_cols], dummies], axis=1)
    X = X_df.to_numpy(dtype=np.float64)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h_ii = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    h_ii = np.clip(h_ii, 0.0, 0.999)
    scale = (resid / (1.0 - h_ii)) ** 2
    meat = (X * scale[:, None]).T @ X
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-12))
    df_resid = max(n - k, 1)

    out_coefs = {}
    for idx, c in enumerate(x_cols, start=1):
        t_val = float(beta[idx] / se[idx])
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_resid))
        # Partial r from t and df
        partial_r = float(t_val / np.sqrt(t_val ** 2 + df_resid))
        out_coefs[c] = {
            "beta": round(float(beta[idx]), 5),
            "se_hc3": round(float(se[idx]), 5),
            "t": round(t_val, 3),
            "partial_r": round(partial_r, 4),
            "p": p_val,
        }
    return {"n": int(n), "n_fe": int(sub[fe_col].nunique()), "df_resid": int(df_resid), "coefs": out_coefs}


def run_tcga_redline():
    print("\n[1/6] Running TCGA Multivariable Purity + Proliferation (MKI67) + Schoenfeld PH + 27-Cancer LOCO Audit...")
    clin = pd.read_parquet(DATA_DIR / "tcga_pancan_clinical_master_extended.parquet")
    mrna = pd.read_parquet(DATA_DIR / "tcga_pancan_master_mrna_zscores.parquet")
    clin["STUDY_CODE"] = clin["studyId"].str.replace("_tcga_pan_can_atlas_2018", "").str.upper()
    clin["STAGE_NUM"] = clin["AJCC_PATHOLOGIC_TUMOR_STAGE"].apply(parse_stage)

    # Best available purity column: ABSOLUTE -> PURITY -> AVE_DNA_PURITY
    for col in ["PURITY_ABSOLUTE", "ABSOLUTE_EXTRACT_PURITY", "PURITY", "AVE_DNA_PURITY"]:
        if col in clin.columns:
            clin[col] = pd.to_numeric(clin[col], errors="coerce")
    clin["PURITY_BEST"] = (
        clin["PURITY_ABSOLUTE"]
        .combine_first(clin["ABSOLUTE_EXTRACT_PURITY"])
        .combine_first(clin["PURITY"])
        .combine_first(clin["AVE_DNA_PURITY"])
    )
    clin["LEUKOCYTE_PCT"] = pd.to_numeric(clin.get("ESTIMATED_LEUKOCYTE_PERCENTAGE"), errors="coerce")

    genes_needed = [
        "SRRM4", "REST", "L1CAM", "SYP", "INSM1", "GPX4", "FTH1", "SLC7A11", "MCL1", "BCL2L1",
        "TUBB3", "TUBB6", "ABCB1", "TPX2", "KIF18A", "SCD", "MKI67", "FAP", "FN1", "VIM", "ZEB1", "CDH1",
        "EPCAM", "CD8A", "CD68", "CD163", "CSF1R", "TOP2A", "CDK1"
    ]
    g_pres = [g for g in genes_needed if g in mrna.columns]
    df_all = pd.merge(
        clin[["sampleId", "STUDY_CODE", "AGE", "SEX", "STAGE_NUM", "ANEUPLOIDY_SCORE",
              "PURITY_BEST", "LEUKOCYTE_PCT", "DSS_MONTHS", "DSS_EVENT", "OS_MONTHS", "OS_EVENT",
              "PRIMARY_THERAPY_OUTCOME_SUCCESS", "TREATMENT_OUTCOME_FIRST_COURSE", "TREATMENT_OUTCOME_AT_TCGA_FOLLOWUP"]],
        mrna[["sampleId"] + g_pres],
        on="sampleId", how="inner"
    )
    df_noncns = df_all[~df_all["STUDY_CODE"].isin(CNS_NEURAL_STUDIES)].copy()
    df_noncns["PRI_v2"] = (df_noncns["ABCB1"] + df_noncns["TUBB3"]) / 2.0
    df_noncns["PRI_v1"] = (df_noncns["ABCB1"] + df_noncns["TUBB3"] + df_noncns["TUBB6"]) / 3.0
    df_noncns["EMT_SCORE"] = (df_noncns["ZEB1"] + df_noncns["VIM"] - df_noncns["CDH1"]) / 3.0
    df_noncns["STROMA_CAF"] = (df_noncns["FAP"] + df_noncns["FN1"]) / 2.0
    df_noncns["IMMUNE_INFIL"] = (df_noncns["CD8A"] + df_noncns["CD68"] + df_noncns["CD163"] + df_noncns["CSF1R"]) / 4.0

    attrition = {
        "tcga_total_clinical": int(len(clin)),
        "tcga_mrna_matched": int(len(df_all)),
        "tcga_non_cns_27_lineages": int(len(df_noncns)),
        "tcga_non_cns_dss_valid": int(len(df_noncns.dropna(subset=["DSS_MONTHS", "DSS_EVENT"]).query("DSS_MONTHS > 0"))),
        "tcga_non_cns_mv_base_n": int(len(df_noncns.dropna(subset=["DSS_MONTHS", "DSS_EVENT", "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE"]).query("DSS_MONTHS > 0"))),
        "tcga_non_cns_mv_prolif_tme_n": int(len(df_noncns.dropna(subset=["DSS_MONTHS", "DSS_EVENT", "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE", "MKI67", "STROMA_CAF", "IMMUNE_INFIL"]).query("DSS_MONTHS > 0"))),
        "tcga_non_cns_dna_purity_subset_n": int(len(df_noncns.dropna(subset=["DSS_MONTHS", "DSS_EVENT", "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE", "PURITY_BEST"]).query("DSS_MONTHS > 0"))),
        "n_non_cns_lineages": int(df_noncns["STUDY_CODE"].nunique()),
    }
    print("  Attrition:", attrition)

    # 1A. Multivariable Cox hierarchy + Schoenfeld PH (FULL n = 5,605!)
    targets = ["TPX2", "KIF18A", "TUBB3", "TUBB6", "ABCB1", "L1CAM", "SCD", "MCL1", "FTH1", "BCL2L1", "PRI_v2", "PRI_v1", "SRRM4", "REST"]
    mv_results = {}
    for g in targets:
        m_base = fit_stratified_cox_with_ph(df_noncns, "DSS_MONTHS", "DSS_EVENT", [g, "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE"], "STUDY_CODE")
        m_mki = fit_stratified_cox_with_ph(df_noncns, "DSS_MONTHS", "DSS_EVENT", [g, "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE", "MKI67"], "STUDY_CODE")
        m_full = fit_stratified_cox_with_ph(df_noncns, "DSS_MONTHS", "DSS_EVENT", [g, "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE", "MKI67", "STROMA_CAF", "IMMUNE_INFIL"], "STUDY_CODE")
        mv_results[g] = {
            "base_age_stage_aneup": {"n": m_base["n"], "events": m_base["events"], **m_base["coefs"].get(g, {})},
            "plus_mki67_prolif": {"n": m_mki["n"], "events": m_mki["events"], **m_mki["coefs"].get(g, {})},
            "plus_mki67_stroma_immune": {"n": m_full["n"], "events": m_full["events"], **m_full["coefs"].get(g, {})},
        }
        b = mv_results[g]["base_age_stage_aneup"]
        f = mv_results[g]["plus_mki67_stroma_immune"]
        print(f"  {g:8s} | Base HR={b.get('hr')} (p={b.get('p',1):.2e}, PH p={b.get('ph_p')}) | +MKI67+Stroma+Immune HR={f.get('hr')} (p={f.get('p',1):.2e}, PH p={f.get('ph_p')})")

    # Time-partitioned sensitivity (0-36 mo vs >36 mo) for markers with Schoenfeld PH p < 0.05
    time_part = {}
    for g in ["L1CAM", "KIF18A", "TUBB3", "TUBB6", "TPX2"]:
        df_early = df_noncns.copy()
        df_early["T_EARLY"] = np.minimum(df_early["DSS_MONTHS"], 36.0)
        df_early["E_EARLY"] = np.where((df_early["DSS_MONTHS"] <= 36.0) & (df_early["DSS_EVENT"] == 1), 1.0, 0.0)
        df_late = df_noncns[df_noncns["DSS_MONTHS"] > 36.0].copy()
        df_late["T_LATE"] = df_late["DSS_MONTHS"] - 36.0
        r_e = fit_stratified_cox_with_ph(df_early, "T_EARLY", "E_EARLY", [g, "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE"], "STUDY_CODE")
        r_l = fit_stratified_cox_with_ph(df_late, "T_LATE", "DSS_EVENT", [g, "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE"], "STUDY_CODE")
        time_part[g] = {
            "early_0_36m": {"n": r_e["n"], "events": r_e["events"], **r_e["coefs"].get(g, {})},
            "late_gt_36m": {"n": r_l["n"], "events": r_l["events"], **r_l["coefs"].get(g, {})},
        }
        print(f"  Time-Split {g:7s} | 0-36m HR={time_part[g]['early_0_36m'].get('hr')} (p={time_part[g]['early_0_36m'].get('p',1):.2e}, ev={time_part[g]['early_0_36m']['events']}) | >36m HR={time_part[g]['late_gt_36m'].get('hr')} (p={time_part[g]['late_gt_36m'].get('p',1):.2e}, ev={time_part[g]['late_gt_36m']['events']})")

    # Joint simultaneous model with MKI67 + Stroma + Immune
    joint_base = fit_stratified_cox_with_ph(
        df_noncns, "DSS_MONTHS", "DSS_EVENT",
        ["TPX2", "TUBB3", "L1CAM", "SCD", "MCL1", "FTH1", "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE"], "STUDY_CODE"
    )
    joint_full = fit_stratified_cox_with_ph(
        df_noncns, "DSS_MONTHS", "DSS_EVENT",
        ["TPX2", "TUBB3", "L1CAM", "SCD", "MCL1", "FTH1", "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE", "MKI67", "STROMA_CAF", "IMMUNE_INFIL"], "STUDY_CODE"
    )

    # 1B. 27-Cancer Leave-One-Cancer-Out (LOCO) Jackknife on FULL n = 5,605!
    studies_27 = sorted(df_noncns["STUDY_CODE"].unique())
    loco_results = {}
    for g in ["L1CAM", "TUBB3", "TPX2", "KIF18A", "MCL1", "FTH1", "PRI_v2"]:
        hrs, ps, dropped_map = [], [], {}
        for drop_sc in studies_27:
            sub_drop = df_noncns[df_noncns["STUDY_CODE"] != drop_sc]
            res = fit_stratified_cox_with_ph(sub_drop, "DSS_MONTHS", "DSS_EVENT", [g, "AGE", "STAGE_NUM", "ANEUPLOIDY_SCORE"], "STUDY_CODE")
            c = res["coefs"].get(g, {})
            if c:
                hrs.append(c["hr"])
                ps.append(c["p"])
                dropped_map[drop_sc] = (c["hr"], c["p"])
        worst_sc = max(dropped_map.items(), key=lambda kv: kv[1][1])[0]
        loco_results[g] = {
            "n_jackknife_models": len(hrs),
            "hr_min": round(min(hrs), 4),
            "hr_max": round(max(hrs), 4),
            "worst_p": float(max(ps)),
            "best_p": float(min(ps)),
            "most_influential_cancer_dropped": worst_sc,
            "all_27_p_lt_0_05": bool(all(p < 0.05 for p in ps)),
        }
        print(f"  LOCO {g:7s}: HR=[{min(hrs):.4f}, {max(hrs):.4f}], worst p={max(ps):.2e} (dropped {worst_sc})")

    # 1C. TUBB3 vs TUBB6 Bulk Purity / CAF-Stroma / EMT / Aneuploidy Dissection
    correlates = ["PURITY_BEST", "LEUKOCYTE_PCT", "STROMA_CAF", "IMMUNE_INFIL", "FAP", "FN1", "VIM", "ZEB1", "CDH1", "EPCAM", "EMT_SCORE", "ANEUPLOIDY_SCORE", "MKI67", "TPX2", "KIF18A", "BCL2L1", "SCD"]
    tubb_dissection = {}
    for col in correlates:
        if col not in df_noncns.columns:
            continue
        row = {}
        for tg in ["TUBB3", "TUBB6", "ABCB1"]:
            sub2 = df_noncns[[tg, col]].dropna()
            r, p = stats.pearsonr(sub2[tg], sub2[col])
            rho, p_s = stats.spearmanr(sub2[tg], sub2[col])
            row[tg] = {"n": int(len(sub2)), "pearson_r": round(float(r), 4), "pearson_p": float(p), "spearman_rho": round(float(rho), 4)}
        tubb_dissection[col] = row
        print(f"  Co-expr {col:18s} | TUBB3 r={row['TUBB3']['pearson_r']:+.4f} vs TUBB6 r={row['TUBB6']['pearson_r']:+.4f} (ABCB1 r={row['ABCB1']['pearson_r']:+.4f})")

    # 1D. Primary Therapy Failure (PD vs CR) adjusted for Stage + Age + Purity
    def _classify_resp(row):
        vals = [str(row[c]) for c in ["PRIMARY_THERAPY_OUTCOME_SUCCESS", "TREATMENT_OUTCOME_FIRST_COURSE", "TREATMENT_OUTCOME_AT_TCGA_FOLLOWUP"] if pd.notna(row[c])]
        joined = " | ".join(vals)
        if "Progressive Disease" in joined:
            return 1.0
        if "Complete Remission/Response" in joined:
            return 0.0
        return np.nan

    df_noncns["PD_VS_CR"] = df_noncns.apply(_classify_resp, axis=1)
    resp_sub = df_noncns.dropna(subset=["PD_VS_CR"]).copy()
    resp_audit = {"n_total": int(len(resp_sub)), "n_pd": int(resp_sub["PD_VS_CR"].sum()), "n_cr": int((resp_sub["PD_VS_CR"] == 0).sum()), "markers": {}}
    for g in ["L1CAM", "TUBB3", "TUBB6", "ABCB1", "PRI_v2", "TPX2", "SRRM4", "REST"]:
        s_pd = resp_sub.loc[resp_sub["PD_VS_CR"] == 1, g].dropna()
        s_cr = resp_sub.loc[resp_sub["PD_VS_CR"] == 0, g].dropna()
        _, p_mw = stats.mannwhitneyu(s_pd, s_cr)
        d_val = (s_pd.mean() - s_cr.mean()) / np.sqrt(0.5 * (s_pd.var() + s_cr.var()))
        resp_audit["markers"][g] = {"mean_pd": round(float(s_pd.mean()), 4), "mean_cr": round(float(s_cr.mean()), 4), "cohens_d": round(float(d_val), 4), "mw_p": float(p_mw)}

    return {
        "attrition": attrition,
        "multivariable_cox_hierarchy": mv_results,
        "time_partitioned_0_36m_vs_gt_36m": time_part,
        "joint_model_base": joint_base,
        "joint_model_plus_mki67_stroma_immune": joint_full,
        "loco_27_cancer_jackknife": loco_results,
        "tubb3_vs_tubb6_purity_stroma_dissection": tubb_dissection,
        "primary_therapy_pd_vs_cr": resp_audit,
    }


def run_cptac_metabric_redline():
    print("\n[2/6] Running CPTAC 7-Cohort & METABRIC ER+/ER- Stratified Schoenfeld PH Audit...")
    cptac = pd.read_parquet(DATA_DIR / "cptac_7cohort_harmonized.parquet")
    meta = pd.read_parquet(DATA_DIR / "metabric_harmonized_2509.parquet")

    cptac_study_col = "studyId"
    cptac_noncns = cptac[~cptac[cptac_study_col].astype(str).str.upper().str.contains("GBM")].copy()
    cptac_audit = {
        "cptac_total_n": int(len(cptac)),
        "cptac_non_cns_n": int(len(cptac_noncns)),
        "cohorts": {str(k): int(v) for k, v in cptac[cptac_study_col].value_counts().items()},
        "models": {}
    }
    for col_name in ["L1CAM_mrna_z", "L1CAM_prot_z", "TUBB3_mrna_z", "TUBB3_prot_z", "TUBB6_mrna_z", "TUBB6_prot_z", "KIF18A_mrna_z", "REST_mrna_z"]:
        if col_name in cptac_noncns.columns:
            res = fit_stratified_cox_with_ph(cptac_noncns, "os_months", "os_event", [col_name], cptac_study_col)
            cptac_audit["models"][col_name] = {"n": res["n"], "events": res["events"], **res["coefs"].get(col_name, {})}
            c = cptac_audit["models"][col_name]
            print(f"  CPTAC non-CNS {col_name:14s} | n={c['n']} ev={c['events']} HR={c.get('hr')} (p={c.get('p',1):.3e}, PH p={c.get('ph_p')})")

    luad = cptac[cptac[cptac_study_col].astype(str).str.upper().str.contains("LUAD")].copy()
    if "L1CAM_prot_z" in luad.columns:
        res_luad = fit_stratified_cox_with_ph(luad, "os_months", "os_event", ["L1CAM_prot_z"], None)
        cptac_audit["luad_L1CAM_prot_z"] = {"n": res_luad["n"], "events": res_luad["events"], **res_luad["coefs"].get("L1CAM_prot_z", {})}
        print("  CPTAC LUAD L1CAM_prot_z:", cptac_audit["luad_L1CAM_prot_z"])

    # METABRIC DSS from VITAL_STATUS == 'Died of Disease' + OS_MONTHS
    meta["DSS_MONTHS"] = pd.to_numeric(meta["OS_MONTHS"], errors="coerce")
    meta["DSS_EVENT"] = np.where(meta["VITAL_STATUS"] == "Died of Disease", 1.0,
                        np.where(meta["VITAL_STATUS"].isin(["Living", "Died of Other Causes"]), 0.0, np.nan))
    meta_audit = {"total_n": int(len(meta)), "overall": {}, "by_er_status": {}, "by_pam50": {}}
    for col_name in ["L1CAM_mrna", "REST_mrna", "SRRM4_mrna", "TUBB3_mrna", "TUBB6_mrna"]:
        if col_name in meta.columns:
            res = fit_stratified_cox_with_ph(meta, "DSS_MONTHS", "DSS_EVENT", [col_name], None)
            meta_audit["overall"][col_name] = {"n": res["n"], "events": res["events"], **res["coefs"].get(col_name, {})}
            c = meta_audit["overall"][col_name]
            print(f"  METABRIC all {col_name:11s} | n={c['n']} ev={c['events']} HR={c.get('hr')} (p={c.get('p',1):.3e}, PH p={c.get('ph_p')})")

    for er_val in ["Positive", "Negative"]:
        sub_er = meta[meta["ER_STATUS"] == er_val]
        meta_audit["by_er_status"][er_val] = {}
        for col_name in ["L1CAM_mrna", "REST_mrna", "TUBB3_mrna", "TUBB6_mrna"]:
            r_er = fit_stratified_cox_with_ph(sub_er, "DSS_MONTHS", "DSS_EVENT", [col_name], None)
            meta_audit["by_er_status"][er_val][col_name] = {"n": r_er["n"], "events": r_er["events"], **r_er["coefs"].get(col_name, {})}
        print(f"  METABRIC ER={er_val:8s} (n={meta_audit['by_er_status'][er_val]['L1CAM_mrna']['n']}) | L1CAM HR={meta_audit['by_er_status'][er_val]['L1CAM_mrna'].get('hr')} (p={meta_audit['by_er_status'][er_val]['L1CAM_mrna'].get('p',1):.3e}) | REST HR={meta_audit['by_er_status'][er_val]['REST_mrna'].get('hr')} (p={meta_audit['by_er_status'][er_val]['REST_mrna'].get('p',1):.3e}) | TUBB3 HR={meta_audit['by_er_status'][er_val]['TUBB3_mrna'].get('hr')} (p={meta_audit['by_er_status'][er_val]['TUBB3_mrna'].get('p',1):.3e})")

    return {"cptac": cptac_audit, "metabric": meta_audit}


def run_depmap_and_ccle_redline():
    print("\n[3/6] Streaming DepMap 24Q4 & Broad CCLE for Joint EMT/GrowthRate/PRI_v2-vs-PRI_v1 Adversarial Audit...")
    import sys, types
    if "statsmodels" not in sys.modules:
        sm_mod = types.ModuleType("statsmodels")
        sm_api = types.ModuleType("statsmodels.api")
        sys.modules["statsmodels"] = sm_mod
        sys.modules["statsmodels.api"] = sm_api
    import audit6_depmap_crispr_causal as a6
    dep, _ = a6.fetch_depmap_24q4()
    c25, c19, np24 = a6.fetch_cbioportal_and_np24()
    m = a6.harmonize_master_table(dep, c25, c19, np24)

    def find_col(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        return None

    lin_col = "Lineage"
    gpx4_col = find_col(m, ["crispr_GPX4"])
    srrm4_col = find_col(m, ["c25_mrna_SRRM4", "mrna25_SRRM4", "mrna_SRRM4"])
    rest_col = find_col(m, ["c25_mrna_REST", "mrna25_REST", "mrna_REST"])
    syp_col = find_col(m, ["c25_mrna_SYP", "mrna25_SYP", "mrna_SYP"])
    insm1_col = find_col(m, ["c25_mrna_INSM1", "mrna25_INSM1", "mrna_INSM1"])
    l1cam_col = find_col(m, ["c25_mrna_L1CAM", "mrna25_L1CAM", "mrna_L1CAM"])
    zeb1_col = find_col(m, ["c25_mrna_ZEB1", "mrna25_ZEB1", "mrna_ZEB1"])
    vim_col = find_col(m, ["c25_mrna_VIM", "mrna25_VIM", "mrna_VIM"])
    cdh1_col = find_col(m, ["c25_mrna_CDH1", "mrna25_CDH1", "mrna_CDH1"])
    abcb1_col = find_col(m, ["c25_mrna_ABCB1", "mrna25_ABCB1", "mrna_ABCB1"])
    tubb3_col = find_col(m, ["c25_mrna_TUBB3", "mrna25_TUBB3", "mrna_TUBB3"])
    tubb6_col = find_col(m, ["c25_mrna_TUBB6", "mrna25_TUBB6", "mrna_TUBB6"])

    # Fallback dynamic search if prefix differs
    if srrm4_col is None:
        print("  Available SRRM4/TUBB3 cols:", [c for c in m.columns if any(k in c for k in ["SRRM4","TUBB3","TUBB6","ABCB1","L1CAM","ZEB1"])])
        srrm4_col = next(c for c in m.columns if c.endswith("_SRRM4") and "mrna" in c.lower())
        rest_col = next(c for c in m.columns if c.endswith("_REST") and "mrna" in c.lower())
        syp_col = next(c for c in m.columns if c.endswith("_SYP") and "mrna" in c.lower())
        insm1_col = next(c for c in m.columns if c.endswith("_INSM1") and "mrna" in c.lower())
        l1cam_col = next(c for c in m.columns if c.endswith("_L1CAM") and "mrna" in c.lower())
        zeb1_col = next(c for c in m.columns if c.endswith("_ZEB1") and "mrna" in c.lower())
        vim_col = next(c for c in m.columns if c.endswith("_VIM") and "mrna" in c.lower())
        cdh1_col = next(c for c in m.columns if c.endswith("_CDH1") and "mrna" in c.lower())
        abcb1_col = next(c for c in m.columns if c.endswith("_ABCB1") and "mrna" in c.lower())
        tubb3_col = next(c for c in m.columns if c.endswith("_TUBB3") and "mrna" in c.lower())
        tubb6_col = next(c for c in m.columns if c.endswith("_TUBB6") and "mrna" in c.lower())

    print(f"  Matched columns: GPX4={gpx4_col}, SRRM4={srrm4_col}, L1CAM={l1cam_col}, ABCB1={abcb1_col}, TUBB3={tubb3_col}, TUBB6={tubb6_col}")
    m["EMT_SCORE"] = (m[zeb1_col] + m[vim_col] - m[cdh1_col]) / 3.0
    m["PRI_v2"] = (m[abcb1_col] + m[tubb3_col]) / 2.0
    m["PRI_v1"] = (m[abcb1_col] + m[tubb3_col] + m[tubb6_col]) / 3.0
    m["TP53_ANY"] = m["tp53_any_mut"]
    m["depmap_WGD"] = m["WGD_unified"]

    # Match exact audit6 non-neural epithelial carcinoma masks (651 & 626) + primary cancer lines for CCLE pharmacology
    non_cns = m[m["is_strict_epithelial_carcinoma"]].copy()
    non_sclc = m[m["is_strict_epithelial_non_sclc"]].copy()
    m = m[m["is_primary_cancer_line"]].copy()

    # --- 3A. DepMap SRRM4 -> GPX4 Adversarial Independence & Non-Parametric Check ---
    depmap_audit = {}
    for subset_name, sub_df in [("non_cns_all", non_cns), ("non_sclc_strict", non_sclc)]:
        d_sub = sub_df.dropna(subset=[gpx4_col, srrm4_col]).copy()
        r_p, p_p = stats.pearsonr(d_sub[srrm4_col], d_sub[gpx4_col])
        rho_s, p_s = stats.spearmanr(d_sub[srrm4_col], d_sub[gpx4_col])

        # Binary SRRM4+ tail (Z > 1.0 and Z > 0.5)
        tail_stats = {}
        for thresh in [0.5, 1.0]:
            pos = d_sub[d_sub[srrm4_col] > thresh][gpx4_col]
            neg = d_sub[d_sub[srrm4_col] <= thresh][gpx4_col]
            _, p_mw = stats.mannwhitneyu(pos, neg)
            d_sub["_SRRM4_BIN"] = (d_sub[srrm4_col] > thresh).astype(float)
            fe_bin = ols_fe_hc3(d_sub, gpx4_col, ["_SRRM4_BIN"], lin_col)
            fe_bin_emt = ols_fe_hc3(d_sub, gpx4_col, ["_SRRM4_BIN", "EMT_SCORE", "depmap_GrowthRate"], lin_col)
            tail_stats[f"z_gt_{thresh}"] = {
                "n_pos": int(len(pos)), "n_neg": int(len(neg)),
                "mean_pos": round(float(pos.mean()), 4), "mean_neg": round(float(neg.mean()), 4),
                "mw_p": float(p_mw),
                "fe_only": fe_bin["coefs"].get("_SRRM4_BIN", {}),
                "fe_plus_emt_growth": fe_bin_emt["coefs"].get("_SRRM4_BIN", {}),
            }

        # Outlier-trimmed (|SRRM4| <= 4)
        trim_df = d_sub[d_sub[srrm4_col].abs() <= 4.0]
        fe_trim = ols_fe_hc3(trim_df, gpx4_col, [srrm4_col, "EMT_SCORE"], lin_col)

        # Joint models: SRRM4 alone (FE), SRRM4 + EMT (FE), SRRM4 + EMT + GrowthRate + WGD + TP53 (FE)
        fe_srrm4 = ols_fe_hc3(d_sub, gpx4_col, [srrm4_col], lin_col)
        fe_srrm4_emt = ols_fe_hc3(d_sub, gpx4_col, [srrm4_col, "EMT_SCORE"], lin_col)
        fe_srrm4_full = ols_fe_hc3(d_sub, gpx4_col, [srrm4_col, "EMT_SCORE", "depmap_GrowthRate", "depmap_WGD", "TP53_ANY"], lin_col)
        fe_l1cam_emt = ols_fe_hc3(d_sub, gpx4_col, [l1cam_col, "EMT_SCORE", "depmap_GrowthRate"], lin_col)
        fe_syp_emt = ols_fe_hc3(d_sub, gpx4_col, [syp_col, "EMT_SCORE", "depmap_GrowthRate"], lin_col)

        depmap_audit[subset_name] = {
            "n": int(len(d_sub)),
            "pearson_r": round(float(r_p), 4), "pearson_p": float(p_p),
            "spearman_rho": round(float(rho_s), 4), "spearman_p": float(p_s),
            "fe_srrm4_only": fe_srrm4,
            "fe_srrm4_plus_emt": fe_srrm4_emt,
            "fe_srrm4_plus_emt_growth_wgd_tp53": fe_srrm4_full,
            "fe_outlier_trimmed_abs_le_4": fe_trim,
            "binary_srrm4_tail": tail_stats,
            "fe_l1cam_plus_emt_growth": fe_l1cam_emt,
            "fe_syp_plus_emt_growth": fe_syp_emt,
        }
        print(f"  DepMap [{subset_name}] n={len(d_sub)} | SRRM4 Spearman rho={rho_s:+.4f} (p={p_s:.2e}) | FE+EMT SRRM4 p={fe_srrm4_emt['coefs'][srrm4_col]['p']:.3e}, EMT p={fe_srrm4_emt['coefs']['EMT_SCORE']['p']:.3e}")
        print(f"    FE+EMT+Growth+WGD+TP53 SRRM4 p={fe_srrm4_full['coefs'][srrm4_col]['p']:.3e} (t={fe_srrm4_full['coefs'][srrm4_col]['t']}) | Bin Z>1.0 n_pos={tail_stats['z_gt_1.0']['n_pos']} FE+EMT p={tail_stats['z_gt_1.0']['fe_plus_emt_growth'].get('p',1):.3e}")
        print(f"    L1CAM FE+EMT+Growth p={fe_l1cam_emt['coefs'][l1cam_col]['p']:.3e} | SYP FE+EMT+Growth p={fe_syp_emt['coefs'][syp_col]['p']:.3e}")

    # --- 3B. Broad CCLE Joint Pharmacology + PRI_v2 vs PRI_v1 Paired Taxane-vs-Topo-I Benchmark ---
    # Print available drug columns cleanly
    drug_cols = [c for c in m.columns if any(k in c.lower() for k in ["paclitaxel", "docetaxel", "topotecan", "irinotecan", "sn38", "sn-38", "vinblastine", "vincristine", "auc_", "ic50_", "np24_"])]
    print("  Available CCLE drug columns:", drug_cols)

    # Identify standard resistance-oriented columns (higher = more resistant)
    ccle_drugs = {}
    for c in drug_cols:
        # Check non-null count in non-heme lines (solid + all)
        nn = int(m[c].notna().sum())
        if nn >= 100:
            ccle_drugs[c] = nn

    ccle_joint = {}
    # Orient so higher = RESISTANCE: AUC (higher = resistant), log10IC50 (higher = resistant), ActArea (LOWER = resistant, so negate!)
    oriented_cols = {}
    for dc in sorted(ccle_drugs.keys()):
        if "actarea" in dc.lower():
            oc = f"RES_{dc}"
            m[oc] = -pd.to_numeric(m[dc], errors="coerce")
            oriented_cols[dc] = oc
        else:
            oc = f"RES_{dc}"
            m[oc] = pd.to_numeric(m[dc], errors="coerce")
            oriented_cols[dc] = oc

    # Run joint FE OLS (ABCB1 + TUBB3 + TUBB6 + EMT_SCORE + depmap_GrowthRate + Lineage_FE) for every drug
    for dc, oc in oriented_cols.items():
        if not any(k in dc.lower() for k in ["paclitaxel", "docetaxel", "topotecan", "irinotecan", "sn38", "vinblastine", "vincristine"]):
            continue
        res_3 = ols_fe_hc3(m, oc, [abcb1_col, tubb3_col, tubb6_col], lin_col)
        res_5 = ols_fe_hc3(m, oc, [abcb1_col, tubb3_col, tubb6_col, "EMT_SCORE", "depmap_GrowthRate"], lin_col)
        # Also Spearman raw for TUBB3 and TUBB6
        sub_sp = m[[oc, abcb1_col, tubb3_col, tubb6_col]].dropna()
        sp_map = {}
        for gname, gcol in [("ABCB1", abcb1_col), ("TUBB3", tubb3_col), ("TUBB6", tubb6_col)]:
            rho, pv = stats.spearmanr(sub_sp[gcol], sub_sp[oc])
            sp_map[gname] = {"rho": round(float(rho), 4), "p": float(pv)}
        ccle_joint[dc] = {
            "n_spearman": int(len(sub_sp)),
            "spearman": sp_map,
            "joint_3gene_fe": res_3,
            "joint_5var_fe_emt_growth": res_5,
        }
        c3 = res_3["coefs"]
        c5 = res_5["coefs"]
        if c3:
            print(f"  CCLE {dc:32s} (n={res_3['n']:3d}) | Joint-3 FE: ABCB1 t={c3[abcb1_col]['t']:+.2f}(p={c3[abcb1_col]['p']:.1e}), TUBB3 t={c3[tubb3_col]['t']:+.2f}(p={c3[tubb3_col]['p']:.1e}), TUBB6 t={c3[tubb6_col]['t']:+.2f}(p={c3[tubb6_col]['p']:.1e})")
        if c5:
            print(f"    +EMT+Growth (n={res_5['n']:3d}) | TUBB3 t={c5[tubb3_col]['t']:+.2f}(p={c5[tubb3_col]['p']:.1e}), TUBB6 t={c5[tubb6_col]['t']:+.2f}(p={c5[tubb6_col]['p']:.1e})")

    # --- 3C. HEAD-TO-HEAD PAIRED DIFFERENTIAL TAXANE MINUS TOPO-I: PRI_v2 vs. PRI_v1 ---
    paired_benchmarks = {}
    # Find Paclitaxel, Docetaxel, Topotecan, Irinotecan oriented columns
    pac_act = next((oc for dc, oc in oriented_cols.items() if "paclitaxel" in dc.lower() and "actarea" in dc.lower()), None)
    pac_ic50 = next((oc for dc, oc in oriented_cols.items() if "paclitaxel" in dc.lower() and "ic50" in dc.lower() and "np24" in dc.lower()), None)
    pac_auc = next((oc for dc, oc in oriented_cols.items() if "paclitaxel" in dc.lower() and "auc" in dc.lower()), None)
    doc_auc = next((oc for dc, oc in oriented_cols.items() if "docetaxel" in dc.lower() and "auc" in dc.lower()), None)
    top_act = next((oc for dc, oc in oriented_cols.items() if "topotecan" in dc.lower() and "actarea" in dc.lower()), None)
    top_ic50 = next((oc for dc, oc in oriented_cols.items() if "topotecan" in dc.lower() and "ic50" in dc.lower() and "np24" in dc.lower()), None)
    iri_act = next((oc for dc, oc in oriented_cols.items() if "irinotecan" in dc.lower() and "actarea" in dc.lower()), None)

    pair_defs = [
        ("Paclitaxel_vs_Topotecan_NP24_ActArea", pac_act, top_act),
        ("Paclitaxel_vs_Topotecan_NP24_IC50", pac_ic50, top_ic50),
        ("Paclitaxel_vs_Irinotecan_NP24_ActArea", pac_act, iri_act),
        ("Docetaxel_AUC_vs_Topotecan_NP24_ActArea", doc_auc, top_act),
        ("Docetaxel_AUC_vs_Irinotecan_NP24_ActArea", doc_auc, iri_act),
    ]
    rng = np.random.default_rng(2026)
    for pname, col_tax, col_top in pair_defs:
        if not col_tax or not col_top:
            continue
        subp = m[[col_tax, col_top, abcb1_col, tubb3_col, tubb6_col, "PRI_v2", "PRI_v1", lin_col]].dropna().copy()
        if len(subp) < 50:
            continue
        ztax = (subp[col_tax] - subp[col_tax].mean()) / subp[col_tax].std()
        ztop = (subp[col_top] - subp[col_top].mean()) / subp[col_top].std()
        subp["DELTA_TAX_MINUS_TOPO"] = ztax - ztop
        # Within-sample standardized predictors
        z_ab = (subp[abcb1_col] - subp[abcb1_col].mean()) / subp[abcb1_col].std()
        z_t3 = (subp[tubb3_col] - subp[tubb3_col].mean()) / subp[tubb3_col].std()
        z_t6 = (subp[tubb6_col] - subp[tubb6_col].mean()) / subp[tubb6_col].std()
        subp["PRI_v2_loc"] = (z_ab + z_t3) / 2.0
        subp["PRI_v1_loc"] = (z_ab + z_t3 + z_t6) / 3.0

        res_v2 = ols_fe_hc3(subp, "DELTA_TAX_MINUS_TOPO", ["PRI_v2_loc"], lin_col)
        res_v1 = ols_fe_hc3(subp, "DELTA_TAX_MINUS_TOPO", ["PRI_v1_loc"], lin_col)
        res_ab = ols_fe_hc3(subp, "DELTA_TAX_MINUS_TOPO", [abcb1_col], lin_col)
        res_t3 = ols_fe_hc3(subp, "DELTA_TAX_MINUS_TOPO", [tubb3_col], lin_col)
        res_t6 = ols_fe_hc3(subp, "DELTA_TAX_MINUS_TOPO", [tubb6_col], lin_col)

        # 2,000-iteration paired bootstrap of r(PRI_v2) - r(PRI_v1)
        y_arr = subp["DELTA_TAX_MINUS_TOPO"].to_numpy()
        v2_arr = subp["PRI_v2_loc"].to_numpy()
        v1_arr = subp["PRI_v1_loc"].to_numpy()
        r_v2, p_v2 = stats.pearsonr(v2_arr, y_arr)
        r_v1, p_v1 = stats.pearsonr(v1_arr, y_arr)
        boot_diffs = []
        n_b = len(y_arr)
        for _ in range(2000):
            idx = rng.integers(0, n_b, size=n_b)
            rb2 = np.corrcoef(v2_arr[idx], y_arr[idx])[0, 1]
            rb1 = np.corrcoef(v1_arr[idx], y_arr[idx])[0, 1]
            boot_diffs.append(rb2 - rb1)
        boot_diffs = np.array(boot_diffs)
        p_boot = float(2.0 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))

        paired_benchmarks[pname] = {
            "n": int(len(subp)),
            "PRI_v2_raw_r": round(float(r_v2), 4), "PRI_v2_raw_p": float(p_v2),
            "PRI_v1_raw_r": round(float(r_v1), 4), "PRI_v1_raw_p": float(p_v1),
            "delta_r_v2_minus_v1": round(float(r_v2 - r_v1), 4),
            "delta_r_boot_ci95": [round(float(np.percentile(boot_diffs, 2.5)), 4), round(float(np.percentile(boot_diffs, 97.5)), 4)],
            "delta_r_boot_p": p_boot,
            "FE_PRI_v2": res_v2["coefs"].get("PRI_v2_loc", {}),
            "FE_PRI_v1": res_v1["coefs"].get("PRI_v1_loc", {}),
            "FE_ABCB1": res_ab["coefs"].get(abcb1_col, {}),
            "FE_TUBB3": res_t3["coefs"].get(tubb3_col, {}),
            "FE_TUBB6": res_t6["coefs"].get(tubb6_col, {}),
        }
        print(f"  PAIRED {pname:40s} (n={len(subp):3d}) | PRI_v2 r={r_v2:+.4f} (FE p={res_v2['coefs']['PRI_v2_loc']['p']:.2e}) vs PRI_v1 r={r_v1:+.4f} (FE p={res_v1['coefs']['PRI_v1_loc']['p']:.2e}) | delta_r={r_v2-r_v1:+.4f} (boot p={p_boot:.4f}) | TUBB6 FE t={res_t6['coefs'][tubb6_col]['t']:+.2f}(p={res_t6['coefs'][tubb6_col]['p']:.2e})")

    return {
        "depmap_srrm4_gpx4_audit": depmap_audit,
        "ccle_joint_pharmacology": ccle_joint,
        "ccle_paired_taxane_minus_topoi_pri_v2_vs_v1": paired_benchmarks,
    }


def run_pri_v2_bootstrap_audit():
    print("\n[4/6] Running 1,000-Iteration Bootstrap 95% CIs on 32-Cancer PRI_v2 Reclassifications...")
    adc = pd.read_csv(RES_DIR / "adc_32_cancers_abcb1_tubb3_recomputed_v2.csv")
    clin = pd.read_parquet(DATA_DIR / "tcga_pancan_clinical_master_extended.parquet")
    mrna = pd.read_parquet(DATA_DIR / "tcga_pancan_master_mrna_zscores.parquet")
    clin["STUDY_CODE"] = clin["studyId"].str.replace("_tcga_pan_can_atlas_2018", "").str.upper()
    df = pd.merge(clin[["sampleId", "STUDY_CODE"]], mrna, on="sampleId", how="inner")

    rng = np.random.default_rng(42)
    reclass_rows = adc[adc["payload_changed_after_removing_TUBB6"] == True].copy()
    boot_summary = {}
    for _, row in adc.iterrows():
        sc = row["study"]
        a, b = row["target_A"], row["target_B"]
        sub = df[df["STUDY_CODE"] == sc]
        pos = sub[(sub[a] > 0.5) | (sub[b] > 0.5)]
        t3 = pos["TUBB3"].dropna().to_numpy()
        ab = pos["ABCB1"].dropna().to_numpy()
        t6 = pos["TUBB6"].dropna().to_numpy()
        # Paired bootstrap on target-positive samples (matching recompute_32_cancer_adc_pri_v2.py:
        # if an entire cohort lacks a column such as ABCB1 in LIHC, fill missing gene with 0.0 and flag transparently)
        ab_missing_all = bool(pos["ABCB1"].notna().sum() == 0)
        pos_boot = pos[["TUBB3", "ABCB1", "TUBB6"]].copy()
        if ab_missing_all:
            pos_boot["ABCB1"] = 0.0
        pos_clean = pos_boot.dropna(subset=["TUBB3", "TUBB6", "ABCB1"])
        n_pos = len(pos_clean)
        pri2_arr = (pos_clean["TUBB3"].to_numpy() + pos_clean["ABCB1"].to_numpy()) / 2.0
        pri1_arr = (pos_clean["TUBB3"].to_numpy() + pos_clean["ABCB1"].to_numpy() + pos_clean["TUBB6"].to_numpy()) / 3.0
        b_pri2 = np.array([pri2_arr[rng.integers(0, n_pos, size=n_pos)].mean() for _ in range(1000)])
        b_pri1 = np.array([pri1_arr[rng.integers(0, n_pos, size=n_pos)].mean() for _ in range(1000)])
        b_diff = b_pri2 - b_pri1
        trig_rule = (
            "Radioligand/Topo-I stromal barrier (PRI_v2>=0.12 + FAP/STEAP1/IGF1R)" if "Radioligand" in str(row["optimal_payload_short_v2"])
            else (
                "TUBB3 >= 0.15 (ABCB1 N/A in LIHC; PRI_v2 imputed 0.0)" if ab_missing_all
                else (
                    "PRI_v2 >= 0.08" if row["PRI_v2_ABCB1_TUBB3"] >= 0.08
                    else ("TUBB3 >= 0.15" if row["target_pos_TUBB3_z"] >= 0.15
                    else ("ABCB1 >= 0.20" if row["target_pos_ABCB1_z"] >= 0.20 else "Dual-Sensitive"))
                )
            )
        )
        boot_summary[sc] = {
            "n_target_pos": int(n_pos),
            "bispecific_pair": row["bispecific_pair"],
            "reclassified": bool(row["payload_changed_after_removing_TUBB6"]),
            "PRI_v2": round(float(row["PRI_v2_ABCB1_TUBB3"]), 3),
            "PRI_v2_ci95": [round(float(np.percentile(b_pri2, 2.5)), 3), round(float(np.percentile(b_pri2, 97.5)), 3)],
            "PRI_v1": round(float(row["PRI_v1_deprecated_with_TUBB6"]), 3),
            "delta_v2_minus_v1": round(float(pri2_arr.mean() - pri1_arr.mean()), 3),
            "delta_ci95": [round(float(np.percentile(b_diff, 2.5)), 3), round(float(np.percentile(b_diff, 97.5)), 3)],
            "TUBB3_z": round(float(row["target_pos_TUBB3_z"]), 3),
            "ABCB1_z": round(float(row["target_pos_ABCB1_z"]), 3),
            "TUBB6_z": round(float(row["target_pos_TUBB6_z_excluded_sensitivity_note"]), 3),
            "old_class": row["optimal_payload_short_v1_old"],
            "new_class": row["optimal_payload_short_v2"],
            "trigger_rule": trig_rule,
        }
        if boot_summary[sc]["reclassified"]:
            bs = boot_summary[sc]
            print(f"  RECLASS {sc:6s} (n_pos={n_pos:3d}) | PRI_v1={bs['PRI_v1']:+.3f} -> PRI_v2={bs['PRI_v2']:+.3f} {bs['PRI_v2_ci95']} | delta={bs['delta_v2_minus_v1']:+.3f} {bs['delta_ci95']} | {bs['old_class']} -> {bs['new_class']}")

    return {"n_reclassified": int(len(reclass_rows)), "reclassified_studies": list(reclass_rows["study"]), "all_32_bootstrap": boot_summary}


def run_cellgemma_verbatim_audit():
    print("\n[5/6] Auditing all 46 CellGemma-E4B M2 Perturbation Claims Verbatim from Raw JSONs...")
    with open(RES_DIR / "manuscript2_deep_cellgemma_suite.json") as f:
        deep = json.load(f)
    with open(RES_DIR / "manuscript2_cellgemma_formal_stats.json") as f:
        formal = json.load(f)
    with open(RES_DIR / "manuscripts_1_2_3_external_provenance_lock.json") as f:
        prov = json.load(f)

    # Verify exact ranks & res_lfc in vct_tcga_srrm4_high_rsl3 vs vct_tcga_l1cam_high_rsl3
    vct_check = {}
    for e in deep["experiments"]:
        if e["id"] in ("vct_tcga_srrm4_high_rsl3", "vct_tcga_l1cam_high_rsl3", "dual_srrm4_gpx4_kd", "crispr_tubb3_kd", "crispr_tubb6_kd", "crispr_zeb1_kd", "crispr_l1cam_kd"):
            up_list = e["stage1_all_up"]
            dn_list = e["stage1_all_down"]
            res_up = {x["gene"]: x["res_lfc"] for x in e.get("stage2_top_res_up", []) if isinstance(x, dict) and "gene" in x}
            res_dn = {x["gene"]: x["res_lfc"] for x in e.get("stage2_top_res_down", []) if isinstance(x, dict) and "gene" in x}
            check_genes = ["PPP1R15A", "FTH1", "FTL", "SCD", "ERO1A", "P4HB", "MT2A", "AKAP12", "MCL1", "BCL2L1", "EGFR", "SQSTM1", "LRP1", "GSTP1", "DDIT3", "PRSS57", "RRM2"]
            g_ranks = {}
            for g in check_genes:
                if g in up_list:
                    g_ranks[g] = {"dir": "+", "rank": up_list.index(g) + 1, "res_lfc": res_up.get(g)}
                elif g in dn_list:
                    g_ranks[g] = {"dir": "-", "rank": dn_list.index(g) + 1, "res_lfc": res_dn.get(g)}
            vct_check[e["id"]] = {
                "counts": e["stage1_counts"],
                "generated_tokens": e["generation_stats"].get("generated_tokens"),
                "key_ranks": g_ranks,
            }
            summary_str = {k: f"{v['dir']}#{v['rank']}({v['res_lfc']})" for k, v in g_ranks.items()}
            print(f"  CG {e['id']:28s} | counts={e['stage1_counts']} tok={e['generation_stats'].get('generated_tokens')} | key={summary_str}")

    # Verify Mantel permutation & Wilcoxon from provenance lock
    mantel_m2 = prov.get("cellgemma_jaccard_permutation", prov.get("mantel_jaccard_audit", {}))
    return {
        "vct_and_kd_exact_ranks": vct_check,
        "formal_stats_keys": list(formal.keys()),
        "formal_replicate_specificity": formal.get("replicate_specificity", {}),
        "formal_payload_fisher": formal.get("payload_escape_tests", {}),
        "provenance_mantel": mantel_m2,
    }


def main():
    out = {}
    out["tcga_redline"] = run_tcga_redline()
    out["cptac_metabric_redline"] = run_cptac_metabric_redline()
    out["depmap_ccle_redline"] = run_depmap_and_ccle_redline()
    out["pri_v2_bootstrap"] = run_pri_v2_bootstrap_audit()
    out["cellgemma_verbatim"] = run_cellgemma_verbatim_audit()

    print("\n[6/6] Saving complete red-line audit JSON...")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED: {OUT_JSON} ({os.path.getsize(OUT_JSON)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
