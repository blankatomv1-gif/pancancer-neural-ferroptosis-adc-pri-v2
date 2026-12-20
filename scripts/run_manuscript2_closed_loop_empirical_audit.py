#!/usr/bin/env python3
"""
Manuscript 2 Closed-Loop Empirical Validation Audit
===================================================
Tests every mechanistic prediction and adaptive escape program discovered by
CellGemma-E4B directly back against real patient multi-omics and wet-lab
functional genomics:
  1. TCGA Pan-Cancer Non-CNS Solid Tumors (N = 8,696 matched mRNA + clinical)
  2. CPTAC 7-Cohort LC-MS/MS Proteogenomics (N = 784)
  3. Broad DepMap 24Q4 Genome-Wide Chronos CRISPR (N = 1,178 lines; 651 non-CNS epithelial)
  4. Broad CCLE Taxane vs. Topo-I Pharmacology (audit6_depmap_causal_crispr.json)

Saves complete exact statistics to results/manuscript2_closed_loop_empirical_audit.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"
OUT_JSON = RES_DIR / "manuscript2_closed_loop_empirical_audit.json"

CNS_NEURAL_STUDIES = {"GBM", "LGG", "PCPG", "SKCM", "UVM"}


def fit_stratified_cox_1var(df: pd.DataFrame, time_col: str, event_col: str, x_col: str, strata_col: str) -> dict[str, Any]:
    """Fast exact partial-likelihood Newton-Raphson stratified Cox PH for a single standardized covariate."""
    sub = df[[time_col, event_col, x_col, strata_col]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    if len(sub) < 40 or sub[event_col].sum() < 15:
        return {"n": int(len(sub)), "events": int(sub[event_col].sum()), "hr": None, "p": None}
    x_std = float(sub[x_col].std())
    if x_std < 1e-8:
        return {"n": int(len(sub)), "events": int(sub[event_col].sum()), "hr": None, "p": None}
    sub["_x"] = (sub[x_col].astype(float) - float(sub[x_col].mean())) / x_std

    # Group by stratum sorted descending by time for O(N) Breslow risk-set accumulation
    strata_arrays = []
    for _, grp in sub.groupby(strata_col):
        if grp[event_col].sum() < 1:
            continue
        g = grp.sort_values(time_col, ascending=False)
        strata_arrays.append((
            g[time_col].to_numpy(dtype=np.float64),
            g[event_col].to_numpy(dtype=np.float64),
            g["_x"].to_numpy(dtype=np.float64),
        ))

    beta = 0.0
    info = 1.0
    for _ in range(25):
        grad = 0.0
        hess = 0.0
        for t, e, x in strata_arrays:
            w = np.exp(np.clip(beta * x, -20.0, 20.0))
            wx = w * x
            wx2 = wx * x
            # Handle ties via Breslow: cumsum on unique descending times
            # Identify last index of each distinct time block
            s0 = np.cumsum(w)
            s1 = np.cumsum(wx)
            s2 = np.cumsum(wx2)
            # For tied times, all rows with same t share the risk set up to the LAST index of that t
            change = np.r_[t[:-1] != t[1:], True]
            end_idx = np.where(change)[0]
            # Broadcast end_idx values back to each tie group
            grp_id = np.cumsum(np.r_[True, t[1:] != t[:-1]]) - 1
            r0 = s0[end_idx[grp_id]]
            r1 = s1[end_idx[grp_id]]
            r2 = s2[end_idx[grp_id]]
            ev = e > 0.5
            if np.any(ev):
                mean_x = r1[ev] / r0[ev]
                var_x = (r2[ev] / r0[ev]) - mean_x ** 2
                grad += float(np.sum(x[ev] - mean_x))
                hess += float(np.sum(var_x))
        if hess <= 1e-12:
            break
        step = grad / hess
        beta += np.clip(step, -1.0, 1.0)
        info = hess
        if abs(step) < 1e-7:
            break

    se = float(1.0 / np.sqrt(max(info, 1e-12)))
    z = float(beta / se)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "n": int(len(sub)),
        "events": int(sub[event_col].sum()),
        "beta": round(float(beta), 4),
        "se": round(se, 4),
        "hr": round(float(np.exp(beta)), 4),
        "ci_low": round(float(np.exp(beta - 1.96 * se)), 4),
        "ci_high": round(float(np.exp(beta + 1.96 * se)), 4),
        "z": round(z, 3),
        "p": p,
    }


def main() -> None:
    out: dict[str, Any] = {}

    # =========================================================================
    # 1. TCGA PAN-CANCER NON-CNS BIFURCATION & CLOSED-LOOP GENE AUDIT
    # =========================================================================
    clin = pd.read_parquet(DATA_DIR / "tcga_pancan_clinical_master_extended.parquet")
    mrna = pd.read_parquet(DATA_DIR / "tcga_pancan_master_mrna_zscores.parquet")
    clin["STUDY"] = clin["studyId"].str.replace("_tcga_pan_can_atlas_2018", "").str.upper()

    # Standardize OS / DSS / PFS event & months columns
    for ep in ["OS", "DSS", "PFS"]:
        scol = f"{ep}_STATUS"
        mcol = f"{ep}_MONTHS"
        if scol in clin.columns:
            clin[f"{ep}_EVENT"] = clin[scol].astype(str).str.startswith("1").astype(float)
            clin.loc[clin[scol].isna(), f"{ep}_EVENT"] = np.nan
        if mcol in clin.columns:
            clin[f"{ep}_TIME"] = pd.to_numeric(clin[mcol], errors="coerce")

    df = pd.merge(
        clin[["sampleId", "patientId", "STUDY", "OS_TIME", "OS_EVENT", "DSS_TIME", "DSS_EVENT", "PFS_TIME", "PFS_EVENT", "ANEUPLOIDY_SCORE", "FRACTION_GENOME_ALTERED"]],
        mrna,
        on="sampleId",
        how="inner",
    )
    non_cns = df[~df["STUDY"].isin(CNS_NEURAL_STUDIES)].copy()
    non_cns["PRI_v2"] = 0.5 * (non_cns["ABCB1"].astype(float) + non_cns["TUBB3"].astype(float))
    non_cns["NE_SWITCH"] = non_cns["SRRM4"].astype(float) - non_cns["REST"].astype(float)
    non_cns["MITOTIC_MOTOR_SCORE"] = non_cns[["KIF18A", "TPX2", "KIF23", "MKI67"]].mean(axis=1)
    non_cns["EMT_SCORE"] = non_cns["ZEB1"].astype(float) + non_cns["VIM"].astype(float) - non_cns["CDH1"].astype(float)

    # Archetype comparison: SRRM4-High/REST-Low (top 10%) vs L1CAM-High/SRRM4-Low (top 10% L1CAM & SRRM4 <= med)
    q90_ne = float(non_cns["NE_SWITCH"].quantile(0.90))
    srrm4_med = float(non_cns["SRRM4"].median())
    q90_l1 = float(non_cns["L1CAM"].quantile(0.90))

    grp_ne = non_cns[non_cns["NE_SWITCH"] >= q90_ne]
    grp_l1 = non_cns[(non_cns["L1CAM"] >= q90_l1) & (non_cns["SRRM4"] <= srrm4_med)]

    compare_genes = [
        "SRRM4", "REST", "SYP", "INSM1", "CHGA", "L1CAM",
        "GPX4", "FTH1", "ACSL4", "SCD", "SLC7A11", "AIFM2",
        "BCL2L1", "MCL1", "TUBB3", "TUBB6", "ABCB1", "PRI_v2",
        "KIF18A", "TPX2", "KIF23", "MKI67", "MITOTIC_MOTOR_SCORE", "EMT_SCORE",
    ]
    archetype_comp = {}
    for g in compare_genes:
        if g not in non_cns.columns:
            continue
        a = grp_ne[g].dropna().to_numpy(dtype=float)
        b = grp_l1[g].dropna().to_numpy(dtype=float)
        u_stat, p_mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled_sd = float(np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2)))
        cohen_d = (float(np.mean(a)) - float(np.mean(b))) / max(pooled_sd, 1e-8)
        archetype_comp[g] = {
            "srrm4_high_mean": round(float(np.mean(a)), 4),
            "srrm4_high_median": round(float(np.median(a)), 4),
            "l1cam_high_mean": round(float(np.mean(b)), 4),
            "l1cam_high_median": round(float(np.median(b)), 4),
            "delta_mean_ne_minus_l1": round(float(np.mean(a) - np.mean(b)), 4),
            "cohen_d": round(cohen_d, 4),
            "mw_p": float(p_mw),
        }

    # TUBB3 vs TUBB6 vs ABCB1 vs PRI_v2 transcriptional correlate dissection in non-CNS TCGA (N=8,696)
    correlates_target = [
        "SRRM4", "REST", "SYP", "L1CAM", "EMT_SCORE", "ZEB1", "VIM", "CDH1",
        "MITOTIC_MOTOR_SCORE", "KIF18A", "TPX2", "MKI67",
        "GPX4", "ACSL4", "SCD", "FTH1", "SLC7A11", "AIFM2",
        "BCL2L1", "MCL1", "ABCB1", "TUBB3", "TUBB6", "SLFN11",
        "ANEUPLOIDY_SCORE", "FRACTION_GENOME_ALTERED",
    ]
    iso_corr = {}
    for anchor in ["TUBB3", "TUBB6", "ABCB1", "PRI_v2", "SRRM4", "NE_SWITCH", "L1CAM"]:
        iso_corr[anchor] = {}
        for tgt in correlates_target:
            if tgt not in non_cns.columns:
                continue
            if anchor == tgt:
                iso_corr[anchor][tgt] = {"r": 1.0, "p": 0.0, "rho": 1.0}
                continue
            sub = non_cns[[anchor, tgt]].dropna()
            x = sub[anchor].to_numpy(dtype=float)
            y = sub[tgt].to_numpy(dtype=float)
            r, p = stats.pearsonr(x, y)
            rho, prho = stats.spearmanr(x, y)
            iso_corr[anchor][tgt] = {"r": round(float(r), 4), "p": float(p), "rho": round(float(rho), 4)}

    # Cancer-type-stratified Cox survival for CellGemma-nominated escape/vulnerability genes in TCGA Non-CNS
    cox_genes = [
        "L1CAM", "TUBB3", "TUBB6", "ABCB1", "PRI_v2",
        "SCD", "FTH1", "GPX4", "ACSL4", "SLC7A11", "AIFM2",
        "BCL2L1", "MCL1", "KIF18A", "TPX2", "MITOTIC_MOTOR_SCORE",
    ]
    tcga_cox = {}
    for g in cox_genes:
        if g not in non_cns.columns:
            continue
        tcga_cox[g] = {
            "OS": fit_stratified_cox_1var(non_cns, "OS_TIME", "OS_EVENT", g, "STUDY"),
            "DSS": fit_stratified_cox_1var(non_cns, "DSS_TIME", "DSS_EVENT", g, "STUDY"),
            "PFS": fit_stratified_cox_1var(non_cns, "PFS_TIME", "PFS_EVENT", g, "STUDY"),
        }

    out["tcga_non_cns"] = {
        "n_non_cns_matched": int(len(non_cns)),
        "n_srrm4_high_rest_low": int(len(grp_ne)),
        "n_l1cam_high_srrm4_low": int(len(grp_l1)),
        "archetype_bifurcation_ne_vs_l1cam": archetype_comp,
        "gene_correlation_dissection": iso_corr,
        "stratified_cox_non_cns": tcga_cox,
    }

    # =========================================================================
    # 2. CPTAC 7-COHORT LC-MS/MS PROTEOGENOMICS CLOSED-LOOP CHECK (N = 784)
    # =========================================================================
    cptac = pd.read_parquet(DATA_DIR / "cptac_7cohort_harmonized.parquet")
    cptac_non_cns = cptac[~cptac["studyId"].str.lower().str.contains("gbm|pbt|brain", na=False)].copy()
    cptac_cox = {}
    for g in ["TUBB3", "TUBB6", "L1CAM", "BCL2L1", "MCL1", "BCL2L11", "KIF18A", "REST"]:
        entry = {}
        for suffix in ["prot_z", "mrna_z"]:
            col = f"{g}_{suffix}"
            if col in cptac_non_cns.columns:
                entry[f"non_cns_{suffix}"] = fit_stratified_cox_1var(cptac_non_cns, "os_months", "os_event", col, "studyId")
                entry[f"all7_{suffix}"] = fit_stratified_cox_1var(cptac, "os_months", "os_event", col, "studyId")
        # Protein-level correlation between TUBB3/TUBB6/L1CAM/KIF18A/BCL2L1/MCL1 in CPTAC
        cptac_cox[g] = entry

    cptac_prot_corrs = {}
    prot_genes = ["TUBB3_prot_z", "TUBB6_prot_z", "L1CAM_prot_z", "KIF18A_prot_z", "BCL2L1_prot_z", "MCL1_prot_z", "REST_prot_z"]
    for a in prot_genes:
        cptac_prot_corrs[a] = {}
        for b in prot_genes:
            if a == b:
                continue
            sub = cptac_non_cns[[a, b]].dropna()
            if len(sub) >= 30:
                r, p = stats.pearsonr(sub[a], sub[b])
                cptac_prot_corrs[a][b] = {"n": int(len(sub)), "r": round(float(r), 4), "p": float(p)}

    out["cptac_proteogenomics"] = {
        "n_all_cohorts": int(len(cptac)),
        "n_non_cns": int(len(cptac_non_cns)),
        "cohorts_non_cns": sorted(cptac_non_cns["studyId"].unique().tolist()),
        "stratified_os_cox": cptac_cox,
        "protein_correlations_non_cns": cptac_prot_corrs,
    }

    # =========================================================================
    # 3. BROAD DEPMAP 24Q4 CAUSAL CRISPR CO-DEPENDENCY NETWORK (N = 1,178)
    # =========================================================================
    dm = pd.read_csv(DATA_DIR / "depmap_24q4_selected_crispr.csv")
    # Also test GPX4 co-dependency vs ferroptosis/apoptosis/mitotic genes across all 1,178 lines
    gpx4_codep = {}
    codep_targets = [
        "ACSL4", "AIFM2", "SLC7A11", "DHODH", "KEAP1", "NFE2L2",
        "BCL2L1", "MCL1", "BCL2", "BAK1", "BAX",
        "KIF18A", "KIFC1", "TUBB3", "TUBB6", "TUBA1C",
        "SRRM4", "REST", "L1CAM", "ZEB1", "VIM", "CDH1",
    ]
    for tgt in codep_targets:
        if tgt not in dm.columns:
            continue
        sub = dm[["GPX4", tgt]].dropna()
        r, p = stats.pearsonr(sub["GPX4"], sub[tgt])
        rho, prho = stats.spearmanr(sub["GPX4"], sub[tgt])
        gpx4_codep[tgt] = {
            "n": int(len(sub)),
            "r": round(float(r), 4),
            "p": float(p),
            "rho": round(float(rho), 4),
            "mean_chronos": round(float(sub[tgt].mean()), 4),
        }

    # Also test KIF18A co-dependency & TUBB3 vs TUBB6 CRISPR essentiality profiles
    tubb_crispr = {}
    for g in ["TUBB3", "TUBB6", "TUBA1C", "GPX4", "BCL2L1", "MCL1", "KIF18A", "ACSL4", "AIFM2", "SLC7A11"]:
        v = dm[g].dropna()
        tubb_crispr[g] = {
            "n": int(len(v)),
            "mean_chronos": round(float(v.mean()), 4),
            "median_chronos": round(float(v.median()), 4),
            "pct_essential_lt_neg05": round(float(100.0 * (v < -0.5).mean()), 2),
        }

    # Extract key verified CCLE / DepMap numbers from audit6_depmap_causal_crispr.json
    audit6 = json.load(open(RES_DIR / "audit6_depmap_causal_crispr.json", encoding="utf-8"))

    out["depmap_24q4_codependency"] = {
        "n_lines_total": int(len(dm)),
        "gpx4_crispr_codependency_network": gpx4_codep,
        "gene_essentiality_summary": tubb_crispr,
        "audit6_test2_tubulin_summary": audit6["causal_test_2_tubulin_isotypes_taxane_vs_topo1_pharmacology"],
        "audit6_test3_neural_ferroptosis_summary": audit6["causal_test_3_neural_mimicry_vs_l1cam_ferroptosis_crispr"],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== CLOSED-LOOP AUDIT COMPLETE ===")
    print("Saved:", OUT_JSON)
    print("\n--- TCGA Non-CNS Archetype Bifurcation (SRRM4-High/REST-Low vs L1CAM-High/SRRM4-Low) ---")
    for g in ["SRRM4", "REST", "SYP", "L1CAM", "GPX4", "FTH1", "ACSL4", "SCD", "SLC7A11", "BCL2L1", "MCL1", "TUBB3", "TUBB6", "ABCB1", "PRI_v2", "KIF18A", "TPX2"]:
        c = archetype_comp[g]
        print(f"  {g:10s}: NE={c['srrm4_high_mean']:+.3f} vs L1={c['l1cam_high_mean']:+.3f} | d={c['cohen_d']:+.3f} | p={c['mw_p']:.2e}")

    print("\n--- TCGA Non-CNS TUBB3 vs TUBB6 Correlates (Why Opposite Taxane Sign!) ---")
    for tgt in ["SRRM4", "L1CAM", "EMT_SCORE", "ZEB1", "VIM", "CDH1", "MITOTIC_MOTOR_SCORE", "KIF18A", "TPX2", "GPX4", "ACSL4", "SCD", "FTH1", "BCL2L1", "MCL1", "ABCB1", "ANEUPLOIDY_SCORE"]:
        r3 = iso_corr["TUBB3"][tgt]["r"]
        r6 = iso_corr["TUBB6"][tgt]["r"]
        ra = iso_corr["ABCB1"][tgt]["r"]
        print(f"  {tgt:20s}: r(TUBB3)={r3:+.4f} | r(TUBB6)={r6:+.4f} | r(ABCB1)={ra:+.4f}")

    print("\n--- TCGA Non-CNS Stratified Cox DSS & OS ---")
    for g in ["L1CAM", "TUBB3", "TUBB6", "ABCB1", "PRI_v2", "SCD", "FTH1", "GPX4", "ACSL4", "BCL2L1", "MCL1", "KIF18A", "TPX2"]:
        d_os = tcga_cox[g]["OS"]
        d_ds = tcga_cox[g]["DSS"]
        print(f"  {g:10s}: OS HR={d_os['hr']} (p={d_os['p']:.2e}) | DSS HR={d_ds['hr']} (p={d_ds['p']:.2e})")

    print("\n--- CPTAC Non-CNS LC-MS/MS Protein Stratified OS Cox ---")
    for g, vals in cptac_cox.items():
        pinfo = vals.get("non_cns_prot_z", {})
        minfo = vals.get("non_cns_mrna_z", {})
        print(f"  {g:10s}: PROT HR={pinfo.get('hr')} (p={pinfo.get('p')}) | mRNA HR={minfo.get('hr')} (p={minfo.get('p')})")

    print("\n--- DepMap 24Q4 GPX4 Chronos Co-Dependency Network (N=1,178) ---")
    for g in ["ACSL4", "AIFM2", "SLC7A11", "DHODH", "KEAP1", "NFE2L2", "BCL2L1", "MCL1", "BCL2", "BAK1", "BAX", "KIF18A", "TUBB3", "TUBB6"]:
        c = gpx4_codep[g]
        print(f"  GPX4 vs {g:10s}: r={c['r']:+.4f} (p={c['p']:.2e}) | mean Chronos={c['mean_chronos']:+.3f}")


if __name__ == "__main__":
    main()
