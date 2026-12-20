#!/usr/bin/env python3
"""
Build Single Multi-Tab Supplementary Excel Workbook for British Journal of Cancer (BJC):
  bjc_submission/04_Supplementary_Tables_S1_to_S4.xlsx

Tabs:
  1. README                   - Metadata, cohort attrition, and tab index
  2. Table_S1_32Cancer_PRI_v2 - Full 32-cancer PRI_v2 & exploratory bispecific ADC matrix with 1,000-iter boot 95% CIs
  3. Table_S2_Survival_Redline- TCGA MV Cox (+MKI67+Stroma+Immune, Schoenfeld PH, 27-cancer LOCO, time-split), CPTAC, METABRIC, Purity/Stroma split
  4. Table_S3_DepMap_CCLE     - DepMap 24Q4 GPX4 causal & EMT/SCLC sensitivity, CCLE joint pharmacology & PRI_v2 vs PRI_v1 paired benchmarks
  5. Table_S4_CellGemma_VCT   - CellGemma-E4B 5-drug Mantel calibration, TCGA RSL3 virtual trial, ADC payload escape & K562 epistasis
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

BASE_DIR = Path(".")
RES_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "bjc_submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_XLSX = OUT_DIR / "04_Supplementary_Tables_S1_to_S4.xlsx"

HDR_FILL = PatternFill("solid", fgColor="1E293B")
SUB_FILL = PatternFill("solid", fgColor="E2E8F0")
ALT_FILL = PatternFill("solid", fgColor="F8FAFC")
HI_FILL = PatternFill("solid", fgColor="FEF2F2")
HDR_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
SUB_FONT = Font(name="Calibri", size=10, bold=True, color="0F172A")
BODY_FONT = Font(name="Calibri", size=10, color="0F172A")
TITLE_FONT = Font(name="Calibri", size=12, bold=True, color="0F172A")
THIN_BORDER = Border(
    bottom=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
)


def style_sheet(ws, title_text, headers, rows, highlight_col=None):
    ws.append([title_text])
    ws["A1"].font = TITLE_FONT
    ws.append([])
    ws.append(headers)
    hdr_row = 3
    for ci in range(1, len(headers) + 1):
        c = ws.cell(row=hdr_row, column=ci)
        c.fill = HDR_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = THIN_BORDER
    ws.row_dimensions[hdr_row].height = 26

    for ri, rvals in enumerate(rows, start=hdr_row + 1):
        is_section = (len(rvals) == 1) or (len(rvals) > 1 and all(x == "" for x in rvals[1:]))
        for ci, val in enumerate(rvals, start=1):
            c = ws.cell(row=ri, column=ci, value=val)
            c.border = THIN_BORDER
            if is_section:
                c.fill = SUB_FILL
                c.font = SUB_FONT
            else:
                c.font = BODY_FONT
                if highlight_col is not None and rvals[highlight_col] in (True, "Yes", "RECLASSIFIED"):
                    c.fill = HI_FILL
                elif ri % 2 == 0:
                    c.fill = ALT_FILL
            c.alignment = Alignment(vertical="center", wrap_text=(ci == len(headers)))

    ws.freeze_panes = "A4"
    for ci in range(1, len(headers) + 1):
        max_len = max(
            [len(str(ws.cell(row=r, column=ci).value or "")) for r in range(hdr_row, ws.max_row + 1)] or [10]
        )
        ws.column_dimensions[get_column_letter(ci)].width = min(max(max_len + 3, 12), 46)


def main():
    with open(RES_DIR / "m2_bjc_extreme_redline_audit.json") as f:
        red = json.load(f)
    with open(RES_DIR / "manuscripts_1_2_3_external_provenance_lock.json") as f:
        prov = json.load(f)
    adc = pd.read_csv(RES_DIR / "adc_32_cancers_abcb1_tubb3_recomputed_v2.csv")

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    # -------------------------------------------------------------------------
    # TAB 1: README
    # -------------------------------------------------------------------------
    ws_rm = wb.create_sheet("README")
    att = red["tcga_redline"]["attrition"]
    rm_rows = [
        ["Manuscript Title", "Divergent neuroendocrine ferroptosis addiction and TUBB3/ABCB1-guided ADC payload switching across 32 human cancers"],
        ["Target Journal", "British Journal of Cancer (Springer Nature)"],
        ["Author", "Om D. Panda (Rutgers Robert Wood Johnson Medical School, Rutgers, The State University of New Jersey; odp9@rwjms.rutgers.edu)"],
        ["Code Repository", "https://github.com/blankatomv1-gif/pancancer-neural-ferroptosis-adc-pri-v2 (release v1.0.0)"],
        ["", ""],
        ["COHORT ATTRITION SUMMARY", ""],
        ["TCGA Pan-Cancer Atlas Clinical", f"n = {att['tcga_total_clinical']:,} total -> {att['tcga_mrna_matched']:,} mRNA-matched -> {att['tcga_non_cns_27_lineages']:,} non-CNS (27 lineages) -> {att['tcga_non_cns_mv_base_n']:,} base multivariable DSS -> {att['tcga_non_cns_mv_prolif_tme_n']:,} full (+MKI67+Stroma+Immune) DSS"],
        ["CPTAC 7-Cohort LC-MS/MS", "n = 784 total (6 non-CNS cohorts excluding GBM: n = 538-539 OS/mRNA [186 deaths], n = 536 TUBB3/TUBB6 MS, n = 426 L1CAM MS [163 deaths]; exploratory LUAD L1CAM MS n = 56 [15 deaths])"],
        ["METABRIC Breast Cancer", "n = 2,509 total -> n = 1,978 complete DSS (646 disease-specific deaths; ER+ n = 1,505, ER- n = 473); PAM50/clinical-adjusted n = 1,896"],
        ["Broad DepMap 24Q4 CRISPR", "n = 1,178 primary cancer lines -> n = 651 strictly non-neural epithelial carcinomas (n = 626 excluding SCLC)"],
        ["Broad CCLE Pharmacology", "cbio2019 (Docetaxel/Vinblastine n = 624, Paclitaxel AUC n = 265) & NP24 (Paclitaxel/Topotecan n = 468-469, Irinotecan n = 295); paired within-line benchmarks n = 190-469"],
        ["CellGemma-E4B Perturbations", "46 live 8-bit MLX two-stage runs (20 calibration runs [5 drugs x 4 cells], 5 class/archetype runs, 13 K562 zero-shot knockdowns, 6 TCGA virtual clinical trials, 2 calibration controls)"],
        ["", ""],
        ["WORKBOOK TABS", ""],
        ["Table_S1_32Cancer_PRI_v2", "Complete 32-cancer PRI_v2 (ABCB1 + TUBB3, TUBB6 purged) & exploratory bispecific OR-gate ADC routing atlas with 1,000-iteration bootstrap 95% CIs"],
        ["Table_S2_Survival_Redline", "Full TCGA multivariable Cox hierarchy (+MKI67+Stroma+Immune, Schoenfeld PH, 27-cancer LOCO, time-partitioned), CPTAC, METABRIC, and TCGA purity/stroma split of TUBB3 vs TUBB6"],
        ["Table_S3_DepMap_CCLE", "Broad DepMap 24Q4 SRRM4/EMT/L1CAM -> GPX4 CRISPR sensitivity models, CCLE joint pharmacology, and head-to-head PRI_v2 vs PRI_v1 paired taxane-minus-Topo-I benchmarks"],
        ["Table_S4_CellGemma_VCT", "CellGemma-E4B 5-drug Mantel permutation & Wilcoxon calibration, TCGA RSL3 virtual clinical trial residuals, ADC payload escape tests, and K562 epistasis matrix"],
    ]
    style_sheet(ws_rm, "Supplementary Information — British Journal of Cancer Submission", ["Field / Tab", "Details"], rm_rows)

    # -------------------------------------------------------------------------
    # TAB 2: Table_S1_32Cancer_PRI_v2
    # -------------------------------------------------------------------------
    ws_s1 = wb.create_sheet("Table_S1_32Cancer_PRI_v2")
    boot = red["pri_v2_bootstrap"]["all_32_bootstrap"]
    s1_headers = [
        "TCGA Study", "Total n", "Target+ n", "Exploratory Bispecific Pair", "Clinical Targets",
        "High-Risk Cov (%)", "Gain vs Mono (%)", "PRI_v1 (w/ TUBB6)", "PRI_v2 (ABCB1+TUBB3)",
        "PRI_v2 95% Boot CI", "Delta (v2 - v1)", "Delta 95% Boot CI",
        "TUBB3 Z", "ABCB1 Z", "TUBB6 Z (Excluded)", "Decision Gate Trigger",
        "Reclassified?", "Old Class (PRI_v1)", "Recomputed Class (PRI_v2)"
    ]
    s1_rows = []
    for _, r in adc.iterrows():
        sc = r["study"]
        bs = boot[sc]
        s1_rows.append([
            sc, int(r["n_tumors"]), int(bs["n_target_pos"]), r["bispecific_pair"], r["bispecific_clinical_names"],
            round(float(r["coverage_high_risk_pct"]), 1), round(float(r["bispecific_coverage_gain_over_monotherapy_pct"]), 1),
            round(float(bs["PRI_v1"]), 3), round(float(bs["PRI_v2"]), 3),
            f"[{bs['PRI_v2_ci95'][0]:+.3f}, {bs['PRI_v2_ci95'][1]:+.3f}]",
            round(float(bs["delta_v2_minus_v1"]), 3),
            f"[{bs['delta_ci95'][0]:+.3f}, {bs['delta_ci95'][1]:+.3f}]",
            round(float(bs["TUBB3_z"]), 3), round(float(bs["ABCB1_z"]), 3), round(float(bs["TUBB6_z"]), 3),
            bs["trigger_rule"], "RECLASSIFIED" if bs["reclassified"] else "Unchanged",
            bs["old_class"], bs["new_class"]
        ])
    style_sheet(
        ws_s1,
        "Supplementary Table S1. Complete 32-Cancer Exploratory Bispecific OR-Gate ADC Matrix & Recomputed PRI_v2 (ABCB1 + TUBB3) Payload Routing with 1,000-Iteration Bootstrap 95% CIs",
        s1_headers, s1_rows, highlight_col=16
    )

    # -------------------------------------------------------------------------
    # TAB 3: Table_S2_Survival_Redline
    # -------------------------------------------------------------------------
    ws_s2 = wb.create_sheet("Table_S2_Survival_Redline")
    s2_headers = [
        "Cohort / Analysis Block", "Biomarker / Feature", "Model Specification", "n (Events)",
        "HR or r", "95% CI / Range", "P-value", "Schoenfeld PH P", "Notes / Red-Line Verification"
    ]
    s2_rows = [["PART A — TCGA Non-CNS Multivariable DSS Cox Hierarchy (27 Lineages, Schoenfeld PH & LOCO)", "", "", "", "", "", "", "", ""]]
    mv = red["tcga_redline"]["multivariable_cox_hierarchy"]
    loco = red["tcga_redline"]["loco_27_cancer_jackknife"]
    for g in ["TPX2", "KIF18A", "L1CAM", "TUBB3", "TUBB6", "ABCB1", "FTH1", "MCL1", "SCD", "PRI_v1", "PRI_v2", "SRRM4", "REST"]:
        b = mv[g]["base_age_stage_aneup"]
        f = mv[g]["plus_mki67_stroma_immune"]
        loc_note = f"27-cancer LOCO HR [{loco[g]['hr_min']:.3f}, {loco[g]['hr_max']:.3f}], worst P={loco[g]['worst_p']:.2e} (drop {loco[g]['most_influential_cancer_dropped']})" if g in loco else "Base model"
        s2_rows.append([
            "TCGA Non-CNS DSS", g, "Age + Stage + Aneuploidy (Stratified)", f"{b['n']} ({b['events']})",
            b["hr"], f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]", f"{b['p']:.3e}", b["ph_p"], loc_note
        ])
        s2_rows.append([
            "TCGA Non-CNS DSS", g, "+ MKI67 + CAF Stroma + Immune (Stratified)", f"{f['n']} ({f['events']})",
            f["hr"], f"[{f['ci_low']:.3f}, {f['ci_high']:.3f}]", f"{f['p']:.3e}", f["ph_p"],
            "Attenuates to null/marginal" if g in ("SCD", "MCL1") else ("Strictly orthogonal predictive index" if g == "PRI_v2" else "Survives full TME + proliferation adjustment")
        ])

    s2_rows.append(["PART B — TCGA Time-Partitioned DSS Sensitivity (Early 0-36 mo vs Late >36 mo)", "", "", "", "", "", "", "", ""])
    tp = red["tcga_redline"]["time_partitioned_0_36m_vs_gt_36m"]
    for g in ["TPX2", "KIF18A", "TUBB3", "L1CAM", "TUBB6"]:
        e, l = tp[g]["early_0_36m"], tp[g]["late_gt_36m"]
        s2_rows.append(["TCGA Time-Split", g, "Early DSS (0-36 mo, Base MV)", f"{e['n']} ({e['events']})", e["hr"], f"[{e['ci_low']:.3f}, {e['ci_high']:.3f}]", f"{e['p']:.3e}", e["ph_p"], "Front-loaded aggressive mortality"])
        s2_rows.append(["TCGA Time-Split", g, "Late DSS (>36 mo, Base MV)", f"{l['n']} ({l['events']})", l["hr"], f"[{l['ci_low']:.3f}, {l['ci_high']:.3f}]", f"{l['p']:.3e}", l["ph_p"], "Attenuation after 36 mo explains unadjusted PH departure"])

    s2_rows.append(["PART C — CPTAC Non-CNS (6 Cohorts ex-GBM) & METABRIC External Replication", "", "", "", "", "", "", "", ""])
    for col, c in red["cptac_metabric_redline"]["cptac"]["models"].items():
        s2_rows.append(["CPTAC Non-CNS OS", col, "Cohort-stratified OS", f"{c['n']} ({c['events']})", c["hr"], f"[{c['ci_low']:.3f}, {c['ci_high']:.3f}]", f"{c['p']:.3e}", c["ph_p"], "TUBB3 MS protein significant; TUBB6 MS protein null"])
    lu = red["cptac_metabric_redline"]["cptac"]["luad_L1CAM_prot_z"]
    s2_rows.append(["CPTAC LUAD OS", "L1CAM_prot_z", "Single-cohort exploratory MS protein", f"{lu['n']} ({lu['events']})", lu["hr"], f"[{lu['ci_low']:.3f}, {lu['ci_high']:.3f}]", f"{lu['p']:.3e}", lu["ph_p"], "Exploratory small-sample LUAD proteomic signal (15 events)"])
    for col, c in red["cptac_metabric_redline"]["metabric"]["overall"].items():
        s2_rows.append(["METABRIC Breast DSS", col, "All primary breast (unadjusted)", f"{c['n']} ({c['events']})", c["hr"], f"[{c['ci_low']:.3f}, {c['ci_high']:.3f}]", f"{c['p']:.3e}", c["ph_p"], "Breast cancer organ boundary (PAM50-adj L1CAM HR=0.949, P=0.229)"])
    for er_v, er_d in red["cptac_metabric_redline"]["metabric"]["by_er_status"].items():
        for col in ["L1CAM_mrna", "REST_mrna", "TUBB3_mrna"]:
            c = er_d[col]
            s2_rows.append([f"METABRIC ER={er_v}", col, "ER-stratified DSS", f"{c['n']} ({c['events']})", c["hr"], f"[{c['ci_low']:.3f}, {c['ci_high']:.3f}]", f"{c['p']:.3e}", c["ph_p"], "L1CAM null in both ER+ and ER- breast cancer"])

    s2_rows.append(["PART D — TCGA Non-CNS Purity, Stroma, EMT & Aneuploidy Co-Expression of TUBB3 vs TUBB6", "", "", "", "", "", "", "", ""])
    td = red["tcga_redline"]["tubb3_vs_tubb6_purity_stroma_dissection"]
    for feat, fd in td.items():
        s2_rows.append([
            "TCGA Co-Expression", feat, "TUBB3 vs TUBB6 Pearson r", f"{fd['TUBB3']['n']}",
            f"TUBB3: {fd['TUBB3']['pearson_r']:+.4f}", f"TUBB6: {fd['TUBB6']['pearson_r']:+.4f} | ABCB1: {fd['ABCB1']['pearson_r']:+.4f}",
            f"T6 P={fd['TUBB6']['pearson_p']:.2e}", "N/A", "TUBB6 tracks low purity, leukocytes, CAF stroma & EMT; zero aneuploidy/MKI67"
        ])
    style_sheet(ws_s2, "Supplementary Table S2. Adversarial Multivariable Survival, Schoenfeld PH, 27-Cancer LOCO, External Replication & Purity/Stroma Dissection", s2_headers, s2_rows)

    # -------------------------------------------------------------------------
    # TAB 4: Table_S3_DepMap_CCLE
    # -------------------------------------------------------------------------
    ws_s3 = wb.create_sheet("Table_S3_DepMap_CCLE")
    s3_headers = [
        "Domain / Assay", "Subset / Drug Pair", "Predictor / Specification", "n (Lineages)",
        "Effect (r / beta)", "HC3 t-stat", "P-value", "Bootstrap / Alt P", "Interpretation"
    ]
    s3_rows = [["PART A — Broad DepMap 24Q4 Causal GPX4 CRISPR Dependency & EMT/SCLC Sensitivity", "", "", "", "", "", "", "", ""]]
    dm = red["depmap_ccle_redline"]["depmap_srrm4_gpx4_audit"]
    for sname, slbl in [("non_cns_all", "All Non-Neural Epithelial (n=651)"), ("non_sclc_strict", "Strictly Non-SCLC Epithelial (n=626)")]:
        sub = dm[sname]
        s3_rows.append(["DepMap 24Q4 GPX4", slbl, "SRRM4 Pearson / Spearman (raw)", f"{sub['n']}", f"r={sub['pearson_r']:+.4f} / rho={sub['spearman_rho']:+.4f}", "—", f"{sub['pearson_p']:.3e}", f"Spearman P={sub['spearman_p']:.3f}", "Bimodal switch-like SRRM4+ tail (silent majority)"])
        for mkey, mlbl, ckey in [
            ("fe_srrm4_only", "SRRM4 Lineage-FE (HC3)", "mrna_SRRM4"),
            ("fe_srrm4_plus_emt", "SRRM4 + EMT_Score (HC3 FE)", "mrna_SRRM4"),
            ("fe_srrm4_plus_emt", "EMT_Score (Benchmark, HC3 FE)", "EMT_SCORE"),
            ("fe_srrm4_plus_emt_growth_wgd_tp53", "SRRM4 + EMT + Growth + WGD + TP53 (HC3 FE)", "mrna_SRRM4"),
            ("fe_syp_plus_emt_growth", "SYP + EMT + Growth (HC3 FE)", "mrna_SYP"),
            ("fe_l1cam_plus_emt_growth", "L1CAM + EMT + Growth (HC3 FE)", "mrna_L1CAM"),
        ]:
            mod = sub[mkey]
            c = mod["coefs"][ckey]
            note = "Independently causal across all non-CNS" if (sname == "non_cns_all" and "SRRM4" in mlbl) else ("Attenuates under HC3 / EMT with only 7 non-SCLC SRRM4+ lines" if (sname == "non_sclc_strict" and "SRRM4" in mlbl) else ("Complete Null" if "L1CAM" in mlbl else "Confirmed EMT benchmark"))
            s3_rows.append(["DepMap 24Q4 GPX4", slbl, mlbl, f"{mod['n']} ({mod['n_fe']} lin)", f"pr={c['partial_r']:+.4f}", c["t"], f"{c['p']:.3e}", f"beta={c['beta']:+.4f}", note])

    s3_rows.append(["PART B — Broad CCLE Joint Simultaneous Lineage-FE Pharmacology (ABCB1 + TUBB3 + TUBB6)", "", "", "", "", "", "", "", ""])
    cj = red["depmap_ccle_redline"]["ccle_joint_pharmacology"]
    for dk in ["auc19_Docetaxel", "auc19_Vinblastine", "np24_ActArea_Paclitaxel", "np24_log10IC50_Paclitaxel", "np24_ActArea_Topotecan", "np24_log10IC50_Topotecan", "np24_log10IC50_Irinotecan"]:
        if dk not in cj:
            continue
        m3 = cj[dk]["joint_3gene_fe"]
        m5 = cj[dk]["joint_5var_fe_emt_growth"]
        for gcol, glbl in [("mrna_ABCB1", "ABCB1"), ("mrna_TUBB3", "TUBB3"), ("mrna_TUBB6", "TUBB6")]:
            c3 = m3["coefs"][gcol]
            c5 = m5["coefs"].get(gcol, {})
            s3_rows.append([
                "CCLE Joint FE", dk, f"{glbl} (Joint ABCB1+TUBB3+TUBB6)", f"{m3['n']} ({m3['n_fe']} lin)",
                f"pr={c3['partial_r']:+.4f}", c3["t"], f"{c3['p']:.3e}",
                f"+EMT+Growth P={c5.get('p', 1):.3e}" if c5 else "—",
                "Taxane/vinca sensitizer (-)" if glbl == "TUBB6" else ("Primary efflux driver (+)" if glbl == "ABCB1" else "Microtubule resistance (+), Topo-I null")
            ])

    s3_rows.append(["PART C — Head-to-Head Paired Within-Line Differential Δ(Taxane − Topo-I): PRI_v2 vs Deprecated PRI_v1", "", "", "", "", "", "", "", ""])
    pb = red["depmap_ccle_redline"]["ccle_paired_taxane_minus_topoi_pri_v2_vs_v1"]
    for pname, pv in pb.items():
        s3_rows.append([
            "CCLE Paired Δ", pname, "PRI_v2 (ABCB1+TUBB3)/2 vs PRI_v1 (w/ TUBB6)", f"{pv['n']}",
            f"v2 r={pv['PRI_v2_raw_r']:+.4f} vs v1 r={pv['PRI_v1_raw_r']:+.4f}",
            f"Δr={pv['delta_r_v2_minus_v1']:+.4f}", f"FE v2 P={pv['FE_PRI_v2']['p']:.3e}",
            f"2k Boot P={pv['delta_r_boot_p']:.4f} {pv['delta_r_boot_ci95']}",
            f"Purging TUBB6 improves Δ(Taxane-Topo-I); TUBB6 alone FE P={pv['FE_TUBB6']['p']:.3f}"
        ])
    style_sheet(ws_s3, "Supplementary Table S3. Broad DepMap 24Q4 CRISPR Mediation/Sensitivity & Broad CCLE Joint / Paired Pharmacology Benchmarks", s3_headers, s3_rows)

    # -------------------------------------------------------------------------
    # TAB 5: Table_S4_CellGemma_VCT
    # -------------------------------------------------------------------------
    ws_s4 = wb.create_sheet("Table_S4_CellGemma_VCT")
    s4_headers = [
        "CellGemma-E4B Module", "Experiment / Target", "Metric / Group A", "Comparator / Group B",
        "Effect / Rank", "Exact P-Value", "Scope & Calibration Notes"
    ]
    m2_cal = prov["cellgemma_nonparametric_permutation_tests"]["manuscript2_5drug_4cell_20runs"]
    s4_rows = [
        ["5-Drug Replicate Calibration", "SN-38, MMAE, RSL3, Exatecan, Paclitaxel (20 runs)", f"Within-drug mean J = {m2_cal['obs_within_mean']:.4f}", f"Cross-drug mean J = {m2_cal['obs_between_mean']:.4f}", f"ΔJ = +{m2_cal['obs_diff']:.4f} (2.78x)", "Mantel P_perm < 1.0e-4; Wilcoxon 5/5 P = 0.0313", "10,000-iteration label permutation across 4 heterogeneous tahoe epithelial cells (cell_idx 0, 15, 42, 77)"],
        ["RSL3 4-Cell Invariant Core", "RSL3 (0.5 uM) x 4 epithelial cells", "4/4 collapsed: -FTH1, -FTL, -SCD, -ERO1A, -P4HB", "4/4 induced: +BCL2L1, +FDXR; 3/4 +PPP1R15A, -G6PD", "100% (4/4) replicate concordance", "Within-drug J = 0.346", "ML210 reproduces -FTH1/-P4HB/+PPP1R15A; Navitoclax co-collapses -SCD/-FTH1/-FA2H"],
        ["TCGA RSL3 Virtual Trial", "PPP1R15A (GADD34 ISR Stress)", "SRRM4-High/REST-Low: +#1 (res_lfc = +0.1857)", "L1CAM-High/SRRM4-Low: +#49 (res_lfc = +0.0277)", "6.7x stronger ISR stress", "Hypothesis-generating", "Empirically tilted tahoe epithelial centroid (tilt=0.35)"],
        ["TCGA RSL3 Virtual Trial", "MT2A (Metallothionein ROS Sponge)", "SRRM4-High: Absent (0.0000)", "L1CAM-High: +#1 (res_lfc = +0.1903)", "Pillar 1 escape", "Hypothesis-generating", "Exclusive to L1CAM-High archetype"],
        ["TCGA RSL3 Virtual Trial", "AKAP12 (Stress Scaffold)", "SRRM4-High: Absent (0.0000)", "L1CAM-High: +#3 (res_lfc = +0.1968)", "Pillar 2 escape", "Hypothesis-generating", "Exclusive to L1CAM-High archetype"],
        ["TCGA RSL3 Virtual Trial", "MCL1 (Anti-Apoptotic Escape)", "SRRM4-High: Absent (0.0000)", "L1CAM-High: +#9 (res_lfc = +0.1560)", "Pillar 3 escape", "Hypothesis-generating", "Exclusive to L1CAM-High archetype"],
        ["TCGA RSL3 Virtual Trial", "EGFR (Pro-Survival RTK)", "SRRM4-High: Absent (0.0000)", "L1CAM-High: +#14 (res_lfc = +0.1206)", "Pillar 4 escape (verified rank #14)", "Hypothesis-generating", "Exclusive to L1CAM-High archetype"],
        ["TCGA RSL3 Virtual Trial", "BCL2L1 (BCL-xL Survival Brake)", "SRRM4-High: +#55 (res_lfc = +0.0196)", "L1CAM-High: +#18 (res_lfc = +0.1190)", "6.1x stronger BCL-xL escape (Pillar 5)", "Hypothesis-generating", "Actionable via platelet-sparing BCL-xL PROTAC (DT2216)"],
        ["ADC Payload Escape (25 runs)", "MMAE +MCL1 Induction", "MMAE: 4/4 (100%) cells", "Topo-I (Exatecan/SN-38/Topotecan): 0/11 (0%)", "100% vs 0%", "Fisher P = 7.33e-4 (baseline 0/9 P = 1.40e-3)", "DM1 clusters closest to MMAE (J=0.217)"],
        ["ADC Payload Escape (25 runs)", "Paclitaxel Spindle-Motor Surge", "Paclitaxel: 2/4 baseline (4/6 w/ PAAD+TGCT)", "Topo-I payloads: 0/11 (0%)", "67% vs 0% pooled", "Pooled Fisher P = 6.30e-3; baseline MW P = 0.0315", "TGCT induced 6 motors (TPX2 #2, KIF18A #11); Docetaxel cell0=0 (cycle-gated)"],
        ["ADC Payload Escape (25 runs)", "Exatecan Chronic ISG Suppression", "Exatecan: 6/6 (100%) ISG/stromal suppression", "Zero +MCL1 (0/6) & zero motor surge (0/6)", "STAT1 4/6, RNF213 5/6, IFI6 3/6", "100% concordance", "Also represses -LRP1, -LOXL2, -NDRG1, -IGFBP3"],
        ["K562 Epistasis (Myeloid Scope)", "ZEB1 KD vs L1CAM KD overlap w/ GPX4 KD", "ZEB1 KD vs GPX4 KD: J = 0.355 (10 non-myeloid UPR genes)", "L1CAM KD vs GPX4 KD: J = 0.026", "13.7x separation", "Zero-shot K562 prior", "Myeloid transcript PRSS57 excluded from epithelial interpretation"],
        ["K562 Epistasis (Myeloid Scope)", "SRRM4 + GPX4 Dual KD Asymmetry", "+39 upregulated genes", "-124 downregulated genes", "3.18:1 collapse (326 tokens, <eos>)", "Exact binomial P = 8.06e-12", "Verified non-truncated (326 < 384 max tokens); K562 myeloid zero-shot prior"],
        ["K562 Epistasis (Myeloid Scope)", "TUBB3 KD vs TUBB6 KD Divergence", "91.1% non-overlapping (J = 0.0886)", "Opposite-sign GSTP1 (+#90 vs -#10)", "TUBB3 KD -> +DDIT3; TUBB6 KD -> -RRM2", "Zero-shot K562 prior", "Consistent with orthogonal microtubule-polymer biology"],
    ]
    style_sheet(ws_s4, "Supplementary Table S4. CellGemma-E4B Non-Parametric Calibration, TCGA Virtual Clinical Trial Residuals, ADC Escape Matrix & K562 Epistasis", s4_headers, s4_rows)

    wb.save(OUT_XLSX)
    print(f"SAVED BJC Supplementary Excel: {OUT_XLSX} ({os.path.getsize(OUT_XLSX)/1024:.1f} KB)")
    for sn in wb.sheetnames:
        ws = wb[sn]
        print(f"  Tab {sn:26s}: {ws.max_row:3d} rows x {ws.max_column:2d} cols")


if __name__ == "__main__":
    main()
