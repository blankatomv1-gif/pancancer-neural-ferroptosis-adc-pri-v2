#!/usr/bin/env python3
"""
Formal Statistical Analysis of the 46-Perturbation Manuscript 2 CellGemma-E4B Dataset
=====================================================================================
Combines the 36 new Manuscript 2 deep perturbations (results/manuscript2_deep_cellgemma_suite.json)
with the 10 matching cell_idx=0 / calibration runs (results/cellgemma_manuscript_perturbations.json)
and computes:
  1. Replicate recurrence (N=4 independent epithelial cells) & signed Jaccard class separation
  2. Exact non-parametric Mann-Whitney U & Fisher tests (Microtubule vs. Topo-I payloads)
  3. Structural-class generalization (Paclitaxel/Docetaxel/MMAE/DM1 vs. Exatecan/SN-38/Topotecan;
     RSL3 vs. ML210; Navitoclax BCL-xLi orthogonality)
  4. Single & Dual-CRISPR Jaccard network & epistatic shift quantification (TUBB3 vs. TUBB6 vs. ABCB1;
     L1CAM vs. SRRM4 vs. REST vs. ZEB1; GPX4 +/- ACSL4, BCL2L1, SCD, AIFM2, SRRM4)
  5. TCGA Patient-Archetype Virtual Clinical Trial contrasts (SRRM4-High vs. L1CAM-High x RSL3;
     TCGA_PAAD vs. TCGA_TGCT x Paclitaxel vs. Exatecan)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

RES_DIR = Path("./results")
DEEP_JSON = RES_DIR / "manuscript2_deep_cellgemma_suite.json"
BASE_JSON = RES_DIR / "cellgemma_manuscript_perturbations.json"
OUT_JSON = RES_DIR / "manuscript2_cellgemma_formal_stats.json"


def get_up_down_sets(exp: dict[str, Any]) -> tuple[list[str], list[str]]:
    up = exp.get("stage1_all_up") or exp.get("stage1_top_up") or []
    dn = exp.get("stage1_all_down") or exp.get("stage1_top_down") or []
    return list(up), list(dn)


def signed_jaccard(exp_a: dict[str, Any], exp_b: dict[str, Any]) -> dict[str, float]:
    ua, da = get_up_down_sets(exp_a)
    ub, db = get_up_down_sets(exp_b)
    sa = {f"+{g}" for g in ua} | {f"-{g}" for g in da}
    sb = {f"+{g}" for g in ub} | {f"-{g}" for g in db}
    inter = len(sa & sb)
    union = len(sa | sb)
    # Also opposite-sign overlap (genes up in A and down in B or vice versa)
    opp = len((set(ua) & set(db)) | (set(da) & set(ub)))
    return {
        "signed_jaccard": round(inter / max(union, 1), 4),
        "n_same_sign": inter,
        "n_opp_sign": opp,
        "net_concordance": round((inter - opp) / max(inter + opp, 1), 4),
    }


def gene_status(exp: dict[str, Any], gene: str) -> dict[str, Any]:
    up, dn = get_up_down_sets(exp)
    s1 = 0
    rank = None
    if gene in up:
        s1 = 1
        rank = up.index(gene) + 1
    elif gene in dn:
        s1 = -1
        rank = -(dn.index(gene) + 1)
    # Check module_scores & top lfc
    lfc = None
    res_lfc = None
    for mv in exp.get("module_scores", {}).values():
        if gene in mv.get("genes", {}):
            ginfo = mv["genes"][gene]
            lfc = ginfo.get("lfc")
            res_lfc = ginfo.get("res_lfc")
            if s1 == 0 and ginfo.get("stage1", "0") != "0":
                st = str(ginfo["stage1"])
                s1 = 1 if st.startswith("+") else -1
                rank = int(st)
    for item in exp.get("stage2_top_up_lfc", []) + exp.get("stage2_top_down_lfc", []):
        if item["gene"] == gene:
            lfc = item.get("lfc")
            if "res_lfc" in item:
                res_lfc = item.get("res_lfc")
    return {"s1": s1, "rank": rank, "lfc": lfc, "res_lfc": res_lfc}


def main() -> None:
    deep = json.load(open(DEEP_JSON, encoding="utf-8"))
    base = json.load(open(BASE_JSON, encoding="utf-8"))

    # Merge the 10 matching baseline runs + 36 new deep runs = 46 total
    keep_base_ids = {
        "ctrl_panobinostat", "ctrl_myc_kd",
        "m2_srrm4_kd", "m2_rest_kd", "m2_gpx4_kd",
        "m2_rsl3", "m2_paclitaxel", "m2_mmae", "m2_sn38", "m2_exatecan",
        "m1_sovilnesib",
    }
    exps: dict[str, dict[str, Any]] = {}
    for e in base["experiments"]:
        if e["id"] in keep_base_ids:
            exps[e["id"]] = e
    for e in deep["experiments"]:
        exps[e["id"]] = e

    out: dict[str, Any] = {
        "total_runs_analyzed": len(exps),
        "new_deep_runs": len(deep["experiments"]),
        "existing_cell0_controls": len(exps) - len(deep["experiments"]),
    }

    # =========================================================================
    # 1. REPLICATE STABILITY ACROSS 4 INDEPENDENT EPITHELIAL CELLS (ARM A)
    # =========================================================================
    drug_groups = {
        "Paclitaxel": ["m2_paclitaxel", "rep_paclitaxel_cell15", "rep_paclitaxel_cell42", "rep_paclitaxel_cell77"],
        "MMAE": ["m2_mmae", "rep_mmae_cell15", "rep_mmae_cell42", "rep_mmae_cell77"],
        "Exatecan": ["m2_exatecan", "rep_exatecan_cell15", "rep_exatecan_cell42", "rep_exatecan_cell77"],
        "SN-38": ["m2_sn38", "rep_sn38_cell15", "rep_sn38_cell42", "rep_sn38_cell77"],
        "RSL3": ["m2_rsl3", "rep_rsl3_cell15", "rep_rsl3_cell42", "rep_rsl3_cell77"],
    }

    # Key M2 pathway genes to track across all Tahoe drugs
    motor_genes = ["KIF18A", "TPX2", "KIF23", "MKI67", "TOP2A", "CENPF", "TUBA1B", "DIAPH3", "BIRC5", "PRC1", "CDK1", "CCNB1", "AURKA", "AURKB", "KIF4A", "KIF2C"]
    escape_genes = ["MCL1", "BCL2L1", "PPP1R15A", "MT2A", "AKAP12", "TXNRD1", "NFE2L2"]
    ferro_dn_genes = ["FTH1", "FTL", "SCD", "G6PD", "SOD2", "ALDH1A1", "P4HB", "ERO1A", "NDRG1", "CA12"]
    isg_dn_genes = ["STAT1", "IFI6", "IFIT2", "IFIT1", "IFIT3", "RNF213", "OAS1", "MX1", "ISG15", "TAPBP"]
    stromal_dn_genes = ["LRP1", "LOXL2", "IGFBP3", "IGFBP4", "NDRG1", "CA12"]

    rep_summary = {}
    for dname, eids in drug_groups.items():
        # Pairwise within-drug signed Jaccard
        j_vals = []
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                j_vals.append(signed_jaccard(exps[eids[i]], exps[eids[j]])["signed_jaccard"])

        # Recurrent Stage-1 genes (>=2/4 cells)
        up_counts: dict[str, int] = {}
        dn_counts: dict[str, int] = {}
        for eid in eids:
            u, d = get_up_down_sets(exps[eid])
            for g in u:
                up_counts[g] = up_counts.get(g, 0) + 1
            for g in d:
                dn_counts[g] = dn_counts.get(g, 0) + 1

        rec_up = sorted([(g, c) for g, c in up_counts.items() if c >= 2], key=lambda x: (-x[1], x[0]))
        rec_dn = sorted([(g, c) for g, c in dn_counts.items() if c >= 2], key=lambda x: (-x[1], x[0]))

        # Per-cell motor / escape / ferro / ISG counts
        per_cell = []
        for eid in eids:
            u, d = get_up_down_sets(exps[eid])
            us, ds = set(u), set(d)
            per_cell.append({
                "id": eid,
                "motor_up": sorted(list(us & set(motor_genes))),
                "motor_dn": sorted(list(ds & set(motor_genes))),
                "escape_up": sorted(list(us & set(escape_genes))),
                "ferro_dn": sorted(list(ds & set(ferro_dn_genes))),
                "isg_dn": sorted(list(ds & set(isg_dn_genes))),
                "stromal_dn": sorted(list(ds & set(stromal_dn_genes))),
            })

        rep_summary[dname] = {
            "n_cells": len(eids),
            "mean_within_drug_jaccard": round(float(np.mean(j_vals)), 4),
            "recurrent_up_ge2": rec_up[:25],
            "recurrent_dn_ge2": rec_dn[:25],
            "per_cell_hits": per_cell,
        }

    # Formal class comparison: Microtubule Payloads vs Topo-I Payloads
    mt_ids = [
        "m2_paclitaxel", "rep_paclitaxel_cell15", "rep_paclitaxel_cell42", "rep_paclitaxel_cell77",
        "class_docetaxel_cell0",
        "m2_mmae", "rep_mmae_cell15", "rep_mmae_cell42", "rep_mmae_cell77",
        "class_dm1_mertansine_cell0",
    ]
    taxane_ids = [
        "m2_paclitaxel", "rep_paclitaxel_cell15", "rep_paclitaxel_cell42", "rep_paclitaxel_cell77",
        "class_docetaxel_cell0",
    ]
    topo_ids = [
        "m2_exatecan", "rep_exatecan_cell15", "rep_exatecan_cell42", "rep_exatecan_cell77",
        "m2_sn38", "rep_sn38_cell15", "rep_sn38_cell42", "rep_sn38_cell77",
        "class_topotecan_cell0",
    ]

    def count_hits(eid_list: list[str], gene_set: list[str], direction: str = "up") -> list[int]:
        gs = set(gene_set)
        counts = []
        for eid in eid_list:
            u, d = get_up_down_sets(exps[eid])
            s = set(u) if direction == "up" else set(d)
            counts.append(len(s & gs))
        return counts

    mt_motor_up = count_hits(mt_ids, motor_genes, "up")
    tax_motor_up = count_hits(taxane_ids, motor_genes, "up")
    topo_motor_up = count_hits(topo_ids, motor_genes, "up")

    u_mt_topo, p_mt_topo = stats.mannwhitneyu(mt_motor_up, topo_motor_up, alternative="greater")
    u_tax_topo, p_tax_topo = stats.mannwhitneyu(tax_motor_up, topo_motor_up, alternative="greater")

    # Also test Fisher exact on binary motor-surge presence (>=1 mitotic motor gene up)
    tax_any = sum(1 for x in tax_motor_up if x >= 1)
    topo_any = sum(1 for x in topo_motor_up if x >= 1)
    _, p_fisher_tax_motor = stats.fisher_exact([[tax_any, len(tax_motor_up) - tax_any], [topo_any, len(topo_motor_up) - topo_any]], alternative="greater")

    # Within-drug vs Cross-class Jaccard separation test
    same_drug_j = []
    cross_class_j = []
    for dname, eids in drug_groups.items():
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                same_drug_j.append(signed_jaccard(exps[eids[i]], exps[eids[j]])["signed_jaccard"])
    for a in mt_ids:
        for b in topo_ids:
            cross_class_j.append(signed_jaccard(exps[a], exps[b])["signed_jaccard"])
    _, p_j_sep = stats.mannwhitneyu(same_drug_j, cross_class_j, alternative="greater")

    out["replicate_and_class_stats"] = {
        "per_drug_replicates": rep_summary,
        "microtubule_vs_topo1_motor_surge": {
            "mt_all_n": len(mt_ids),
            "mt_all_motor_up_counts": dict(zip(mt_ids, mt_motor_up)),
            "taxane_motor_up_counts": dict(zip(taxane_ids, tax_motor_up)),
            "topo1_motor_up_counts": dict(zip(topo_ids, topo_motor_up)),
            "mt_vs_topo1_mw_p": float(p_mt_topo),
            "taxane_vs_topo1_mw_p": float(p_tax_topo),
            "taxane_vs_topo1_fisher_p": float(p_fisher_tax_motor),
        },
        "jaccard_reproducibility": {
            "mean_same_drug_jaccard": round(float(np.mean(same_drug_j)), 4),
            "mean_mt_vs_topo1_jaccard": round(float(np.mean(cross_class_j)), 4),
            "mw_p": float(p_j_sep),
        },
    }

    # =========================================================================
    # 2. STRUCTURAL-CLASS GENERALIZATION (ARM B: Docetaxel, DM1, Topotecan, ML210, Navitoclax)
    # =========================================================================
    arm_b_ids = ["class_docetaxel_cell0", "class_dm1_mertansine_cell0", "class_topotecan_cell0", "class_ml210_gpx4i_cell0", "class_navitoclax_bclxli_cell0"]
    arm_b_summary = {}
    for eid in arm_b_ids:
        e = exps[eid]
        u, d = get_up_down_sets(e)
        arm_b_summary[eid] = {
            "name": e["name"],
            "top_up_12": u[:12],
            "top_dn_12": d[:12],
            "motor_up": sorted(list(set(u) & set(motor_genes))),
            "escape_up": sorted(list(set(u) & set(escape_genes))),
            "ferro_dn": sorted(list(set(d) & set(ferro_dn_genes))),
            "isg_dn": sorted(list(set(d) & set(isg_dn_genes))),
            "stromal_dn": sorted(list(set(d) & set(stromal_dn_genes))),
            "jaccard_vs_paclitaxel": signed_jaccard(e, exps["m2_paclitaxel"]),
            "jaccard_vs_exatecan": signed_jaccard(e, exps["m2_exatecan"]),
            "jaccard_vs_rsl3": signed_jaccard(e, exps["m2_rsl3"]),
            "jaccard_vs_mmae": signed_jaccard(e, exps["m2_mmae"]),
        }
    out["arm_b_structural_class"] = arm_b_summary

    # =========================================================================
    # 3. GENETIC & COMBINATORIAL DUAL-CRISPR EPISTASIS (ARM C, N=13 K562 RUNS)
    # =========================================================================
    k562_ids = [
        "crispr_tubb3_kd", "crispr_tubb6_kd", "crispr_abcb1_kd",
        "m2_srrm4_kd", "m2_rest_kd", "crispr_l1cam_kd", "crispr_zeb1_kd",
        "m2_gpx4_kd", "dual_gpx4_acsl4_kd", "dual_gpx4_bcl2l1_kd",
        "dual_gpx4_scd_kd", "dual_gpx4_aifm2_kd", "dual_srrm4_gpx4_kd",
    ]
    k562_jaccard = {}
    for a in k562_ids:
        k562_jaccard[a] = {}
        for b in k562_ids:
            k562_jaccard[a][b] = signed_jaccard(exps[a], exps[b])["signed_jaccard"]

    # Track ferroptosis stress core across single GPX4 KD vs Dual-CRISPRs
    ferro_stress_core = ["CHAC1", "ATF5", "DDIT4", "TRIB3", "CCPG1", "EIF4EBP1", "SLC3A2", "PHGDH", "GDF15", "DDIT3", "BTG1", "BTG2", "TXNIP", "PRSS57", "MAP1B"]
    growth_dn_core = ["CKB", "MARCKSL1", "RRM2", "PSMG1", "H1-2", "H1-4", "H1-5", "VIM", "CALR", "PKM", "PRMT1", "SRM", "ODC1", "PAICS", "CYCS", "LMNB1", "HSPD1"]

    epistasis_table = {}
    for eid in k562_ids:
        e = exps[eid]
        u, d = get_up_down_sets(e)
        n_up, n_dn = len(u), len(d)
        # Binomial test for transcriptional collapse asymmetry (e.g., SRRM4+GPX4 = +39 / -124)
        p_binom = float(stats.binomtest(n_dn, n_up + n_dn, p=0.5, alternative="greater").pvalue)
        epistasis_table[eid] = {
            "name": e["name"],
            "n_up": n_up,
            "n_dn": n_dn,
            "dn_to_up_ratio": round(n_dn / max(n_up, 1), 3),
            "collapse_binom_p": p_binom,
            "ferro_stress_up": sorted(list(set(u) & set(ferro_stress_core))),
            "growth_dn": sorted(list(set(d) & set(growth_dn_core))),
            "top_up_10": u[:10],
            "top_dn_10": d[:10],
            "jaccard_vs_gpx4_kd": signed_jaccard(e, exps["m2_gpx4_kd"]),
            "jaccard_vs_srrm4_kd": signed_jaccard(e, exps["m2_srrm4_kd"]),
            "jaccard_vs_zeb1_kd": signed_jaccard(e, exps["crispr_zeb1_kd"]),
            "jaccard_vs_l1cam_kd": signed_jaccard(e, exps["crispr_l1cam_kd"]),
        }

    # Explicit TUBB3 KD vs TUBB6 KD divergence
    u3, d3 = get_up_down_sets(exps["crispr_tubb3_kd"])
    u6, d6 = get_up_down_sets(exps["crispr_tubb6_kd"])
    tubb_div = {
        "signed_jaccard_tubb3_vs_tubb6": signed_jaccard(exps["crispr_tubb3_kd"], exps["crispr_tubb6_kd"]),
        "shared_up": sorted(list(set(u3) & set(u6))),
        "shared_dn": sorted(list(set(d3) & set(d6))),
        "tubb3_unique_up_top15": [g for g in u3 if g not in set(u6)][:15],
        "tubb3_unique_dn_top15": [g for g in d3 if g not in set(d6)][:15],
        "tubb6_unique_up_top15": [g for g in u6 if g not in set(u3)][:15],
        "tubb6_unique_dn_top15": [g for g in d6 if g not in set(d3)][:15],
        "opposite_sign_genes": {
            "up_in_tubb3_dn_in_tubb6": sorted(list(set(u3) & set(d6))),
            "dn_in_tubb3_up_in_tubb6": sorted(list(set(d3) & set(u6))),
        },
    }

    out["arm_c_genetic_epistasis"] = {
        "k562_jaccard_matrix": k562_jaccard,
        "epistasis_table": epistasis_table,
        "tubb3_vs_tubb6_divergence": tubb_div,
    }

    # =========================================================================
    # 4. TCGA PATIENT-ARCHETYPE VIRTUAL CLINICAL TRIALS (ARM D, N=6 RUNS)
    # =========================================================================
    arm_d_ids = [
        "vct_tcga_paad_paclitaxel", "vct_tcga_paad_exatecan",
        "vct_tcga_tgct_paclitaxel", "vct_tcga_tgct_exatecan",
        "vct_tcga_srrm4_high_rsl3", "vct_tcga_l1cam_high_rsl3",
    ]
    arm_d_summary = {}
    for eid in arm_d_ids:
        e = exps[eid]
        u, d = get_up_down_sets(e)
        arm_d_summary[eid] = {
            "name": e["name"],
            "tcga_archetype": e.get("tcga_cancer"),
            "top_up_15": u[:15],
            "top_dn_15": d[:15],
            "motor_up": sorted(list(set(u) & set(motor_genes))),
            "escape_up": sorted(list(set(u) & set(escape_genes))),
            "ferro_dn": sorted(list(set(d) & set(ferro_dn_genes))),
            "isg_dn": sorted(list(set(d) & set(isg_dn_genes))),
            "stromal_dn": sorted(list(set(d) & set(stromal_dn_genes))),
            "key_genes": {
                g: gene_status(e, g)
                for g in ["PPP1R15A", "FTH1", "FTL", "SCD", "ERO1A", "P4HB", "BCL2L1", "MCL1", "MT2A", "AKAP12", "TPX2", "KIF18A", "MKI67", "CENPF", "KIF23", "TUBA1B", "STAT1", "IFI6", "LRP1", "LOXL2", "NDRG1", "IGFBP3"]
            },
        }

    # Direct SRRM4-High vs L1CAM-High RSL3 contrast
    u_ne, d_ne = get_up_down_sets(exps["vct_tcga_srrm4_high_rsl3"])
    u_l1, d_l1 = get_up_down_sets(exps["vct_tcga_l1cam_high_rsl3"])
    arm_d_summary["contrast_srrm4_vs_l1cam_rsl3"] = {
        "signed_jaccard": signed_jaccard(exps["vct_tcga_srrm4_high_rsl3"], exps["vct_tcga_l1cam_high_rsl3"]),
        "srrm4_high_unique_up_top15": [g for g in u_ne if g not in set(u_l1)][:15],
        "srrm4_high_unique_dn_top15": [g for g in d_ne if g not in set(d_l1)][:15],
        "l1cam_high_unique_up_top15": [g for g in u_l1 if g not in set(u_ne)][:15],
        "l1cam_high_unique_dn_top15": [g for g in d_l1 if g not in set(d_ne)][:15],
    }

    out["arm_d_tcga_virtual_trials"] = arm_d_summary

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Concise readable report to stdout
    print("=== FORMAL STATISTICS ON 46 LIVE CELLGEMMA-E4B PERTURBATIONS ===")
    print("Jaccard Reproducibility:", out["replicate_and_class_stats"]["jaccard_reproducibility"])
    print("\n--- Motor Surge (Microtubule vs Topo-I) ---")
    ms = out["replicate_and_class_stats"]["microtubule_vs_topo1_motor_surge"]
    print("  Taxanes motor_up:", ms["taxane_motor_up_counts"])
    print("  MT all  motor_up:", ms["mt_all_motor_up_counts"])
    print("  Topo-I  motor_up:", ms["topo1_motor_up_counts"])
    print(f"  Taxane vs Topo-I MW p={ms['taxane_vs_topo1_mw_p']:.4g}, Fisher p={ms['taxane_vs_topo1_fisher_p']:.4g} | All MT vs Topo-I MW p={ms['mt_vs_topo1_mw_p']:.4g}")

    print("\n--- Replicate Per-Drug Key Pathway Hits (N=4 cells each) ---")
    for dname, info in rep_summary.items():
        print(f"  {dname} (mean J={info['mean_within_drug_jaccard']}): RecUp={info['recurrent_up_ge2'][:8]} | RecDn={info['recurrent_dn_ge2'][:8]}")
        for pc in info["per_cell_hits"]:
            print(f"    {pc['id']:25s}: motor+={pc['motor_up']} | esc+={pc['escape_up']} | ferro-={pc['ferro_dn']} | isg-={pc['isg_dn']}")

    print("\n--- Arm B Structural Class Generalization ---")
    for eid, info in arm_b_summary.items():
        print(f"  {eid:28s}: motor+={info['motor_up']} | esc+={info['escape_up']} | ferro-={info['ferro_dn']} | isg-={info['isg_dn']}")
        print(f"    J(Pac)={info['jaccard_vs_paclitaxel']['signed_jaccard']} J(MMAE)={info['jaccard_vs_mmae']['signed_jaccard']} J(Exa)={info['jaccard_vs_exatecan']['signed_jaccard']} J(RSL3)={info['jaccard_vs_rsl3']['signed_jaccard']}")

    print("\n--- Arm C Genetic & Dual-CRISPR Epistasis (K562, N=13) ---")
    for eid in k562_ids:
        et = epistasis_table[eid]
        print(f"  {eid:22s} (+{et['n_up']:2d}/-{et['n_dn']:3d}, p_coll={et['collapse_binom_p']:.2e}): J_GPX4={et['jaccard_vs_gpx4_kd']['signed_jaccard']:.3f} J_ZEB1={et['jaccard_vs_zeb1_kd']['signed_jaccard']:.3f} J_L1={et['jaccard_vs_l1cam_kd']['signed_jaccard']:.3f} | ferro+={et['ferro_stress_up']} | growth-={et['growth_dn'][:6]}")
    print("  TUBB3 vs TUBB6 KD Divergence:", tubb_div["signed_jaccard_tubb3_vs_tubb6"], "Opp:", tubb_div["opposite_sign_genes"])

    print("\n--- Arm D TCGA Virtual Clinical Trials (N=6) ---")
    for eid in arm_d_ids:
        ad = arm_d_summary[eid]
        print(f"  {eid:28s}: motor+={ad['motor_up']} | esc+={ad['escape_up']} | ferro-={ad['ferro_dn']} | isg-={ad['isg_dn']} | stromal-={ad['stromal_dn']}")
        kg = {k: (v["rank"], v["res_lfc"]) for k, v in ad["key_genes"].items() if v["s1"] != 0}
        print(f"    Key S1 hits (rank, res_lfc): {kg}")
    print("  SRRM4-High vs L1CAM-High RSL3 contrast:", arm_d_summary["contrast_srrm4_vs_l1cam_rsl3"])


if __name__ == "__main__":
    main()
