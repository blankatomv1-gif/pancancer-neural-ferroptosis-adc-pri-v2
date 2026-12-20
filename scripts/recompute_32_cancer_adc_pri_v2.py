#!/usr/bin/env python3
"""
Recompute the 32-Cancer Bispecific ADC & Mandatory Payload-Switch Matrix (PRI v2)
strictly using CCLE-validated taxane/MMAE resistance drivers: ABCB1 + TUBB3 ONLY.

Scientific Basis (Audit 6 / Section XXI):
In Broad CCLE dose-response pharmacology (N = 401-595 cell lines), ABCB1 (MDR1 efflux,
Paclitaxel-Topotecan paired FE p = 2.85e-6) and TUBB3 mRNA (Docetaxel FE p = 5.33e-4;
Paclitaxel FE p = 7.09e-4; Topotecan FE p = 0.186) drive taxane/microtubule resistance while
sparing Topo-I payloads, whereas TUBB6 moves in the OPPOSITE direction (greater Docetaxel
sensitivity, FE p = 2.07e-4). Therefore, TUBB6 is removed from PRI and evasion counts and
reported strictly as an orthogonal sensitivity control column.
"""
import json
import os
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = "."
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

from run_deep_agent5_ancestry_sex_sv_and_bispecific_adc import (
    fast_univariate_cox_vec,
    ADC_ANTIGEN_LABELS,
    LINEAGE_COMPANION_THERAPIES,
)

TARGETS_25 = [
    "CD276", "TACSTD2", "NECTIN4", "FOLR1", "MSLN", "GPC3", "STEAP1", "FOLH1",
    "FAP", "LRRC15", "VTCN1", "ROR1", "ROR2", "PTK7", "AXL", "MERTK", "DLL3",
    "CLDN18", "CEACAM5", "CD70", "NT5E", "CD47", "IGF1R", "EPHA2", "EPHB2"
]

LINEAGE_ANCHOR_TARGETS = {
    "ACC": {"IGF1R", "FAP", "CD276", "DLL3", "ROR1"},
    "BLCA": {"NECTIN4", "TACSTD2", "CD276", "EPHA2", "FAP", "PTK7"},
    "BRCA": {"TACSTD2", "NECTIN4", "VTCN1", "FOLR1", "CD276", "ROR1", "NT5E"},
    "CESC": {"TACSTD2", "NECTIN4", "CD276", "FOLR1", "NT5E", "ROR1", "AXL"},
    "CHOL": {"TACSTD2", "CLDN18", "CEACAM5", "MSLN", "FAP", "CD276", "NT5E"},
    "COADREAD": {"CEACAM5", "TACSTD2", "CD276", "EPHA2", "FAP", "LRRC15", "PTK7"},
    "DLBC": {"CD70", "ROR1", "CD47", "CD276"},
    "ESCA": {"CLDN18", "TACSTD2", "CEACAM5", "CD276", "NECTIN4", "FAP", "PTK7"},
    "GBM": {"CD276", "DLL3", "AXL", "PTK7", "STEAP1", "EPHB2", "LRRC15"},
    "HNSC": {"TACSTD2", "CD276", "NECTIN4", "NT5E", "FAP", "LRRC15", "AXL", "EPHA2"},
    "KICH": {"CD70", "CD276", "TACSTD2", "STEAP1", "ROR1", "IGF1R"},
    "KIRC": {"CD70", "CD276", "AXL", "NT5E", "FAP", "ROR2"},
    "KIRP": {"CD70", "TACSTD2", "MSLN", "CD276", "FOLR1", "ROR1"},
    "LAML": {"CD47", "CD70", "CD276", "AXL", "MERTK", "IGF1R"},
    "LGG": {"DLL3", "CD276", "PTK7", "AXL", "MERTK", "ROR1"},
    "LIHC": {"GPC3", "CD276", "TACSTD2", "FAP", "VTCN1", "ROR1"},
    "LUAD": {"TACSTD2", "CD276", "CEACAM5", "FOLR1", "NECTIN4", "MSLN", "PTK7", "ROR1"},
    "LUSC": {"TACSTD2", "CD276", "NECTIN4", "PTK7", "FAP", "LRRC15", "EPHA2"},
    "MESO": {"MSLN", "CD276", "FAP", "LRRC15", "PTK7", "AXL"},
    "OV": {"FOLR1", "MSLN", "TACSTD2", "VTCN1", "CD276", "PTK7", "ROR1"},
    "PAAD": {"CLDN18", "MSLN", "TACSTD2", "CEACAM5", "FAP", "NT5E", "CD276"},
    "PCPG": {"DLL3", "CD276", "IGF1R", "ROR1", "MERTK"},
    "PRAD": {"FOLH1", "STEAP1", "CD276", "TACSTD2", "FAP"},
    "SARC": {"LRRC15", "FAP", "CD276", "AXL", "ROR2", "ROR1", "IGF1R"},
    "SKCM": {"CD276", "AXL", "ROR1", "ROR2", "IGF1R", "FAP", "DLL3"},
    "STAD": {"CLDN18", "TACSTD2", "CEACAM5", "CD276", "FAP", "MSLN", "GPC3"},
    "TGCT": {"CD276", "TACSTD2", "ROR1", "IGF1R", "PTK7"},
    "THCA": {"TACSTD2", "CD276", "NT5E", "CLDN18", "MERTK"},
    "THYM": {"TACSTD2", "CD276", "DLL3", "IGF1R", "PTK7", "CD47", "EPHB2"},
    "UCEC": {"FOLR1", "TACSTD2", "VTCN1", "MSLN", "CD276", "DLL3", "ROR1"},
    "UCS": {"TACSTD2", "FOLR1", "VTCN1", "CD276", "MSLN", "FAP", "GPC3"},
    "UVM": {"CD276", "AXL", "IGF1R", "ROR1", "MERTK"}
}


def short_payload_tag(label):
    if "Radioligand" in label:
        return "Radioligand / Topo-I (DXd)"
    if "MANDATORY" in label:
        return "Topo-I (DXd / SN-38) — MANDATORY SWITCH"
    return "MMAE / DM4 OR Topo-I (Dual-Sensitive)"


def main():
    clin = pd.read_parquet(os.path.join(DATA_DIR, "tcga_pancan_clinical_master_extended.parquet"))
    mrna = pd.read_parquet(os.path.join(DATA_DIR, "tcga_pancan_master_mrna_zscores.parquet"))
    with open(os.path.join(DATA_DIR, "gene_modules_architecture.json")) as f:
        gene_modules = json.load(f)

    old_csv = pd.read_csv(os.path.join(RESULTS_DIR, "deep_agent5_32_cancers_bispecific_adc_matrix.csv"))
    old_map = {row["study"]: row for _, row in old_csv.iterrows()}

    clin["STUDY_CODE"] = clin["studyId"].str.replace("_tcga_pan_can_atlas_2018", "").str.upper()

    mod_map = {
        "NSC_MI": "NSC_NEURAL_MIMICRY",
        "MT_KIS": "MICROTUBULE_KINETOCHORE_MOTORS",
        "CSC_I": "CSC_PLURIPOTENCY_EMT",
        "MII_S": "MICROBIOME_MUCOSAL_INNATE"
    }
    for short_name, mod_key in mod_map.items():
        g_pres = [g for g in gene_modules[mod_key] if g in mrna.columns]
        raw_score = mrna[g_pres].clip(-5.0, 5.0).mean(axis=1)
        mrna[short_name] = (raw_score - raw_score.mean()) / raw_score.std()

    df_adc = pd.merge(
        clin[["sampleId", "STUDY_CODE", "OS_MONTHS", "OS_EVENT", "PFS_MONTHS", "PFS_EVENT",
              "PRIMARY_THERAPY_OUTCOME_SUCCESS", "TREATMENT_OUTCOME_FIRST_COURSE", "TREATMENT_OUTCOME_AT_TCGA_FOLLOWUP"]],
        mrna,
        on="sampleId", how="inner"
    )

    all_studies_32 = sorted(clin["STUDY_CODE"].dropna().unique())
    pairs_300 = list(combinations(TARGETS_25, 2))

    rows_v2 = []
    reclassifications = []

    for sc in all_studies_32:
        sub = df_adc[df_adc["STUDY_CODE"] == sc].copy()
        sub_os = sub.dropna(subset=["OS_MONTHS", "OS_EVENT"])
        sub_os = sub_os[sub_os["OS_MONTHS"] > 0]
        use_os = (len(sub_os) > 0 and sub_os["OS_EVENT"].sum() >= 18)
        t_col = "OS_MONTHS" if use_os else "PFS_MONTHS"
        e_col = "OS_EVENT" if use_os else "PFS_EVENT"
        ep_label = "OS" if use_os else "PFS"

        sub_surv = sub.dropna(subset=[t_col, e_col])
        sub_surv = sub_surv[sub_surv[t_col] > 0]
        if len(sub_surv) < 10 or sub_surv[e_col].sum() < 3:
            sub_surv = sub_os

        X_pairs = np.column_stack([
            np.nanmean(np.column_stack([sub_surv[a].values, sub_surv[b].values]), axis=1) * np.sqrt(2.0)
            for a, b in pairs_300
        ])
        z_pairs, hr_pairs, p_pairs = fast_univariate_cox_vec(
            X_pairs.astype(np.float64),
            sub_surv[t_col].values.astype(np.float64),
            sub_surv[e_col].values.astype(np.float64)
        )

        is_pd_clin = (
            (sub["PRIMARY_THERAPY_OUTCOME_SUCCESS"] == "Progressive Disease") |
            (sub["TREATMENT_OUTCOME_FIRST_COURSE"] == "Progressive Disease") |
            (sub["TREATMENT_OUTCOME_AT_TCGA_FOLLOWUP"] == "Progressive Disease")
        )
        med_ev_t = sub_surv.loc[sub_surv[e_col] == 1, t_col].median() if (sub_surv[e_col] == 1).sum() > 0 else 24.0
        is_early_fail = (sub[e_col] == 1) & (sub[t_col] <= max(float(med_ev_t), 15.0))
        composite_risk = (sub["NSC_MI"].fillna(0) + sub["MT_KIS"].fillna(0) + sub["CSC_I"].fillna(0) - sub["MII_S"].fillna(0)) / 2.0
        is_high_risk_pd = is_pd_clin | is_early_fail | (composite_risk >= np.nanpercentile(composite_risk, 70))

        hr_sub = sub[is_high_risk_pd]
        pd_only_sub = sub[is_pd_clin] if is_pd_clin.sum() >= 5 else hr_sub
        anchors = LINEAGE_ANCHOR_TARGETS.get(sc, set())

        pair_records = []
        for idx_p, (a, b) in enumerate(pairs_300):
            pos_all = (sub[a] > 0.5) | (sub[b] > 0.5)
            pos_hr = (hr_sub[a] > 0.5) | (hr_sub[b] > 0.5)
            pos_pd = (pd_only_sub[a] > 0.5) | (pd_only_sub[b] > 0.5)
            pos_a_hr = (hr_sub[a] > 0.5).mean() * 100.0
            pos_b_hr = (hr_sub[b] > 0.5).mean() * 100.0

            cov_all_pct = float(pos_all.mean() * 100.0)
            cov_hr_pct = float(pos_hr.mean() * 100.0)
            cov_pd_pct = float(pos_pd.mean() * 100.0)
            synergy_cov_gain = float(cov_hr_pct - max(pos_a_hr, pos_b_hr))

            if pos_all.sum() >= 3:
                s_t3 = sub.loc[pos_all, "TUBB3"].dropna()
                s_t6 = sub.loc[pos_all, "TUBB6"].dropna()
                s_ab = sub.loc[pos_all, "ABCB1"].dropna()
                s_top = sub.loc[pos_all, "TOP2A"].dropna()
                s_slf = sub.loc[pos_all, "SLFN11"].dropna()
                tubb3_pos = float(s_t3.mean()) if len(s_t3) > 0 else 0.0
                tubb6_pos = float(s_t6.mean()) if len(s_t6) > 0 else 0.0
                abcb1_pos = float(s_ab.mean()) if len(s_ab) > 0 else 0.0
                top2a_pos = float(s_top.mean()) if len(s_top) > 0 else 0.0
                slfn11_pos = float(s_slf.mean()) if len(s_slf) > 0 else 0.0
                # STRICTLY ABCB1 + TUBB3 ONLY (TUBB6 removed per CCLE sign-flip audit)
                mt_evasion_pct_v2 = float(
                    ((sub.loc[pos_all, "TUBB3"].fillna(-9) > 0.5) |
                     (sub.loc[pos_all, "ABCB1"].fillna(-9) > 0.5)).mean() * 100.0
                )
            else:
                tubb3_pos = tubb6_pos = abcb1_pos = top2a_pos = slfn11_pos = 0.0
                mt_evasion_pct_v2 = 0.0

            # RECOMPUTED PRI_v2: Strictly (ABCB1 + TUBB3) / 2.0
            pri_v2 = (tubb3_pos + abcb1_pos) / 2.0
            topo1_sens_score = (top2a_pos + slfn11_pos) / 2.0

            if ("FOLH1" in (a, b) and sc == "PRAD") or (
                {"FAP", "STEAP1", "IGF1R"} & {a, b}
                and pri_v2 >= 0.12
                and sc in ("PRAD", "BLCA", "LUSC", "STAD", "PAAD", "SARC", "UVM")
            ):
                payload_class_v2 = "Radioligand (177Lu / 225Ac) or Topo-I Bystander Payload (Deruxtecan [DXd])"
                rationale_v2 = (
                    f"Stromal/osteotropic barrier with elevated ABCB1+TUBB3 resistance (PRI_v2={pri_v2:+.2f}, "
                    f"TUBB3={tubb3_pos:+.2f}, ABCB1={abcb1_pos:+.2f}; excluded TUBB6={tubb6_pos:+.2f}); cross-fire radioligand or DXd preferred"
                )
            elif pri_v2 >= 0.08 or tubb3_pos >= 0.15 or abcb1_pos >= 0.20:
                payload_class_v2 = "Topoisomerase-I Payload (Deruxtecan [DXd] / Govitecan [SN-38]) — MANDATORY MMAE SWITCH"
                rationale_v2 = (
                    f"Target+ cells co-express CCLE-validated taxane-resistance drivers TUBB3 ({tubb3_pos:+.2f} SD) "
                    f"and/or ABCB1 ({abcb1_pos:+.2f} SD) [PRI_v2={pri_v2:+.2f}; excluded TUBB6={tubb6_pos:+.2f}]; Topo-I switch recommended"
                )
            else:
                payload_class_v2 = "Auristatin/Maytansinoid (MMAE / DM4) OR Topo-I (DXd) Dual-Sensitive"
                rationale_v2 = (
                    f"Low ABCB1 ({abcb1_pos:+.2f} SD) and TUBB3 ({tubb3_pos:+.2f} SD) [PRI_v2={pri_v2:+.2f}; excluded TUBB6={tubb6_pos:+.2f}]; "
                    f"retains microtubule (MMAE/DM4) and Topo-I (DXd, TOP2A/SLFN11={topo1_sens_score:+.2f}) sensitivity"
                )

            anchor_bonus = (1.25 if a in anchors else 0.0) + (1.25 if b in anchors else 0.0)
            z_val = float(z_pairs[idx_p]) if not np.isnan(z_pairs[idx_p]) else 0.0
            synergy_score = (
                z_val
                + 0.055 * (cov_hr_pct - 50.0)
                + 0.035 * (cov_pd_pct - 50.0)
                + 0.030 * synergy_cov_gain
                + anchor_bonus
            )

            pair_records.append({
                "study": sc,
                "n_tumors": int(len(sub)),
                "endpoint": ep_label,
                "target_A": a,
                "target_B": b,
                "bispecific_pair": f"{a} x {b}",
                "bispecific_clinical_names": f"{ADC_ANTIGEN_LABELS[a]} + {ADC_ANTIGEN_LABELS[b]}",
                "z_combined_hazard": round(z_val, 3),
                "hr_combined_hazard": round(float(hr_pairs[idx_p]) if not np.isnan(hr_pairs[idx_p]) else 1.0, 3),
                "p_combined_hazard": float(p_pairs[idx_p]) if not np.isnan(p_pairs[idx_p]) else 1.0,
                "coverage_high_risk_pct": round(cov_hr_pct, 1),
                "coverage_chemo_refractory_pd_pct": round(cov_pd_pct, 1),
                "coverage_all_tumors_pct": round(cov_all_pct, 1),
                "bispecific_coverage_gain_over_monotherapy_pct": round(synergy_cov_gain, 1),
                "PRI_v2_ABCB1_TUBB3": round(float(pri_v2), 3),
                "PRI_v1_deprecated_with_TUBB6": round(float(old_map[sc]["payload_resistance_index_PRI"]), 3),
                "target_pos_TUBB3_z": round(tubb3_pos, 3),
                "target_pos_ABCB1_z": round(abcb1_pos, 3),
                "target_pos_TUBB6_z_excluded_sensitivity_note": round(tubb6_pos, 3),
                "target_pos_ABCB1_or_TUBB3_evasion_pct": round(mt_evasion_pct_v2, 1),
                "target_pos_TOP2A_SLFN11_z": round(float(topo1_sens_score), 3),
                "optimal_payload_class_v2": payload_class_v2,
                "optimal_payload_short_v2": short_payload_tag(payload_class_v2),
                "optimal_payload_short_v1_old": short_payload_tag(str(old_map[sc]["optimal_payload_class"])),
                "payload_changed_after_removing_TUBB6": short_payload_tag(payload_class_v2) != short_payload_tag(str(old_map[sc]["optimal_payload_class"])),
                "payload_switch_rationale_v2": rationale_v2,
                "trimodal_clinical_combination_v2": f"Bispecific {a}x{b} ADC ({payload_class_v2.split(' —')[0]}) + {LINEAGE_COMPANION_THERAPIES.get(sc, 'PD-1/CTLA-4 + KIF18A blockade')}",
                "clinical_synergy_score": round(float(synergy_score), 3),
            })

        pair_records.sort(key=lambda x: -x["clinical_synergy_score"])
        best = pair_records[0]
        rows_v2.append(best)
        if best["payload_changed_after_removing_TUBB6"]:
            reclassifications.append({
                "study": sc,
                "pair": best["bispecific_pair"],
                "old_PRI": best["PRI_v1_deprecated_with_TUBB6"],
                "new_PRI_v2": best["PRI_v2_ABCB1_TUBB3"],
                "TUBB3_z": best["target_pos_TUBB3_z"],
                "ABCB1_z": best["target_pos_ABCB1_z"],
                "TUBB6_z_removed": best["target_pos_TUBB6_z_excluded_sensitivity_note"],
                "old_payload": best["optimal_payload_short_v1_old"],
                "new_payload": best["optimal_payload_short_v2"],
            })

    df_v2 = pd.DataFrame(rows_v2)
    out_csv = os.path.join(RESULTS_DIR, "adc_32_cancers_abcb1_tubb3_recomputed_v2.csv")
    out_json = os.path.join(RESULTS_DIR, "adc_32_cancers_abcb1_tubb3_recomputed_v2.json")
    df_v2.to_csv(out_csv, index=False)

    counts_v2 = df_v2["optimal_payload_short_v2"].value_counts().to_dict()
    counts_v1 = df_v2["optimal_payload_short_v1_old"].value_counts().to_dict()
    summary = {
        "formula_v2": "PRI_v2 = (Z_ABCB1 + Z_TUBB3) / 2.0  [TUBB6 removed per CCLE taxane-sensitivity sign-flip FE p = 2.07e-4]",
        "n_cancers": int(len(df_v2)),
        "mean_hr_coverage_pct": round(float(df_v2["coverage_high_risk_pct"].mean()), 2),
        "mean_bispecific_gain_pct": round(float(df_v2["bispecific_coverage_gain_over_monotherapy_pct"].mean()), 2),
        "mean_ABCB1_or_TUBB3_evasion_pct": round(float(df_v2["target_pos_ABCB1_or_TUBB3_evasion_pct"].mean()), 2),
        "payload_counts_v1_deprecated": counts_v1,
        "payload_counts_v2_recomputed": counts_v2,
        "n_lineages_reclassified_after_removing_TUBB6": int(len(reclassifications)),
        "reclassified_lineages": reclassifications,
        "table_32_cancers": rows_v2,
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("=== RECOMPUTED 32-CANCER ADC MATRIX (ABCB1 + TUBB3 ONLY) ===")
    print("V1 payload counts (deprecated with TUBB6):", counts_v1)
    print("V2 payload counts (ABCB1 + TUBB3 only)   :", counts_v2)
    print(f"Reclassified lineages ({len(reclassifications)}):")
    for r in reclassifications:
        print(" ", r)
    print("\nFull 32-Cancer Table Summary:")
    for r in rows_v2:
        chg = " *CHANGED*" if r["payload_changed_after_removing_TUBB6"] else ""
        print(f"  {r['study']:8s} | {r['bispecific_pair']:16s} | HR_cov={r['coverage_high_risk_pct']:5.1f}% (+{r['bispecific_coverage_gain_over_monotherapy_pct']:4.1f}%) | "
              f"PRI_v2={r['PRI_v2_ABCB1_TUBB3']:+.2f} (old={r['PRI_v1_deprecated_with_TUBB6']:+.2f}) | "
              f"TUBB3={r['target_pos_TUBB3_z']:+.2f} ABCB1={r['target_pos_ABCB1_z']:+.2f} [TUBB6={r['target_pos_TUBB6_z_excluded_sensitivity_note']:+.2f}] | "
              f"{r['optimal_payload_short_v2']}{chg}")


if __name__ == "__main__":
    main()
