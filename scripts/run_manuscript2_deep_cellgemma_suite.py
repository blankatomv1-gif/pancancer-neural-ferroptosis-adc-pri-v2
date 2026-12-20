#!/usr/bin/env python3
"""
Manuscript 2 Deep CellGemma-E4B Perturbation & Virtual Clinical Trial Suite
===========================================================================
Executes 36 new live local CellGemma-E4B two-stage inferences on Apple Silicon
MLX GPU + official Google DeepMind Stage-2 ExpressionDecoders, paired with the
10 existing Manuscript 2 / calibration runs (46 total perturbations) to power
statistical replicate inference, structural class generalization, combinatorial
CRISPR epistasis, and TCGA patient-archetype virtual clinical trials:

  Arm A (15 runs): Multi-cell replicate robustness across 3 additional diverse
                   Tahoe epithelial single cells (cell_idx = 15, 42, 77; paired
                   with cell_idx = 0 -> N = 4 independent cells/drug) for
                   Paclitaxel, MMAE, Exatecan, SN-38, and RSL3.
  Arm B  (5 runs): Structural-class generalization & combination controls on
                   Tahoe cell_idx = 0: Docetaxel, DM1 (Mertansine), Topotecan,
                   ML210 (orthogonal GPX4i), and Navitoclax (BCL-2/BCL-xLi).
  Arm C (10 runs): Single & Dual-CRISPR mechanistic dissection on K562:
                   TUBB3 KD, TUBB6 KD, ABCB1 KD, L1CAM KD, ZEB1 KD, plus
                   GPX4+ACSL4 (rescue), GPX4+BCL2L1 (escape co-target),
                   GPX4+SCD (MUFA shield), GPX4+AIFM2 (FSP1 parallel axis),
                   and SRRM4+GPX4 (neuroendocrine splicing epistasis).
  Arm D  (6 runs): Real TCGA Patient-Archetype Conditioned Virtual Trials on
                   Tahoe cell_idx = 0 (tilt_strength = 0.35):
                   - TCGA_PAAD (Mandatory Topo-I Switch) x Paclitaxel / Exatecan
                   - TCGA_TGCT (TUBB6-reverted Dual-Sensitive) x Paclitaxel / Exatecan
                   - TCGA Non-CNS SRRM4-High/REST-Low Archetype x RSL3
                   - TCGA Non-CNS L1CAM-High/SRRM4-Low Archetype x RSL3

Saves incrementally after every run to results/manuscript2_deep_cellgemma_suite.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, ".")

import numpy as np
import pandas as pd

from cellgemma_engine import CellGemmaEngine

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
OUT_JSON = BASE_DIR / "results" / "manuscript2_deep_cellgemma_suite.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

CNS_NEURAL_STUDIES = {"GBM", "LGG", "PCPG", "SKCM", "UVM"}


def compute_tcga_non_cns_archetypes() -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """
    Computes exact empirical gene Z-score centroids from our 9,219 strictly
    non-neural TCGA solid tumors for:
      1) SRRM4-High / REST-Low Neuroendocrine-Plasticity Archetype (top 10% SRRM4 - REST)
      2) L1CAM-High / SRRM4-Low Invasive Epithelial Archetype (top 10% L1CAM with SRRM4 < median)
    """
    clin = pd.read_parquet(DATA_DIR / "tcga_pancan_clinical_master_extended.parquet", columns=["sampleId", "studyId"])
    mrna = pd.read_parquet(DATA_DIR / "tcga_pancan_master_mrna_zscores.parquet")
    clin["STUDY"] = clin["studyId"].str.replace("_tcga_pan_can_atlas_2018", "").str.upper()
    non_cns = clin[~clin["STUDY"].isin(CNS_NEURAL_STUDIES)].copy()
    merged = pd.merge(non_cns[["sampleId", "STUDY"]], mrna, on="sampleId", how="inner")
    gcols = [c for c in mrna.columns if c not in ("studyId", "patientId", "sampleId")]

    ne_score = merged["SRRM4"].astype(float) - merged["REST"].astype(float)
    q90_ne = float(ne_score.quantile(0.90))
    srrm4_med = float(merged["SRRM4"].median())
    l1_q90 = float(merged["L1CAM"].quantile(0.90))

    grp_ne = merged[ne_score >= q90_ne]
    grp_l1 = merged[(merged["L1CAM"] >= l1_q90) & (merged["SRRM4"] <= srrm4_med)]

    cent_ne = {
        str(k).upper(): round(float(v), 4)
        for k, v in grp_ne[gcols].clip(-3.0, 3.0).median(axis=0).items()
        if np.isfinite(v)
    }
    cent_l1 = {
        str(k).upper(): round(float(v), 4)
        for k, v in grp_l1[gcols].clip(-3.0, 3.0).median(axis=0).items()
        if np.isfinite(v)
    }
    meta = {
        "n_non_cns_total": int(len(merged)),
        "n_srrm4_high_rest_low": int(len(grp_ne)),
        "n_l1cam_high_srrm4_low": int(len(grp_l1)),
        "srrm4_high_key_markers": {
            g: cent_ne.get(g) for g in ["SRRM4", "REST", "SYP", "INSM1", "CHGA", "L1CAM", "GPX4", "ACSL4", "SCD", "FTH1", "TUBB3", "TUBB6", "ABCB1"]
        },
        "l1cam_high_key_markers": {
            g: cent_l1.get(g) for g in ["SRRM4", "REST", "SYP", "INSM1", "CHGA", "L1CAM", "GPX4", "ACSL4", "SCD", "FTH1", "TUBB3", "TUBB6", "ABCB1"]
        },
    }
    return cent_ne, cent_l1, meta


def main() -> None:
    cent_ne, cent_l1, archetype_meta = compute_tcga_non_cns_archetypes()
    print("[TCGA Archetypes Computed]", json.dumps(archetype_meta, indent=2), flush=True)

    # Load any existing completed runs for safe resume
    existing_by_id: dict[str, dict[str, Any]] = {}
    if OUT_JSON.exists():
        try:
            prev = json.load(open(OUT_JSON, encoding="utf-8"))
            for item in prev.get("experiments", []):
                existing_by_id[item["id"]] = item
            print(f"[Resume] Loaded {len(existing_by_id)} completed runs from {OUT_JSON}", flush=True)
        except Exception:
            pass

    experiments: list[dict[str, Any]] = []

    # ARM A: Replicate Single-Cell Robustness (3 new diverse Tahoe cells x 5 core drugs = 15 runs)
    for drug_name, conc in [
        ("Paclitaxel", 0.5),
        ("MMAE", 0.05),
        ("Exatecan", 0.5),
        ("SN-38", 0.5),
        ("RSL3", 0.5),
    ]:
        for cidx, seed in [(15, 101), (42, 202), (77, 303)]:
            experiments.append({
                "id": f"rep_{drug_name.lower().replace('-', '')}_cell{cidx}",
                "arm": "ArmA_Replicate_Robustness",
                "dataset": "tahoe",
                "kind": "drug",
                "name": drug_name,
                "concentration_um": conc,
                "cell_idx": cidx,
                "seed": seed,
                "hypothesis": f"Replicate cell_idx={cidx} stability test for {drug_name}",
            })

    # ARM B: Structural-Class Generalization & Orthogonal Combination Controls (5 runs)
    experiments.extend([
        {
            "id": "class_docetaxel_cell0",
            "arm": "ArmB_Class_Generalization",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Docetaxel",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Second taxane control testing mitotic-motor adaptive surge reproducibility",
        },
        {
            "id": "class_dm1_mertansine_cell0",
            "arm": "ArmB_Class_Generalization",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "DM1",
            "concentration_um": 0.05,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Maytansinoid ADC payload (Mertansine) completing Auristatin/Maytansinoid/Topo-I triad",
        },
        {
            "id": "class_topotecan_cell0",
            "arm": "ArmB_Class_Generalization",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Topotecan",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Third Topo-I inhibitor matching CCLE paired Paclitaxel-Topotecan pharmacology",
        },
        {
            "id": "class_ml210_gpx4i_cell0",
            "arm": "ArmB_Class_Generalization",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "ML210",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Structurally orthogonal nitroisoxazole GPX4i validating -FTH1/-SCD/+BCL2L1",
        },
        {
            "id": "class_navitoclax_bclxli_cell0",
            "arm": "ArmB_Class_Generalization",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Navitoclax",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "BCL-2/BCL-xL BH3-mimetic probing orthogonality to RSL3 adaptive +BCL2L1 escape",
        },
    ])

    # ARM C: Mechanistic Genetic & Combinatorial Dual-CRISPR Epistasis (10 runs)
    experiments.extend([
        {
            "id": "crispr_tubb3_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "crispr",
            "name": "TUBB3 KD",
            "genes_target": ["TUBB3"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct genetic footprint of neuronal beta-III tubulin (PRI_v2 resistance driver)",
        },
        {
            "id": "crispr_tubb6_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "crispr",
            "name": "TUBB6 KD",
            "genes_target": ["TUBB6"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct genetic contrast vs TUBB3 KD explaining opposite CCLE taxane sensitivity",
        },
        {
            "id": "crispr_abcb1_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "crispr",
            "name": "ABCB1 KD",
            "genes_target": ["ABCB1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "MDR1 efflux transporter knockdown baseline",
        },
        {
            "id": "crispr_l1cam_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "crispr",
            "name": "L1CAM KD",
            "genes_target": ["L1CAM"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct transcriptional contrast vs SRRM4 KD / REST KD (GPX4-independent arm)",
        },
        {
            "id": "crispr_zeb1_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "crispr",
            "name": "ZEB1 KD",
            "genes_target": ["ZEB1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Mesenchymal EMT positive benchmark for GPX4-ferroptosis axis",
        },
        {
            "id": "dual_gpx4_acsl4_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "GPX4 + ACSL4 Dual KD",
            "genes_target": ["GPX4", "ACSL4"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Canonical ferroptosis genetic rescue (ACSL4 co-ablation buffering GPX4 loss)",
        },
        {
            "id": "dual_gpx4_bcl2l1_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "GPX4 + BCL2L1 Dual KD",
            "genes_target": ["GPX4", "BCL2L1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Co-targeting RSL3-induced adaptive BCL2L1 escape alongside GPX4",
        },
        {
            "id": "dual_gpx4_scd_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "GPX4 + SCD Dual KD",
            "genes_target": ["GPX4", "SCD"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Dual ablation of GPX4 and MUFA ferroptosis shield SCD",
        },
        {
            "id": "dual_gpx4_aifm2_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "GPX4 + AIFM2 Dual KD",
            "genes_target": ["GPX4", "AIFM2"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Parallel FSP1/CoQ10 + GPX4 dual ferroptosis defense collapse",
        },
        {
            "id": "dual_srrm4_gpx4_kd",
            "arm": "ArmC_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "SRRM4 + GPX4 Dual KD",
            "genes_target": ["SRRM4", "GPX4"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Epistatic interaction between neuroendocrine splicing switch SRRM4 and GPX4",
        },
    ])

    # ARM D: TCGA Patient-Archetype Conditioned Virtual Clinical Trials (6 runs)
    experiments.extend([
        {
            "id": "vct_tcga_paad_paclitaxel",
            "arm": "ArmD_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Paclitaxel",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "tcga_cancer": "PAAD",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "TCGA PAAD (TUBB3=+0.33, Mandatory Topo-I Switch) response to Paclitaxel",
        },
        {
            "id": "vct_tcga_paad_exatecan",
            "arm": "ArmD_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Exatecan",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "tcga_cancer": "PAAD",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "TCGA PAAD (TUBB3=+0.33, Mandatory Topo-I Switch) response to Exatecan/DXd",
        },
        {
            "id": "vct_tcga_tgct_paclitaxel",
            "arm": "ArmD_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Paclitaxel",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "tcga_cancer": "TGCT",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "TCGA TGCT (PRI_v2=-0.30, TUBB6=+0.43 Reverted Dual-Sensitive) response to Paclitaxel",
        },
        {
            "id": "vct_tcga_tgct_exatecan",
            "arm": "ArmD_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Exatecan",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "tcga_cancer": "TGCT",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "TCGA TGCT (PRI_v2=-0.30, TUBB6=+0.43 Reverted Dual-Sensitive) response to Exatecan/DXd",
        },
        {
            "id": "vct_tcga_srrm4_high_rsl3",
            "arm": "ArmD_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "RSL3",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": cent_ne,
            "custom_profile_label": "TCGA_NonCNS_SRRM4High_RESTLow",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "Real TCGA 9,219 non-CNS SRRM4-High/REST-Low patient archetype treated with RSL3",
        },
        {
            "id": "vct_tcga_l1cam_high_rsl3",
            "arm": "ArmD_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "RSL3",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": cent_l1,
            "custom_profile_label": "TCGA_NonCNS_L1CAMHigh_SRRM4Low",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "Real TCGA 9,219 non-CNS L1CAM-High/SRRM4-Low patient archetype treated with RSL3",
        },
    ])

    engine = CellGemmaEngine()
    engine.ensure_model()

    results_list: list[dict[str, Any]] = []
    t_suite_start = time.time()

    for idx, spec in enumerate(experiments, 1):
        eid = spec["id"]
        if eid in existing_by_id:
            print(f"[{idx:02d}/{len(experiments)}] SKIP (cached): {eid}", flush=True)
            results_list.append(existing_by_id[eid])
            continue

        print(f"[{idx:02d}/{len(experiments)}] Running {eid} ({spec['arm']}) ...", flush=True)
        res = engine.predict(
            dataset=spec["dataset"],
            kind=spec["kind"],
            name=spec["name"],
            concentration_um=spec.get("concentration_um", 0.5),
            genes_target=spec.get("genes_target"),
            cell_idx=spec.get("cell_idx", 0),
            tcga_cancer=spec.get("tcga_cancer"),
            custom_zscores=spec.get("custom_zscores"),
            custom_profile_label=spec.get("custom_profile_label"),
            tilt_strength=spec.get("tilt_strength", 0.35),
            temperature=0.7,
            max_new_tokens=384,
            seed=spec.get("seed", 42),
        )
        res["id"] = eid
        res["arm"] = spec["arm"]
        res["hypothesis"] = spec["hypothesis"]
        results_list.append(res)
        existing_by_id[eid] = res

        gs = res["generation_stats"]
        print(
            f"   -> {gs['elapsed_seconds']}s ({gs['tokens_per_sec']} t/s) | "
            f"S1 +{res['stage1_counts']['n_up']}/-{res['stage1_counts']['n_down']} | "
            f"Up: {res['stage1_top_up'][:5]} | Dn: {res['stage1_top_down'][:5]}",
            flush=True,
        )

        # Checkpoint save after every single run
        payload = {
            "suite_name": "Manuscript 2 Deep CellGemma-E4B Perturbation & Virtual Clinical Trial Suite",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backend": engine.backend,
            "model_id": engine.mlx_model_id if engine.backend == "mlx" else engine.hf_model_id,
            "decoders_repo": "google/cellgemma-e4b",
            "tcga_archetype_metadata": archetype_meta,
            "completed_experiments": len(results_list),
            "planned_experiments": len(experiments),
            "total_elapsed_seconds": round(time.time() - t_suite_start, 2),
            "experiments": results_list,
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print(
        f"\n[DONE] All {len(results_list)}/{len(experiments)} Manuscript 2 Deep CellGemma runs saved to {OUT_JSON} "
        f"in {time.time() - t_suite_start:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
