# Non-CNS Neuroendocrine Ferroptosis Addiction & TUBB3/ABCB1-Guided ADC Payload Routing (`PRI_v2`)

Reproducible multi-omic, functional-genomic, pharmacological, and single-cell perturbation analysis code accompanying the original research article:

> **Divergent neuroendocrine ferroptosis addiction and *TUBB3*/*ABCB1*-guided antibody–drug conjugate payload switching across 32 human cancers**  
> Om D. Panda  
> Rutgers Robert Wood Johnson Medical School, Rutgers, The State University of New Jersey, 675 Hoes Lane West, Piscataway, NJ 08854, USA  
> Corresponding author: `odp9@rwjms.rutgers.edu`

---

## Key Scientific Findings

1. **Mirror-Image Non-CNS Neural Plasticity Bifurcation:** Across 8,696 non-CNS TCGA carcinomas, `SRRM4`-High/`REST`-Low tumors (*n* = 766; enriched in `MESO`, `KIRP`, `CHOL`, `KICH`, `KIRC`, `OV`) hyper-express `GPX4` (*d* = +0.786, *P* = 1.19 × 10⁻³⁴) and `FTH1` with depleted `SLC7A11`/`MCL1`, whereas `L1CAM`-High/`SRRM4`-Low tumors (*n* = 403; enriched in `CESC`, `BLCA`, `LUSC`, `HNSC`) elevate `TUBB3`, `KIF18A`/`TPX2`, and `MCL1`. External validation confirms `L1CAM` mortality in CPTAC non-CNS mRNA (*n* = 538, HR = 1.214, *P* = 0.0052) while establishing a strict organ boundary in METABRIC breast cancer (*n* = 1,978, unadjusted HR = 1.043, *P* = 0.289; PAM50-adjusted HR = 0.949, *P* = 0.229; null in both ER+ and ER− subsets).
2. **Causal `DepMap 24Q4` `GPX4` Lethality & EMT/SCLC Sensitivity:** Across 651 non-neural epithelial lines, bimodal `SRRM4` activation independently predicts `GPX4` CRISPR lethality even after adjusting for lineage, canonical mesenchymal EMT (`ZEB1+VIM−CDH1`), growth rate, WGD, and `TP53` (HC3 FE *P* = 0.0394; *n* = 26 `SRRM4+` lines), while `L1CAM` is completely null across all mRNA and Gygi LC-MS/MS protein models (*P* = 0.461–0.923). Excluding SCLC leaves only 7 `SRRM4+` 2D cell lines (classical FE *P* = 2.28 × 10⁻³, HC3 *P* = 0.181), underscoring the need for non-SCLC organoid validation.
3. **Mechanistic & Pharmacological Resolution of the `TUBB3` vs. `TUBB6` Opposite-Sign Trap:** In bulk TCGA tumors, `TUBB6` tracks low DNA purity (*r* = −0.237), leukocyte infiltration (*r* = +0.322), CAF stroma (*r* = +0.356), and EMT (*r* = +0.326) with zero correlation to aneuploidy (*r* = +0.001) or proliferation (`MKI67` *r* = −0.018), and `CPTAC` LC-MS/MS `TUBB6` protein is prognostically null (*P* = 0.190 vs. `TUBB3` protein HR = 1.214, *P* = 0.0117). In Broad CCLE simultaneous lineage-FE pharmacology, `ABCB1` and `TUBB3` drive microtubule-agent resistance while `TUBB6` independently tracks taxane/vinca *sensitivity* (`Docetaxel` *P* = 4.5 × 10⁻⁴, surviving EMT + growth adjustment at *P* = 0.032). Head-to-head paired within-line `Δ(Taxane − Topo-I)` benchmarks prove purging `TUBB6` (`PRI_v2 = (Z_ABCB1 + Z_TUBB3)/2`) significantly improves payload discrimination over deprecated `PRI_v1` (`Paclitaxel−Topotecan log10IC50` Δ*r* = +0.066, bootstrap *P* = 0.020; `Docetaxel−Topotecan` Δ*r* = +0.170, bootstrap *P* < 5 × 10⁻⁴).
4. **Closed-Loop Multivariable Hardening & `PRI_v2` 32-Cancer Reclassification:** `TPX2`, `KIF18A`, `L1CAM`, `TUBB3`, and `FTH1` survive full adjustment for age, stage, aneuploidy, `MKI67`, CAF stroma, and immune infiltration (*n* = 5,445, all *P* ≤ 0.0021; `TPX2`/`KIF18A`/`L1CAM`/`TUBB3` pass 27/27 leave-one-cancer-out jackknife iterations), whereas `SCD` (*P* = 0.403) and `MCL1` (*P* = 0.086) attenuate candidly. `PRI_v2` remains strictly orthogonal to untreated prognosis (`HR = 0.997, P = 0.925`) and reclassifies 7 of 32 TCGA lineages (`TGCT`, `LGG`, `SKCM`, `SARC`, `UCS`, `OV`, `ESCA`), quantified with 1,000-iteration bootstrap 95% CIs.
5. **Calibrated `CellGemma-E4B` Hypothesis-Generating Virtual Trials:** Across 5 drugs × 4 epithelial cells (Mantel 10,000-iteration *P* < 1.0 × 10⁻⁴; paired Wilcoxon 5/5 *P* = 0.0313), `RSL3` collapses `-FTH1/-FTL/-SCD/-ERO1A/-P4HB` and induces `+BCL2L1` (`4/4` cells), `L1CAM`-High archetypes mount a 5-pillar escape (`+MT2A #1`, `+AKAP12 #3`, `+MCL1 #9`, `+EGFR #14`, `+BCL2L1 #18 [6.1×]`), and `MMAE` (`4/4 +MCL1`, Fisher *P* = 7.33 × 10⁻⁴) and `Paclitaxel` (`4/6` pooled motor surge, *P* = 6.30 × 10⁻³) induce acute escape absent under Topo-I payloads (`0/11`).

---

## Repository Structure

```text
.
├── scripts/
│   ├── audit_m2_bjc_extreme_redline.py                       # Full adversarial red-line audit (purity/MKI67/LOCO/PH, DepMap EMT/HC3, CCLE PRI_v2 vs PRI_v1, 32-cancer boot CIs)
│   ├── run_manuscript2_closed_loop_empirical_audit.py        # TCGA mirror-image archetype & DepMap GPX4 co-dependency audit
│   ├── run_manuscript2_multivariable_and_lineage_audit.py    # Non-CNS multivariable Cox & 27-lineage tropism audit
│   ├── recompute_32_cancer_adc_pri_v2.py                     # 32-cancer exploratory bispecific OR-gate & PRI_v2 (ABCB1+TUBB3) three-gate matrix
│   ├── audit6_depmap_crispr_causal.py                        # Broad DepMap 24Q4 & Broad CCLE cBioPortal/NP24 harmonization
│   ├── audit6_cptac_proteomics.py                            # CPTAC 7-cohort LC-MS/MS & mRNA proteogenomic survival audit
│   ├── audit6_metabric_replication.py                        # METABRIC primary breast cancer validation & organ-boundary audit
│   ├── cellgemma_engine.py                                   # Local two-stage CellGemma-E4B MLX + Stage-2 ExpressionDecoder runner
│   ├── run_manuscript2_deep_cellgemma_suite.py               # 36-run deep perturbation suite (4-cell replicates, TCGA VCTs, K562 epistasis)
│   ├── analyze_manuscript2_cellgemma_stats.py                # Replicate Jaccard, Fisher escape tests, and K562 epistasis aggregation
│   ├── verify_and_lock_external_provenance_and_jaccard_perm.py # 10,000-iteration Mantel label-permutation & paired Wilcoxon calibration
│   ├── build_bjc_figures_1_to_4.py                           # Standalone 300 DPI LZW TIFF & vector PDF Figures 1-4
│   └── build_bjc_supp_tables.py                              # Multi-tab Supplementary Tables S1-S4 Excel generator
├── results_summary/                                          # Locked cohort-level aggregate summary JSONs/CSVs (zero individual-level restricted data)
├── supplementary/
│   └── Supplementary_Tables_S1_to_S4.xlsx                    # Complete multi-tab Supplementary Tables S1-S4
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Public Data Accessions

- **TCGA PanCancer Atlas 2018** (cBioPortal / GDC): `*_tcga_pan_can_atlas_2018`
- **CPTAC LC-MS/MS Proteogenomics** (cBioPortal): `brca_cptac_2020`, `coad_cptac_2019`, `gbm_cptac_2021`, `luad_cptac_2020`, `lusc_cptac_2021`, `paad_cptac_2021`, `ucec_cptac_2020`
- **METABRIC** (cBioPortal): `brca_metabric`
- **Broad DepMap 24Q4 & CCLE** (Figshare DOI `10.25452/figshare.plus.27993248`; cBioPortal `ccle_broad_2019`, `ccle_broad_2025`; Broad CCLE NP24 drug profiling)
- **CellGemma-E4B** (Hugging Face, Apache 2.0): `google/cellgemma-e4b`

## License

MIT License (Copyright 2026 Om D. Panda).
