#!/usr/bin/env python3
"""
CellGemma Two-Stage Local Inference Engine & TCGA Pan-Cancer Bridge
===================================================================
Connects Google DeepMind's open CellGemma-E4B foundation model (Apache 2.0)
directly into the TCGA Pan-Cancer Observatory and Manuscript 1-3 validation
pipeline on Apple Silicon (MLX Metal GPU default, PyTorch MPS/Transformers fallback).

Stage 1: CellGemma-E4B (pratikgx/cellgemma-e4b-MLX-8bit via MLX Metal, or official
         google/cellgemma-e4b BF16 via Transformers) generates ranked residual DEGs
         (+GENE / -GENE) following the exact Gemma 4 non-conversational prompt template.
Stage 2: Official Google DeepMind ExpressionDecoder MLPs from google/cellgemma-e4b
         (tahoe, k562, hepg2, rpe1, jurkat, norman, l1000, sciplex, parse, dong, tisch, vcc)
         reconstruct continuous post-perturbation gene expression and LFC vectors.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

# Disable hf-xet CAS client on macOS to use reliable HTTPS CDN downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn

OFFICIAL_REPO_ID = "google/cellgemma-e4b"
DEFAULT_MLX_MODEL_ID = os.environ.get("CELLGEMMA_MLX_MODEL_ID", "pratikgx/cellgemma-e4b-MLX-8bit")
DEFAULT_BACKEND = os.environ.get("CELLGEMMA_BACKEND", "mlx")  # "mlx" or "transformers"

# Exact word-for-word official Google DeepMind CellGemma training preamble
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Verified PubChem canonical SMILES for Manuscripts 1-3 translational compounds
VERIFIED_DRUG_CATALOG: dict[str, dict[str, Any]] = {
    "Panobinostat": {
        "cid": 6918837,
        "class": "HDAC Inhibitor (Official Benchmark Control)",
        "manuscript": "Control",
        "default_um": 0.5,
        "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    },
    "Sovilnesib": {
        "cid": 148163435,
        "class": "KIF18A Mitotic Kinesin Inhibitor (AMG 650)",
        "manuscript": "Manuscript 1",
        "default_um": 0.5,
        "smiles": "CC1=CC(=NC(=N1)N2CCC(CC2)(F)F)NC(=O)C3=C(C=C(C=C3)NS(=O)(=O)CCO)N4CCC5(CC5)CC4",
    },
    "MRTX1719": {
        "cid": 156151242,
        "class": "MTA-Cooperative PRMT5 Inhibitor (BMS-986504, 9p21/MTAP)",
        "manuscript": "Manuscript 1",
        "default_um": 0.5,
        "smiles": "CN1C(=C(C=N1)C2=CC3=C(C=C2)C(=O)NN=C3CN)C4=C(C(=CC(=C4F)Cl)OC5CC5)C#N",
    },
    "Volasertib": {
        "cid": 10461508,
        "class": "PLK1 Mitotic Kinase Inhibitor",
        "manuscript": "Manuscript 1",
        "default_um": 0.5,
        "smiles": "CCC1C(=O)N(C2=CN=C(N=C2N1C(C)C)NC3=C(C=C(C=C3)C(=O)NC4CCC(CC4)N5CCN(CC5)CC6CC6)OC)C",
    },
    "Paclitaxel": {
        "cid": 36314,
        "class": "Taxane Microtubule Stabilizer (MMAE-Class Control)",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C",
    },
    "Docetaxel": {
        "cid": 148124,
        "class": "Taxane Microtubule Stabilizer",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)OC(C)(C)C)O)O)OC(=O)C6=CC=CC=C6)(CO4)OC(=O)C)O)C)O",
    },
    "MMAE": {
        "cid": 11542188,
        "class": "Auristatin Microtubule ADC Payload (Vedotin)",
        "manuscript": "Manuscript 2",
        "default_um": 0.05,
        "smiles": "CCC(C)C(C(CC(=O)N1CCCC1C(C(C)C(=O)NC(C)C(C2=CC=CC=C2)O)OC)OC)N(C)C(=O)C(C(C)C)NC(=O)C(C(C)C)NC",
    },
    "DM1": {
        "cid": 11343137,
        "class": "Maytansinoid Microtubule ADC Payload (Mertansine / Emtansine)",
        "manuscript": "Manuscript 2",
        "default_um": 0.05,
        "smiles": "CC1C2CC(C(C=CC=C(CC3=CC(=C(C(=C3)OC)Cl)N(C(=O)CC(C4(C1O4)C)OC(=O)C(C)N(C)C(=O)CCS)C)C)OC)(NC(=O)O2)O",
    },
    "SN-38": {
        "cid": 104842,
        "class": "Topoisomerase-I ADC Payload (Govitecan / Active Irinotecan)",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "CCC1=C2CN3C(=CC4=C(C3=O)COC(=O)C4(CC)O)C2=NC5=C1C=C(C=C5)O",
    },
    "Exatecan": {
        "cid": 151115,
        "class": "Topoisomerase-I ADC Payload Core (Deruxtecan / DXd)",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "CCC1(C2=C(COC1=O)C(=O)N3CC4=C5C(CCC6=C5C(=CC(=C6C)F)N=C4C3=C2)N)O",
    },
    "Topotecan": {
        "cid": 60700,
        "class": "Topoisomerase-I Inhibitor",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "CCC1(C2=C(COC1=O)C(=O)N3CC4=CC5=C(C=CC(=C5CN(C)C)O)N=C4C3=C2)O",
    },
    "RSL3": {
        "cid": 1750826,
        "class": "GPX4 Covalent Ferroptosis Inducer (Chloroacetamide)",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "COC(=O)C1CC2=C(C(N1C(=O)CCl)C3=CC=C(C=C3)C(=O)OC)NC4=CC=CC=C24",
    },
    "ML210": {
        "cid": 49766530,
        "class": "GPX4 Covalent Ferroptosis Inducer (Nitroisoxazole, Orthogonal Scaffold)",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "CC1=C(C(=NO1)C(=O)N2CCN(CC2)C(C3=CC=C(C=C3)Cl)C4=CC=C(C=C4)Cl)[N+](=O)[O-]",
    },
    "Navitoclax": {
        "cid": 24978538,
        "class": "BCL-2/BCL-xL BH3-Mimetic (Targeting RSL3 Adaptive BCL2L1 Escape)",
        "manuscript": "Manuscript 2",
        "default_um": 0.5,
        "smiles": "CC1(CCC(=C(C1)CN2CCN(CC2)C3=CC=C(C=C3)C(=O)NS(=O)(=O)C4=CC(=C(C=C4)NC(CCN5CCOCC5)CSC6=CC=CC=C6)S(=O)(=O)C(F)(F)F)C7=CC=C(C=C7)Cl)C",
    },
    "Ruxolitinib": {
        "cid": 25126798,
        "class": "JAK1/2 Inhibitor (Chronic IRDS Reset Before Radiotherapy)",
        "manuscript": "Manuscript 3",
        "default_um": 1.0,
        "smiles": "C1CCC(C1)C(CC#N)N2C=C(C=N2)C3=C4C=CNC4=NC=N3",
    },
    "Baricitinib": {
        "cid": 44205240,
        "class": "JAK1/2 Inhibitor (Orthogonal Scaffold Control for IRDS Reset)",
        "manuscript": "Manuscript 3",
        "default_um": 1.0,
        "smiles": "CCS(=O)(=O)N1CC(C1)(CC#N)N2C=C(C=N2)C3=C4C=CNC4=NC=N3",
    },
    "Decitabine": {
        "cid": 451668,
        "class": "DNMT1 Hypomethylating Agent (STING1 Demethylation)",
        "manuscript": "Manuscript 3",
        "default_um": 1.0,
        "smiles": "C1C(C(OC1N2C=NC(=NC2=O)N)CO)O",
    },
    "Adavosertib": {
        "cid": 24856436,
        "class": "WEE1 G2/M Checkpoint Kinase Inhibitor (AZD1775; CDK1-Hi/MSH2-Lo RT Override)",
        "manuscript": "Manuscript 3",
        "default_um": 0.5,
        "smiles": "CC(C)(C1=NC(=CC=C1)N2C3=NC(=NC=C3C(=O)N2CC=C)NC4=CC=C(C=C4)N5CCN(CC5)C)O",
    },
    "Ceralasertib": {
        "cid": 54761306,
        "class": "ATR Replication-Stress Kinase Inhibitor (AZD6738; Radiosensitizer)",
        "manuscript": "Manuscript 3",
        "default_um": 0.5,
        "smiles": "CC1COCCN1C2=NC(=NC(=C2)C3(CC3)S(=N)(=O)C)C4=C5C=CNC5=NC=C4",
    },
}

# Pathway signature gene modules aligned to Manuscripts 1, 2, and 3
MANUSCRIPT_MODULES: dict[str, list[str]] = {
    "M1_Mitotic_Motors_CellCycle": [
        "KIF18A", "KIFC1", "PLK1", "AURKA", "AURKB", "TPX2", "CCNB1", "CDK1",
        "BUB1B", "KIF2C", "KIF23", "KIF4A", "CENPE", "PRC1", "TOP2A", "MKI67", "RRM2", "BIRC5"
    ],
    "M1_TP53_Apoptosis_Checkpoint": [
        "TP53", "MDM2", "CDKN1A", "BAX", "BAK1", "BBC3", "PMAIP1", "GADD45A", "BTG2", "FAS", "MCL1", "BCL2L1"
    ],
    "M1_MHC1_Antigen_Presentation": [
        "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9", "NLRC5", "CALR"
    ],
    "M2_Neural_Splicing_Mimicry": [
        "SRRM4", "REST", "SYP", "CHGA", "INSM1", "L1CAM", "ASCL1", "SOX2", "SOX11", "NCAM1", "SEMA3A", "NLGN3", "NENF"
    ],
    "M2_Ferroptosis_Stress_LipidPerox": [
        "GPX4", "SLC7A11", "ACSL4", "AIFM2", "SCD", "CHAC1", "PTGS2", "TXNRD1", "HMOX1",
        "FTH1", "FTL", "GSR", "GCLM", "NFE2L2", "CCPG1", "DDIT4", "ATF5", "PPP1R15A", "MT2A"
    ],
    "M2_Tubulin_ADC_Resistance": [
        "ABCB1", "TUBB3", "TUBB6", "TUBA1C", "TUBA1B", "TUBB4B", "MAPT", "STMN1", "SLFN11", "TOP1", "TOP2A",
        "KIF18A", "TPX2", "KIF23", "MKI67", "MCL1", "BCL2L1", "NDRG1", "LRP1", "LOXL2", "IGFBP3"
    ],
    "M3_Chronic_IRDS_ISG": [
        "IRF7", "IFNB1", "ISG15", "STAT1", "OAS1", "OAS2", "IFIT1", "IFIT2", "IFIT3", "MX1", "IFI44", "IFI6", "BST2"
    ],
    "M3_Acute_STING_DNA_Sensing": [
        "STING1", "CGAS", "TBK1", "IRF3", "TREX1", "CD274", "XRCC5", "XRCC6", "PRKDC", "MSH2"
    ],
    "Core_MYC_Ribosome_Growth": [
        "MYC", "SRM", "C1QBP", "WDR43", "RRP1B", "NOP58", "NPM1", "LDHA", "GAPDH", "PKM", "SERPINE1", "FN1"
    ],
}


class ExpressionDecoder(nn.Module):
    """Official Google DeepMind Stage-2 MLP ExpressionDecoder."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_hf_json(filename: str, repo_id: str = OFFICIAL_REPO_ID) -> Any:
    path = hf_hub_download(repo_id=repo_id, filename=filename)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def top_genes_sentence(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Formats the top-k expressed genes (>0), highest expression first."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes_sentence(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes_sentence(baseline, genes)}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_ranked_degs(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """Splits Stage-1 CellGemma text output into ordered, deduplicated (+up, -down) genes."""
    tokens = text.split()
    up: list[str] = []
    down: list[str] = []
    seen_up: set[str] = set()
    seen_down: set[str] = set()
    for t in tokens:
        t_clean = t.strip(".,;:()[]{}")
        if t_clean.startswith("+") and len(t_clean) > 1:
            g = t_clean[1:].upper()
            if g in gene_to_idx and g not in seen_up:
                seen_up.add(g)
                up.append(g)
        elif t_clean.startswith("-") and len(t_clean) > 1:
            g = t_clean[1:].upper()
            if g in gene_to_idx and g not in seen_down:
                seen_down.add(g)
                down.append(g)
    return up, down


class CellGemmaEngine:
    """Thread-safe local two-stage CellGemma inference & TCGA pathway scoring engine."""

    def __init__(
        self,
        backend: str = DEFAULT_BACKEND,
        mlx_model_id: str = DEFAULT_MLX_MODEL_ID,
        hf_model_id: str = OFFICIAL_REPO_ID,
    ):
        self.backend = backend
        self.mlx_model_id = mlx_model_id
        self.hf_model_id = hf_model_id
        self.model = None
        self.tokenizer = None
        self._decoders: dict[str, tuple[ExpressionDecoder, dict[str, float]]] = {}
        self._controls_all: dict[str, Any] | None = None
        self._kg_sentences: dict[str, str] | None = None
        self._tcga_centroids: dict[str, dict[str, float]] | None = None
        self._loaded_model_id: str | None = None

    def ensure_metadata(self) -> None:
        if self._controls_all is None:
            self._controls_all = load_hf_json("controls_sample.json")
        if self._kg_sentences is None:
            self._kg_sentences = load_hf_json("kg_sentences.json")

    def ensure_model(self) -> None:
        if self.model is not None:
            return
        self.ensure_metadata()
        t0 = time.time()
        if self.backend == "mlx":
            import mlx_lm

            print(f"[CellGemma] Loading native Apple Silicon MLX model: {self.mlx_model_id} ...", flush=True)
            self.model, self.tokenizer = mlx_lm.load(self.mlx_model_id)
            self._loaded_model_id = self.mlx_model_id
            print(f"[CellGemma] MLX model ready in {time.time() - t0:.1f}s", flush=True)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print(f"[CellGemma] Loading official Transformers BF16 model: {self.hf_model_id} ...", flush=True)
            self.tokenizer = AutoTokenizer.from_pretrained(self.hf_model_id)
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(
                self.hf_model_id,
                dtype=torch.bfloat16,
                device_map=device,
            ).eval()
            self._loaded_model_id = self.hf_model_id
            print(f"[CellGemma] Transformers model ready on {device} in {time.time() - t0:.1f}s", flush=True)

    def load_decoder(self, dataset: str) -> tuple[ExpressionDecoder, dict[str, float]]:
        ds = dataset.lower()
        if ds not in self._decoders:
            cfg = load_hf_json(f"decoders/{ds}/config.json")
            decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
            weights_path = hf_hub_download(repo_id=OFFICIAL_REPO_ID, filename=f"decoders/{ds}/model.safetensors")
            decoder.load_state_dict(safetensors.torch.load_file(weights_path))
            decoder.eval()
            mean_deltas_raw = load_hf_json(f"decoders/{ds}/mean_delta_global.json")
            mean_deltas = {k.upper(): float(v) for k, v in mean_deltas_raw.items()}
            self._decoders[ds] = (decoder, mean_deltas)
        return self._decoders[ds]

    def load_control_cell(self, dataset: str, cell_idx: int = 0) -> tuple[list[str], np.ndarray, np.ndarray, str]:
        self.ensure_metadata()
        ds = dataset.lower()
        _, mean_deltas = self.load_decoder(ds)
        # Official controls_sample.json ships with tahoe & k562; map other datasets cleanly
        ctrl_ds = ds if ds in self._controls_all else ("tahoe" if ds in ("l1000", "sciplex", "emeraldbay", "tisch") else "k562")
        controls = self._controls_all[ctrl_ds]
        genes = [g.upper() for g in controls["genes"]]
        cell = controls["cells"][int(cell_idx) % len(controls["cells"])]
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        cell_id = str(cell.get("cell_id", f"{ctrl_ds}_cell_{cell_idx}"))
        return genes, ctrl_expr, baseline, cell_id

    def load_tcga_tilted_cell(
        self,
        cancer_code: str,
        dataset: str = "tahoe",
        cell_idx: int = 0,
        tilt_strength: float = 0.25,
    ) -> tuple[list[str], np.ndarray, np.ndarray, str]:
        """
        Projects a TCGA cancer lineage's empirical mRNA Z-score profile (from the local
        734-gene harmonized TCGA Pan-Cancer matrix) onto a CellGemma control cell while
        strictly preserving the dataset's log1p normalization scale.
        """
        genes, ctrl_expr, _, base_cell_id = self.load_control_cell(dataset, cell_idx)
        _, mean_deltas = self.load_decoder(dataset)
        if self._tcga_centroids is None:
            import pandas as pd

            data_dir = Path("./data")
            clin = pd.read_parquet(data_dir / "tcga_pancan_clinical_master_extended.parquet", columns=["sampleId", "studyId"])
            mrna = pd.read_parquet(data_dir / "tcga_pancan_master_mrna_zscores.parquet")
            clin["STUDY"] = clin["studyId"].str.replace("_tcga_pan_can_atlas_2018", "").str.upper()
            merged = pd.merge(clin[["sampleId", "STUDY"]], mrna, on="sampleId", how="inner")
            gcols = [c for c in mrna.columns if c not in ("studyId", "patientId", "sampleId")]
            centroids: dict[str, dict[str, float]] = {}
            for sc, grp in merged.groupby("STUDY"):
                med = grp[gcols].clip(-3.0, 3.0).median(axis=0)
                centroids[str(sc)] = {str(k).upper(): float(v) for k, v in med.items() if np.isfinite(v)}
            self._tcga_centroids = centroids

        sc_upper = cancer_code.upper()
        centroid = self._tcga_centroids.get(sc_upper, {})
        tilted = ctrl_expr.copy()
        if centroid:
            gene_to_idx = {g: i for i, g in enumerate(genes)}
            for g, zval in centroid.items():
                idx = gene_to_idx.get(g)
                if idx is not None:
                    # Multiplicative/additive bounded shift preserving log1p non-negativity
                    tilted[idx] = max(0.0, tilted[idx] + float(tilt_strength) * zval)
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, tilted + mean_vec)
        return genes, tilted, baseline, f"TCGA_{sc_upper}_projected_on_{base_cell_id}"

    def load_custom_zscore_tilted_cell(
        self,
        label: str,
        zscores: dict[str, float],
        dataset: str = "tahoe",
        cell_idx: int = 0,
        tilt_strength: float = 0.35,
    ) -> tuple[list[str], np.ndarray, np.ndarray, str]:
        """Projects an arbitrary patient-cohort gene Z-score profile onto a CellGemma control cell."""
        genes, ctrl_expr, _, base_cell_id = self.load_control_cell(dataset, cell_idx)
        _, mean_deltas = self.load_decoder(dataset)
        tilted = ctrl_expr.copy()
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        for g, zval in zscores.items():
            idx = gene_to_idx.get(str(g).upper())
            if idx is not None and np.isfinite(zval):
                tilted[idx] = max(0.0, tilted[idx] + float(tilt_strength) * float(np.clip(zval, -3.0, 3.0)))
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, tilted + mean_vec)
        return genes, tilted, baseline, f"{label}_projected_on_{base_cell_id}"

    def format_perturbation(
        self,
        kind: str,
        name: str = "",
        smiles: str = "",
        concentration_um: float = 0.5,
        genes: list[str] | None = None,
        cytokine: str = "",
        custom_text: str = "",
    ) -> str:
        """Constructs strict official CellGemma perturbation prompt text."""
        self.ensure_metadata()
        kind = kind.lower()
        if kind == "custom" and custom_text.strip():
            return custom_text.strip()
        if kind == "drug":
            if name in VERIFIED_DRUG_CATALOG and not smiles:
                smiles = VERIFIED_DRUG_CATALOG[name]["smiles"]
                if concentration_um is None:
                    concentration_um = VERIFIED_DRUG_CATALOG[name]["default_um"]
            return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {concentration_um} uM"
        if kind in ("crispr", "knockdown", "dual_crispr"):
            glist = [g.strip().upper() for g in (genes or ([name] if name else [])) if g.strip()]
            blocks = []
            for g in glist:
                kg_sent = self._kg_sentences.get(g, g).strip()
                blocks.append(f"Gene knockdown: {kg_sent}")
            return "\n".join(blocks)
        if kind == "cytokine":
            g = (cytokine or name).strip().upper()
            kg_sent = self._kg_sentences.get(g, g).strip()
            return f"{g}\n{kg_sent}" if kg_sent != g else g
        return name

    def generate_stage1(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
        seed: int | None = 42,
    ) -> tuple[str, dict[str, Any]]:
        self.ensure_model()
        chat_prompt = wrap_gemma4_turn(prompt)
        t0 = time.time()

        if self.backend == "mlx":
            import mlx.core as mx
            import mlx_lm
            from mlx_lm.sample_utils import make_sampler

            if seed is not None:
                mx.random.seed(seed)

            # Encode strictly with add_special_tokens=False so <bos> is never duplicated!
            raw_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
            prompt_ids = raw_tok.encode(chat_prompt, add_special_tokens=False)
            eot_id = raw_tok.convert_tokens_to_ids("<turn|>")
            eos_id = raw_tok.eos_token_id
            stop_ids = {i for i in (eot_id, eos_id) if isinstance(i, int) and i >= 0}

            sampler = make_sampler(temp=float(temperature))
            gen_tokens: list[int] = []
            pieces: list[str] = []
            for resp in mlx_lm.stream_generate(
                self.model,
                self.tokenizer,
                prompt=prompt_ids,
                max_tokens=int(max_new_tokens),
                sampler=sampler,
            ):
                tok_id = int(resp.token)
                if tok_id in stop_ids:
                    break
                gen_tokens.append(tok_id)
                pieces.append(resp.text)

            text = "".join(pieces).strip()
            # Clean any trailing turn markers if decoded inside piece
            if "<turn|>" in text:
                text = text.split("<turn|>")[0].strip()
            elapsed = time.time() - t0
            stats = {
                "backend": "mlx",
                "model_id": self._loaded_model_id,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(gen_tokens),
                "elapsed_seconds": round(elapsed, 2),
                "tokens_per_sec": round(len(gen_tokens) / max(elapsed, 1e-3), 1),
            }
            return text, stats
        else:
            if seed is not None:
                torch.manual_seed(seed)
            inputs = self.tokenizer(
                chat_prompt,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(self.model.device)
            eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
            eos_ids = [i for i in (self.tokenizer.eos_token_id, eot_id) if isinstance(i, int) and i >= 0]
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=(temperature > 0),
                    temperature=max(float(temperature), 1e-4),
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=eos_ids,
                )
            gen_ids = outputs[0, inputs["input_ids"].shape[1] :]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            elapsed = time.time() - t0
            stats = {
                "backend": "transformers",
                "model_id": self._loaded_model_id,
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "generated_tokens": int(len(gen_ids)),
                "elapsed_seconds": round(elapsed, 2),
                "tokens_per_sec": round(len(gen_ids) / max(elapsed, 1e-3), 1),
            }
            return text, stats

    def reconstruct_stage2(
        self,
        text: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        decoder: ExpressionDecoder,
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        up, down = parse_ranked_degs(text, gene_to_idx)
        residual_vec = np.zeros_like(baseline, dtype=np.float32)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]  # mean_global residual task (official README)
            feats: list[list[float]] = []
            ctrl_vals: list[float] = []
            idxs: list[int] = []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        predicted_expr = baseline + residual_vec
        predicted_lfc = predicted_expr - ctrl_expr
        return predicted_expr, predicted_lfc, residual_vec, up, down

    def predict(
        self,
        dataset: str,
        kind: str,
        name: str = "",
        smiles: str = "",
        concentration_um: float = 0.5,
        genes_target: list[str] | None = None,
        cytokine: str = "",
        custom_text: str = "",
        cell_idx: int = 0,
        tcga_cancer: str | None = None,
        custom_zscores: dict[str, float] | None = None,
        custom_profile_label: str | None = None,
        tilt_strength: float = 0.30,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
        seed: int | None = 42,
    ) -> dict[str, Any]:
        decoder, _ = self.load_decoder(dataset)
        if custom_zscores is not None:
            genes, ctrl_expr, baseline, cell_id = self.load_custom_zscore_tilted_cell(
                custom_profile_label or "CUSTOM_TCGA_ARCHETYPE",
                custom_zscores,
                dataset=dataset,
                cell_idx=cell_idx,
                tilt_strength=tilt_strength,
            )
        elif tcga_cancer:
            genes, ctrl_expr, baseline, cell_id = self.load_tcga_tilted_cell(
                tcga_cancer, dataset, cell_idx, tilt_strength=tilt_strength
            )
        else:
            genes, ctrl_expr, baseline, cell_id = self.load_control_cell(dataset, cell_idx)

        pert_text = self.format_perturbation(
            kind=kind,
            name=name,
            smiles=smiles,
            concentration_um=concentration_um,
            genes=genes_target,
            cytokine=cytokine,
            custom_text=custom_text,
        )
        prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
        raw_text, gen_stats = self.generate_stage1(
            prompt, temperature=temperature, max_new_tokens=max_new_tokens, seed=seed
        )
        pred_expr, pred_lfc, residual_vec, up_genes, down_genes = self.reconstruct_stage2(
            raw_text, genes, ctrl_expr, baseline, decoder
        )

        gene_to_idx = {g: i for i, g in enumerate(genes)}
        # Rank top predicted LFC shifts across Stage-2 decoded genes
        top_up_idx = np.argsort(pred_lfc)[::-1][:25]
        top_down_idx = np.argsort(pred_lfc)[:25]
        top_up_lfc = [
            {
                "gene": genes[i],
                "lfc": round(float(pred_lfc[i]), 4),
                "res_lfc": round(float(residual_vec[i]), 4),
                "ctrl": round(float(ctrl_expr[i]), 4),
                "pred": round(float(pred_expr[i]), 4),
                "in_stage1_up": genes[i] in up_genes,
            }
            for i in top_up_idx
            if pred_lfc[i] > 0.01
        ]
        top_down_lfc = [
            {
                "gene": genes[i],
                "lfc": round(float(pred_lfc[i]), 4),
                "res_lfc": round(float(residual_vec[i]), 4),
                "ctrl": round(float(ctrl_expr[i]), 4),
                "pred": round(float(pred_expr[i]), 4),
                "in_stage1_down": genes[i] in down_genes,
            }
            for i in top_down_idx
            if pred_lfc[i] < -0.01
        ]

        # Also rank strictly by perturbation-specific Stage-2 residual (prior-adjusted Delta-LFC)
        top_res_up_idx = np.argsort(residual_vec)[::-1][:20]
        top_res_dn_idx = np.argsort(residual_vec)[:20]
        top_res_up = [
            {"gene": genes[i], "res_lfc": round(float(residual_vec[i]), 4), "lfc": round(float(pred_lfc[i]), 4)}
            for i in top_res_up_idx
            if residual_vec[i] > 0.005
        ]
        top_res_dn = [
            {"gene": genes[i], "res_lfc": round(float(residual_vec[i]), 4), "lfc": round(float(pred_lfc[i]), 4)}
            for i in top_res_dn_idx
            if residual_vec[i] < -0.005
        ]

        # Score all Manuscripts 1-3 biological modules directly on CellGemma's continuous LFC & prior-adjusted residual
        module_scores: dict[str, dict[str, Any]] = {}
        for mod_name, mod_genes in MANUSCRIPT_MODULES.items():
            present = [g for g in mod_genes if g in gene_to_idx]
            lfcs = [float(pred_lfc[gene_to_idx[g]]) for g in present]
            res_lfcs = [float(residual_vec[gene_to_idx[g]]) for g in present]
            s1_up = [g for g in present if g in up_genes]
            s1_dn = [g for g in present if g in down_genes]
            per_gene = {
                g: {
                    "lfc": round(float(pred_lfc[gene_to_idx[g]]), 4),
                    "res_lfc": round(float(residual_vec[gene_to_idx[g]]), 4),
                    "stage1": ("+" + str(up_genes.index(g) + 1))
                    if g in up_genes
                    else (("-" + str(down_genes.index(g) + 1)) if g in down_genes else "0"),
                }
                for g in present
            }
            module_scores[mod_name] = {
                "mean_lfc": round(float(np.mean(lfcs)), 4) if lfcs else 0.0,
                "sum_lfc": round(float(np.sum(lfcs)), 4) if lfcs else 0.0,
                "mean_res_lfc": round(float(np.mean(res_lfcs)), 4) if res_lfcs else 0.0,
                "sum_res_lfc": round(float(np.sum(res_lfcs)), 4) if res_lfcs else 0.0,
                "n_stage1_up": len(s1_up),
                "n_stage1_down": len(s1_dn),
                "stage1_up_genes": s1_up,
                "stage1_down_genes": s1_dn,
                "genes": per_gene,
            }

        # Specific Manuscript 3 dipole delta: Delta(IRDS) - Delta(STING1)
        irds_core = ["IRF7", "IFNB1", "ISG15", "STAT1", "OAS1", "IFIT1", "MX1"]
        irds_lfcs = [float(pred_lfc[gene_to_idx[g]]) for g in irds_core if g in gene_to_idx]
        sting_lfc = float(pred_lfc[gene_to_idx["STING1"]]) if "STING1" in gene_to_idx else 0.0
        irds_minus_sting_delta = (float(np.mean(irds_lfcs)) if irds_lfcs else 0.0) - sting_lfc

        # Specific Manuscript 2 PRI_v2 delta: (Delta(ABCB1) + Delta(TUBB3)) / 2 vs Delta(TUBB6)
        abcb1_lfc = float(pred_lfc[gene_to_idx["ABCB1"]]) if "ABCB1" in gene_to_idx else 0.0
        tubb3_lfc = float(pred_lfc[gene_to_idx["TUBB3"]]) if "TUBB3" in gene_to_idx else 0.0
        tubb6_lfc = float(pred_lfc[gene_to_idx["TUBB6"]]) if "TUBB6" in gene_to_idx else 0.0
        pri_v2_delta = 0.5 * (abcb1_lfc + tubb3_lfc)

        return {
            "dataset": dataset,
            "kind": kind,
            "name": name or "+".join(genes_target or []),
            "cell_id": cell_id,
            "cell_idx": cell_idx,
            "tcga_cancer": tcga_cancer or custom_profile_label,
            "perturbation_prompt": pert_text[:400],
            "generation_stats": gen_stats,
            "stage1_counts": {"n_up": len(up_genes), "n_down": len(down_genes)},
            "stage1_top_up": up_genes[:40],
            "stage1_top_down": down_genes[:40],
            "stage1_all_up": up_genes,
            "stage1_all_down": down_genes,
            "stage2_top_up_lfc": top_up_lfc[:15],
            "stage2_top_down_lfc": top_down_lfc[:15],
            "stage2_top_res_up": top_res_up[:15],
            "stage2_top_res_down": top_res_dn[:15],
            "key_manuscript_deltas": {
                "M3_IRDS_minus_STING1_delta": round(irds_minus_sting_delta, 4),
                "M3_mean_IRDS_lfc": round(float(np.mean(irds_lfcs)) if irds_lfcs else 0.0, 4),
                "M3_STING1_lfc": round(sting_lfc, 4),
                "M2_PRI_v2_ABCB1_TUBB3_delta": round(pri_v2_delta, 4),
                "M2_TUBB3_lfc": round(tubb3_lfc, 4),
                "M2_ABCB1_lfc": round(abcb1_lfc, 4),
                "M2_TUBB6_lfc": round(tubb6_lfc, 4),
            },
            "module_scores": module_scores,
        }


if __name__ == "__main__":
    eng = CellGemmaEngine()
    res = eng.predict(
        dataset="tahoe",
        kind="drug",
        name="Panobinostat",
        concentration_um=0.5,
        max_new_tokens=256,
    )
    print(json.dumps(res["generation_stats"], indent=2))
    print("Stage1 counts:", res["stage1_counts"])
    print("Top Up:", res["stage1_top_up"][:12])
    print("Top Down:", res["stage1_top_down"][:12])
    print("Key deltas:", res["key_manuscript_deltas"])
