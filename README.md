# MOD-DINO

**MOD-DINO: Multi-Receptive Alignment, Overlapping Dense Tokens, and Deformable Aggregation for Ultrasound Image Segmentation**

This repository contains the code, canonical 5-fold data splits, evaluation protocol, and verified result tables for **MOD-DINO**, a dense-prediction adaptation of **DINOv3 ViT-S/16** built on top of [SegDINO](https://github.com/script-Yang/segdino).

---

## Architecture Overview

MOD-DINO introduces three non-overlapping modifications, one per stage of the network:

| Symbol | Module | Stage | Mechanism | ΔParams |
|---|---|---|---|---|
| **M** | **MRF** — Residual Multi-Receptive-Field Alignment | Decoder alignment | `1×1 → {DWConv3×3 d=1,2,3} summed → GN → GELU → 1×1`, residual | −1,394,176 |
| **O** | **ODTSA** — Adaptive Overlapping Dense Token Encoding | Patch embedding | Shared pretrained `16×16` kernel at **stride 8** (`32×32` grid) + zero-init sub-patch adaptive reweighting | −184,336 |
| **D** | **DLGA** — Deformable Local-Global Aggregation | Block-11 attention | 4-point deformable sampling of `V` added to the SDPA output through a zero-initialized projection | +175,496 |

Net change: **22.69 M vs. 24.09 M** parameters (−5.8%).

---

## Verified Results (Unified `gt/255 > 0.5` / `>127` Protocol)

All metrics are computed from 5-fold best checkpoints (`mean ± sample std`, `ddof=1`).  
Full CSVs for all 14 benchmark models, module ablations, internal ablations, replacements, and cross-backbone experiments are available in [`results/verified_20261218_gt127/`](results/verified_20261218_gt127/).

| Method | Dataset | Dice (%) ↑ | IoU (%) ↑ | HD95 (px) ↓ | ASD (px) ↓ |
|---|---|---:|---:|---:|---:|
| SegDINO (Baseline) | BUSI | 79.75 ± 1.39 | 70.88 | 23.89 | 8.58 |
| SegDINO (Baseline) | DDTI | 78.75 ± 2.79 | 68.52 | 20.10 | 7.43 |
| SegDINO (Baseline) | UDIAT | 79.48 ± 3.07 | 69.99 | 16.68 | 6.37 |
| SegDINO (Baseline) | TN3K | 82.42 ± 0.43 | 73.56 | 19.09 | 6.63 |
| **SegDINO (Baseline)** | **Macro Avg** | **80.10** | **70.73** | **19.94** | **7.25** |
| **MOD-DINO (Ours)** | BUSI | **82.08 ± 1.44** | **73.99** | **21.71** | **7.75** |
| **MOD-DINO (Ours)** | DDTI | **83.00 ± 1.67** | **73.53** | **16.87** | **6.01** |
| **MOD-DINO (Ours)** | UDIAT | **86.08 ± 1.40** | **77.89** | **11.89** | **3.78** |
| **MOD-DINO (Ours)** | TN3K | **84.76 ± 0.35** | **76.51** | **17.67** | **6.02** |
| **MOD-DINO (Ours)** | **Macro Avg** | **83.98** | **75.48** | **17.03** | **5.89** |

**Training protocol.** BUSI / DDTI / UDIAT: standard 5-fold cross-validation. TN3K: official test split (614 images) held fixed with 5-fold CV inside the official trainval split. All runs use `256×256` input, seed 42, 50 epochs, AdamW (`lr = wd = 1e-4`), batch size 4, BCE loss, and full backbone fine-tuning.

---

## Repository Layout

```text
MOD-DINO/
├── code/
│   ├── component/          2³ component ablation (8 self-contained sandboxes; v1v2v3 = full model)
│   ├── internal/           Module-internal ablations (C1, C2, C3, M1, M2, D1, D2, K0, K10)
│   ├── replacement/        Same-slot operator replacements (R1, R2, R4, R5, R7, R8, R9; R3/R6 reuse K0/D2)
│   └── backbone/           Cross-backbone transfer study (DINOv3-B, DeiT3-S, ConvNeXt-S, Swin-S, VMamba-S)
├── splits/                 Canonical 5-fold split JSONs (20 files) + make_folds.py
├── results/
│   └── verified_20261218_gt127/   Unified >127 4-metric summary CSVs (external, internal/ablation, backbone)
├── tools/                  collect_metrics.py and set_paths.py
├── docs/                   Additional experiment documentation
├── requirements.txt
└── LICENSE
```

Each sandbox under `code/` is self-contained and verifies its configuration via `candidate_config.py`.

---

## Quick Start

### 1. Environment

```bash
conda create -n moddino python=3.10 -y
conda activate moddino
pip install -r requirements.txt
```

### 2. External Assets (Not Redistributed)

| Asset | Source |
|---|---|
| DINOv3 codebase | `git clone https://github.com/facebookresearch/dinov3.git` |
| `dinov3_vits16_pretrain.pth` | Official DINOv3 ViT-S/16 pretrained weights |

### 3. Data Availability

The four ultrasound datasets (**BUSI**, **DDTI**, **UDIAT**, **TN3K**) are publicly available from their original sources and are **not** redistributed here. Only canonical fold-split definitions (`splits/canonical/*.json`) are included.

### 4. Pretrained / Trained Checkpoints

Trained model checkpoints are omitted from GitHub due to file size. A public release link (e.g., Hugging Face / Zenodo) will be added upon paper acceptance.

---

## Citation

If you find this code or benchmark useful in your research, please cite:

```bibtex
@article{moddino2026,
  title   = {MOD-DINO: Multi-Receptive Alignment, Overlapping Dense Tokens, and Deformable Aggregation for Ultrasound Image Segmentation},
  author  = {TODO: Authors},
  journal = {TODO: Journal},
  year    = {2026}
}
```
