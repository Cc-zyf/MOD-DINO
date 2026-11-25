# MOD-DINO

**MOD-DINO: Multi-Receptive Alignment, Overlapping Dense Tokens and Deformable Aggregation for Ultrasound Image Segmentation**

This repository contains the complete code, data splits, evaluation protocol and result tables of MOD-DINO,
a dense-prediction adaptation of **DINOv3 ViT-S/16** built on top of [SegDINO](https://github.com/script-Yang/segdino).

MOD-DINO introduces three **non-overlapping** modifications, one per stage of the network:

| Symbol | Module | Stage | Mechanism in one line | ΔParams |
|---|---|---|---|---|
| **M** | **MRF** — Residual Multi-Receptive-Field alignment | decoder alignment | `1×1 → {DWConv3×3 d=1,2,3} summed → GN → GELU → 1×1`, residual | **−1,394,176** |
| **O** | **ODTSA** — Adaptive Overlapping Dense Token Encoding | patch embedding | one module, two internal branches: (a) **dense projection** — shared pretrained 16×16 kernel at **stride 8** → 32×32 grid; (b) **adaptive reweighting** — zero-init sub-patch contribution reweighting | **−184,336** (deconv −196,608, conditioner +12,272) |
| **D** | **DLGA** — Deformable Local-Global Aggregation | block-11 attention | 4-point deformable sampling of `V` added to the SDPA output through a zero-initialised projection | **+175,496** |

Net effect: **22.69 M params vs 24.09 M** of the baseline (−5.8%), while improving Dice on all four datasets.

---

## Results (5-fold cross validation, Dice)

| Method | BUSI | DDTI | UDIAT | TN3K | Mean |
|---|---|---|---|---|---|
| SegDINO (baseline, our re-run) | 0.7975 | 0.7875 | 0.7948 | 0.8242 | 0.8010 |
| **MOD-DINO (ours)** | **0.8208** ±0.0144 | **0.8300** ±0.0167 | **0.8608** ±0.0140 | **0.8476** ±0.0035 | **0.8398** |

Full comparison against 12 published segmentation methods: [`docs/SOTA对比表.md`](docs/SOTA对比表.md).

**Protocol.** BUSI / DDTI / UDIAT: standard 5-fold cross validation. TN3K: official test split (614 images)
held fixed, 5-fold CV within the official trainval split. All runs: 256×256, seed 42, 50 epochs,
AdamW (lr = wd = 1e-4), batch size 4, BCE loss, **full fine-tuning** of the backbone.

---

## Repository layout

```
MOD-DINO/
├── code/
│   ├── component/          2³ component ablation, 8 self-contained sandboxes
│   │   ├── A/ only1/ only2/ only3/ v1v2/ v1v3/ v2v3/
│   │   ├── v1v2v3/         ★ the full model reported in the paper
│   │   └── README.md       configuration rules (read this before running anything)
│   ├── internal/           module-internal ablation, 9 sandboxes (C1 C2 C3 M1 M2 D1 D2 K0 K10)
│   ├── replacement/        module-replacement experiments, 7 sandboxes
│   │                       (R1 R2 R4 R5 R7 R8 R9; R3/R6 reuse K0/D2, declared in experiments.json)
│   └── backbone/           cross-backbone transfer study, 10 sandboxes (DINOv3-B, DeiT3-S, ConvNeXt-S, Swin-S, VMamba-S)
├── splits/                 5-fold definitions (20 canonical JSON files) + make_folds.py
├── results/                tidy per-fold and per-dataset metrics (CSV, no weights)
├── tools/                  collect_metrics.py (regenerate results/), set_paths.py (retarget paths)
├── docs/                   experiment summaries, SOTA table, naming/terminology
└── _driver/                batch runners used for the ablation sweeps
```

Each sandbox is **self-contained** (its own `engine.py`, `dpt.py`, `blocks.py`, `variant.py`, `dataset.py`)
and declares its expected configuration in `candidate_config.py`; a mismatch raises an error instead of
silently training the wrong model. This is deliberate: every number in the paper can be traced to one sandbox.

---

## Quick start

### 1. Environment

```bash
conda create -n moddino python=3.10 -y
conda activate moddino
pip install -r requirements.txt
```

Two external assets are **not** included in this repository:

| Asset | How to obtain |
|---|---|
| DINOv3 code | `git clone https://github.com/facebookresearch/dinov3.git` |
| `dinov3_vits16_pretrain.pth` | official DINOv3 ViT-S/16 weights (download from the DINOv3 release page) |

Expected layout after download:

```
<ASSETS>/
├── dinov3/                             # cloned DINOv3 repository
└── web_pth/dinov3_vits16_pretrain.pth  # ViT-S/16 pretrained weights
```

### 2. Data

| Dataset | Content | Notes |
|---|---|---|
| BUSI | breast ultrasound, 3 classes flattened to binary | masks `.png` |
| DDTI | thyroid ultrasound | masks `.PNG` (**uppercase**) |
| UDIAT | breast ultrasound | masks `.png` |
| TN3K | thyroid nodule, official split (614 test) | masks are JPEG, see caveat below |

The datasets are public; please download them from their original sources and follow their licences.
Image/mask files are **not** redistributed here — only the fold definitions.

### 3. Fold definitions

`splits/canonical/<DATASET>_fold<k>.json` lists the train/val/test file names for every fold.
`splits/make_folds.py` regenerates them, and `splits/五折划分说明.md` documents the exact procedure
(including the TN3K official-split handling). `splits/splits_index_our.csv` is a human-readable index
and `splits/HASH_RECIPE.txt` records how the files were hashed.

### 4. Retarget the author-local paths (required once)

The sandboxes are the **byte-identical code that produced the reported results**, so they still contain the
author's absolute paths in module-level constants (`PROJECT`, `ASSETS`, `PY`). Retarget them in one step:

```bash
python tools/set_paths.py \
  --project  /path/to/your/五折-like/workspace \
  --assets   /path/to/your/assets        # the folder containing dinov3/ and web_pth/
```

The script rewrites only those three constants and writes `tools/paths_report.json` recording what changed.
Alternatively pass `--repo_dir`, `--dino_ckpt`, `--data_dir`, `--save_dir` explicitly to every command
(they all accept CLI overrides) and skip the script entirely.

### 5. Train the full model (MOD-DINO = `code/component/v1v2v3`)

`--mask_ext` differs per dataset: `.png` for BUSI/UDIAT, `.PNG` for DDTI, `.jpg` for TN3K.

**BUSI, fold 0**

```bash
MRF_MODE=mrf MRF_DIL=1,2,3 python -u code/component/v1v2v3/train_segdino.py \
  --data_dir <DATA>/BUSI --dataset BUSI \
  --repo_dir <ASSETS>/dinov3 --dino_ckpt <ASSETS>/web_pth/dinov3_vits16_pretrain.pth \
  --input_h 256 --input_w 256 --img_dir_name img --label_dir_name mask --mask_ext .png \
  --dino_size s --mode unfrozen --experiment_mode on --candidate_strength 0.05 \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 --num_workers 4 \
  --save_dir runs/MOD-DINO/BUSI/fold0
```

**DDTI, fold 0** (note `--mask_ext .PNG`)

```bash
MRF_MODE=mrf MRF_DIL=1,2,3 python -u code/component/v1v2v3/train_segdino.py \
  --data_dir <DATA>/DDTI --dataset DDTI \
  --repo_dir <ASSETS>/dinov3 --dino_ckpt <ASSETS>/web_pth/dinov3_vits16_pretrain.pth \
  --input_h 256 --input_w 256 --img_dir_name img --label_dir_name mask --mask_ext .PNG \
  --dino_size s --mode unfrozen --experiment_mode on --candidate_strength 0.05 \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 --num_workers 4 \
  --save_dir runs/MOD-DINO/DDTI/fold0
```

**UDIAT, fold 0**

```bash
MRF_MODE=mrf MRF_DIL=1,2,3 python -u code/component/v1v2v3/train_segdino.py \
  --data_dir <DATA>/UDIAT --dataset UDIAT \
  --repo_dir <ASSETS>/dinov3 --dino_ckpt <ASSETS>/web_pth/dinov3_vits16_pretrain.pth \
  --input_h 256 --input_w 256 --img_dir_name img --label_dir_name mask --mask_ext .png \
  --dino_size s --mode unfrozen --experiment_mode on --candidate_strength 0.05 \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 --num_workers 4 \
  --save_dir runs/MOD-DINO/UDIAT/fold0
```

**TN3K, fold 0** (official test split; note `--mask_ext .jpg`)

```bash
MRF_MODE=mrf MRF_DIL=1,2,3 python -u code/component/v1v2v3/train_segdino.py \
  --data_dir <DATA>/TN3K --dataset TN3K \
  --repo_dir <ASSETS>/dinov3 --dino_ckpt <ASSETS>/web_pth/dinov3_vits16_pretrain.pth \
  --input_h 256 --input_w 256 --img_dir_name img --label_dir_name mask --mask_ext .jpg \
  --dino_size s --mode unfrozen --experiment_mode on --candidate_strength 0.05 \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 --num_workers 4 \
  --save_dir runs/MOD-DINO/TN3K/fold0
```

Repeat with `--data_dir` pointing at the fold-specific split directory and `fold1 … fold4`.

**Other sandboxes.** Use the same command with three changes:

1. the sandbox directory (`code/component/<sandbox>/`);
2. `MRF_MODE` / `--experiment_mode`, taken **only** from the authoritative table in
   [`code/component/README.md`](code/component/README.md);
3. `--candidate_strength` for the `K0` / `K10` internal-ablation sandboxes (`0` and `0.10`).

Getting (2) wrong is the single most common mistake — e.g. `only3` must run `EM=off MRF_MODE=plain`
and `v1v3` must run `EM=off MRF_MODE=mrf`. The sandboxes fail loudly if the pair is inconsistent,
and the checkpoint records `experiment_config` so any run can be audited afterwards.

### 6. Test

```bash
python -u code/component/v1v2v3/test_segdino.py \
  --data_dir <DATA>/BUSI --dataset BUSI ... --experiment_mode on \
  --save_root runs/MOD-DINO/BUSI/fold0/test_results --ckpt runs/MOD-DINO/BUSI/fold0/ckpts/best.pth
```

(Pass the same architectural flags used at training time.)

### 7. Reproduce the tables in `results/`

```bash
python tools/collect_metrics.py --seg-root /path/to/your/workspace --out results
```

This regenerates `component_folds.csv` / `component_summary.csv` (160 + 32 rows) and
`internal_folds.csv` / `internal_summary.csv` (180 + 36 rows). Every row keeps `summary_path`
and `checkpoint_sha256`, so any number can be traced to the exact file that produced it.

The replacement table is produced by `code/replacement/summarize.py` (36 rows, each validated against
`experiment_config`, `TRAIN_COMPLETE.json`, epoch count, test-set identity and checkpoint hash).
The cross-backbone results (`results/backbone/backbone_summary.csv` and `backbone_folds.csv`, 20 + 100 rows)
are evaluated via `code/backbone/eval_backbone_formal.py`; see [`code/backbone/README.md`](code/backbone/README.md).

---

## Sanity check: parameter fingerprints

Measured from the released checkpoints (`state_dict` numel). Additivity holds to ±1 parameter across
all eight sandboxes — the strongest single proof that no sandbox carries an unintended module.

| Sandbox | ① | ② | ③ | Params | vs A |
|---|---|---|---|---|---|
| A | ✗ | ✗ | ✗ | 24,090,929 | — |
| only1 | ✓ | ✗ | ✗ | 22,696,753 | −1,394,176 |
| only2 | ✗ | ✓ | ✗ | 23,906,594 | −184,335 |
| only3 | ✗ | ✗ | ✓ | 24,266,425 | +175,496 |
| v1v2 | ✓ | ✓ | ✗ | 22,512,418 | −1,578,511 |
| v1v3 | ✓ | ✗ | ✓ | 22,872,249 | −1,218,680 |
| v2v3 | ✗ | ✓ | ✓ | 24,082,090 | −8,839 |
| **v1v2v3 (MOD-DINO)** | ✓ | ✓ | ✓ | **22,687,914** | **−1,403,015** |

Decomposition of ②: the projection layer itself has **±0** parameters (kernel 16×16 unchanged; stride and
padding do not enter the count). The −196,608 comes from the decoder's transposed convolution shrinking from
`k=4,s=4` (262,144) to `k=2,s=2` (65,536) because the token grid doubles from 16×16 to 32×32; the conditioner
adds +12,272 back.

---

## Caveats and implementation notes

1. **TN3K masks are JPEG.** The masks contain intermediate grey values. The code resizes with nearest
   interpolation and then binarises at `> 0.5`. Report this convention when comparing with works that
   threshold JPEG masks differently.
2. **DLGA sampling coordinates.** The implementation builds the base grid with
   `torch.meshgrid(..., indexing="ij")` and passes the row/column indices as the `x`/`y` channels of
   `grid_sample`, i.e. the sampling grid is transposed relative to a textbook formulation. All reported
   numbers correspond to this implementation. Do not describe the module as "centred neighbourhood
   sampling at each token" — describe it as reference-grid-based sampling with learned offsets, and state
   the coordinate convention explicitly.
3. **`A` and `only1` use the historical `v3_06` variant shell.** The extra multi-scale CNN stream is gated
   by `if enabled:` and is never constructed when `experiment_mode=off`, which is why their parameter counts
   match a plain backbone exactly. Never run these two sandboxes with `EM=on`.
4. **R3 and R6 are reuse experiments** (`R3 = K0`, `R6 = D2`), declared in
   `code/replacement/experiments.json` with `reuse_manifest.json` pointing at the original summaries.
5. **Single seed (42).** Fold-to-fold variability is reported as sample standard deviation across the five
   folds; run-to-run variability is not characterised beyond the re-tests archived in the internal report.
6. **`v1v2` / TN3K**: the 5-fold mean is 0.8445. An earlier internal note quoted 0.8461, which was a
   single-fold value from when only fold 0 had finished; the table above uses the complete five folds.

---

## Documentation

| File | Content |
|---|---|
| `docs/模块内部消融总结.md` | module-internal ablation (component removal, isoparametric, functional disabling, κ sweep) |
| `docs/内部消融_全部最佳权重重测_20261123.md` | complete 9-group × 4-dataset × 5-fold (180-run) internal ablation retest report |
| `docs/模块替换消融总结.md` | 9 external replacements with per-dataset analysis |
| `docs/骨干替换消融总结.md` | cross-backbone transfer study across 5 backbones (100 runs on BUSI & TN3K) |
| `docs/四沙盒全结果指标汇总_20261031.md` | component-ablation audit, per-fold |
| `docs/三创新点_设计优势与有效性证据_20261025.md` | design rationale and evidence per module |
| `docs/三创新点理解与技术梳理.md` | architecture walk-through, useful when drawing figures |
| `docs/第二创新点演进史.md` | **four-generation evolution of ODTSA** (G0 dense tokens → G1 three rejected candidates → G2 sub-patch reweighting → G3 local-residual fix), with the evidence that drove each change |
| `docs/SOTA对比表.md` | comparison against 12 published methods |
| `docs/命名与术语表.md` | naming and terminology used in the paper and figures |

---

## Acknowledgements

This work builds on [SegDINO](https://github.com/script-Yang/segdino) (DINOv3 backbone + DPT decoder) and
[DINOv3](https://github.com/facebookresearch/dinov3). We thank the authors for releasing their code and weights.

## License

MIT — see [`LICENSE`](LICENSE). The datasets remain under their original licences.
