# 沙盒 `only1` — 仅创新点① MRF

## 1. 本沙盒是什么

**只开①（残差多感受野对齐块 MRF）**，② 密 token 关、③ deformable 无。

| 项 | 值 |
|---|---|
| ① MRF | **✓**（`MRF_MODE=mrf`，dilations=(1,2,3)）|
| ② 密 token（32×32）| ✗（`experiment_mode off` → stride 16 / 16×16 网格）|
| ③ deformable | ✗ |
| **运行配置** | `experiment_mode off` + `MRF_MODE=mrf` |
| trainable 参数量 | **22,682,913** |
| 产物目录名前缀 | `v3_06_multiscale_cnn_fifth_path_off_*` ⚠️（见 §7）|

> ① 的机制：把 DPT 的 4 路对齐卷积（原 3×3 Conv）换成 `1×1 投影 → 三路空洞 DWConv 求和 → GN → GELU → 1×1 → 残差相加`。
> 因为它**替换**了原卷积而不是叠加，所以开启 MRF 后参数量比基座**少** 1,394,176。

## 2. 训练启动（可直接复制）

```bash
cd /home/zyf/Desktop/compara_model/segdino
S2=/home/zyf/Desktop/code/model_compare/segdino-main
WF=/home/zyf/Desktop/compara_model/segdino/五折
PY=/home/zyf/anaconda3/envs/segdino310/bin/python

MRF_MODE=mrf MRF_DIL=1,2,3 $PY $WF/code/only1/train_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 \
  --mode unfrozen --experiment_mode off \
  --save_dir $WF/results/only1/BUSI/fold0_BUSI/runs
```

**推荐统一调度**：
```bash
bash $WF/_driver/run_abl.sh only1 off mrf BUSI     # → results/only1/BUSI/fold{0..4}_BUSI/
bash $WF/_driver/run_abl.sh only1 off mrf TN3K     # → results/only1/TN3K_v2/（官方 614 test）
```

## 3. 测试启动

```bash
MRF_MODE=mrf MRF_DIL=1,2,3 $PY $WF/code/only1/test_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --mode unfrozen --experiment_mode off \
  --save_root $WF/results/only1/BUSI/fold0_BUSI/results \
  --ckpt $WF/results/only1/BUSI/fold0_BUSI/runs/ckpts/best.pth
```

> **`--mask_ext`**：BUSI/UDIAT `.png`、DDTI `.PNG`、TN3K `.jpg`　**TN3K 数据目录**：`$WF/splits_folds/TN3K_fixed`

## 4. 各项参数在哪里改

| 想改什么 | 位置 |
|---|---|
| epochs / lr / weight_decay / seed / batch_size | `engine.py` → `parser()`（默认 50 / 1e-4 / 1e-4 / 42 / 4）|
| **① 开关** | 环境变量 `MRF_MODE`（`mrf`=开 / `plain`=关 / `gn`=3×3+GN 对照）。**本沙盒必须 mrf** |
| **① 空洞率** | 环境变量 `MRF_DIL`（默认 `1,2,3`；`1,1,1` 是同参数量对照）|
| MRF 结构（通道/分组/默认 dilation）| `blocks.py` → `MRFBlock.__init__`（`out_c=128, dilations=(1,2,3), gn_groups=8`）|
| MRF 模式选择逻辑 | `blocks.py` → `get_mrf_config()`、`_make_scratch()` |
| ② 密 token 开关 | `--experiment_mode`（本沙盒固定 off）|
| DPT 宽度 / 输出通道 | `dpt.py` → `DPTHead.__init__`（`features=128, out_channels=(96,192,384,768)`）|
| 输入分辨率 | `--input_h` / `--input_w` |
| 数据目录 / 保存位置 | `--data_dir` / `--save_dir` / `--save_root` |

## 5. 代码架构与数据流

```
train_segdino.py ─► engine.main_train()      test_segdino.py ─► engine.main_test()
```
| 文件 | 职责 |
|---|---|
| `engine.py` | 参数解析、建模型、训练/评估、HD95、ckpt 存取（`load_checked` 严格比对配置）|
| `dpt.py` | `DPTHead`（4 路投影 → `scratch.layer*_rn` 对齐层 → 融合 → 输出头）+ `DPT` |
| **`blocks.py`** | **① 的实现**：`MRFBlock`（残差多感受野块）+ `_make_scratch()`（按 `MRF_MODE` 构建对齐卷积）|
| `variant.py` | 本沙盒变体壳（见 §7，`enabled=False`，不激活）|
| `variant_base.py` | `BaseVariant` 接口（`patch_backbone` 保持 stride 16）|
| `dataset.py` | `FolderDataset` + `ResizeAndNormalize` |

**数据流**：image → backbone(patch16, stride16, 16×16) → 4 路特征 → 1×1 投影 → **`scratch.layer*_rn` = MRFBlock（①在此生效）** → 融合 → `output_conv` → logits

## 6. 历史结果（五折）

| BUSI | DDTI | UDIAT |
|---|---|---|
| 0.7979 | 0.7820 | 0.8011 |

（另：TN3K 官方 614 test —— 老权重 runs_mrf_C_TN3K_2 实测 **0.8281**）

## 7. 注意事项 / 陷阱

1. **`variant.py` 是 `v3_06` 历史壳**（同 `A/`）：`experiment_mode=off` → 不激活，安全；**切勿用 `EM=on`**。
2. **`MRF_MODE` 必须与训练时一致**：ckpt 内嵌 `experiment_config.mrf` 会被严格校验，不一致直接报错。
   （历史教训：同一权重用不同 `MRF_MODE` 测试会得到错误的数字，脚本已在 `load_checked` 里挡住这种误操作。）
3. **权重不可跨模式混用**：`mrf` 与 `plain` 的参数量不同，`strict=True` 加载会失败。
4. 参数量自检：日志应打印 `trainable= 22682913`。
5. 本沙盒与 `A/` 代码**逐字节相同**，只有运行时 `MRF_MODE` 区分。
