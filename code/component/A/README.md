# 沙盒 `A` — 纯基座（无①无②无③）

## 1. 本沙盒是什么

**对照组：完全不带三个创新点的基座模型**（DINOv3 ViT-S/16 + DPT 解码器，官方划分/五折协议）。

| 项 | 值 |
|---|---|
| ① MRF | ✗ |
| ② 密 token（32×32）| ✗ |
| ③ deformable | ✗ |
| **运行配置** | `experiment_mode off` + `MRF_MODE=plain` |
| trainable 参数量 | **24,077,089** |
| 产物目录名前缀 | `v3_06_multiscale_cnn_fifth_path_off_*` ⚠️（见 §7 说明）|

## 2. 训练启动（可直接复制）

```bash
cd /home/zyf/Desktop/compara_model/segdino
S2=/home/zyf/Desktop/code/model_compare/segdino-main
WF=/home/zyf/Desktop/compara_model/segdino/五折
PY=/home/zyf/anaconda3/envs/segdino310/bin/python

MRF_MODE=plain MRF_DIL=1,2,3 $PY $WF/code/A/train_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 \
  --mode unfrozen --experiment_mode off \
  --save_dir $WF/results/A/BUSI/fold0_BUSI/runs
```

**推荐用统一调度脚本**（自动建目录、跑完 5 折、带断点续跑）：
```bash
bash $WF/_driver/run_abl.sh A off plain BUSI          # → results/A/BUSI/fold{0..4}_BUSI/
bash $WF/_driver/run_abl.sh A off plain TN3K          # → results/A/TN3K/   （官方 614 test）
```

## 3. 测试启动

```bash
MRF_MODE=plain MRF_DIL=1,2,3 $PY $WF/code/A/test_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --mode unfrozen --experiment_mode off \
  --save_root $WF/results/A/BUSI/fold0_BUSI/results \
  --ckpt $WF/results/A/BUSI/fold0_BUSI/runs/ckpts/best.pth
```
输出：`<save_root>/<VARIANT_ID>_off_<DS>_seed42_<sha12>/{test_metrics.csv, summary.json}`

> **`--mask_ext` 取值**：BUSI/UDIAT = `.png`，DDTI = `.PNG`，TN3K = `.jpg`
> **TN3K 数据目录**：`$WF/splits_folds/TN3K_fixed`（内含 `TN3K/` 子目录），`--dataset TN3K`

## 4. 各项参数在哪里改

| 想改什么 | 位置 |
|---|---|
| epochs / lr / weight_decay / seed / batch_size | `engine.py` → `parser()`（默认 50 / 1e-4 / 1e-4 / 42 / 4），或用命令行覆盖 |
| 输入分辨率 | `--input_h` / `--input_w`（默认 256）|
| **① MRF 开关** | 环境变量 `MRF_MODE=plain`（本沙盒固定 plain）|
| MRF 结构默认值 | `blocks.py` → `MRFBlock.__init__`（`out_c=128, dilations=(1,2,3), gn_groups=8`）|
| **② 密 token 开关** | `--experiment_mode`（本沙盒固定 off；实现在 `variant.py::patch_backbone`）|
| DPT 宽度 / 输出通道 | `dpt.py` → `DPTHead.__init__`（`features=128, out_channels=(96,192,384,768)`）|
| 数据目录 / 划分 | `--data_dir`（五折用 `splits_folds/<DS>_fold<k>`）|
| 结果保存位置 | `--save_dir`（训练）/ `--save_root`（测试）|
| 归一化 / 采样 | `dataset.py` → `ResizeAndNormalize`、`FolderDataset` |

## 5. 代码架构与数据流

```
train_segdino.py (6行) ──► engine.main_train()      训练入口
test_segdino.py  (6行) ──► engine.main_test()       测试入口
```

| 文件 | 职责 |
|---|---|
| `engine.py` | 参数解析 `parser()`、配置快照 `config()`、建模型 `build_model()`、数据加载 `make_loader()`、训练循环 `main_train()`、评估 `evaluate()`、HD95 `hd95()`、ckpt 保存 `save_ckpt()`、**严格校验加载** `load_checked()`、测试 `main_test()` |
| `dpt.py` | `DPTHead`：4 路 1×1 投影 → `scratch`（含 MRF 对齐层 `layer1..4_rn`）→ 融合 → `output_conv`；`DPT`：backbone + variant 挂钩 |
| `blocks.py` | `MRFBlock` + `_make_scratch()`；`get_mrf_config()` 读 `MRF_MODE`/`MRF_DIL` |
| `variant.py` | 本沙盒变体（见 §7：是 v3_06 壳，`enabled=False` 时不激活）|
| `variant_base.py` | `BaseVariant` 接口：`patch_backbone / install_hooks / prepare / after_backbone / fused / final / auxiliary_loss / clear` |
| `dataset.py` | `FolderDataset`（读 `img/`+`mask/`）+ `ResizeAndNormalize` |

**数据流**：image → backbone(patch16, stride16, 16×16) → 4 路特征 → 1×1 投影 → `scratch.layer*_rn`（plain=3×3 Conv 对齐）→ 融合 → `output_conv` → logits

## 6. 历史结果（五折 BUSI/DDTI/UDIAT）

| BUSI | DDTI | UDIAT |
|---|---|---|
| 0.7975 | 0.7875 | 0.7948 |

## 7. 注意事项 / 陷阱

1. **`variant.py` 里是 `v3_06_multiscale_cnn_fifth_path` 的历史壳**（`VARIANT_ID` 与产物目录名都带它）。
   该 CNN 分支由 `if enabled:` 门控，`experiment_mode=off` → `enabled=False` → **分支不创建**，所以本沙盒 == 纯基座（参数量 24.08M 可证）。
   **绝不能用 `--experiment_mode on` 跑本沙盒**——会静默启用废弃分支（跑出既不是 A 也不是任何候选的模型）。
2. **训练/测试配置必须一致**：`load_checked()` 严格比对 ckpt 内嵌 `experiment_config`，不一致直接报
   `Checkpoint config mismatch`（不会静默加载错配权重）。
3. **`--mode` 必须 `unfrozen`**（`frozen` 会直接抛错，见 `build_model`）。
4. 参数量自检：启动日志里 `[Config] ... trainable= 24077089` 必须与此一致。
5. 本沙盒代码与 `only1/` **逐字节相同**，差异只在运行时 `MRF_MODE`（plain vs mrf）。
