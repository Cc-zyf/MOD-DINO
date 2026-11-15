# 沙盒 `v1v3` — 创新点① MRF + ③ deformable

## 1. 本沙盒是什么

**同时开①（MRF）和③（deformable 可变形局部注意力）**，② 密 token 关（stride 16 / **16×16 网格**）。

| 项 | 值 |
|---|---|
| ① MRF | **✓**（`MRF_MODE=mrf`，dilations=(1,2,3)）|
| ② 密 token | ✗（`experiment_mode off` → stride 16 / 16×16 网格）|
| ③ deformable | **✓**（engine 内置注入，16 处 deform 代码，网格 16×16）|
| **运行配置** | `experiment_mode off` + `MRF_MODE=mrf` |
| trainable 参数量 | **22,858,409** |
| 产物目录名前缀 | `deformable_lga_off_*` |

> 组合语义：③ 接在 ① 的基座上（而不是 ② 的密 token 基座）。因为②关，③ 的注入网格是 16×16。

## 2. 训练启动（可直接复制）

```bash
cd /home/zyf/Desktop/compara_model/segdino
S2=/home/zyf/Desktop/code/model_compare/segdino-main
WF=/home/zyf/Desktop/compara_model/segdino/五折
PY=/home/zyf/anaconda3/envs/segdino310/bin/python

MRF_MODE=mrf MRF_DIL=1,2,3 $PY $WF/code/v1v3/train_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 \
  --mode unfrozen --experiment_mode off \
  --save_dir $WF/results/v1v3/BUSI/fold0_BUSI/runs
```

**推荐统一调度**：
```bash
bash $WF/_driver/run_abl.sh v1v3 off mrf BUSI       # → results/v1v3/BUSI/fold{0..4}_BUSI/
bash $WF/_driver/run_abl.sh v1v3 off mrf TN3K       # → results/v1v3/TN3K/
```

> ⚠️ **极易写错的一个沙盒**：必须是 `off mrf`。若误写成 `on mrf`，会跑成 ①+②+③（= v1v2v3），**不报错但语义完全不同**。判别法见 §7。

## 3. 测试启动

```bash
MRF_MODE=mrf MRF_DIL=1,2,3 $PY $WF/code/v1v3/test_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --mode unfrozen --experiment_mode off \
  --save_root $WF/results/v1v3/BUSI/fold0_BUSI/results \
  --ckpt $WF/results/v1v3/BUSI/fold0_BUSI/runs/ckpts/best.pth
```

> **`--mask_ext`**：BUSI/UDIAT `.png`、DDTI `.PNG`、TN3K `.jpg`

## 4. 各项参数在哪里改

| 想改什么 | 位置 |
|---|---|
| epochs / lr / weight_decay / seed / batch_size | `engine.py` → `parser()` |
| **① 开关 / 空洞率** | 环境变量 `MRF_MODE`（本沙盒固定 mrf）、`MRF_DIL`（默认 1,2,3）|
| MRF 结构 | `blocks.py` → `MRFBlock.__init__`、`get_mrf_config()`、`_make_scratch()` |
| **③ 的开关** | **沙盒内置，无独立开关**（用本沙盒 = ③开）|
| **③ 的实现与参数** | `engine.py` 内 deform 注入段（block 索引、offset 网络、`grid_sample`、`_div` 网格除数）|
| **③ 的网格除数** | `engine.py` 的 `_div`（本沙盒适配 16×16，随 `experiment_mode off` 自动生效）|
| ② 开关 | `--experiment_mode`（本沙盒固定 off）|
| 变体接口 / 辅助 | `variant_base.py`（`needs_highres`）、`variant_helpers.py` |
| DPT 宽度 / 输出通道 | `dpt.py` → `DPTHead.__init__` |
| 输入分辨率 / 数据 / 保存 | `--input_h`、`--input_w` / `--data_dir` / `--save_dir`、`--save_root` |

## 5. 代码架构与数据流

```
train_segdino.py ─► engine.main_train()      test_segdino.py ─► engine.main_test()
```
| 文件 | 职责 |
|---|---|
| **`engine.py`** | 参数解析、建模型、**③ deform 注入（16 处代码，网格 16×16）**、训练/评估、HD95、ckpt 存取 |
| `dpt.py` | `DPTHead` + `DPT` |
| **`blocks.py`** | **① 的实现**：`MRFBlock`（残差多感受野块）|
| `variant.py` | `VARIANT_ID="deformable_lga"`；`patch_stride = 8 if enabled else 16`（本沙盒 off → 16）|
| `variant_base.py` | `BaseVariant` 接口 |
| `variant_helpers.py` | 局部变体辅助（坐标/目标生成）|
| `dataset.py` | `FolderDataset` + `ResizeAndNormalize` |

**数据流**：image → backbone(patch16/stride16, 16×16) → **block11 处 ③ deform 重采样（16×16 网格）** → 4 路特征 → 1×1 投影 → **`scratch.layer*_rn` = MRFBlock（①在此生效）** → 融合 → `output_conv` → logits

## 6. 结果

五折 BUSI/DDTI/UDIAT 与 TN3K 单次：**2026-10-07 晚起跑，正在生成**（见 `results/v1v3/`、`results/v1v3/第二次/`、`results/v1v3/第三次/`）。

> 复现同 seed 的多轮结果：同 seed 42、同配置重复运行 3 次，输出分别在 `results/v1v3/<DS>/`、`第二次/<DS>/`、`第三次/<DS>/`。

## 7. 注意事项 / 陷阱

1. **配置必须 `off mrf`**（2026-10-07 真实事故：误用 `on mrf` 跑成 ①②③，20:36 发现并重跑）。判别法：
   - **显存指纹**：本沙盒（②关）≈ **1.1 GB/任务**；出现 2.5 GB ⇒ ②被误开；
   - **ckpt 内嵌配置**：
     ```python
     import torch; print(torch.load("...best.pth", map_location="cpu", weights_only=False)["experiment_config"])
     # 正确：{'schema': 1, 'variant': 'deformable_lga', 'experiment_mode': 'off',
     #        'mrf': {'mode':'mrf','dilations':[1,2,3]}, ...}
     ```
   - **产物目录名**：正确应为 `deformable_lga_off_BUSI_seed42_*`（若出现 `_on_` 则跑错）。
2. **③ 的网格除数与 ② 强绑定**：本沙盒 engine 适配 16×16，v2v3/v1v2v3 适配 32×32。
   用错配置会 **fail-loud 报 shape 错**（不会静默出错）——但 `EM=on` 在本沙盒不会撞 shape（会走 32×32 分支）而变成 ①②③，所以**必须靠 §7.1 的三条判据识别**。
3. **训练/测试配置必须一致**（`load_checked` 严格比对，不一致直接报错）。
4. 参数量自检：日志应打印 `trainable= 22858409`。
5. 本沙盒与 `only3/` 代码**逐字节相同**，差异只在运行时 `MRF_MODE`（mrf vs plain）。
