# 沙盒 `only3` — 仅创新点③ deformable（可变形局部注意力）

## 1. 本沙盒是什么

**只开③（backbone block11 注入可变形局部注意力）**，① MRF 关、② 密 token 关。

| 项 | 值 |
|---|---|
| ① MRF | ✗（`MRF_MODE=plain`）|
| ② 密 token | ✗（`experiment_mode off` → stride 16 / **16×16 网格**）|
| ③ deformable | **✓**（本沙盒 engine 内置注入，共 16 处 deform/grid_sample/offset 代码）|
| **运行配置** | `experiment_mode off` + `MRF_MODE=plain` |
| trainable 参数量 | **24,252,585** |
| 产物目录名前缀 | `deformable_lga_off_*` |

> ③ 的机制：在 backbone 第 11 个 block 处用 `grid_sample` + 可学习 offset 对 K/V 做**可变形重采样**，
> 改变 token 的**实际交互位置**（不是重新加权）。注入网格随 ② 的开关自适应：**②关 → 16×16**（本沙盒），②开 → 32×32。

## 2. 训练启动（可直接复制）

```bash
cd /home/zyf/Desktop/compara_model/segdino
S2=/home/zyf/Desktop/code/model_compare/segdino-main
WF=/home/zyf/Desktop/compara_model/segdino/五折
PY=/home/zyf/anaconda3/envs/segdino310/bin/python

MRF_MODE=plain MRF_DIL=1,2,3 $PY $WF/code/only3/train_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 \
  --mode unfrozen --experiment_mode off \
  --save_dir $WF/results/only3/BUSI/fold0_BUSI/runs
```

**推荐统一调度**：
```bash
bash $WF/_driver/run_abl.sh only3 off plain BUSI    # → results/only3/BUSI/fold{0..4}_BUSI/
bash $WF/_driver/run_abl.sh only3 off plain TN3K    # → results/only3/TN3K/
```

> ⚠️ **本沙盒是调度最容易写错的一个**：必须是 `off plain`（②关、①关）。
> 若误写成 `on`，就会跑成 ②+③（= v2v3），且**不会报错**——判别方法见 §7。

## 3. 测试启动

```bash
MRF_MODE=plain MRF_DIL=1,2,3 $PY $WF/code/only3/test_segdino.py \
  --data_dir $WF/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir $S2/dinov3 --dino_ckpt $S2/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --mode unfrozen --experiment_mode off \
  --save_root $WF/results/only3/BUSI/fold0_BUSI/results \
  --ckpt $WF/results/only3/BUSI/fold0_BUSI/runs/ckpts/best.pth
```

> **`--mask_ext`**：BUSI/UDIAT `.png`、DDTI `.PNG`、TN3K `.jpg`

## 4. 各项参数在哪里改

| 想改什么 | 位置 |
|---|---|
| epochs / lr / weight_decay / seed / batch_size | `engine.py` → `parser()` |
| **③ 的开关** | **本沙盒内置，无独立开关**（用哪个沙盒跑就是开/关③）|
| **③ 的实现与参数** | `engine.py` 内的 deform 注入段（block 索引、offset 网络、grid_sample 调用、`_div` 网格除数）|
| **③ 的网格除数** | `engine.py` 的 `_div` 逻辑（本沙盒 = 适配 16×16；②关时自动生效）|
| ② 开关 | `--experiment_mode`（本沙盒固定 off）|
| ① MRF 开关 | 环境变量 `MRF_MODE`（本沙盒固定 plain）|
| DPT 宽度 / 输出通道 | `dpt.py` → `DPTHead.__init__` |
| 变体接口 / 辅助 | `variant_base.py`（`needs_highres`）、`variant_helpers.py` |
| 输入分辨率 / 数据目录 / 保存位置 | `--input_h`、`--input_w` / `--data_dir` / `--save_dir`、`--save_root` |

## 5. 代码架构与数据流

```
train_segdino.py ─► engine.main_train()      test_segdino.py ─► engine.main_test()
```
| 文件 | 职责 |
|---|---|
| **`engine.py`** | 参数解析、建模型、**③ deform 注入（本沙盒专属，16 处代码）**、训练/评估、HD95、ckpt 存取 |
| `dpt.py` | `DPTHead` + `DPT` |
| `blocks.py` | MRF 对齐层（本沙盒 plain = 原 3×3 Conv）|
| `variant.py` | `VARIANT_ID="deformable_lga"`；`patch_stride = 8 if enabled else 16`（本沙盒 off → 16）|
| `variant_base.py` | `BaseVariant` 接口（③ 通过其 `needs_highres` 声明需要高分辨率输入）|
| `variant_helpers.py` | 局部变体辅助（坐标/目标生成）|
| `dataset.py` | `FolderDataset` + `ResizeAndNormalize` |

**数据流**：image → backbone(patch16/stride16, 16×16) → **block11 处 ③ deform 重采样（16×16 网格）** → 4 路特征 → 1×1 投影 → `scratch.layer*_rn`（plain 3×3）→ 融合 → `output_conv` → logits

## 6. 历史结果（五折）

| BUSI | DDTI | UDIAT |
|---|---|---|
| 0.7961 | 0.7824 | 0.7971 |

（对照基座 A：0.7975 / 0.7875 / 0.7948 —— ③ 单独的边际贡献 ≈ 0，宏 −0.14pp）

## 7. 注意事项 / 陷阱

1. **调度配置必须 `off plain`**（2026-10-07 真实事故：误用 `on plain` 跑了 8 分钟才被发现，已全部重跑）。
   两条判别法：
   - **显存指纹**：本沙盒（②关）≈ **1.1 GB/任务**；若出现 2.5 GB 说明②被误开；
   - **ckpt 内嵌配置**：
     ```python
     import torch; print(torch.load("...best.pth", map_location="cpu", weights_only=False)["experiment_config"])
     # 正确：{'schema': 1, 'variant': 'deformable_lga', 'experiment_mode': 'off', 'mrf': {'mode':'plain','dilations':None}, ...}
     ```
2. **③ 无需①/②作为前置**：本沙盒的判据是"③ 单独是否有效"，网格自动切到 16×16（engine 内 `_div`）。
   若把本沙盒用 `EM=on` 跑，会变成 ②+③（且网格 32×32）——**这不是配置错误会报错，而是语义悄悄变味**，务必按 §7.1 校验。
3. **训练/测试配置必须一致**（`load_checked` 严格比对，配置不同直接报错）。
4. 参数量自检：日志应打印 `trainable= 24252585`。
5. 本沙盒与 `v1v3/` 代码**逐字节相同**，差异只在运行时 `MRF_MODE`（plain vs mrf）。
