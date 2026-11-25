# 跨代际骨干替换消融沙盒（Backbone Replacement Study）

本目录包含第四组正式消融实验的全部 **10 个独立自包含沙盒**（5 种代表性视觉骨干 × 2 种配置），以及测试集批量评估脚本 `eval_backbone_formal.py`。

## 一、实验设计（双轨同构协议）

由于柱状单尺度 ViT（DINOv3-B/16、DeiT3-S/16）具有 `16×16` patch 投影与柱状注意力层，可完整迁移全部三个模块（`MRF + ODTSA + DLGA`）；而分层金字塔骨干（ConvNeXt-S、Swin-S、VMamba-S）自带 `4×4` 下采样 stem 与多阶段分层结构（不存在 `16×16` ViT 投影核与末层柱状全局注意力），因此采用严格按架构同构性划分的**双轨对照**：

| 轨道 | 沙盒编号 | 骨干网络 | 对照组 | 增强组 |
|---|---|---|---|---|
| **Track A（柱状 ViT）** | `01` vs `02` | DINOv3-ViT-B/16 | `baseline`（原版 DPT 对齐） | `full`（① MRF + ② ODTSA + ③ DLGA 全开） |
| **Track A（柱状 ViT）** | `03` vs `04` | DeiT3-S/16 | `baseline`（原版 DPT 对齐） | `full`（① MRF + ② ODTSA + ③ DLGA 全开） |
| **Track B（金字塔骨干）** | `05` vs `06` | ConvNeXt-S | `plain`（DPT 四路 `3×3` 普通对齐） | `mrf`（DPT 四路替换为 ① MRF 对齐） |
| **Track B（金字塔骨干）** | `07` vs `08` | Swin-S | `plain`（DPT 四路 `3×3` 普通对齐） | `mrf`（DPT 四路替换为 ① MRF 对齐） |
| **Track B（金字塔骨干）** | `09` vs `10` | VMamba-S | `plain`（DPT 四路 `3×3` 普通对齐） | `mrf`（DPT 四路替换为 ① MRF 对齐） |

所有训练均严格保持同一超参配方：`256×256`、`seed=42`、`50 epochs`、`batch_size=4`、`AdamW (lr=wd=1e-4)`、`BCEWithLogitsLoss`、全参数微调、无学习率衰减器，在 **BUSI** 与 **TN3K** 上完成标准五折交叉验证（共 `10 × 2 × 5 = 100` 次正式训练）。

---

## 二、预训练权重清单与 SHA256 校验

本实验禁止随机初始化骨干训练（`require_pretrained=True` 硬校验）。请准备以下官方预训练权重文件（可通过根目录 `python tools/set_paths.py --pretrained /your/pretrained/dir ...` 一键重定向路径）：

| 骨干 | 官方预训练权重文件名 | SHA256 |
|---|---|---|
| DINOv3-ViT-B/16 | `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | `73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c` |
| DeiT3-S/16 | `deit_3_small_224_1k.pth` | `4b69bf7d87e95ab1bbb566f9eb3c4b7f562790cfd7d556a37f6e2a86b232488b` |
| ConvNeXt-S | `convnext_small_1k_224_ema.pth` | `fe969be0ad46c62ace0981c933ff47af59b9753365d71466efa6896571a879ad` |
| Swin-S | `swin_small_patch4_window7_224.pth` | `875218773dbfa716e61c2db6a6620db4d517d410b1a6d42fc908070ac5ca3db7` |
| VMamba-S | `vssm_small_0229_ckpt_epoch_222.pth` | `c540366e366d81acf69251810e7ea7268e0ca8bcb6843f3b773c1f0105bd30cb` |

### 外部依赖说明
- `01`、`02`（DINOv3-B/16）：依赖官方 `dinov3` 仓库（经 `tools/set_paths.py --assets` 指定）。
- `09`、`10`（VMamba-S）：依赖官方 [VMamba](https://github.com/MzeroMiko/VMamba) 源码（固定 commit `2ed52ead062a51a64521ed3871d52914bf532876`）及 `fvcore`、`yacs`。在 `09_vmamba_s_plain/` 与 `10_vmamba_s_mrf/` 下建立软链接 `third_party/VMamba -> /path/to/VMamba` 即可。

---

## 三、训练与测试命令示例

```bash
# 1. 单折正式训练（50 epochs，以 02_dinov3_b_full 在 BUSI fold0 为例）
python -u code/backbone/02_dinov3_b_full/train.py \
  --backbone dinov3_b --enhanced 1 \
  --pretrained <PRETRAINED>/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  --data-root <SPLITS>/BUSI/BUSI_fold0 --dataset BUSI --fold 0 \
  --output runs/backbone/02_dinov3_b_full/BUSI/fold0 --epochs 50

# 2. 单折测试集评估（使用验证集最优 best.pth）
python -u code/backbone/02_dinov3_b_full/test.py \
  --data-root <SPLITS>/BUSI/BUSI_fold0 --dataset BUSI \
  --checkpoint runs/backbone/02_dinov3_b_full/BUSI/fold0/best.pth \
  --output runs/backbone/02_dinov3_b_full/BUSI/fold0/test
```

完整五折结果见 [`results/backbone/backbone_summary.csv`](../../results/backbone/backbone_summary.csv)、逐折明细见 [`results/backbone/backbone_folds.csv`](../../results/backbone/backbone_folds.csv)，分析报告见 [`docs/骨干替换消融总结.md`](../../docs/骨干替换消融总结.md)。
