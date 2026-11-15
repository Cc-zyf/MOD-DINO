# 新消融沙盒 —— 第二创新点（子 patch 局部残差重加权）模块内部消融

> 建立日期：2026-10-31。
> 主模型 = `03_subpatch_local_residual_fix`（① MRF + ② 子 patch 局部残差重加权 + ③ Deformable-LGA 全开），
> 完整四集×五折结果已完成（`第二创新点尝试/最终选择/03_subpatch_local_residual_fix/result/`）。
> 本目录回答"新第二创新点 conditioner 的三个分量各自贡献多大"，与既有的 2³ 组合消融（only2 / v1v2 / v2v3 / 03）互补。

## 一、三个消融沙盒

conditioner（`candidate_projection.py` 的 `Conditioner`）由三个可独立关闭的分量组成，
对应 `Conditioner.forward` 的计算图：

```text
base ─► LN ─► 1×1(384→24) ─► GN ─► GELU ─► u
                                              │
四象限 descriptor ─► 1×1(4→24) ──×0.1───────⊕ ─► u0          [C2 去掉这一支]
                                              │
                    ┌─────────────────────────┤
                    │  DW3(3×3)─GN─GELU ─┐   │
                    │  DW5(5×5)─GN─GELU ─┴─►融合48→24 ─┐     [C3 去掉这一整块]
                    └────────────────────────────────⊕ ─► residual
                                                          │
                                                          ▼ GN ─► v
                              GAP─MLP(24→8→24) ─► 1+0.1·tanh ─► ×  [C1 去掉这一支]
                                                          │
                                                          ▼ conditioned ─► 1×1(24→24, 零初始化) ─► logits
```

| 沙盒 | 消融内容 | 删除的分量 | 新增参数 | 回答的问题 |
|---|---|---|---|---:|---|
| **C1** | 去全局增益 | `global_context`（GAP→MLP 有界增益） | 11856 | 有界全局增益是否必要 |
| **C2** | 去四象限 descriptor | `descriptor_projection`（4→24） | 12176 | 四象限能量占比信息是否必要 |
| **C3** | 去局部残差 | `dw3`+`dw5`+`local_fuse`（3×3/5×5 DWConv 融合） | 10304 | 局部残差融合是否必要 |

> 完整 `03` 的 conditioner 新增参数 = 12272（三个分量之和 416 + 96 + 1968 = 2480 被逐项扣除）。
> 每个沙盒的 `CANDIDATE_ID`（`candidate_config.py`）与 `engine.py` 的 `variant`/`conditioner` 描述字段均唯一，
> `load_checked()` 严格比对，**不会**与主模型 `03` 或彼此混用权重。

## 二、参数量指纹（实测，2026-10-31）

| 沙盒 | trainable 总数 | conditioner 新增 | 与主模型差 |
|---|---|---|---:|---:|
| 主模型 `03`（①+②+③） | 22,674,073 | 12,272 | — |
| C1 去全局增益 | 22,673,657 | 11,856 | −416 |
| C2 去 descriptor | 22,673,977 | 12,176 | −96 |
| C3 去局部残差 | 22,672,105 | 10,304 | −1,968 |

## 三、运行方式

三个沙盒与主模型 `03` 使用**完全相同**的训练配方与划分（256px / seed42 / 50ep / bs4 / AdamW lr=wd=1e-4 / BCE / val Dice 选 best），
只改 conditioner 的一个分量。`experiment_mode=on`、`MRF_MODE=mrf MRF_DIL=1,2,3` 恒定不变（这两个开关不是移除 ①③ 的手段）。

每个沙盒独立运行，入口 `train_segdino.py`（轻量日志运行时，经 `../_simple_queue` 注入）：

```bash
cd /home/zyf/Desktop/compara_model/segdino/五折/模块内部消融/新消融沙盒
PY=/home/zyf/anaconda3/envs/segdino310/bin/python
ASSETS=/home/zyf/Desktop/code/model_compare/segdino-main

# 例：C1 跑 BUSI fold0（其余数据集/折/沙盒同理，改目录与参数即可）
cd C1
MRF_MODE=mrf MRF_DIL=1,2,3 $PY -u train_segdino.py \
  --data_dir /home/zyf/Desktop/compara_model/segdino/五折/splits_folds/BUSI/BUSI_fold0 --dataset BUSI \
  --repo_dir $ASSETS/dinov3 --dino_ckpt $ASSETS/web_pth/dinov3_vits16_pretrain.pth \
  --input_h 256 --input_w 256 --img_dir_name img --label_dir_name mask --mask_ext .png \
  --dino_size s --mode unfrozen --experiment_mode on \
  --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 \
  --num_workers 4 --probe_images 8 --trace_every 1 --candidate_strength 0.05 \
  --save_dir /home/zyf/Desktop/compara_model/segdino/五折/模块内部消融/新消融沙盒/C1/result/BUSI/fold0/runs
```

- `--mask_ext`：BUSI/UDIAT `.png`、DDTI `.PNG`、TN3K `.jpg`。
- 产物布局与 `03` 一致：`result/<数据集>/fold<k>/runs/{ckpts,epoch_summary.jsonl,...}`，训练完成后 `test_segdino.py` 出 `test_results/`。

## 四、训练规模

3 沙盒 × 4 数据集 × 5 折 = 60 次训练 + 60 次测试（TN3K 保持官方 614 固定 test，五个训练/验证折不动）。
TN3K 单折约 3.5–4h，BUSI/DDTI/UDIAT 单折约 30–45min。

## 五、判定标准（沿用项目惯例）

1. 方向一致性：4 数据集中 ≥2 个同向才算信号；
2. 噪声带：单点差异需 > 同 seed 重跑噪声带才可解读（|Δ| < 0.9pp 时结论保守）；
3. 效率并报：C1/C2/C3 删了参数，论文需同时报 Params/FLOPs，不能只看 Dice。

## 六、冒烟状态（2026-10-31）

- 三沙盒 `candidate_projection` 单元前向/反向：参数量指纹 + 新增参数梯度全接通，PASS；
- 三沙盒 `build_model`（含 `_enable_deformable` + `install_candidate`）GPU 完整前向：logits 形状 (2,1,256,256)，PASS；
- 尚未跑 `verify_sandbox.py` 生成新的 `verification_report.json`（本目录沙盒按 `train_segdino.py` 直跑，不依赖该报告）。
