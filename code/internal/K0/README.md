# K0 —— κ=0（conditioner 强度置零，全程训练）

- **主模型**：`03_subpatch_local_residual_fix`（① MRF + ② 子patch局部残差重加权 + ③ Deformable-LGA 全开）。
- **唯一变量**：`--candidate_strength 0`，全程训练都置 0。
- **含义**：conditioner 结构**完整保留**（`Conditioner` 的 global_context / descriptor_projection / dw3+dw5+local_fuse / output 全在，参数量 12272 不变），
  但贡献系数 `coefficients = strength/2 * (t - t.mean)` 恒为 0，`delta = 0`，前向输出严格退化为原始卷积投影 `base`。
  - 这**不是**原始基线 A，也**没有**删除密 token / MRF / LGA；它只禁用第二模块的自适应重加权修正。
  - κ=0 时 conditioner 参数的梯度被 0 阻断（不参与训练），但前向图与参数量仍在。
- **回答的问题**：新增自适应重加权相对"仅密 token（无重加权修正）"是否有训练增量。
- **代码改动**：仅 `candidate_config.py` 的 `CANDIDATE_ID='K0_strength0'`（其余代码与完整 03 逐字节一致，`train_fast.py`/`test_fast.py` 同其它沙盒）。
- **参数量**：trainable = 22,674,073（与主模型 03 完全一致）。
- **运行**：`MRF_MODE=mrf MRF_DIL=1,2,3`、`--experiment_mode on`，训练命令加 `--candidate_strength 0`。
