# C2 —— 去四象限 descriptor（conditioner 内部消融）

- **主模型**：`03_subpatch_local_residual_fix`（①+②+③ 全开）。
- **唯一变量**：conditioner 里删除 `descriptor_projection`（4→24 的 1×1，四象限能量占比信息的投影）。
  `forward` 中 `u0 = u`（不再加 `0.1 * descriptor_projection(descriptor)`）。
- **回答的问题**：四象限能量占比信息是否必要？
- **代码改动**（相对 `03`，仅 3 处）：
  1. `candidate_projection.py` `Conditioner.__init__`：删除 `self.descriptor_projection = ...`；
  2. `candidate_projection.py` `Conditioner.forward`：`u0 = u`；
  3. `candidate_config.py`：`CANDIDATE_ID='C2_no_descriptor'`，`EXPECTED_ADDED_PARAMETERS=12176`。
- **注意**：`CandidateProjection.forward` 里的四象限能量计算（`_quadrants` → energy → descriptor）仍保留，
  因为它同时为 `contrast`（子 patch 对比）提供输入；只有 conditioner 的 descriptor 投影支路被移除。
- **参数量**：trainable 总数 22,673,977（conditioner 新增 12,176，比主模型 −96）。
- **运行**：见上级 `README.md` 第三节；`MRF_MODE=mrf MRF_DIL=1,2,3`、`--experiment_mode on` 恒定。
