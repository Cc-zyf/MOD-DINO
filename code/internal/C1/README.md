# C1 —— 去全局增益（conditioner 内部消融）

- **主模型**：`03_subpatch_local_residual_fix`（①+②+③ 全开）。
- **唯一变量**：conditioner 里删除 `global_context`（GAP→MLP 的 24→8→24 有界增益，`gain = 1 + 0.1·tanh(...)`）。
  `forward` 中 `conditioned = v`（不再乘 gain）。
- **回答的问题**：有界全局增益是否必要？
- **代码改动**（相对 `03`，仅 3 处）：
  1. `candidate_projection.py` `Conditioner.__init__`：删除 `self.global_context = ...`；
  2. `candidate_projection.py` `Conditioner.forward`：`conditioned = v`，删除 gain 相关 `_trace` 与 collect 指标；
  3. `candidate_config.py`：`CANDIDATE_ID='C1_no_global_gain'`，`EXPECTED_ADDED_PARAMETERS=11856`。
- **参数量**：trainable 总数 22,673,657（conditioner 新增 11,856，比主模型 −416）。
- **运行**：见上级 `README.md` 第三节；`MRF_MODE=mrf MRF_DIL=1,2,3`、`--experiment_mode on` 恒定。
