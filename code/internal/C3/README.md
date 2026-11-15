# C3 —— 去局部残差（conditioner 内部消融）

- **主模型**：`03_subpatch_local_residual_fix`（①+②+③ 全开）。
- **唯一变量**：conditioner 里删除局部残差通路 `dw3`(3×3 DWConv) + `dw5`(5×5 DWConv) + `norm3`/`norm5` + `local_fuse`(48→24)。
  `forward` 中 `residual = u0`（不再加局部残差融合）。
- **回答的问题**：3×3/5×5 DWConv 局部残差融合是否必要？
- **代码改动**（相对 `03`，仅 3 处）：
  1. `candidate_projection.py` `Conditioner.__init__`：删除 `dw3/dw5/norm3/norm5/local_fuse`；
  2. `candidate_projection.py` `Conditioner.forward`：`residual = u0`；
  3. `candidate_config.py`：`CANDIDATE_ID='C3_no_local_residual'`，`EXPECTED_ADDED_PARAMETERS=10304`。
- **参数量**：trainable 总数 22,672,105（conditioner 新增 10,304，比主模型 −1,968）。
- **运行**：见上级 `README.md` 第三节；`MRF_MODE=mrf MRF_DIL=1,2,3`、`--experiment_mode on` 恒定。
