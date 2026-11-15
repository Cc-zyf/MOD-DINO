# R9_LGA_CA

基于三创新点全开，每次只替换目标位置。

新训练实验。`replacement_modules.py` 定义模块（Coordinate Attention，Hou et al. CVPR 2021 适配版）；`engine.py` 末尾固定挂载位置（③ LGA → CA）。

训练：`python run.py --datasets BUSI TN3K --channels 6`
预览：追加 `--dry-run`

输出：本目录 `result/<数据集>/foldN/{runs,results,logs}`。
