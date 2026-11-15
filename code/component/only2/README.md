# only2：最新第二点的模块组合消融

## 固定结构
MRF：禁用，恢复四路普通3×3对齐卷积。
新第二点：始终启用，k16/s8/p4密token＋局部残差/GN/3×3和5×5深度卷积条件预测器＋四象限共享核贡献重组。κ=0.05，新增12272参数，与现存完整版本逐字相同。
LGA：禁用，不创建offset_conv和zero_proj。
保持experiment_mode=on；该开关不是MRF/LGA消融开关。combination.py锁定组合，冲突环境直接报错。

## 配方
原DINOv3预训练初始化，256²，全参训练50轮、bs4、AdamW lr=wd=1e-4、BCE、无调度器/新增强/新辅助loss、seed42，各集自己的val Dice选best。
读取现有四集五折目录，不重划不复制。TN3K五个模型仍各评同一官方614张test，不是五个互斥测试折。

## 运行
```bash
cd /home/zyf/Desktop/compara_model/segdino/第二创新点尝试/最终选择/only2
PY=/home/zyf/anaconda3/envs/segdino310/bin/python
# 预览：四集×5次＝20次训练＋20次测试，不启动
$PY run.py
# 将来决定训练时执行
$PY -u run.py --execute --max_parallel 4
# 只跑BUSI/DDTI
$PY -u run.py --execute --datasets BUSI DDTI --run_name seed42_busi_ddti --max_parallel 4
```
默认2并发，可设1–8；默认4GB空闲显存守门，不自动改batch，不自动重试OOM。结果在本沙盒result/<run_name>/<dataset>/fold<k>/，包括runs/ckpts、train.log、test_attemptNNN、TRAIN_DONE/TEST_DONE、详细日志及all_results.json/all_fold_metrics.csv。相同完成任务只有--resume且指纹/最佳权重哈希匹配才跳过；半截任务拒绝覆盖，使用新run_name。
沿用trace_every=1的逐批逐层记录，体积较大。代码变化后入口拒绝过期verification_report；需重新核验。

## 验证与边界
verify_sandbox.py验证初始等价、非方形输入、MRF/LGA实际存在性、真实BCE五步梯度、日志无副作用和检查点错配拒载。result/_verification仅有BUSI/DDTI各8train＋4val的一轮冒烟；测试入口使用验证图，正式test未读。冒烟不代表最终效果已经验证。
不同组合不能混用权重，不加载原完整模型关模块冒充本组重训。不复制旧结果到新组合。

## 二次复审
本次仅修复run.py的进程锁、续评与结果校验，模型不改。参见上级三组合沙盒_二次复审说明.md。RUNNING.lock释放后保留状态记录，文件存在不代表有进程运行。
