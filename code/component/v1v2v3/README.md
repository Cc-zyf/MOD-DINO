# 子patch贡献重组：局部残差条件预测器修复版

服务器位置：`/home/zyf/Desktop/compara_model/segdino/第二创新点尝试/三候选后的二候选/03_subpatch_local_residual_fix`。

本次只建立独立沙盒，不自动启动正式训练。原数据和划分、原B、旧权重、MRF和LGA均不改；新增系数上限仍为κ=0.05，不是0.0001。

## 结构

```text
原F0 → 逐token LN → 无bias 1×1：384→24 → GN6(无仿射) → GELU → U
四象限占比 → 无bias 1×1：4→24 → 固定0.1倍 ──────────────────⊕ → U0
                                                                     │
                            ┌────────────────────────────────────────┤
                            │                       DW3→GN→GELU ─┐  │
                            │                       DW5→GN→GELU ─┴→融合48→24
                            └───────────────────────────────────────⊕ → GN → V
V → GAP → MLP24→8→24 → 1+0.1tanh，范围[0.9,1.1] ───────────────×
                                                                     ↓
                                          无bias 1×1：24→24，零初始化
                                                                     ↓
                                           四象限×6组有界去均值系数
                                                                     ↓
                                                 原有子patch贡献重组
```

GN均为6组、无可训练仿射。内部残差保留局部通路；全局信息只作有界增益，不再广播拼接后覆盖局部响应。输出初始为0，外层仍是F0+ΔF，初始保持原版数值。

四象限投影始终切片同一个原16×16核，不复制专家参数；k16/s8/p4、32×32网格、384通道、原偏置只加一次等规则不变。

理论新增12272参数。修复改善的是条件预测器空间响应的可传递性，尚未证明改善Dice，不得把更高spatial_ratio等同于语义质量。

## 先跑两次

```bash
cd /home/zyf/Desktop/compara_model/segdino/第二创新点尝试/三候选后的二候选/03_subpatch_local_residual_fix
PY=/home/zyf/anaconda3/envs/segdino310/bin/python

# 预览：BUSI fold0＋DDTI fold0，不训练、不写正式结果
$PY run.py

# 正式启动这两个任务；无需重训旧基线
nohup $PY -u run.py --execute > result/launch_seed42_fold0.log 2>&1 &
```

默认：50轮、bs4、AdamW lr=wd=1e-4、BCE、seed42、全参训练、val Dice选best；数据路径和DDTI `.PNG`均显式固定。默认并行2任务，有4GB空闲显存守门，不改变batch、不自动重试OOM。

本轮用于val预筛，默认不读test。若以后决定完整五折：`$PY run.py --execute --folds 0 1 2 3 4 --max_parallel 4 --run_name seed42_5fold_localfix`。不能在第一轮未判断前自动启动。

## 结果位置

```text
result/
  _verification/                         工程核验、微型冒烟
  seed42_fold0_localfix/
    plan.json / status.json / RUNNING.lock
    BUSI/fold0/、DDTI/fold0/
      job.json / process.json / train.log / DONE或FAILED.json
      runs/ckpts/best.pth、latest.pth
      runs/epoch_summary.jsonl
      runs/train_steps.jsonl
      runs/validation_cases.jsonl
      runs/diagnostics/
```

`--resume`只跳过指纹和best哈希匹配的完整任务；半截结果拒绝覆盖，保留现场并使用新run_name。代码变动后核验报告过期，入口会拒绝正式训练。

## 日志重点

- 默认trace_every=1，每训练batch、每验证图记录关键Conv、GN、LN、Linear、Transformer、MRF等的输入输出统计及有限值，训练反向和参数梯度亦记录；不是所有CUDA原子操作或完整激活张量。
- 每训练步记录系数、梯度、AdamW实际更新；先检查首5步输出头和前层是否依次接通。
- 新增conditioner_compressed/u0/residual/head_input/logits_spatial_ratio，定位内部空间信号在哪一步变弱。比例是幅度统计，不是准确率/信息量。
- 记录全局gain最小/最大/均值及饱和率，确认在[0.9,1.1]内。
- 保留四象限重建误差、贡献差异、逐组系数、空间std及基于完整val逐图矩计算的跨图std。
- 固定验证探针保留on/base、空间均值系数、固定空间错位，记录投影→LN→block0→logits→mask变化；验证最优轮与末轮均有完整病例指标及预测存档。
- 数据审计只报告train/val，不修改数据、不删重复样本、不额外划分。

## 核验范围

verification_report.json记录单位测试、CPU非方形/256²初始等价、GPU完整模型初始等价、真实BCE五步梯度、参数唯一注册、日志不改变输出、检查点严格加载及错配拒绝。`result/_verification`另存BUSI/DDTI各8张train＋4张val的一轮冒烟。冒烟评测入口使用4张val，不读正式test；这些结果不属于论文指标。

修复版不能加载旧B权重冒充新训练；结构元数据和代码SHA会拦截错配。
