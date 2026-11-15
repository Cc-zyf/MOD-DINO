# 最新第二点：三个模块组合消融沙盒

建立日期：2026-10-24。服务器根目录：

`/home/zyf/Desktop/compara_model/segdino/第二创新点尝试/最终选择`

## 固定结构定义

| 沙盒 | ①MRF | ②预训练兼容自适应重叠密集令牌编码 | ③Deformable-LGA | 实测可训练参数 |
|---|---|---|---|---:|
| only2 | 关，四路普通3×3对齐 | 开 | 关，不创建偏移/融合投影 | 23,892,753 |
| v1v2 | 开，d=1/2/3 | 开 | 关，不创建偏移/融合投影 | 22,498,577 |
| v2v3 | 关，四路普通3×3对齐 | 开 | 开，block索引11 | 24,068,249 |
| 现存03_subpatch_local_residual_fix | 开 | 开 | 开 | 已有完整四集结果，未改动 |

这三组的②都不是旧的“只改步长”：都包含k16/s8/p4密token、四象限共享预训练核贡献分解、局部残差与GN校准、3×3/5×5深度卷积条件预测器、有界全局增益和分组贡献重组，κ=0.05。

三个沙盒的candidate_projection.py与现存完整方案逐字节相同。只有MRF/LGA组合和必要的元数据、入口、核验适配不同；数据、损失、指标与日志引擎未改。

## 实验矩阵怎么填

如果最新②作为最终第二点，含②的四格使用新版本：

- 仅②：本次only2；
- ①+②：本次v1v2；
- ②+③：本次v2v3；
- ①+②+③：现存03_subpatch_local_residual_fix完整结果。

不含②的A、only1、only3、v1v3可以在核对相同划分和训练/评估口径后复用现有结果。不能把旧only2/v1v2/v2v3结果改名当新②消融。完整模型无需为了建这三个沙盒再重训。

## 验证状态

- 三组全部通过单位投影初始等价及完整模型方形/非方形输入初始等价（相对于对应不含新增子patch分支的参考结构）；
- MRF实际实例数分别0/4/0，LGA偏移参数和融合参数实际存在状态分别false/false/true；
- 新增参数均12,272，无重复Parameter注册，真实图像BCE五步反传验证上游接通；
- 日志记录不改变前向输出，检查点配置/强度/组合错配被拒绝；
- 每组BUSI、DDTI各8张train＋4张val跑一轮，保存/加载/评测端均通过；冒烟测试入口只读取四张验证图，不读取正式test；
- 正式50轮训练未启动，正式测试未启动。微型冒烟不代表最终训练指标。

验证记录在各沙盒verification_report.json及result/_verification下，总记录为根目录“三组合沙盒_验证结果_20261024.json”。

## 运行方式

每个沙盒独立运行。例如only2：

```bash
cd /home/zyf/Desktop/compara_model/segdino/第二创新点尝试/最终选择/only2
PY=/home/zyf/anaconda3/envs/segdino310/bin/python

# 只检查计划、路径，不训练；默认四集各5次
$PY run.py

# 将来启动正式四集实验
$PY -u run.py --execute --max_parallel 4

# 若先做BUSI/DDTI
$PY -u run.py --execute --datasets BUSI DDTI --run_name seed42_busi_ddti --max_parallel 4
```

v1v2、v2v3更换cd路径即可。默认max_parallel=2，允许显式1–8，空闲显存低于4GB则等待，不改batch、不静默重试OOM。每个沙盒自身并发独立计算，不能把三个各8并发视为全局总8并发。

默认配方：原DINOv3预训练初始化、256²、全参训练、50轮、bs4、AdamW lr=wd=1e-4、BCE、无调度器和新增增强/辅助loss、seed42。最佳权重由本数据集自己的val Dice选择，训练全部完成后自动逐份测试。

四集各5次，每沙盒20次训练＋20次测试；三个沙盒合计60次训练＋60次测试。TN3K保持官方614张固定test，现有五个训练/验证折不动，不是把官方test重新五等分。

## 产物与保护

```text
<沙盒>/result/seed42_5fold/
├── plan.json / status.json / all_results.json
└── <BUSI|DDTI|UDIAT|TN3K>/fold<0..4>/
    ├── job.json / TRAIN_DONE.json / TEST_DONE.json / DONE.json / train.log
    ├── runs/ckpts/best.pth、latest.pth
    ├── runs/epoch_summary.jsonl、train_steps.jsonl、validation_cases.jsonl
    ├── runs/diagnostics/
    └── test_attempt001/.../test_metrics.csv、summary.json
```

模块组合由combination.py锁定；训练/测试元数据包含组合标识、开关、强度和源码SHA。保持experiment_mode=on，该开关不是移除MRF或LGA的手段。

源码变动后run.py拒绝过期核验。已完成训练的任务仅在--resume且指纹和best哈希匹配时跳过训练；评测未完成则新建test_attempt002等目录重试评测，保留旧现场，不重训。半截训练拒绝覆盖，不从头静默重跑。默认逐批逐层日志体积较大，与近期完整方案相同；请留意磁盘占用。

已有完整模型目录、已有best和旧实验结果均未覆盖或复制进三个新组合。

## 2026-10-24 二次独立复审

修复仅涉及run.py，不改模型：

1. 使用进程级排他锁，异常退出后的旧锁可识别处理。正常释放后锁文件保留元数据，不能仅凭文件存在判断仍在运行。
2. 区分训练完成与评测完成；评测失败可以--resume继续，使用独立attempt目录，避免覆盖或重训。
3. 复用测试结果时同时核对on模式、组合元数据、最佳权重SHA、病例ID、CSV均值及空预测/HD95无限值计数。
4. 启动前检查三种split的图像/mask配对，记录文件名、大小、mtime清单指纹；TN3K测试数量锁定614。该指纹不是所有图像像素的SHA；训练期仍保留原数据审计。
5. 自动汇总Dice/IoU/HD95及样本标准差、异常计数和逐折CSV，修正入口旧说明中误写的“默认两任务”。

三组重新通过完整模型核验；每组13项纯模拟调度边界检查通过。模拟测试不代表真实50轮训练，也未读取正式测试图像。正式训练仍未启动。
