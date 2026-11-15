# 六组模块替换消融实验

服务器根目录：

```text
/home/zyf/Desktop/compara_model/segdino/五折/模块替换消融/六替换沙盒
```

本目录单独管理“用其他模块替换我们的模块”的实验。内部消融仍在原来的“新消融沙盒”，两套实验分开呈现。

## 1. 六个实验与不变项

每组均以当前正式三创新点全开模型为基座，只替换下表指定的位置。正式全开作为共同对照，不需要为每行再重复训练。

| 文件夹 | 替换位置 | 具体实现 | 其余两点 | 运行方式 |
|---|---|---|---|---|
| R1_MRF_ASPP | 四路MRF对齐块 | 各路先投影至128；1×1、3×3空洞率1/2/3、全局池化共5路，每路32通道；拼接融合至128并加投影残差 | ODTSA κ=0.05、原LGA保留 | 新训练 |
| R2_MRF_RFB | 四路MRF对齐块 | 各路投影至128；4个32通道分支，组合1×1、非对称1×3/3×1或1×5/5×1及空洞卷积；拼接融合并加残差 | ODTSA κ=0.05、原LGA保留 | 新训练 |
| R3_ODTSA_StaticOverlap | 图像到token的ODTSA | k16/s8/p4预训练投影，κ=0，自适应重组不影响输出 | 原MRF、原LGA保留 | 优先复用K0 |
| R4_ODTSA_ConvStem | 整个图像到token入口 | 3次3×3 stride2卷积，3→48→96→192，再1×1至384；GN8+GELU；256→32网格 | 原MRF、原LGA保留 | 新训练 |
| R5_LGA_CBAM_V | 最后一个Transformer块中V局部分支 | Patch V→通道注意力（共享平均/最大池化MLP，r=16）→空间注意力（7×7）→零初始化384→384输出投影→加到原全局Attention输出 | 原MRF、ODTSA κ=0.05保留 | 新训练 |
| R6_LGA_DWConv_V | 同一V局部分支 | Patch V→3×3 DWConv→零初始化384→384投影→加到原全局Attention输出 | 原MRF、ODTSA κ=0.05保留 | 优先复用D2 |

ASPP/RFB/CBAM均为匹配本模型接口的适配版本，不是对应论文完整网络的官方复现。MRF各路输入分别为96/192/384/768通道，输出统一128，空间尺寸不变。两种V分支都保留原Q/K/V、RoPE及全局SDPA，只处理patch V，prefix输出不增加局部残差。

ConvStem的入口权重随机初始化，Transformer权重继续来自同一DINOv3预训练文件。它不能做到入口预训练权重逐字迁移，因此结果同时反映入口结构和初始化差异，论文应披露。其接口仍为[B,384,H/8,W/8]。

本轮不改变既有LGA采样坐标约定，不调整正式实验，也不启动新训练。

## 2. K0和D2如何复用

原结果分别位于：

```text
五折/模块内部消融/新消融沙盒/K0/result
五折/模块内部消融/新消融沙盒/D2/result
```

R3和R6各自保留可独立运行的源码，但不复制旧权重。运行队列时先核对完成标记、实际配置ID、best.pth的SHA256与测试summary一致性；符合条件后，在新实验对应折的result目录写入`reuse_manifest.json`，指向真实原始结果。

已有K0或D2结果不需要再训练。缺失的折可由本实验队列补跑；若只想核对复用，使用`--reuse-only`，此时不训练缺失折。

K0保留了计算图中的条件器，但κ=0使输出与静态投影一致。因此可复用其准确率对照，效率表应另外测真正的静态卷积入口，不能把K0计算开销当作静态入口开销。

## 3. 后续训练指令

先进入根目录：

```bash
cd /home/zyf/Desktop/compara_model/segdino/五折/模块替换消融/六替换沙盒
```

只预览，不训练：

```bash
python3 run_queue.py --dry-run
```

只检查并登记K0/D2复用，不训练：

```bash
python3 run_queue.py --sandboxes R3_ODTSA_StaticOverlap R6_LGA_DWConv_V --reuse-only
```

先做BUSI、TN3K，两集五折、6个动态通道：

```bash
nohup python3 -u run_queue.py --datasets BUSI TN3K --channels 6 > queue_BUSI_TN3K.log 2>&1 &
```

直接做四集五折：

```bash
nohup python3 -u run_queue.py --channels 6 > queue_all.log 2>&1 &
```

只跑某一替换（其他参数同样可选）：

```bash
python3 R1_MRF_ASPP/run.py --datasets BUSI DDTI --folds 0 --channels 2
```

四个新模块×四数据集×五折=80次新增训练，另40格优先引用K0/D2。若只跑BUSI+TN3K，则40次新增训练。不要同时执行以上多个有重叠实验的命令；每个沙盒的独占锁会阻止重复队列。六通道是本队列内部上限，不会自动限制服务器上其他项目的并发；正式开跑前应确认GPU余量。

## 4. 配方、保存与中断处理

沿用原固定划分、输入256×256、全参训练、50轮、batch4、AdamW、lr/weight_decay均1e-4、seed42、无新辅助损失；各折自己的val Dice选best，随后测试。验证batch1。TN3K五个模型仍使用官方固定614例test，不重新划分官方test。

```text
每个沙盒/
├── README.md
├── run.py
├── engine.py                 # 配置严格校验及目标替换挂载
├── replacement_modules.py    # 新模块实现（R1/R2/R4/R5）
├── replacement_spec.py       # 固定实验身份
├── train_fast.py / test_fast.py
├── verification_report.json
└── result/<数据集>/foldN/
    ├── runs/ckpts/best.pth、latest.pth
    ├── runs/epoch_summary.jsonl、TRAIN_COMPLETE.json
    ├── results/<测试输出目录>/test_metrics.csv、summary.json
    ├── logs/train.log、test.log
    └── reuse_manifest.json   # 仅复用格
```

队列动态补位，一个任务完成即可启动下一个，不按沙盒整组等待。训练后立即排测试。独立输出与实验ID、源码哈希共同防止权重混用；不会覆盖正式源代码或旧消融结果。

只保存逐轮loss/val/时间、权重、逐病例测试指标，不启用逐算子全层诊断。新替换组测试使用无梯度推理。

已完成的训练/测试可以跳过；发现半途训练目录时直接停止并提示，不自动删除、不假装严格断点续训。现有训练保存方式不含AdamW/RNG状态，断电后需先检查并归档未完成折，再按原配方重跑。不要在已有训练子进程仍运行时再次启动队列。

## 5. 核验与结果解释

交付检查在CPU执行：256×256真实模型前向；64×96非方形前向；连续两次反传；新增模块梯度非零；梯度有限；无参数重复注册；输出接口正确。人工数据训练次数为0。

| 实验 | 全模型参数量 |
|---|---:|
| 正式三点全开 | 22,674,073 |
| R1 ASPP | 23,153,049 |
| R2 RFB | 22,929,817 |
| R3 K0静态输出 | 22,674,073（含未发挥输出作用的条件器） |
| R4 ConvStem | 22,649,945 |
| R5 CBAM-V | 22,664,947 |
| R6 DWConv-V | 22,649,873 |

这些是接口一致的替换实验，不是严格等参数实验。论文表格同时列出参数量、FLOPs及实测时延；不能仅凭参数量估算时延。

结果应逐数据集报告五次模型的均值±样本标准差（ddof=1）、IoU、HD95有限值均值及inf/空预测计数。BUSI/DDTI/UDIAT是固定五折；TN3K是同一官方测试集上五个已定义模型的结果，描述时须区分。

分析优先比较正式全开与同折替代模块，并核对病例ID和测试清单。不要挑每行最好的折或用测试集选择结构/轮次。替换结果未出来前，不预设我们的模块一定优于替代方法。模块替换、模块间开关、模块内部消融分别组织成独立表格。

## 6. 最后一次源码复核与接续安排

四个新替换实验（R1/R2/R4/R5）的模型母版明确来自：

```text
/home/zyf/Desktop/compara_model/segdino/五折/code/v1v2v3
```

正式`candidate_config.py`逐字保留，默认κ=0.05；`blocks.py`、`candidate_projection.py`、`dpt.py`、`variant.py`、`dataset.py`等16个文件与正式版本逐字一致。`engine.py`完整保留正式代码，在末尾添加目标替换的封装。`train_fast.py/test_fast.py`只是共享的轻量训练评估驱动，不实现C1/C2/C3/M1/M2/D1等任何结构消融。

因此，R1/R2不会同时关闭ODTSA的条件器，R4不会删掉MRF或LGA，R5不会同时改MRF空洞率或ODTSA强度。R3的κ=0、R6的DWConv则是各自明确定义的替换目标，并非意外混入的配置。

复查修正了CBAM构建时的随机数消耗干扰：四个新实验中，目标替换以外的共享参数初值均与正式全开模型一致。原D2保留历史实现，构建不同分支会改变后续条件器的随机初值；它仍可作为结构替换实验复用，但不能称为“所有未替换张量初值逐位一致”的严格初始化配对实验。

队列进一步核对数据集/折号、κ、测试病例ID集合、CSV和summary均值、checkpoint SHA256及数据文件配对；会拒绝重复命令参数、错误来源和半成品输出。队列锁由训练/测试子进程继承，即使父队列异常退出，也不能重复启动同一沙盒。

已授权接到前面的K0/K10任务之后，使用6通道。`launch_after_strengths.py`等待两套前序队列结束，验证四集五折完成且无遗留进程后，自动进入替换实验队列。日志为`followup_after_strengths.log`。所有新结果仍位于各自沙盒`result/<数据集>/foldN/{runs,results,logs}`。

本次复核证据：`formal_source_review.json`、`initialization_review.json`、`verification_report.json`、`queue_review.json`及`final_review.json`。这些验证不替代真实训练效果与显存峰值检查。

