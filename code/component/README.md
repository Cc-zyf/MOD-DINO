# 消融沙盒使用说明（deformable_lga 作为第三创新点 ③）

> ## ⚠️ 调度铁律（2026-10-07 事故记录，务必遵守）
>
> **1. 本文件的配置表是唯一权威。** 禁止使用 `_driver/run_channel.sh` 里的历史 SPEC 表——其中
> `only3:on:plain`、`v1v3:on:mrf` 已过时且**错误**（会把 only3 跑成 ②+③、把 v1v3 跑成 ①+②+③，
> 2026-10-07 20:27 的真实事故即由此产生，20:36 发现并全部重跑）。
>
> **2. 统一用 `_driver/run_abl.sh` 调度**，参数严格按上表：
> ```
> only1 : off mrf      # 仅① MRF
> only2 : on  plain    # 仅② 密token
> only3 : off plain    # 仅③ deformable（★ 容易错写成 on）
> v1v2  : on  mrf      # ①+②
> v1v3  : off mrf      # ①+③（★ 容易错写成 on）
> v2v3  : on  plain    # ②+③
> all   : on  mrf      # ①+②+③
> ```
> 用法：`bash _driver/run_abl.sh <GROUP> <EM> <MM> <DS> [OUT_ROOT]`
>
> **3. 两条自查判据（跑错必被这两条抓到）**
> - **显存指纹**：`EM=off`（16×16 网格）≈ **1.1GB/任务**；`EM=on`（32×32 网格）≈ **2.5GB/任务**。
>   若 only3/v1v3 通道显存出现 2.5GB，说明②被误开。
> - **ckpt 内嵌配置（最终凭据）**：
>   ```python
>   import torch; print(torch.load("<ckpt>", map_location="cpu", weights_only=False)["experiment_config"])
>   # 必须与上表一致：only3 -> EM='off'+MRF='plain'；v1v3 -> EM='off'+MRF='mrf'
>   ```
>   结果目录名内嵌 `_on_`/`_off_` 标记、runner 日志首行也会写明 `stride16/32`——三者须一致。
>
> **4. 历史结果合法性（已核验）**：A / only1 / only2 / only3 五折 / v1v2 的全部旧结果**配置正确**
> （ckpt 内嵌 config 与目录名标记逐条核对通过），无需重跑。

## 一、八个沙盒总览（2026-10-07 全量代码审计通过）

| 沙盒 | ①MRF | ②密token | ③deformable | 运行配置<br>(EM / MRF_MODE) | trainable 参数量 | 产物目录名前缀 |
|---|---|---|---|---|---|---|
| `A/` | ✗ | ✗ | ✗ | off / plain | 24,077,089 | `v3_06_multiscale_cnn_fifth_path_off_*` ⚠️ |
| `only1/` | ✓ | ✗ | ✗ | off / mrf | 22,682,913 | 同上 ⚠️ |
| `only2/` | ✗ | ✓ | ✗ | on / plain | 23,892,753 | `03_subpatch_local_residual_fix` |
| `only3/` | ✗ | ✗ | ✓ | off / plain | 24,252,585 | `deformable_lga_off_*` |
| `v1v2/` | ✓ | ✓ | ✗ | on / mrf | 22,498,577 | `03_subpatch_local_residual_fix` |
| `v1v3/` | ✓ | ✗ | ✓ | off / mrf | 22,858,409 | `deformable_lga_off_*` |
| `v2v3/` | ✗ | ✓ | ✓ | on / plain | 24,068,249 | `03_subpatch_local_residual_fix` |
| `v1v2v3/` | ✓ | ✓ | ✓ | on / mrf | **22,674,073**（`state_dict`: 22,687,914）| `03_subpatch_local_residual_fix` |

**参数量可加性 = 最强一致性证据**：以 `A = 24,077,089`（trainable 参数；含非训练 buffer 的 `state_dict` 总元素为 `24,090,929`）为基准，① = `−1,394,176`、② = `−184,336`（反卷积缩减 `−196,608` + Conditioner `+12,272`）、③ = `+175,496`，
全部 8 个沙盒实测值**零误差吻合**各自的模块组合 → 没有任何沙盒多带或少带模块。

> ⚠️ **② 的 −184,336 归因（已回代码核查）**：patch 投影层本身参数量为 **±0**（kernel 16×16 不变，stride/padding 不参与参数量计算）。
> `−196,608` 来自 `dpt.py` 的 `up_factor = 2 if self.patch_stride == 8 else 4`（token 网格 16×16 → 32×32 后，解码器反卷积核由 `ConvTranspose2d(128,128,k=4,s=4)` 262,144 缩为 `ConvTranspose2d(128,128,k=2,s=2)` 65,536）；子 patch 局部残差重加权器（Conditioner）新增 `+12,272`，合计 `−184,336`。

> ### ⚠️ 重要：A / only1 的变体壳是 `v3_06`（历史遗留，切勿误用 EM=on）
> `A/variant.py`、`only1/variant.py` 里写着 `VARIANT_ID = "v3_06_multiscale_cnn_fifth_path"`（双尺度 CNN 第五分支），
> 产物目录名也因此带 `v3_06_...` 前缀。**这无害**：该 CNN 分支由 `if enabled:` 门控，A/only1 固定跑 `EM=off`
> → 分支根本不创建（参数量 24.08M / 22.68M 与"纯基座 / 基座+MRF"完全吻合可证）。
> **但绝不能用 `EM=on` 跑 A/only1**——那会静默启用这个废弃分支，跑出一个既不是 A 也不是 only1 的东西。

## 二、代码架构（八个沙盒骨架完全一致）

```
train_segdino.py   (6 行)   → engine.main_train()         训练入口
test_segdino.py    (6 行)   → engine.main_test()          测试入口
engine.py         (~250 行) 参数解析 / 建模型 / 训练循环 / 验证 / HD95 / ckpt 存取（含严格配置校验）
dpt.py                      DPTHead（4 路 1×1 投影 → scratch 对齐层 → 融合 → 输出头）+ DPT（backbone + variant 挂钩）
blocks.py                   MRF 块 + _make_scratch（按 MRF_MODE 环境变量选择对齐卷积实现）
variant.py                  本沙盒的创新模块（VARIANT_ID + Variant 类，经 BaseVariant 钩子接入）
variant_base.py             BaseVariant 接口（patch_backbone / install_hooks / prepare / after_backbone / fused / final …）
variant_helpers.py          局部变体辅助（坐标 / 目标生成；only2 起的沙盒才有）
dataset.py                  FolderDataset + ResizeAndNormalize
```

**三个创新点的接入位置**
| | 机制 | 开关 | 代码位置 |
|---|---|---|---|
| ① MRF | 替换 DPT 对齐卷积（原 3×3 → 残差多感受野空洞卷积）| 环境变量 `MRF_MODE=mrf/plain/gn`，可选 `MRF_DIL=1,2,3` | `blocks.py`（`_make_scratch`/`get_mrf_config`）|
| ② 密 token | patch conv stride 16→8（16×16 → 32×32 网格）| `--experiment_mode on/off` | `variant.py`（`patch_backbone`）|
| ③ deformable | backbone block11 注入可变形局部注意力 | 沙盒内置（含③的 4 个沙盒 engine 有 16 处 deform 代码，其余为 0）| `engine.py` + `variant.py`（`needs_highres`）|

**审计实测的代码差异结构**
- `A` ≡ `only1`、`only2` ≡ `v1v2`、`only3` ≡ `v1v3`、`v2v3` ≡ `v1v2v3`（各自**逐字节相同**），差异只由运行时 `MRF_MODE` 决定；
- 含③的 4 个沙盒（only3/v1v3/v2v3/v1v2v3）engine 有 deform 注入；不含③的 4 个为 0 处；
- only3/v1v3 的 engine 适配 16×16 网格（`_div`），v2v3/v1v2v3 适配 32×32——**配置用错会 fail-loud 报 shape 错，不会静默出错**。

## 三、逐沙盒详细说明
每个沙盒目录下有各自的 `README.md`：本沙盒定位、训练/测试启动指令、参数修改位置、架构与数据流、注意事项。

## 四、2³ 消融矩阵（五折 Dice，当前定版权威值）

> 数据来源：`results/component/component_summary.csv`（由 `tools/collect_metrics.py` 从各折 `summary.json` 采集，160 行全部可追溯）。
> 完整模型即 `v1v2v3`，论文中称 **MOD-DINO**。

| 组 | ① | ② | ③ | BUSI | DDTI | UDIAT | TN3K | 四集均值 |
|---|---|---|---|---|---|---|---|---|
| A（基座）| ✗ | ✗ | ✗ | 0.7975±0.0139 | 0.7875±0.0279 | 0.7948±0.0307 | 0.8242±0.0043 | 0.8010 |
| only1 | ✓ | ✗ | ✗ | 0.7979±0.0125 | 0.7904±0.0209 | 0.8011±0.0297 | 0.8273±0.0035 | 0.8042 |
| only2 | ✗ | ✓ | ✗ | 0.8152±0.0177 | 0.8216±0.0183 | 0.8476±0.0146 | 0.8437±0.0050 | 0.8320 |
| only3 | ✗ | ✗ | ✓ | 0.8013±0.0063 | 0.7875±0.0213 | 0.7971±0.0353 | 0.8278±0.0051 | 0.8034 |
| v1v2 | ✓ | ✓ | ✗ | 0.8176±0.0196 | 0.8233±0.0258 | 0.8551±0.0170 | 0.8445±0.0025 | 0.8351 |
| v1v3 | ✓ | ✗ | ✓ | 0.7989±0.0097 | 0.7878±0.0164 | 0.7982±0.0349 | 0.8313±0.0011 | 0.8041 |
| v2v3 | ✗ | ✓ | ✓ | 0.8169±0.0121 | 0.8274±0.0235 | 0.8561±0.0277 | 0.8452±0.0033 | 0.8364 |
| **v1v2v3（MOD-DINO）** | ✓ | ✓ | ✓ | **0.8208±0.0144** | **0.8300±0.0167** | **0.8608±0.0140** | **0.8476±0.0035** | **0.8398** |

> 注：`v1v2` 的 TN3K 为五折均值 0.8445（旧文档中的 0.8461 是当时仅完成 fold0 的单折值，已更正）。

## 运行模板（以 only3 BUSI fold0 为例）

```bash
MRF_MODE=plain MRF_DIL=1,2,3 python 五折/code/only3/train_segdino.py \
  --data_dir 五折/splits_folds/BUSI_fold0 --dataset BUSI \
  --input_h 256 --input_w 256 --dino_size s \
  --repo_dir /home/zyf/Desktop/code/model_compare/segdino-main/dinov3 \
  --dino_ckpt /home/zyf/Desktop/code/model_compare/segdino-main/web_pth/dinov3_vits16_pretrain.pth \
  --img_dir_name img --label_dir_name mask --mask_ext .png \
  --epochs 50 --batch_size 4 --lr 1e-4 --seed 42 \
  --mode unfrozen --experiment_mode off \
  --save_dir <runs 目录>
# test 同参数（--experiment_mode off），--save_root <结果目录> --ckpt <best.pth>
```

**关键对应关系**：
- ① MRF 的开关 = 环境变量 `MRF_MODE`（`mrf`=开，`plain`=关；DIL 固定 1,2,3）；
- ② 密 token 的开关 = `--experiment_mode`（`on`=stride 8 / 32×32 网格，`off`=stride 16 / 16×16 网格）；
- ③ deformable 的开关 = 使用哪个沙盒（四个沙盒的 engine 都内置 block11 deform 注入，无独立开关）。

**已验证**（2026-10-07 冒烟）：四沙盒在各自配置下前向/反向均通过，deform 梯度流动正常；
only3/v1v3 的 deform 注入网格已随 ② 关闭自动切到 16×16（engine.py 内 `_div` 逻辑），无 shape 冲突。

