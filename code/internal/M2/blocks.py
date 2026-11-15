"""blocks.py —— 创新沙盒：残差多感受野对齐块（替换原 3×3 layer*_rn）。

通过环境变量在运行时选择模式（_make_scratch() 被调用时读取，每次构建都会
打印当前模式；训练与测试进程必须使用同一模式，权重不可跨模式混用）：

  MRF_MODE=mrf     [实验C] 残差多感受野块：1×1投影 → 三路DWConv求和
                   → GroupNorm → GELU → 1×1 → 与投影残差相加
  MRF_MODE=gn      [实验B] 原 3×3 Conv + GroupNorm + GELU（控制"单纯加非线性"）
  MRF_MODE=plain   [实验A] 原版 3×3 Conv（权重名与原版逐字兼容，可直接加载基线权重）

仅 mrf 模式支持 MRF_DIL 环境变量设置空洞率，逗号分隔：
  MRF_DIL=1,2,3   （默认；有效采样覆盖 3×3/5×5/7×7 网格位置）
  MRF_DIL=1,1,1   [实验D] 同感受野对照：与默认参数量完全相同，用于剥离
                  "不同感受野"与"模块结构本身"的贡献

说明：DINO 特征经自注意力已含全局信息，此处的 dilation 只改变 token 网格上的
采样覆盖（空洞 3×3 仍只采样 9 个位置，不等价于密集 5×5/7×7 卷积），
不代表网络在原图上的实际感受野。

接口与原版一致：_make_scratch(in_shape, out_shape, groups=1, expand=False)。
mrf 模式仅支持 groups=1；expand=True 一律报错（未实现，避免静默失效）。
"""
import os
import torch
from torch import nn


class MRFBlock(nn.Module):
    """残差多感受野对齐块：Cin → out_c，空间尺寸不变。"""

    def __init__(self, in_c, out_c=128, dilations=(1, 2, 3), gn_groups=8):
        super().__init__()
        if not isinstance(gn_groups, int) or gn_groups <= 0:
            raise ValueError(f"gn_groups 必须为正整数（当前 {gn_groups}）")
        if out_c % gn_groups != 0:
            raise ValueError(
                f"out_c 必须能被 gn_groups 整除（out_c={out_c}, gn_groups={gn_groups}）")
        self.proj = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
        self.dw = nn.ModuleList([
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=d, dilation=d,
                      groups=out_c, bias=False)
            for d in dilations
        ])
        self.norm = nn.GroupNorm(gn_groups, out_c)
        self.act = nn.GELU()
        self.fuse = nn.Conv2d(out_c, out_c, kernel_size=1, bias=False)

    def forward(self, x):
        p = self.proj(x)                                # 通道统一: Cin → 128
        s = self.dw[0](p)
        for dw in self.dw[1:]:
            s = s + dw(p)                               # 多感受野求和（无注意力）
        return p + self.fuse(self.act(self.norm(s)))    # 残差修正


def get_mrf_config():
    """读取并校验当前 MRF 配置（训练保存与测试校验共用同一解析规则）。

    返回 {"mode": str, "dilations": list|None}；非 mrf 模式下 dilations 为 None。
    """
    # ABLATION M2: 本沙盒锁定 MRF_MODE=mrf + MRF_DIL=1,1,1（① 内部消融：空洞率退化，等参数量）
    EXPECTED_MRF_MODE = "mrf"
    EXPECTED_MRF_DIL = "1,1,1"
    mode = os.environ.get("MRF_MODE", EXPECTED_MRF_MODE).strip().lower()
    if mode != EXPECTED_MRF_MODE:
        raise RuntimeError(
            f"[ABL-CHECK] 沙盒 M2 锁定 MRF_MODE={EXPECTED_MRF_MODE}，"
            f"但当前环境为 {mode!r}（避免误跑成完整模型）")
    if mode not in ("mrf", "gn", "plain"):
        raise ValueError(f"未知 MRF_MODE: {mode}，可选 mrf/gn/plain")

    dilations = None
    if mode == "mrf":
        dil_str = os.environ.get("MRF_DIL", EXPECTED_MRF_DIL).strip()
        try:
            dilations = [int(x.strip()) for x in dil_str.split(",")]
        except ValueError as exc:
            raise ValueError(
                f"MRF_DIL 必须是三个正整数，例如 1,2,3（当前: '{dil_str}'）") from exc
        if len(dilations) != 3 or any(d <= 0 for d in dilations):
            raise ValueError(
                f"MRF_DIL 必须包含三个正整数（当前解析结果: {dilations}）")
        if dilations != [1, 1, 1]:
            raise RuntimeError(
                f"[ABL-CHECK] 沙盒 M2 锁定 MRF_DIL={EXPECTED_MRF_DIL}，"
                f"但当前为 {dilations}（避免误跑成 1,2,3 完整模型）")
    return {"mode": mode, "dilations": dilations}


def _make_scratch(in_shape, out_shape, groups=1, expand=False):
    """签名与原版一致；内部按 MRF_MODE（调用时读取）构建四种对齐卷积。"""
    cfg = get_mrf_config()
    mode = cfg["mode"]

    if expand:
        raise NotImplementedError("本沙盒不支持 expand=True（原版调用恒为 False）")

    if mode == "mrf":
        if groups != 1:
            raise ValueError(f"mrf 模式仅支持 groups=1（当前 {groups}）")
        dilations = tuple(cfg["dilations"])
        print(f"[blocks] MRF_MODE=mrf  dilations={dilations}")
        layers = [MRFBlock(cin, out_shape, dilations=dilations)
                  for cin in in_shape]
    elif mode == "gn":
        if out_shape % 8 != 0:
            raise ValueError(f"gn 模式要求 out_shape 能整除 8（当前 {out_shape}）")
        print(f"[blocks] MRF_MODE=gn   groups={groups}")
        layers = [nn.Sequential(
            nn.Conv2d(cin, out_shape, kernel_size=3, stride=1, padding=1,
                      bias=False, groups=groups),
            nn.GroupNorm(8, out_shape),
            nn.GELU(),
        ) for cin in in_shape]
    else:  # plain：与原版逐字一致（bias=False），权重名 layer*_rn.weight
        print(f"[blocks] MRF_MODE=plain groups={groups}")
        layers = [nn.Conv2d(cin, out_shape, kernel_size=3, stride=1, padding=1,
                            bias=False, groups=groups)
                  for cin in in_shape]

    scratch = nn.Module()
    for i, rn in enumerate(layers, start=1):
        setattr(scratch, f"layer{i}_rn", rn)
    return scratch
