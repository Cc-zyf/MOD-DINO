"""SegDINO + unchanged MRF alignment + one local second-point variant.

The off path preserves the original innovation_mrf state_dict names and math.
"""
import torch
from torch import nn
from torch.nn import functional as F
from blocks import _make_scratch
from variant import Variant, VARIANT_ID


class DPTHead(nn.Module):
    def __init__(self, nclass, in_channels, features=128,
                 out_channels=(96, 192, 384, 768), up_factor=4):
        super().__init__()
        if len(out_channels) != 4:
            raise ValueError("DPTHead needs four channel widths")
        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels, width, 1) for width in out_channels
        ])
        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.stem_transpose = None
        self.scratch.output_conv = nn.Conv2d(features * 4, nclass, 1)
        self.proj = nn.ConvTranspose2d(features, features, up_factor,
                                       stride=up_factor, bias=False)

    def forward(self, out_features, patch_h, patch_w, variant=None):
        projected = []
        for i, x in enumerate(out_features):
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            projected.append(self.projects[i](x))
        aligned = [getattr(self.scratch, f"layer{i + 1}_rn")(projected[i])
                   for i in range(4)]
        if variant is not None:
            aligned = variant.aligned(aligned)
        first = self.proj(aligned[0])
        target_hw = first.shape[-2:]
        paths = [first] + [F.interpolate(z, size=target_hw, mode="bilinear",
                                         align_corners=True) for z in aligned[1:]]
        fused = torch.cat(paths, dim=1)
        coarse = self.scratch.output_conv(fused)
        return coarse, {"aligned": aligned, "paths": paths, "fused": fused}


class DPT(nn.Module):
    def __init__(self, encoder_size="small", nclass=1, features=128,
                 out_channels=(96, 192, 384, 768), backbone=None,
                 experiment_mode="on"):
        super().__init__()
        if backbone is None or nclass != 1:
            raise ValueError("A DINOv3 backbone and nclass=1 are required")
        if experiment_mode not in ("on", "off"):
            raise ValueError("experiment_mode must be on or off")
        self.encoder_size = encoder_size
        self.experiment_mode = experiment_mode
        self.variant_id = VARIANT_ID
        self.intermediate_layer_idx = {
            "small": [2, 5, 8, 11], "base": [2, 5, 8, 11],
            "large": [4, 11, 17, 23],
        }
        self.backbone = backbone
        self.variant = Variant(features=features, embed_dim=backbone.embed_dim,
                               enabled=experiment_mode == "on")
        self.variant.patch_backbone(self.backbone)
        self.patch_stride = self.variant.patch_stride
        self.head = DPTHead(nclass, backbone.embed_dim, features,
                            out_channels, up_factor=2 if self.patch_stride == 8 else 4)
        self._last_logits = None

    def lock_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, x, highres=None):
        if x.shape[-2] % self.patch_stride or x.shape[-1] % self.patch_stride:
            raise ValueError("Input height/width must be divisible by patch stride")
        patch_h = x.shape[-2] // self.patch_stride
        patch_w = x.shape[-1] // self.patch_stride
        features = self.backbone.get_intermediate_layers(
            x, n=self.intermediate_layer_idx[self.encoder_size])
        coarse, context = self.head(features, patch_h, patch_w,
                                    self.variant if self.experiment_mode == "on" else None)
        if self.experiment_mode == "on":
            coarse = self.variant.lowres(x, coarse, context)
        logits = F.interpolate(coarse, size=x.shape[-2:], mode="bilinear",
                               align_corners=True)
        if self.experiment_mode == "on":
            logits = self.variant.final(x, logits, context, highres=highres)
        self._last_logits = logits
        return logits

    def auxiliary_loss(self, targets):
        if self._last_logits is None:
            raise RuntimeError("Call forward before auxiliary_loss")
        if self.experiment_mode == "off":
            return self._last_logits.sum() * 0
        return self.variant.auxiliary_loss(targets)
