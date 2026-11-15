"""Two-scale spatial CNN branch; alternative to the single-scale fifth path."""
import torch
from torch import nn
from torch.nn import functional as F
from variant_base import BaseVariant

VARIANT_ID = "v3_06_multiscale_cnn_fifth_path"


class Variant(BaseVariant):
    extra_channels = 128

    def __init__(self, features, embed_dim, enabled=True):
        super().__init__(features, embed_dim, enabled)
        self._detail = None
        if enabled:
            with torch.random.fork_rng(devices=[]):
                self.stem = nn.Sequential(
                    nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
                    nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                )
                self.local = nn.Conv2d(64, 64, 3, padding=1)
                self.context = nn.Conv2d(64, 64, 3, stride=2, padding=1)
                self.combine = nn.Sequential(nn.Conv2d(128, features, 1), nn.GroupNorm(8, features), nn.GELU())

    def prepare(self, image):
        base = self.stem(image)
        local = self.local(base)
        global_context = F.interpolate(self.context(base), size=base.shape[-2:], mode="bilinear", align_corners=True)
        self._detail = self.combine(torch.cat((local, global_context), dim=1))

    def fused(self, fused, context):
        if self._detail is None:
            raise RuntimeError("Multiscale CNN stream was not prepared")
        detail = F.interpolate(self._detail, size=fused.shape[-2:], mode="bilinear", align_corners=True)
        return torch.cat((fused, detail), dim=1)

    def clear(self):
        super().clear()
        self._detail = None
