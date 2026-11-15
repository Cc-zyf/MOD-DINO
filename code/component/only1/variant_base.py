"""Common interface: dense-token SegDINO is always on; enabled toggles only point 3."""
import torch
from torch import nn


class BaseVariant(nn.Module):
    patch_stride = 16          # ONLY: plain base (ViT/16, no dense tokens)
    needs_highres = False
    extra_channels = 0
    replaces_head = False

    def __init__(self, features, embed_dim, enabled=True):
        super().__init__()
        self.enabled = bool(enabled)
        self.features = features
        self.embed_dim = embed_dim
        self._aux = None

    def patch_backbone(self, backbone):
        """ONLY sandbox: plain ViT/16 base -- keep stride 16, no dense tokens."""
        proj = backbone.patch_embed.proj
        if proj.kernel_size != (16, 16) or proj.stride != (16, 16):
            raise ValueError("Expected an unmodified DINOv3 ViT/16 backbone")

    def install_hooks(self, backbone):
        pass

    def prepare(self, image):
        pass

    def after_backbone(self, features, patch_hw):
        pass

    def upsample_first(self, aligned, upsampled):
        return upsampled

    def predict(self, fused, coarse, context):
        return coarse

    def aligned(self, paths):
        return paths

    def paths(self, paths):
        return paths

    def fused(self, fused, context):
        return fused

    def lowres(self, image, coarse, context):
        return coarse

    def final(self, image, logits, context, highres=None):
        return logits

    def auxiliary_loss(self, target):
        if self._aux is None:
            return target.sum() * 0
        return self._aux(target)

    def clear(self):
        self._aux = None
