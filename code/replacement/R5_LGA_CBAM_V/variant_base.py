"""Shared no-op interface copied into each independent sandbox."""
import torch
from torch import nn


class BaseVariant(nn.Module):
    patch_stride = 16
    needs_highres = False

    def __init__(self, features, embed_dim, enabled=True):
        super().__init__()
        self.enabled = bool(enabled)
        self.features = features
        self.embed_dim = embed_dim
        self._aux = None

    def patch_backbone(self, backbone):
        pass

    def aligned(self, paths):
        return paths

    def lowres(self, image, coarse, context):
        return coarse

    def final(self, image, logits, context, highres=None):
        return logits

    def auxiliary_loss(self, target):
        if self._aux is None:
            return target.sum() * 0
        return self._aux(target)
