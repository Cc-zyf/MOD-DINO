"""Main ViT/16 weights at stride 8, with a 32x32 token grid."""
from torch import nn
from variant_base import BaseVariant

VARIANT_ID = "deformable_lga"


class Variant(BaseVariant):
    def __init__(self, features, embed_dim, enabled=True):
        super().__init__(features, embed_dim, enabled)
        self.patch_stride = 8 if enabled else 16

    def patch_backbone(self, backbone):
        if not self.enabled:
            return
        proj = backbone.patch_embed.proj
        if proj.kernel_size != (16, 16) or proj.stride != (16, 16):
            raise ValueError("Expected DINOv3 ViT/16 patch projection")
        new = nn.Conv2d(proj.in_channels, proj.out_channels, 16, stride=8,
                        padding=4, bias=proj.bias is not None)
        new.load_state_dict(proj.state_dict(), strict=True)
        backbone.patch_embed.proj = new
        backbone.patch_embed.patch_size = (8, 8)
        backbone.patch_size = 8
