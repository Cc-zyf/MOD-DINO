"""Targets and coordinates used by locally supplied variants."""
import torch
from torch.nn import functional as F


def center_target(mask, hw, sigma=2.0):
    # Compute the centroid before resizing: nearest-neighbor downsampling may
    # erase the tiny lesion that this location target is meant to preserve.
    mask = mask.float()
    _, _, full_h, full_w = mask.shape
    h, w = hw
    yy, xx = torch.meshgrid(torch.arange(h, device=mask.device),
                            torch.arange(w, device=mask.device), indexing="ij")
    source_y = torch.arange(full_h, device=mask.device)[None, None, :, None]
    source_x = torch.arange(full_w, device=mask.device)[None, None, None, :]
    mass = mask.sum((2, 3), keepdim=True).clamp_min(1)
    cy = (mask * source_y).sum((2, 3), keepdim=True) / mass * (h - 1) / max(full_h - 1, 1)
    cx = (mask * source_x).sum((2, 3), keepdim=True) / mass * (w - 1) / max(full_w - 1, 1)
    heat = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    return heat * (mask.sum((2, 3), keepdim=True) > 0)
