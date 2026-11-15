"""Self-contained training/testing driver; copied unchanged into every sandbox."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from blocks import get_mrf_config
from dataset import FolderDataset, ResizeAndNormalize
from dpt import DPT
from variant import VARIANT_ID as SOURCE_VARIANT_ID
from candidate_config import KIND, DEFAULT_STRENGTH, CANDIDATE_ID
from candidate_projection import install_candidate
VARIANT_ID = CANDIDATE_ID


def parser(train):
    p = argparse.ArgumentParser(description=f"MRF + {VARIANT_ID}")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--dataset", required=True, choices=["BUSI", "DDTI", "TN3K", "UDIAT"])
    p.add_argument("--input_h", type=int, default=256)
    p.add_argument("--input_w", type=int, default=256)
    p.add_argument("--dino_size", choices=["s", "b"], default="s")
    p.add_argument("--repo_dir", required=True)
    p.add_argument("--dino_ckpt", required=True)
    p.add_argument("--img_dir_name", default="img")
    p.add_argument("--label_dir_name", default="mask")
    p.add_argument("--mask_ext", default=".png")
    p.add_argument("--mode", choices=["frozen", "unfrozen"], default="unfrozen")
    p.add_argument("--experiment_mode", choices=["on", "off"], default="on")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=4 if train else 1)
    p.add_argument("--candidate_strength",type=float,default=DEFAULT_STRENGTH)
    p.add_argument("--probe_images",type=int,default=8)
    p.add_argument("--trace_every",type=int,default=1)
    if not train:
        p.add_argument("--candidate_eval_mode",choices=["on","base","translation_only","scale_only","spatial_mean","permuted"],default="on")
    if train:
        p.add_argument("--epochs", type=int, default=50)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--weight_decay", type=float, default=1e-4)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--save_dir", required=True)
    else:
        p.add_argument("--ckpt", required=True)
        p.add_argument("--save_root", required=True)
    return p


def config(args):
    root=Path(__file__).resolve().parent
    names=['engine.py','candidate_config.py','candidate_projection.py','runtime_driver.py','diagnostics.py','audit_data.py',
           'blocks.py','dpt.py','dataset.py','variant.py','variant_base.py','variant_helpers.py']
    return {'schema':4,'variant':CANDIDATE_ID,'source_variant':SOURCE_VARIANT_ID,
        'candidate':{'kind':KIND,'strength':args.candidate_strength,
            'input_interface':'dense_projection_k16_s8_p4','hidden_channels':24,'dw_kernels':[3,5],'geometry_scale_bound':0.1,'conditioner':'local_residual_groupnorm_no_output_bias_v1','global_gain_bound':0.1,'descriptor_gain':0.1,'groupnorm_groups':6,'subpatch_groups':6,'subpatch_quadrants':4,'anchor':'exact original Conv plus zero-anchored correction'},
        'experiment_mode':args.experiment_mode,'mrf':get_mrf_config(),
        'dino_size':args.dino_size,'input_size':[args.input_h,args.input_w],'mode':args.mode,
        'data_root':str(Path(args.data_dir).resolve()),'dataset':args.dataset,
        'mask_ext':args.mask_ext,'img_dir_name':args.img_dir_name,'label_dir_name':args.label_dir_name,
        'deformable':True,'code_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}}


def build_model(args):
    if args.mode!='unfrozen' or args.experiment_mode!='on' or args.dino_size!='s':
        raise ValueError('Requires full unfrozen original v1v2v3 base, not frozen or stride16 off')
    if get_mrf_config()!={'mode':'mrf','dilations':[1,2,3]}:
        raise ValueError('Requires MRF_MODE=mrf MRF_DIL=1,2,3')
    if min(args.input_h,args.input_w)<32 or args.input_h%8 or args.input_w%8:
        raise ValueError('input must be >=32, divisible by8')
    if not 1<=args.probe_images<=16:raise ValueError('probe_images must be 1..16')
    if args.trace_every<1:raise ValueError('trace_every must be >=1')
    if args.mode == "frozen" and args.experiment_mode == "on" and VARIANT_ID in (
            "05_overlap_patch", "09_dense_tokens"):
        raise ValueError("Patch-projection replacement requires --mode unfrozen")
    entry = "dinov3_vits16" if args.dino_size == "s" else "dinov3_vitb16"
    backbone = torch.hub.load(args.repo_dir, entry, source="local",
                              weights=args.dino_ckpt)
    model = DPT(encoder_size="small" if args.dino_size == "s" else "base",
                nclass=1, backbone=backbone,
                experiment_mode=args.experiment_mode)
    if args.mode == "frozen":
        model.lock_backbone()
    _enable_deformable(model, (args.input_h // 8, args.input_w // 8))
    install_candidate(model,args.candidate_strength)
    return model


def make_loader(args, split, needs_highres):
    ds = FolderDataset(root=os.path.join(args.data_dir, args.dataset), split=split,
                       img_dir_name=args.img_dir_name,
                       label_dir_name=args.label_dir_name,
                       mask_ext=args.mask_ext,
                       transform=ResizeAndNormalize((args.input_h, args.input_w)),
                       return_highres=needs_highres)
    return DataLoader(ds, batch_size=args.batch_size if split != "val" else 1,
                      shuffle=(split == "train"), num_workers=args.num_workers,
                      drop_last=(split == "train"))


def unpack(batch, device):
    image, target, meta = batch[:3]
    highres = batch[3].to(device) if len(batch) == 4 else None
    return image.to(device), target.to(device), meta, highres


def batch_scores(logits, target):
    pred = (torch.sigmoid(logits) > 0.5).float()
    gt = (target > 0.5).float()
    inter = (pred * gt).sum(dim=(2, 3))
    pred_sum = pred.sum(dim=(2, 3))
    gt_sum = gt.sum(dim=(2, 3))
    dice = (2 * inter + 1e-6) / (pred_sum + gt_sum + 1e-6)
    iou = (inter + 1e-6) / (pred_sum + gt_sum - inter + 1e-6)
    return dice.flatten(), iou.flatten()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    dices, ious = [], []
    for batch in loader:
        image, target, _, highres = unpack(batch, device)
        output = model(image, highres=highres)
        d, i = batch_scores(output, target)
        dices.extend(d.cpu().tolist())
        ious.extend(i.cpu().tolist())
    return float(np.mean(dices)), float(np.mean(ious))


def save_ckpt(path, model, args, epoch, val_dice, val_iou):
    torch.save({"state_dict": model.state_dict(), "experiment_config": config(args),
                "epoch": epoch, "val_dice": val_dice, "val_iou": val_iou,
                "train_args": vars(args)}, path)


# --- Deformable LGA MVP (third-innovation candidate) ---
# Single-block (block 11) deformable local attention appended via ZERO-INIT
# projection: Y = Y_base + ZeroProj(Y_deform) -> step-0 bitwise equal to base.
# K=4 offsets learned from value features; grid_sample-based sampling.
# Monkey-patch of the target block's attn.compute_attention (same rationale
# as ASSR: SDPA hides logits; bias channel asserted away in source).
import types as _types


def _enable_deformable(model, hw, block_idx=11, k_points=4, offset_range=2.0):
    Hh, Ww = hw
    n_patch = Hh * Ww
    C = model.backbone.blocks[block_idx].attn.qkv.in_features

    offset_conv = nn.Conv2d(C // 1, 2 * k_points, 3, padding=1).to(
        next(model.parameters()).device)
    zero_proj = nn.Linear(C, C).to(next(model.parameters()).device)
    nn.init.zeros_(zero_proj.weight)
    nn.init.zeros_(zero_proj.bias)
    model.deform_offset_conv = offset_conv
    model.deform_zero_proj = zero_proj

    # fixed reference offsets: 4 diagonal neighbors (in grid units)
    state = {"hw": (Hh, Ww), "n_patch": n_patch}
    model.deform_state = state

    def patched_compute_attention(self, qkv, attn_bias=None, rope=None):
        B, N, _ = qkv.shape
        Cc = self.qkv.in_features
        qkv_r = qkv.reshape(B, N, 3, self.num_heads, Cc // self.num_heads)
        q, k, v = torch.unbind(qkv_r, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, Cc)

        # ---- deformable local branch (MVP, value features of patch tokens) ----
        vmap = v.transpose(1, 2).reshape(B, N, Cc)             # (B, N, Cc) full width
        vgrid = vmap[:, -n_patch:, :].transpose(1, 2).reshape(B, Cc, Hh, Ww)
        qpatch = q.transpose(1, 2).reshape(B, N, Cc)[:, -n_patch:, :]
        qgrid = qpatch.transpose(1, 2).reshape(B, Cc, Hh, Ww)
        off = torch.tanh(offset_conv(vmap[:, -n_patch:, :].transpose(1, 2).reshape(
            B, Cc, Hh, Ww))) * offset_range                    # (B, 2K, H, W)
        ref = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]],
                           dtype=torch.float32, device=vgrid.device)
        base = torch.stack(torch.meshgrid(
            torch.arange(Hh, device=vgrid.device), torch.arange(Ww, device=vgrid.device),
            indexing="ij"), dim=0).float()                     # (2, H, W)
        local = vgrid.new_zeros(vgrid.shape)
        for kk in range(k_points):
            disp = off[:, 2 * kk:2 * kk + 2] + ref[kk][None, :, None, None]
            grid = (base + disp).permute(0, 2, 3, 1)
            grid = torch.stack([grid[..., 0] * 2.0 / (Ww - 1) - 1.0,
                                grid[..., 1] * 2.0 / (Hh - 1) - 1.0], dim=-1)
            local = local + torch.nn.functional.grid_sample(
                vgrid, grid, mode="bilinear", padding_mode="border", align_corners=True)
        local = local / k_points
        delta = zero_proj(local.flatten(2).transpose(1, 2))    # (B, n_patch, Cc)
        x = x.clone()
        x[:, -n_patch:, :] = x[:, -n_patch:, :] + delta        # prefix tokens untouched
        return x

    blk = model.backbone.blocks[block_idx]
    blk.attn.compute_attention = _types.MethodType(patched_compute_attention, blk.attn)
    return state

def main_train():
    args = parser(True).parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    print("[Config]", config(args), "trainable=", sum(p.numel() for p in model.parameters() if p.requires_grad))
    needs_hr = model.variant.needs_highres and args.experiment_mode == "on"
    train_loader = make_loader(args, "train", needs_hr)
    val_loader = make_loader(args, "val", needs_hr)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    save_dir = Path(args.save_dir)
    ckpt_dir = save_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"[Train {epoch}]", leave=False):
            image, target, _, highres = unpack(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(image, highres=highres)
            loss = criterion(output, target) + model.auxiliary_loss(target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        val_dice, val_iou = evaluate(model, val_loader, device)
        print(f"[Epoch {epoch}] loss={np.mean(losses):.6f} val_dice={val_dice:.6f} val_iou={val_iou:.6f}", flush=True)
        save_ckpt(ckpt_dir / "latest.pth", model, args, epoch, val_dice, val_iou)
        if val_dice > best:
            best = val_dice
            save_ckpt(ckpt_dir / "best.pth", model, args, epoch, val_dice, val_iou)
            print(f"[Best] epoch={epoch} val_dice={best:.6f}", flush=True)
    print(f"[Summary] Best Val Dice = {best:.6f}")


def binary_boundary(mask):
    mask8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    border = np.zeros_like(mask8)
    for contour in contours:
        cv2.drawContours(border, [contour], -1, color=1, thickness=1)
    return border


def hd95(pred, target):
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return float("inf")
    pb, tb = binary_boundary(pred), binary_boundary(target)
    if not pb.any():
        pb = pred.astype(np.uint8)
    if not tb.any():
        tb = target.astype(np.uint8)
    dt = cv2.distanceTransform((1 - tb).astype(np.uint8), cv2.DIST_L2, 5)
    dp = cv2.distanceTransform((1 - pb).astype(np.uint8), cv2.DIST_L2, 5)
    distances = np.concatenate((dt[pb > 0], dp[tb > 0]))
    return float(np.percentile(distances, 95)) if distances.size else float("inf")


def load_checked(model, path, expected, device):
    obj = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(obj, dict) or obj.get("experiment_config") != expected:
        raise RuntimeError(f"Checkpoint config mismatch: ckpt={obj.get('experiment_config') if isinstance(obj, dict) else None}; expected={expected}")
    model.load_state_dict(obj["state_dict"], strict=True)
    return obj


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def main_test():
    args = parser(False).parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    obj = load_checked(model, args.ckpt, config(args), device)
    ckpt_hash = checkpoint_sha256(args.ckpt)
    model.eval()
    needs_hr = model.variant.needs_highres and args.experiment_mode == "on"
    test_loader = make_loader(args, "test", needs_hr)
    rows = []
    for batch in tqdm(test_loader, desc="[Test]"):
        image, target, meta, highres = unpack(batch, device)
        logits = model(image, highres=highres)
        ds, js = batch_scores(logits, target)
        pred = (torch.sigmoid(logits) > 0.5).cpu().numpy()
        truth = (target > 0.5).cpu().numpy()
        for i in range(image.shape[0]):
            rows.append({"id": meta["id"][i], "dice": float(ds[i]),
                         "iou": float(js[i]), "hd95": hd95(pred[i, 0], truth[i, 0]),
                         "empty_prediction": int(not pred[i, 0].any())})
    seed = obj.get("train_args", {}).get("seed", "unknown")
    output_dir = Path(args.save_root) / (
        f"{VARIANT_ID}_{args.experiment_mode}_{args.dataset}_seed{seed}_{ckpt_hash[:12]}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    finite = [r["hd95"] for r in rows if math.isfinite(r["hd95"])]
    summary = {"variant": VARIANT_ID, "mode": args.experiment_mode,
               "dataset": args.dataset, "n": len(rows), "checkpoint_epoch": obj["epoch"],
               "checkpoint_val_dice": obj["val_dice"],
               "checkpoint_sha256": ckpt_hash, "checkpoint_path": str(Path(args.ckpt).resolve()),
               "seed": seed,
               "dice": float(np.mean([r["dice"] for r in rows])),
               "iou": float(np.mean([r["iou"] for r in rows])),
               "hd95_finite_mean": float(np.mean(finite)) if finite else float("inf"),
               "hd95_inf_count": len(rows) - len(finite),
               "empty_prediction_count": sum(r["empty_prediction"] for r in rows)}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Test Summary] Dice={summary['dice']:.4f} IoU={summary['iou']:.4f} HD95={summary['hd95_finite_mean']:.4f} inf={summary['hd95_inf_count']}/{len(rows)}")

# Keep the reference metric/LGA implementations; use audited logging/evaluation entrypoints.
def main_train():
    import sys
    from runtime_driver import train
    return train(sys.modules[__name__])

def main_test():
    import sys
    from runtime_driver import test
    return test(sys.modules[__name__])

# Isolated module-replacement experiment; no changes to the official source.
from replacement_spec import REPLACEMENT_ID, REPLACEMENT_KIND
from replacement_modules import apply_replacement, enable_cbam, enable_ca
_original_config = config
_original_build = build_model

if REPLACEMENT_KIND == 'cbam':
    _reference_enable_deformable = _enable_deformable
    def _enable_deformable(model, hw, **kwargs):
        # Advance RNG exactly like the formal LGA, then replace within fork_rng.
        # This keeps the untouched ODTSA conditioner's initialization identical.
        _reference_enable_deformable(model, hw, **kwargs)
        with torch.random.fork_rng(devices=[]):
            state = enable_cbam(model, hw, **kwargs)
        del model.deform_offset_conv
        return state
if REPLACEMENT_KIND == 'ca':
    _reference_enable_deformable = _enable_deformable
    def _enable_deformable(model, hw, **kwargs):
        # Advance RNG exactly like the formal LGA, then replace within fork_rng.
        # This keeps the untouched ODTSA conditioner's initialization identical.
        _reference_enable_deformable(model, hw, **kwargs)
        with torch.random.fork_rng(devices=[]):
            state = enable_ca(model, hw, **kwargs)
        del model.deform_offset_conv
        return state

def config(args):
    cfg = _original_config(args)
    cfg['variant'] = REPLACEMENT_ID
    cfg['replacement'] = {'kind': REPLACEMENT_KIND, 'base': 'formal v1v2v3',
        'scope': 'four decoder alignment blocks' if REPLACEMENT_KIND in ('aspp', 'rfb', 'ppm')
          else 'image-to-token projection' if REPLACEMENT_KIND in ('stem', 'multiscale')
          else 'block index11 V residual; global attention unchanged',
        'pretrained_entry': REPLACEMENT_KIND not in ('stem', 'multiscale'),
        'adaptation': 'interface-adapted component; not official full architecture',
        'entry_normalization': 'GN8+GELU' if REPLACEMENT_KIND in ('stem', 'multiscale') else 'unchanged',
        'mrf_branch_width': 32 if REPLACEMENT_KIND in ('aspp', 'rfb') else None}
    if REPLACEMENT_KIND == 'stem':
        cfg['candidate'] = {'kind': 'ConvStem', 'channels': [3, 48, 96, 192, 384],
                          'stride_stages': [2, 2, 2, 1], 'adaptive_reassembly': False,
                          'initialization': 'random; backbone blocks pretrained'}
    if REPLACEMENT_KIND == 'multiscale':
        cfg['candidate'] = {'kind': 'MultiScalePatchEmbed', 'kernels': [8, 12, 16], 'stride': 8,
                          'per_branch_channels': 128, 'adaptive_reassembly': False,
                          'initialization': 'random; backbone blocks pretrained'}
    if REPLACEMENT_KIND == 'ppm':
        cfg['replacement']['module'] = {'name': 'PPM', 'bins': [1, 2, 4, 8], 'branch_width': 32,
                          'pooling': 'global avg pyramid', 'initialization': 'random'}
    if REPLACEMENT_KIND == 'ca':
        cfg['replacement']['module'] = {'name': 'CoordinateAttention', 'reduction': 16,
                          'activation': 'GELU', 'norm': 'GroupNorm8', 'reference': 'Hou et al. CVPR 2021'}
    for name in ('replacement_modules.py', 'replacement_spec.py', 'train_fast.py', 'test_fast.py'):
        cfg['code_sha256'][name] = hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
    return cfg

VARIANT_ID = REPLACEMENT_ID

def build_model(args):
    return apply_replacement(_original_build(args), REPLACEMENT_KIND)

# Force lightweight entrypoints if someone invokes legacy train/test scripts.
def main_train():
    from train_fast import main
    return main()
def main_test():
    from test_fast import main
    return main()
