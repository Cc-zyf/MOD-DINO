"""Self-contained training/testing driver for the dense-token + MRF base."""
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
from torch.utils.data import DataLoader
from tqdm import tqdm

from blocks import get_mrf_config
from dataset import FolderDataset, ResizeAndNormalize
from dpt import DPT
from variant import VARIANT_ID


def parser(train):
    p = argparse.ArgumentParser(description=f"MRF + dense tokens + {VARIANT_ID}")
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
    return {
        "schema": 3, "base": "mrf_dense_stride8", "variant": VARIANT_ID,
        "third_mode": args.experiment_mode,
        "mrf": get_mrf_config(), "dino_size": args.dino_size,
        "input_size": [args.input_h, args.input_w], "mode": args.mode,
        "dataset": args.dataset,
    }


def build_model(args):
    if args.mode == "frozen":
        raise ValueError("The dense-token backbone requires --mode unfrozen")
    entry = "dinov3_vits16" if args.dino_size == "s" else "dinov3_vitb16"
    backbone = torch.hub.load(args.repo_dir, entry, source="local",
                              weights=args.dino_ckpt)
    model = DPT(encoder_size="small" if args.dino_size == "s" else "base",
                nclass=1, backbone=backbone,
                experiment_mode=args.experiment_mode)
    if args.mode == "frozen":
        model.lock_backbone()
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
