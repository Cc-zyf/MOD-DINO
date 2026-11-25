"""Isolated training entry for a single new-backbone job.

Default usage is one-epoch smoke only. Formal jobs require an explicit 50-epoch
queue generated separately after user acceptance.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from model import build


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


DATA = load_module("frozen_formal_dataset", ROOT / "dataset.py")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def loader(root, split, mask_ext, batch_size, workers, shuffle):
    ds = DATA.FolderDataset(str(root), split=split, img_dir_name="img", label_dir_name="mask",
                            mask_ext=mask_ext, transform=DATA.ResizeAndNormalize((256, 256)), strict_pair=True)
    return DataLoader(ds, batch_size=batch_size if split == "train" else 1, shuffle=shuffle,
                      drop_last=split == "train", num_workers=workers, pin_memory=True)


@torch.no_grad()
def validate(model, data, device):
    model.eval(); scores = []
    for image, mask, _ in data:
        image, mask = image.to(device), mask.to(device)
        probability = model(image).sigmoid()
        pred = probability > .5; truth = mask > .5
        inter = (pred & truth).flatten(1).sum(1).float()
        denom = pred.flatten(1).sum(1) + truth.flatten(1).sum(1)
        scores.extend(((2 * inter + 1e-7) / (denom + 1e-7)).cpu().tolist())
    return float(np.mean(scores)), len(scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True, choices=["dinov3_b", "deit3_s", "convnext_s", "swin_s", "vmamba_s"])
    p.add_argument("--enhanced", type=int, required=True, choices=[0, 1])
    p.add_argument("--pretrained", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--dataset", required=True, choices=["BUSI", "TN3K"])
    p.add_argument("--fold", type=int, required=True, choices=range(5))
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists(): raise FileExistsError(f"Refusing overwrite: {output}")
    if a.epochs not in (1, 50): raise ValueError("Only audited smoke=1 or formal=50 epochs are allowed")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    model = build(a.backbone, bool(a.enhanced), a.seed, a.pretrained, require_pretrained=True).to(device)
    data_root = Path(a.data_root) / a.dataset
    mask_ext = ".jpg" if a.dataset == "TN3K" else ".png"
    train = loader(data_root, "train", mask_ext, a.batch_size, a.workers, True)
    val = loader(data_root, "val", mask_ext, 1, a.workers, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss()
    output.mkdir(parents=True)
    config = vars(a) | {"device": str(device), "pretrained_sha256": sha256(a.pretrained),
                        "train_n": len(train.dataset), "val_n": len(val.dataset),
                        "recipe": "unfrozen AdamW BCE lr/wd 1e-4 bs4; no scheduler"}
    atomic_json(output / "experiment_config.json", config)
    history = []; best = -1.0; start = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train(); losses = []; finite_grad = True
        for image, mask, _ in train:
            image, mask = image.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(image), mask)
            if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
            loss.backward()
            finite_grad &= all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
            if not finite_grad: raise FloatingPointError("non-finite gradient")
            optimizer.step(); losses.append(float(loss.detach()))
        dice, n = validate(model, val, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_dice": dice,
                  "val_n": n, "finite_gradients": finite_grad}
        history.append(record); atomic_json(output / "history.json", history)
        state = {"model": model.state_dict(), "epoch": epoch, "val_dice": dice, "experiment_config": config}
        torch.save(state, output / "latest.pth")
        if dice > best:
            best = dice; torch.save(state, output / "best.pth")
        print(json.dumps(record), flush=True)
    if device.type == "cuda": torch.cuda.synchronize(device)
    atomic_json(output / "SMOKE_COMPLETE.json", {"epochs": a.epochs, "best_val_dice": best,
                "elapsed_seconds": time.time() - start, "formal_training": a.epochs == 50,
                "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 1048576 if device.type == "cuda" else 0.0,
                "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 1048576 if device.type == "cuda" else 0.0,
                "batch_size": a.batch_size, "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"})


if __name__ == "__main__":
    main()
