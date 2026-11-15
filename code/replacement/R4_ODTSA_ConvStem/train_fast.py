"""Fast training entrypoint: identical training semantics to the reference runtime_driver.train,
but with every observational/diagnostic subsystem removed (no layer hooks, no batch traces,
no paired probes, no data audit, no npz archives, no per-step gradient dumps).

Only kept: val Dice model selection, best/last checkpoints, per-epoch metrics, config/env provenance.
"""
import sys
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    args = E.parser(True).parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = E.build_model(args).to(device)
    configuration = E.config(args)
    print('[Config]', configuration, 'trainable=',
          sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)

    needs_hr = model.variant.needs_highres and args.experiment_mode == 'on'
    train_loader = E.make_loader(args, 'train', needs_hr)
    val_loader = E.make_loader(args, 'val', needs_hr)

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    save_dir = Path(args.save_dir)
    ckpt_dir = save_dir / 'ckpts'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_json(save_dir / 'experiment_config.json', configuration)
    _write_json(save_dir / 'environment.json', {
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'seed': args.seed,
        'device': str(device),
        'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'opencv': E.cv2.__version__, 'numpy': np.__version__,
        'recipe': 'full unfrozen AdamW BCE lr/wd1e-4 bs4 50 epochs; no auxiliary loss',
        'logging_profile': 'fast_no_diagnostics_v1',
        'diagnostics': False, 'paired_probe': False, 'data_audit': False,
        'validation_prediction_archives': False, 'layer_tracing': False,
    })

    best = -1.0
    summary_path = save_dir / 'epoch_summary.jsonl'
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        start = time.time()
        for batch in tqdm(train_loader, desc=f'[Train {epoch}]', leave=False):
            image, target, meta, highres = E.unpack(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(image, highres=highres)
            loss = criterion(output, target) + model.auxiliary_loss(target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss in epoch {epoch}')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        val_dice, val_iou = E.evaluate(model, val_loader, device)
        is_best = val_dice > best
        E.save_ckpt(ckpt_dir / 'latest.pth', model, args, epoch, val_dice, val_iou)
        if is_best:
            best = val_dice
            E.save_ckpt(ckpt_dir / 'best.pth', model, args, epoch, val_dice, val_iou)
            print(f'[Best] epoch={epoch} val_dice={best:.6f}', flush=True)
        with summary_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'epoch': epoch, 'train_loss': float(np.mean(losses)),
                                'dice': float(val_dice), 'iou': float(val_iou),
                                'is_best': is_best, 'elapsed_seconds': time.time() - start}) + '\n')
        print(f'[Epoch {epoch}] loss={np.mean(losses):.6f} val_dice={val_dice:.6f} '
              f'val_iou={val_iou:.6f} best={best:.6f}', flush=True)

    print(f'[Summary] Best Val Dice = {best:.6f}', flush=True)
    _write_json(save_dir / 'TRAIN_COMPLETE.json',
                {'epochs': args.epochs, 'best_val_dice': best, 'test_evaluated': False})


if __name__ == '__main__':
    main()
