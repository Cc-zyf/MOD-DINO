"""Fast testing entrypoint: identical evaluation semantics to the reference main_test,
with diagnostics removed. Writes case-level CSV + summary.json only.
"""
import sys
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


@torch.no_grad()
def main():
    args = E.parser(False).parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = E.build_model(args).to(device)
    obj = E.load_checked(model, args.ckpt, E.config(args), device)
    ckpt_hash = E.checkpoint_sha256(args.ckpt)
    model.eval()
    needs_hr = model.variant.needs_highres and args.experiment_mode == 'on'
    test_loader = E.make_loader(args, 'test', needs_hr)

    rows = []
    for batch in tqdm(test_loader, desc='[Test]'):
        image, target, meta, highres = E.unpack(batch, device)
        logits = model(image, highres=highres)
        ds, js = E.batch_scores(logits, target)
        pred = (torch.sigmoid(logits) > 0.5).cpu().numpy()
        truth = (target > 0.5).cpu().numpy()
        for i in range(image.shape[0]):
            rows.append({'id': meta['id'][i], 'dice': float(ds[i]),
                         'iou': float(js[i]), 'hd95': E.hd95(pred[i, 0], truth[i, 0]),
                         'empty_prediction': int(not pred[i, 0].any())})

    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise RuntimeError('Empty test set or duplicate test IDs')

    seed = obj.get('train_args', {}).get('seed', 'unknown')
    output_dir = Path(args.save_root) / \
        f'{E.VARIANT_ID}_{args.experiment_mode}_{args.dataset}_seed{seed}_{ckpt_hash[:12]}'
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'test_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    finite = [r['hd95'] for r in rows if math.isfinite(r['hd95'])]
    summary = {'variant': E.VARIANT_ID, 'mode': args.experiment_mode,
               'dataset': args.dataset, 'n': len(rows), 'checkpoint_epoch': obj['epoch'],
               'checkpoint_val_dice': obj['val_dice'],
               'checkpoint_sha256': ckpt_hash, 'checkpoint_path': str(Path(args.ckpt).resolve()),
               'seed': seed,
               'dice': float(np.mean([r['dice'] for r in rows])),
               'iou': float(np.mean([r['iou'] for r in rows])),
               'hd95_finite_mean': float(np.mean(finite)) if finite else float('inf'),
               'hd95_inf_count': len(rows) - len(finite),
               'empty_prediction_count': sum(r['empty_prediction'] for r in rows)}
    _write_json(output_dir / 'summary.json', summary)
    print(f"[Test Summary] Dice={summary['dice']:.4f} IoU={summary['iou']:.4f} "
          f"HD95={summary['hd95_finite_mean']:.4f} inf={summary['hd95_inf_count']}/{len(rows)}")


if __name__ == '__main__':
    main()
