"""汇总 C1/C2/C3 三个内部消融沙盒的四数据集×五折指标，与主模型 03 对比。

读取各沙盒 result/<DS>/fold<k>/results/*/summary.json，按「沙盒×数据集」聚合
五折 Dice/IoU/HD95 的 mean ± std，输出 Markdown 表与 CSV。
"""
import json
import math
import csv
from pathlib import Path

ROOT = Path('/home/zyf/Desktop/compara_model/segdino/五折/模块内部消融/新消融沙盒')
SANDBOXES = ['C1', 'C2', 'C3', 'M1', 'M2', 'D1', 'D2']
DATASETS = ['BUSI', 'DDTI', 'UDIAT', 'TN3K']
FOLDS = list(range(5))

# 沙盒中文标签（用于可读性）
LABELS = {
    'C1': '去全局增益', 'C2': '去四象限descriptor', 'C3': '去局部残差',
    'M1': 'MRF→Conv+GN+GELU', 'M2': 'MRF空洞率1,1,1', 'D1': 'deform→固定四点', 'D2': 'deform→DWConv',
}

# 主模型 03 的参考值（来自 四沙盒全结果指标汇总_20261031.md）
MAIN = {
    'BUSI':  {'dice': 0.820806, 'iou': 0.739889, 'hd95': 21.711},
    'DDTI':  {'dice': 0.829972, 'iou': 0.735265, 'hd95': 16.869},
    'TN3K':  {'dice': 0.847595, 'iou': 0.765087, 'hd95': 17.666},
    'UDIAT': {'dice': 0.860845, 'iou': 0.778859, 'hd95': 11.888},
}


def mean_std(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd


def collect():
    rows = []
    for sb in SANDBOXES:
        for ds in DATASETS:
            per_fold = {}
            for fold in FOLDS:
                results_dir = ROOT / sb / 'result' / ds / f'fold{fold}' / 'results'
                summaries = list(results_dir.glob('*/summary.json'))
                if len(summaries) != 1:
                    per_fold[fold] = None
                    continue
                per_fold[fold] = json.loads(summaries[0].read_text())
            dice = [per_fold[f]['dice'] for f in FOLDS if per_fold[f] is not None]
            iou = [per_fold[f]['iou'] for f in FOLDS if per_fold[f] is not None]
            hd95 = [per_fold[f]['hd95_finite_mean'] for f in FOLDS
                    if per_fold[f] is not None and per_fold[f]['hd95_finite_mean'] is not None]
            rows.append({
                'sandbox': sb, 'dataset': ds, 'n_folds': len(dice),
                'dice_mean': mean_std(dice)[0], 'dice_std': mean_std(dice)[1],
                'iou_mean': mean_std(iou)[0], 'iou_std': mean_std(iou)[1],
                'hd95_mean': mean_std(hd95)[0] if hd95 else None,
            })
    return rows


def main():
    rows = collect()
    # 逐折明细 CSV
    detail = []
    for sb in SANDBOXES:
        for ds in DATASETS:
            for fold in FOLDS:
                results_dir = ROOT / sb / 'result' / ds / f'fold{fold}' / 'results'
                summaries = list(results_dir.glob('*/summary.json'))
                if len(summaries) != 1:
                    continue
                s = json.loads(summaries[0].read_text())
                detail.append({'sandbox': sb, 'dataset': ds, 'fold': fold,
                               'dice': s['dice'], 'iou': s['iou'],
                               'hd95': s['hd95_finite_mean'], 'n': s['n'],
                               'empty_prediction': s['empty_prediction_count'],
                               'hd95_inf': s['hd95_inf_count'],
                               'val_dice': s['checkpoint_val_dice'],
                               'best_epoch': s['checkpoint_epoch']})

    out_csv = ROOT / '消融结果_汇总.csv'
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader()
        w.writerows(detail)

    # 打印 Markdown 表
    def row_vals(metric):
        out = []
        for sb in SANDBOXES:
            subset = [r for r in rows if r['sandbox'] == sb]
            vals = []
            for ds in DATASETS:
                r = next(x for x in subset if x['dataset'] == ds)
                vals.append(f"{r[f'{metric}_mean']:.4f}")
            out.append((sb, vals))
        return out

    print('\n## Dice 五折均值（主模型 03 vs 7 组内部消融）\n')
    print('| 消融 | 创新点 | BUSI | DDTI | UDIAT | TN3K | 均值 |')
    print('|---|---|---|---|---|---|---|')
    print('| **主模型 03** | — | ' + ' | '.join(f"{MAIN[d]['dice']:.4f}" for d in DATASETS) +
          f" | {sum(MAIN[d]['dice'] for d in DATASETS)/4:.4f} |")
    for sb in SANDBOXES:
        subset = [r for r in rows if r['sandbox'] == sb]
        vals = []
        for ds in DATASETS:
            r = next(x for x in subset if x['dataset'] == ds)
            vals.append(f"{r['dice_mean']:.4f}")
        avg = sum(r['dice_mean'] for r in subset) / 4
        tag = '②' if sb.startswith('C') else ('①' if sb.startswith('M') else '③')
        print(f'| {LABELS[sb]} | {tag} | ' + ' | '.join(vals) + f' | {avg:.4f} |')

    print('\n## Dice 差异（消融 − 主模型，负值 = 去掉/退化后下降）\n')
    print('| 消融 | 创新点 | BUSI | DDTI | UDIAT | TN3K | 平均Δ |')
    print('|---|---|---|---|---|---|---|')
    for sb in SANDBOXES:
        subset = [r for r in rows if r['sandbox'] == sb]
        vals = []
        for ds in DATASETS:
            r = next(x for x in subset if x['dataset'] == ds)
            d = r['dice_mean'] - MAIN[ds]['dice']
            vals.append(f"{d:+.4f}")
        avg_d = sum(r['dice_mean'] - MAIN[r['dataset']]['dice'] for r in subset) / 4
        tag = '②' if sb.startswith('C') else ('①' if sb.startswith('M') else '③')
        print(f'| {LABELS[sb]} | {tag} | ' + ' | '.join(vals) + f' | {avg_d:+.4f} |')

    print('\n## IoU 五折均值\n')
    print('| 消融 | BUSI | DDTI | UDIAT | TN3K |')
    print('|---|---|---|---|---|')
    print('| **主模型 03** | ' + ' | '.join(f"{MAIN[d]['iou']:.4f}" for d in DATASETS) + ' |')
    for sb in SANDBOXES:
        subset = [r for r in rows if r['sandbox'] == sb]
        vals = []
        for ds in DATASETS:
            r = next(x for x in subset if x['dataset'] == ds)
            vals.append(f"{r['iou_mean']:.4f}")
        print(f'| {LABELS[sb]} | ' + ' | '.join(vals) + ' |')

    print(f'\n逐折明细已写入: {out_csv}')
    print(f'总计 {len(detail)} 折')


if __name__ == '__main__':
    main()
