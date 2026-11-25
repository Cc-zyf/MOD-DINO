#!/usr/bin/env python3
"""Collect per-fold test metrics from original run directories into tidy CSVs.

This script reproduces the tables in `results/` from a full local run tree.
It is intentionally read-only: it never writes into the run directories.

Usage
-----
    python tools/collect_metrics.py --seg-root /path/to/五折 --out results

Selection rules (documented for auditability)
---------------------------------------------
Component ablation (2^3 matrix):
    BUSI / DDTI / UDIAT :  <seg-root>/results/<sandbox>/<ds>/fold<k>_<ds>/.../summary.json
    TN3K                :  <seg-root>/results/<sandbox>/TN3K/fold<k>_TN3K/.../summary.json
    If several summaries exist for one fold (historical re-tests), prefer paths
    without "retest", then paths containing "attempt001", then the lexicographically
    last path.

Internal ablation:
    Prefer authoritative best-checkpoint re-evaluations under
    <seg-root>/模块内部消融/新消融沙盒/retest_20261123/<id>/<ds>/fold<k>/*/summary.json,
    falling back to <id>/result/<ds>/fold<k>/.../summary.json.

Every emitted row keeps `summary_path` so any number can be traced back to the
exact file that produced it.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

COMPONENT = ["A", "only1", "only2", "only3", "v1v2", "v1v3", "v2v3", "v1v2v3"]
INTERNAL = ["C1", "C2", "C3", "M1", "M2", "D1", "D2", "K0", "K10"]
DATASETS = ["BUSI", "DDTI", "UDIAT", "TN3K"]

FIELDS = [
    "sandbox", "dataset", "fold", "n", "dice", "iou",
    "hd95_finite_mean", "hd95_inf_count", "empty_prediction_count",
    "checkpoint_path", "checkpoint_sha256", "summary_path",
]


def _score(path: str) -> int:
    score = 0
    if "retest" in path:
        score -= 5
    if "attempt001" in path:
        score += 1
    return score


def _pick_per_fold(root: Path) -> dict[int, Path]:
    cand: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for f in root.rglob("summary.json"):
        m = re.search(r"fold(\d)", str(f))
        if not m:
            continue
        cand[int(m.group(1))].append((_score(str(f)), str(f)))
    picked: dict[int, Path] = {}
    for fold, lst in cand.items():
        lst.sort(reverse=True)
        picked[fold] = Path(lst[0][1])
    return picked


def _row(sandbox: str, ds: str, fold: int, path: Path) -> dict:
    s = json.loads(path.read_text())
    return {
        "sandbox": sandbox,
        "dataset": ds,
        "fold": fold,
        "n": s.get("n"),
        "dice": s.get("dice"),
        "iou": s.get("iou"),
        "hd95_finite_mean": s.get("hd95_finite_mean"),
        "hd95_inf_count": s.get("hd95_inf_count"),
        "empty_prediction_count": s.get("empty_prediction_count"),
        "checkpoint_path": s.get("checkpoint_path"),
        "checkpoint_sha256": s.get("checkpoint_sha256"),
        "summary_path": str(path),
    }


def _summarise(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["sandbox"], r["dataset"])].append(r)
    out = []
    for (sandbox, ds), items in grouped.items():
        dices = [i["dice"] for i in items]
        ious = [i["iou"] for i in items]
        hd = [i["hd95_finite_mean"] for i in items if i["hd95_finite_mean"] is not None]
        out.append({
            "sandbox": sandbox,
            "dataset": ds,
            "folds": len(items),
            "n_total": sum(i["n"] or 0 for i in items),
            "dice_mean": round(statistics.mean(dices), 6),
            "dice_sample_std": round(statistics.stdev(dices), 6) if len(dices) > 1 else 0.0,
            "iou_mean": round(statistics.mean(ious), 6),
            "hd95_mean": round(statistics.mean(hd), 6) if hd else "",
            "hd95_inf_total": sum(i["hd95_inf_count"] or 0 for i in items),
            "empty_pred_total": sum(i["empty_prediction_count"] or 0 for i in items),
        })
    order = {s: i for i, s in enumerate(COMPONENT + INTERNAL)}
    out.sort(key=lambda x: (order.get(x["sandbox"], 99), DATASETS.index(x["dataset"]) if x["dataset"] in DATASETS else 9))
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def collect_component(seg_root: Path) -> list[dict]:
    rows = []
    for sb in COMPONENT:
        for ds in DATASETS:
            root = seg_root / "results" / sb / ds
            if not root.exists():
                print(f"  [skip] missing {root}")
                continue
            picked = _pick_per_fold(root)
            for fold in range(5):
                if fold not in picked:
                    print(f"  [warn] {sb}/{ds}/fold{fold} missing")
                    continue
                rows.append(_row(sb, ds, fold, picked[fold]))
    return rows


def collect_internal(seg_root: Path) -> list[dict]:
    base = seg_root / "模块内部消融" / "新消融沙盒"
    retest_base = base / "retest_20261123"
    rows = []
    for sb in INTERNAL:
        for ds in DATASETS:
            picked: dict[int, Path] = {}
            retest_ds = retest_base / sb / ds
            if retest_ds.exists():
                for fold in range(5):
                    matches = sorted((retest_ds / f"fold{fold}").glob("*/summary.json"))
                    if matches:
                        picked[fold] = matches[-1]
            if len(picked) < 5:
                root = base / sb / "result" / ds
                if root.exists():
                    fallback = _pick_per_fold(root)
                    for fold, p in fallback.items():
                        picked.setdefault(fold, p)
            for fold in range(5):
                if fold not in picked:
                    print(f"  [warn] {sb}/{ds}/fold{fold} missing")
                    continue
                rows.append(_row(sb, ds, fold, picked[fold]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-root", required=True, help="path to the 五折 directory of the study")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    seg_root = Path(args.seg_root).expanduser().resolve()
    out = Path(args.out)

    print("== component ablation ==")
    rows = collect_component(seg_root)
    _write_csv(out / "component" / "component_folds.csv", rows)
    _write_csv(out / "component" / "component_summary.csv", _summarise(rows))

    print("== internal ablation ==")
    rows = collect_internal(seg_root)
    _write_csv(out / "internal" / "internal_folds.csv", rows)
    _write_csv(out / "internal" / "internal_summary.csv", _summarise(rows))


if __name__ == "__main__":
    main()
