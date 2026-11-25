#!/usr/bin/env python3
"""Retarget the author-local absolute paths baked into the released sandboxes.

The sandboxes under `code/` are the byte-identical code that produced every reported
number, so they still contain the author's absolute paths in module-level constants
(`PROJECT`, `ASSETS`, `PY`) and in config manifests. This script rewrites those
*prefixes* in place and records exactly what changed.

Usage
-----
    python tools/set_paths.py --project /data/workspace --assets /data/assets \
        [--pretrained /data/pretrained] [--python python] [--dry-run]

Prefix mapping
--------------
    /home/zyf/Desktop/compara_model/segdino/实验补强_20261117/pretrained -> --pretrained (default: <project>/实验补强_20261117/pretrained)
    /home/zyf/Desktop/compara_model/segdino                              -> --project
    /home/zyf/Desktop/code/model_compare/segdino-main                    -> --assets
    /home/zyf/anaconda3/envs/segdino310/bin/python                       -> --python (default: python)

Notes
-----
* Suffixes are preserved, so `/…/segdino/五折/splits_folds/BUSI` becomes
  `<project>/五折/splits_folds/BUSI`. Keep the workspace layout, or edit the
  individual argparse defaults after running this script.
* Run with `--dry-run` first to see the diff statistics.
* The script is idempotent: running it twice with the same arguments is a no-op.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

OLD = {
    "pretrained": "/home/zyf/Desktop/compara_model/segdino/实验补强_20261117/pretrained",
    "pretrained_escaped": r"/home/zyf/Desktop/compara_model/segdino/\u5b9e\u9a8c\u8865\u5f3a_20261117/pretrained",
    "project": "/home/zyf/Desktop/compara_model/segdino",
    "assets": "/home/zyf/Desktop/code/model_compare/segdino-main",
    "python": "/home/zyf/anaconda3/envs/segdino310/bin/python",
}

SUFFIXES = {".py", ".sh", ".md", ".json", ".yaml", ".yml", ".cfg", ".txt"}
SKIP_DIRS = {"__pycache__", ".git", "result", "results", "runs", "ckpts"}


def iter_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() not in SUFFIXES:
            continue
        yield p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="new workspace root (replaces the 五折 parent)")
    ap.add_argument("--assets", required=True, help="new assets root containing dinov3/ and web_pth/")
    ap.add_argument("--pretrained", default=None, help="directory containing the 5 backbone study pretrained .pth files")
    ap.add_argument("--python", default="python", help="python interpreter used by the runners")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default="tools/paths_report.json")
    args = ap.parse_args()

    proj = args.project.rstrip("/")
    pretrained_dir = args.pretrained.rstrip("/") if args.pretrained else f"{proj}/实验补强_20261117/pretrained"

    # Ordered longest-prefix first so --pretrained takes precedence over --project
    mapping = [
        (OLD["pretrained"], pretrained_dir),
        (OLD["pretrained_escaped"], pretrained_dir),
        (OLD["project"], proj),
        (OLD["assets"], args.assets.rstrip("/")),
        (OLD["python"], args.python),
    ]

    root = Path(__file__).resolve().parents[1]
    stats: Counter = Counter()
    changed_files = []

    for f in iter_files(root):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        new = text
        for old, rep in mapping:
            if old in new:
                n = new.count(old)
                new = new.replace(old, rep)
                stats[old] += n
        if new != text:
            changed_files.append(str(f.relative_to(root)))
            if not args.dry_run:
                f.write_text(new, encoding="utf-8")

    print("prefix replacements:")
    for old, rep in mapping:
        if stats[old]:
            print(f"  {stats[old]:4d}  {old}  ->  {rep}")
    print(f"files {'to change' if args.dry_run else 'changed'}: {len(changed_files)}")

    if not args.dry_run:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({
            "mapping": dict(mapping),
            "replacements": dict(stats),
            "files": changed_files,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report written to {report}")


if __name__ == "__main__":
    main()
