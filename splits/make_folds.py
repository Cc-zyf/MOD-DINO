#!/usr/bin/env python3
"""生成五折 split（每数据集独立）：全量病例 seed42 洗牌分 5 折；
每折 test=该折，其余 80/20 分 train/val。图片用软链接，不复制数据。"""
import os, glob, random, sys

SRC = "/home/zyf/Desktop/code/model_compare/segdino-main/dataset_splits/splits"
DST = "/home/zyf/Desktop/compara_model/segdino/五折/splits_folds"
DS = ["BUSI", "DDTI", "TN3K", "UDIAT"]
SEED = 42

def imgs(d):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "img", "*"))
                  if os.path.splitext(p)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp"))

def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)

for ds in DS:
    ids = {}
    for part in ("train", "val", "test"):
        for f in imgs(os.path.join(SRC, ds, part)):
            ids[os.path.splitext(f)[0]] = part
    all_ids = sorted(ids)
    rng = random.Random(SEED)
    rng.shuffle(all_ids)
    n = len(all_ids)
    folds = [all_ids[i::5] for i in range(5)]
    print(f"[{ds}] 全量 {n} 例 (train/val/test = "
          f"{sum(1 for v in ids.values() if v=='train')}/{sum(1 for v in ids.values() if v=='val')}/{sum(1 for v in ids.values() if v=='test')})")
    covered = set()
    for k, fold_ids in enumerate(folds):
        rest = [i for i in all_ids if i not in set(fold_ids)]
        rng2 = random.Random(SEED + 100 + k)
        rng2.shuffle(rest)
        n_val = max(1, int(len(rest) * 0.2))
        split_of = {}
        for i in rest[:n_val]:
            split_of[i] = "val"
        for i in rest[n_val:]:
            split_of[i] = "train"
        for i in fold_ids:
            split_of[i] = "test"
        for split, members in (("train", [i for i, s in split_of.items() if s == "train"]),
                               ("val", [i for i, s in split_of.items() if s == "val"]),
                               ("test", fold_ids)):
            for mid in members:
                src_img = glob.glob(os.path.join(SRC, ds, ids[mid], "img", mid + ".*"))[0]
                src_msk = glob.glob(os.path.join(SRC, ds, ids[mid], "mask", mid + ".*"))[0]
                link(src_img, os.path.join(DST, f"{ds}_fold{k}", split, "img", os.path.basename(src_img)))
                link(src_msk, os.path.join(DST, f"{ds}_fold{k}", split, "mask", os.path.basename(src_msk)))
        covered |= set(fold_ids)
        print(f"  fold{k}: train={sum(1 for s in split_of.values() if s=='train')} "
              f"val={sum(1 for s in split_of.values() if s=='val')} test={len(fold_ids)}")
    assert covered == set(all_ids) and len(covered) == n, f"{ds} 折覆盖不完整!"
    print(f"  校验: 5 折 test 并集 = 全量 {n} 例、互斥 ✓")
print("DONE")
