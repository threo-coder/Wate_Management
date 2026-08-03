#!/usr/bin/env python3
"""
STEP 3: UNDER-SAMPLE ORGANIC + MERGE + STRATIFIED 80/20 SPLIT

Unified master pool = step1_remapped/{Dataset,GARBAGE} + step2_autolabeled/{modified,raw}

UNSAMPLE: randomly drop pure-organic GARBAGE images (box class-4 only) until the
          global organic_waste box count cap (ORG_CAP) is reached.  Pure-organic
          images carry no non-organic boxes, so dropping them alters no other class.

SPLIT:    stratified 80/20 per class. Each image is tagged by its PRIMARY class
          (the class with the most boxes in that image); each per-class bucket is
          shuffled then split 80/20 so minority classes stay proportional in val.

OUTPUT:   /home/night/waste_mangement/master_final/{train,val}/{images,labels} + data.yaml
"""

import random
import shutil
from pathlib import Path
from collections import Counter, defaultdict
import yaml

SEED = 7
ORG_CAP = 15000          # cap global organic carbon box count (~ plastic/paper)
TRAIN_RATIO = 0.8

W = Path("/home/night/waste_mangement")
STAGE = Path("/home/night/waste_mangement")
OUT = Path("/home/night/waste_mangement/master_final")

NAMES = ["e-waste", "general_waste", "glass", "metal",
         "organic_waste", "paper", "plastic"]
NC = len(NAMES)

FLAT_SOURCES = [
    ("ds", "step1_remapped/Dataset"),
    ("mod", "step2_autolabeled/modified"),
    ("raw", "step2_autolabeled/raw"),
]


def read_boxes(p):
    rows = []
    for line in p.read_text().splitlines():
        t = line.split()
        if len(t) >= 5:
            rows.append((int(t[0]), float(t[1]), float(t[2]), float(t[3]), float(t[4])))
    return rows


def gather():
    recs = []
    for tag, sub in FLAT_SOURCES:
        img_dir = STAGE / sub / "images"
        lbl_dir = STAGE / sub / "labels"
        if not img_dir.is_dir():
            continue
        for img in img_dir.iterdir():
            if img.is_file():
                lbl = lbl_dir / (img.stem + ".txt")
                recs.append({"tag": tag, "img": img,
                             "boxes": read_boxes(lbl) if lbl.exists() else []})
    gb = STAGE / "step1_remapped" / "GARBAGE"
    for sp in ["train", "valid", "test"]:
        img_dir = gb / sp / "images"
        lbl_dir = gb / sp / "labels"
        for img in img_dir.iterdir():
            if img.is_file():
                lbl = lbl_dir / (img.stem + ".txt")
                recs.append({"tag": "gb", "img": img,
                             "boxes": read_boxes(lbl) if lbl.exists() else []})
    return recs


def primary_class(rec):
    if not rec["boxes"]:
        return -1
    c = Counter(cls for cls, *_ in rec["boxes"])
    return max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def undersample_organic(recs, cap):
    random.seed(SEED)
    cur = Counter(cls for r in recs for cls, *_ in r["boxes"])
    droppable = [i for i, r in enumerate(recs)
                 if r["tag"] == "gb" and r["boxes"]
                 and all(cls == 4 for cls, *_ in r["boxes"])]
    random.shuffle(droppable)
    removed = []
    for i in droppable:
        if cur[4] <= cap:
            break
        for cls, *_ in recs[i]["boxes"]:
            cur[cls] -= 1
        removed.append(i)
    for i in sorted(removed, reverse=True):
        recs.pop(i)
    return recs, removed


def stratified_split(recs):
    random.seed(SEED)
    buckets = defaultdict(list)
    for idx, r in enumerate(recs):
        buckets[primary_class(r)].append(idx)
    train_i, val_i = [], []
    for idxs in buckets.values():
        random.shuffle(idxs)
        cut = int(len(idxs) * TRAIN_RATIO)
        train_i.extend(idxs[:cut])
        val_i.extend(idxs[cut:])
    random.shuffle(train_i)
    random.shuffle(val_i)
    return train_i, val_i


def copy_split(recs, idxs, split_dir):
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for i in idxs:
        r = recs[i]
        name = f"{r['tag']}_{r['img'].stem}{r['img'].suffix}"
        shutil.copy2(r["img"], img_dir / name)
        with open(lbl_dir / (Path(name).stem + ".txt"), "w") as f:
            for cls, x, y, w, h in r["boxes"]:
                f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def report(recs, idxs, label):
    dist = Counter()
    for i in idxs:
        for cls, *_ in recs[i]["boxes"]:
            dist[cls] += 1
    print(f"{label}: {len(idxs)} images")
    for c in range(NC):
        print(f"    {c} {NAMES[c]:<15} {dist[c]}")
    return dist


def main():
    random.seed(SEED)
    recs = gather()
    before = Counter(cls for r in recs for cls, *_ in r["boxes"])
    print(f"gathered master pool: {len(recs)} images | organic boxes before: {before[4]}")

    recs, removed = undersample_organic(recs, ORG_CAP)
    after = Counter(cls for r in recs for cls, *_ in r["boxes"])
    print(f"undersample removed {len(removed)} pure-organic GARBAGE images -> organic now {after[4]}")

    train_i, val_i = stratified_split(recs)
    print("\n=== SPLIT RESULT ===")
    report(recs, train_i, "TRAIN")
    report(recs, val_i, "VAL")

    copy_split(recs, train_i, OUT / "train")
    copy_split(recs, val_i, OUT / "val")

    data = {"train": str(OUT / "train" / "images"),
            "val": str(OUT / "val" / "images"),
            "nc": NC, "names": NAMES}
    with open(OUT / "data.yaml", "w") as f:
        yaml.dump(data, f, default_flow_style=False)

    print("\nWrote", OUT / "data.yaml")
    print("train imgs:", len(list((OUT / "train" / "images").iterdir())),
          "| val imgs:", len(list((OUT / "val" / "images").iterdir())))


if __name__ == "__main__":
    main()