#!/usr/bin/env python3
"""
STEP 1: TAXONOMY REMAPPING (labeled sources only)

Non-destructively copies the two labeled sources into a staging area, remapping
every label to the 7-class taxonomy:

    [0 e-waste, 1 general_waste, 2 glass, 3 metal, 4 organic_waste, 5 paper, 6 plastic]

Sources processed:
  - Dataset/                 (flat images/ + labels/)       -> remapped copy
  - GARBAGE CLASSIFICATION/  (train/valid/test splits)      -> remapped copy

Every real image is paired with its label by stem + ".txt".  Windows
":Zone.Identifier" attachment markers are excluded. Each remapped label line is
validated to lie in [0..6].

The source directories are NEVER modified.
"""

import os
import re
import shutil
from pathlib import Path
from collections import Counter

BASE = Path("/home/night/waste_mangement")
STAGE = Path("/home/night/waste_mangement/step1_remapped")

TARGET_CLASSES = ["e-waste", "general_waste", "glass", "metal",
                  "organic_waste", "paper", "plastic"]
NC = len(TARGET_CLASSES)

# Dataset/ original label order:
#   ['cardboard'(0), 'miscellaneous'(1), 'organic'(2), 'paper'(3),
#    'glass'(4), 'metal'(5), 'plastic'(6)]
DATASET_MAP = {0: 5,    # cardboard     -> paper
               1: 1,    # miscellaneous -> general_waste
               2: 4,    # organic       -> organic_waste
               3: 5,    # paper         -> paper
               4: 2,    # glass         -> glass
               5: 3,    # metal         -> metal
               6: 6}    # plastic       -> plastic

# GARBAGE CLASSIFICATION original label_ids:
#   ['BIODEGRADABLE'(0), 'CARDBOARD'(1), 'GLASS'(2), 'METAL'(3),
#    'PAPER'(4), 'PLASTIC'(5)]
GARBAGE_MAP = {0: 4,    # BIODEGRADABLE -> organic_waste
               1: 5,    # CARDBOARD     -> paper
               2: 2,    # GLASS         -> glass
               3: 3,    # METAL         -> metal
               4: 5,    # PAPER         -> paper
               5: 6}    # PLASTIC       -> plastic

ZONE_RE = re.compile(r":Zone\.Identifier$")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}


def is_real_image(name: str) -> bool:
    """True if name is an actual image file (not a Zone.Identifier marker)."""
    return not ZONE_RE.search(name) and Path(name).suffix.lower() in IMG_EXTS


def read_boxes(label_path: Path):
    boxes = []
    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                boxes.append((int(parts[0]),
                              float(parts[1]), float(parts[2]),
                              float(parts[3]), float(parts[4])))
    return boxes


def write_boxes(label_path: Path, boxes):
    with open(label_path, "w") as f:
        for cls_id, x, y, w, h in boxes:
            f.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def remap(source_name, src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir,
          class_map, map_name):
    """Copy + remap one labeled source. Returns (copied, skipped_no_label, dist)."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    dist = Counter()
    copied = 0
    skipped_no_label = 0

    for name in sorted(os.listdir(src_img_dir)):
        if not is_real_image(name):
            continue
        img_path = src_img_dir / name
        stem = Path(name).stem
        lbl_path = src_lbl_dir / (stem + ".txt")
        if not lbl_path.exists():
            skipped_no_label += 1
            continue

        boxes = read_boxes(lbl_path)
        remapped = []
        bad = []
        for cls_id, x, y, w, h in boxes:
            new_cls = class_map.get(cls_id, cls_id)
            if not (0 <= new_cls < NC):
                bad.append((cls_id, new_cls))
                continue
            remapped.append((new_cls, x, y, w, h))
            dist[new_cls] += 1
        if bad:
            print(f"    [WARN] {source_name}/{name}: invalid class in {lbl_path.name}: "
                  f"{sorted(set(bad))} (label skipped for these boxes)")

        # Copy image + write remapped label
        shutil.copy2(img_path, dst_img_dir / name)
        write_boxes(dst_lbl_dir / (stem + ".txt"), remapped)
        copied += 1

    return copied, skipped_no_label, dist


def main():
    print("=" * 64)
    print("STEP 1: TAXONOMY REMAPPING (labeled sources)")
    print(f"Target taxonomy: {TARGET_CLASSES}")
    print("=" * 64)

    # --- Dataset/ -----------------------------------------------------------
    src_img = BASE / "Dataset" / "images"
    src_lbl = BASE / "Dataset" / "labels"
    dst_img = STAGE / "Dataset" / "images"
    dst_lbl = STAGE / "Dataset" / "labels"
    print("\n[1/2] Dataset/  (flat)")
    d_copied, d_skip, d_dist = remap(
        "Dataset", src_img, src_lbl, dst_img, dst_lbl, DATASET_MAP, 0)

    # --- GARBAGE CLASSIFICATION/ (preserve split structure) -----------------
    garb_total = 0
    garb_dist = Counter()
    print("\n[2/2] GARBAGE CLASSIFICATION/  (train/valid/test)")
    for split in ["train", "valid", "test"]:
        s_img = BASE / "GARBAGE CLASSIFICATION" / split / "images"
        s_lbl = BASE / "GARBAGE CLASSIFICATION" / split / "labels"
        g_img = STAGE / "GARBAGE" / split / "images"
        g_lbl = STAGE / "GARBAGE" / split / "labels"
        c, skip, dist = remap(f"GARBAGE/{split}", s_img, s_lbl,
                              g_img, g_lbl, GARBAGE_MAP, 0)
        garb_total += c
        garb_dist.update(dist)
        print(f"  {split}: copied={c} no_label={skip}")

    # --- Summary ------------------------------------------------------------
    print("\n" + "=" * 64)
    print("STEP 1 SUMMARY")
    print("=" * 64)
    print(f"Dataset copied:      {d_copied}  (skipped no-label: {d_skip})")
    print(f"GARBAGE total copied: {garb_total}")
    combined = Counter()
    combined.update(d_dist)
    combined.update(garb_dist)
    print("\nRemapped class distribution (box-level):")
    for i, name in enumerate(TARGET_CLASSES):
        print(f"  {i} {name:<15} {combined[i]}")
    print(f"\nOutput root: {STAGE}")


if __name__ == "__main__":
    main()