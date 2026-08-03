#!/usr/bin/env python3
"""Pick a few representative images per class into sample_images/ (for the git repo).

Read-only on the training dataset: only copies, never modifies source images.
Safe to run while training is active (training only reads these files too).
"""
import glob
import os
import shutil

SRC_IMG = "/home/night/waste_mangement/master_final/train/images"
SRC_LBL = "/home/night/waste_mangement/master_final/train/labels"
OUT = "/home/night/waste_mangement/sample_images"

CLASSES = ["e-waste", "general_waste", "glass", "metal", "organic_waste", "paper", "plastic"]
PER_CLASS = 3

for c in range(len(CLASSES)):
    out_dir = os.path.join(OUT, CLASSES[c])
    os.makedirs(out_dir, exist_ok=True)
    copied = 0
    for lbl in sorted(glob.glob(os.path.join(SRC_LBL, "*.txt"))):
        try:
            with open(lbl) as f:
                classes = {int(line.split()[0]) for line in f if line.strip()}
        except Exception:
            continue
        if c not in classes:
            continue
        stem = os.path.splitext(os.path.basename(lbl))[0]
        img = os.path.join(SRC_IMG, stem + ".jpg")
        if not os.path.exists(img):
            img = os.path.join(SRC_IMG, stem + ".JPG")
        if not os.path.exists(img):
            img = os.path.join(SRC_IMG, stem + ".png")
        if not os.path.exists(img):
            continue
        shutil.copy2(img, os.path.join(out_dir, os.path.basename(img)))
        copied += 1
        if copied >= PER_CLASS:
            break
    print(f"{CLASSES[c]:15s} -> {copied} images")
