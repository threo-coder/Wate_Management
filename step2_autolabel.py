#!/usr/bin/env python3
"""
STEP 2: AUTO-LABEL UNLABELED SOURCES
  * modified-dataset/  -> every image gets a single full-frame box -> class 0 (e-waste)
  * 9 raw folders       -> YOLOv8x-COCO object detection; the folder's canonical
                           class is authoritative, the detector supplies box geometry
                           (highest-confidence box), full-frame box as fallback.

Output staged under step2_autolabeled/ as flat images/ + labels/ pairs,
filenames prefixed with source to guarantee uniqueness.
"""

import shutil
from pathlib import Path
from collections import Counter

BASE = Path("/home/night/waste_mangement")
STAGE = Path("/home/night/waste_mangement/step2_autolabeled")

TARGET_CLASSES = ["e-waste", "general_waste", "glass", "metal",
                  "organic_waste", "paper", "plastic"]
NC = len(TARGET_CLASSES)

FULL_FRAME = (0.5, 0.5, 1.0, 1.0)  # cx, cy, w, h (normalized)

# modified-dataset subfolders are all e-waste.
MODIFIED_FOLDERS = ["Battery", "Keyboard", "Microwave", "Mobile", "Mouse",
                    "PCB", "Player", "Printer", "Television", "Washing Machine"]

# 9 raw folders -> canonical target class id.
RAW_FOLDER_MAP = {
    "1-Cardboard": 5,            # paper
    "2-Food Organics": 4,        # organic_waste
    "3-Glass": 2,                # glass
    "4-Metal": 3,                # metal
    "5-Miscellaneous Trash": 1,  # general_waste
    "6-Paper": 5,                # paper
    "7-Plastic": 6,              # plastic
    "8-Textile Trash": 1,        # general_waste
    "9-Vegetation": 4,           # organic_waste
}

IMG_OK = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}


def image_files(dirs):
    out = []
    for d in dirs:
        p = Path(d)
        if p.is_dir():
            out.extend(f for f in p.iterdir()
                       if f.is_file() and f.suffix.lower() in IMG_OK)
    return out


def write_label(out, boxes):
    with open(out, "w") as f:
        for cls, cx, cy, w, h in boxes:
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


# --------------------------------------------------------------------------
# B. modified-dataset -> full-frame e-waste
# --------------------------------------------------------------------------
def process_modified():
    img_dir = STAGE / "modified" / "images"
    lbl_dir = STAGE / "modified" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    sources = []
    for split in ["train", "val", "test"]:
        for folder in MODIFIED_FOLDERS:
            d = Path(BASE / "modified-dataset" / split / folder)
            if d.is_dir():
                sources.append(d)

    imgs = image_files(sources)
    for img in imgs:
        stem = f"{img.parent.parent.name}_{img.parent.name}_{img.stem}"
        shutil.copy2(img, img_dir / (stem + img.suffix))
        write_label(lbl_dir / (stem + ".txt"), [(0, *FULL_FRAME)])
    print(f"[B] modified-dataset: {len(imgs)} images -> full-frame e-waste (class 0)")


# --------------------------------------------------------------------------
# C. 9 raw folders -> detector boxes, folder-authoritative class
# --------------------------------------------------------------------------
def process_raw(model):
    img_dir = STAGE / "raw" / "images"
    lbl_dir = STAGE / "raw" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    used_full = 0
    total = 0
    per_folder = {}

    for folder, cls in RAW_FOLDER_MAP.items():
        d = BASE / folder
        imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_OK]
        per_folder[folder] = len(imgs)
        for img in imgs:
            total += 1
            stem = f"{folder}_{img.stem}"
            shutil.copy2(img, img_dir / (stem + img.suffix))

            preds = model(str(img), conf=0.25, verbose=False)[0]
            if preds.boxes is not None and len(preds.boxes) > 0:
                xywhn = preds.boxes.xywhn.cpu().numpy()
                confs = preds.boxes.conf.cpu().numpy()
                best = int(confs.argmax())
                cx, cy, w, h = xywhn[best]
                boxes = [(cls, float(cx), float(cy), float(w), float(h))]
            else:
                boxes = [(cls, *FULL_FRAME)]
                used_full += 1

            write_label(lbl_dir / (stem + ".txt"), boxes)

    print(f"[C] raw: {total} images across {len(per_folder)} folders "
          f"(full-frame fallback: {used_full})")
    return per_folder


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-modified", action="store_true")
    ap.add_argument("--model", default="/home/night/yolov8x.pt")
    a = ap.parse_args()

    if not a.skip_modified:
        process_modified()

    from ultralytics import YOLO
    print(f"Loading detector: {a.model}")
    model = YOLO(a.model)
    per_folder = process_raw(model)

    print("\n=== Step 2 auto-label summary ===")
    print("modified: 3000 images -> e-waste (class 0)")
    print("raw per-folder: " + ", ".join(f"{k}={v}" for k, v in per_folder.items()))
    total_staged = sum(image_files([STAGE/"modified"/"images", STAGE/"raw"/"images"]))
    print(f"total images staged in step2_autolabeled: {len(total_staged)}")


if __name__ == "__main__":
    main()