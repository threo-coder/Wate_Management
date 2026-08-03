#!/usr/bin/env python3
"""
Waste classification fine-tune - run on your Ubuntu box (adjust DATA / PRETRAINED).

7 classes: e-waste, general_waste, glass, metal, organic_waste, paper, plastic
Highly imbalanced (general_waste ~2%, e-waste ~4.5%) -> per-class loss weights.

Requirements on Ubuntu:
    pip install ultralytics torch
    # GPU build (match your CUDA), e.g. CUDA 12.1:
    pip install torch --index-url https://download.pytorch.org/whl/cu121

Usage:
    python3 train_waste_final.py
"""
import os
import torch
from ultralytics.models.yolo.detect import DetectionTrainer

# ---- paths (defaults fit this machine; override with WM_DATA / WM_PRETRAINED / WM_PROJ) ----
DATA       = os.environ.get("WM_DATA",       "/home/night/waste_mangement/master_final/data.yaml")
PRETRAINED = os.environ.get("WM_PRETRAINED", "/home/night/waste/yolov8n.pt")
OUT_PROJ   = os.environ.get("WM_PROJ",       "/home/night/runs")
# workers: keep LOW on this 7.4 GB-RAM box to avoid the silent OOM-kill that
# terminated every earlier run. 4 workers instead of 8.
WORKERS    = int(os.environ.get("WM_WORKERS", "4"))

# Per-class loss weights, order = data.yaml names:
#   [e-waste, general_waste, glass, metal, organic_waste, paper, plastic]
# e-waste 3x, general_waste 2x (the two minorities), rest neutral.
CW = torch.tensor([3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)


class WeightedDetectionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        m = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        m.class_weights = CW.to(next(m.parameters()).device)
        return m


TRAIN_ARGS = dict(
    data=DATA,
    model=PRETRAINED,
    epochs=100,
    patience=15,
    imgsz=640,
    batch=16,
    workers=WORKERS,
    device=0,
    # ---- aggressive augmentation ----
    mosaic=1.0,
    mixup=0.15,
    degrees=5.0,
    scale=0.7,
    translate=0.2,
    flipud=0.1,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    close_mosaic=0,
    # ---- other ----
    cos_lr=False,
    project=OUT_PROJ,
    name="waste_step4",
    exist_ok=True,
    verbose=True,
)


def main():
    trainer = WeightedDetectionTrainer(overrides=TRAIN_ARGS)
    trainer.train()


if __name__ == "__main__":
    main()
