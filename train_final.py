#!/usr/bin/env python3
"""
STEP 4: TRAIN yolov8n on master_final/data.yaml

Tuned config:
  * Per-class loss weighting via model.class_weights (native in ultralytics 8.4.114)
      -> e-waste 3.0x, general_waste 3.0x    (heavy emphasis on minority classes)
  * Aggressive augmentation: mosaic=1.0, mixup=0.15, degrees, scale, translate, HSV
  * epochs=100, patience=15, imgsz=640
"""

import torch
from ultralytics.models.yolo.detect import DetectionTrainer

DATA = "/home/night/waste_mangement/master_final/data.yaml"
PRETRAINED = "/home/night/waste/yolov8n.pt"

# Per-class loss weights [0..6]  (overrides the loss' default equal weighting)
CW = torch.tensor([3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
# e-waste 3x, general_waste 2x; glass/metal/organic/paper/plastic neutral.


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
    workers=8,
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
    project="/home/night/runs",
    name="waste_step4",
    exist_ok=True,
    verbose=True,
)


def main():
    trainer = WeightedDetectionTrainer(overrides=TRAIN_ARGS)
    trainer.train()


if __name__ == "__main__":
    main()