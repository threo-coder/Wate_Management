# Waste Management — YOLOv8 Object Detection

Detect and classify household waste into 7 material categories using a fine-tuned
YOLOv8n model.

## Classes (7)

| id | name            | ~boxes (train+val) | share  |
|----|-----------------|--------------------|--------|
| 0  | e-waste         | 3,000              | 4.6%   |
| 1  | general_waste   | 1,297              | 2.0%   |
| 2  | glass           | 10,645             | 16.2%  |
| 3  | metal           | 8,946              | 13.6%  |
| 4  | organic_waste   | 15,000             | 22.8%  |
| 5  | paper           | 12,370             | 18.8%  |
| 6  | plastic         | 14,606             | 22.2%  |

The dataset is **highly imbalanced** (`general_waste` and `e-waste` are the
minorities), so training applies per-class loss weighting: e-waste ×3.0,
general_waste ×2.0.

## Repository layout

```
step1_remap.py        # remap raw class folders -> unified 7-class labels
step2_autolabel.py    # auto-label / fix unlabeled images
step3_merge_split.py  # merge sources, stratified train/val split
step4: train_waste_final.py   # YOLOv8n fine-tune (per-class weights + strong aug)
make_samples.py       # (repo helper) copy a few example images per class
sample_images/        # example images per class (for browsing the repo)
```

> The full training dataset (`master_final/`, ~6 GB) is **gitignored**.
> To reproduce it: run `step1_remap.py` → `step2_autolabel.py` → `step3_merge_split.py`
> on the raw category folders, or regenerate `master_final/` from your own data.

## Train

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install ultralytics torch

# point DATA / PRETRAINED / OUT_PROJ at your paths (or set WM_DATA, WM_PRETRAINED, WM_PROJ)
nohup python3 train_waste_final.py > train.log 2>&1 &
tail -f train.log
```

Outputs go to `runs/waste_step4/` (checkpoints + `results.csv`).
Hyperparameters: 100 epochs, patience 15, imgsz 640, batch 16,
mosaic 1.0 / mixup 0.15 / scale 0.7 augmentation.

## Results

_TBD — add your final per-class mAP50 / mAP50-95 table here._
