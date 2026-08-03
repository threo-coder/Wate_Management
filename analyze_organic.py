#!/usr/bin/env python3
"""Analyze GARBAGE organic-waste images to size the undersample."""
from pathlib import Path
from collections import Counter

W = Path("/home/night/waste_mangement")


def classes(p):
    return [int(l.split()[0]) for l in p.read_text().splitlines() if len(l.split()) >= 5]


GAR_DIRS = [W / "step1_remapped" / "GARBAGE" / sp / "labels"
            for sp in ["train", "valid", "test"]]

garb_img = 0
garb_boxes = 0
org_imgs = 0
org_boxes = 0
pure_organic = 0
pure_organic_boxes = 0
nonpure_org_imgs = 0
nonpure_org_rel_boxes = 0  # organic boxes in non-pure organic images (already counted)
bucket = Counter()

all_files = [p for d in GAR_DIRS for p in d.iterdir()]
for p in all_files:
    b = classes(p)
    garb_img += 1
    garb_boxes += len(b)
    bucket[len(b)] += 1
    o = b.count(4)
    if o > 0:
        org_imgs += 1
        org_boxes += o
        if o == len(b):
            pure_organic += 1
            pure_organic_boxes += o
        else:
            nonpure_org_imgs += 1

print(f"GARBAGE images              : {garb_img}")
print(f"GARBAGE total boxes         : {garb_boxes}")
print(f"images w/ >=1 organic box   : {org_imgs}")
print(f"organic boxes total         : {org_boxes}")
print(f"pure-organic images         : {pure_organic}  (boxes {pure_organic_boxes})")
print(f"mixed images w/ organic     : {nonpure_org_imgs}")
print(f"total-box-per-image hist    : {dict(sorted(bucket.items()))}")