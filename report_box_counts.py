#!/usr/bin/env python3
"""Per-class box count report across all merged sources (pre Step-3 split)."""
from pathlib import Path
from collections import Counter

W = Path("/home/night/waste_mangement")
NAMES = ["e-waste", "general_waste", "glass", "metal",
         "organic_waste", "paper", "plastic"]


def count_labels(dirs):
    c = Counter()
    imgs = 0
    empty = 0
    for d in dirs:
        if not d.is_dir():
            continue
        for p in d.rglob("*.txt"):
            imgs += 1
            n = 0
            for line in p.read_text().splitlines():
                t = line.split()
                if len(t) >= 5:
                    c[int(t[0])] += 1
                    n += 1
            if n == 0:
                empty += 1
    return c, imgs, empty


sources = {
    "Dataset":  [W / "step1_remapped" / "Dataset" / "labels"],
    "GARBAGE":  [W / "step1_remapped" / "GARBAGE" / "train" / "labels",
                 W / "step1_remapped" / "GARBAGE" / "valid" / "labels",
                 W / "step1_remapped" / "GARBAGE" / "test" / "labels"],
    "modified": [W / "step2_autolabeled" / "modified" / "labels"],
    "raw":      [W / "step2_autolabeled" / "raw" / "labels"],
}

total = Counter()
hdr = f"{'SOURCE':<12}{'imgs':>6}{'empty':>6}" + "".join(f"{n:>10}" for n in NAMES)
print(hdr)
print("-" * len(hdr))
row_total_imgs = 0
for name, dirs in sources.items():
    c, imgs, empty = count_labels(dirs)
    total.update(c)
    row_total_imgs += imgs
    line = f"{name:<12}{imgs:>6}{empty:>6}" + "".join(f"{c[i]:>10}" for i in range(7))
    print(line)
print("-" * len(hdr))
print(f"{'MERGED':<12}{row_total_imgs:>6}{'':>6}" + "".join(f"{total[i]:>10}" for i in range(7)))
print()
print("Per-class box distribution:")
for i, n in enumerate(NAMES):
    print(f"  {i} {n:<15} {total[i]:>7}")