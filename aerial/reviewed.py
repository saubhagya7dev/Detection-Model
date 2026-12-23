"""Read the reviewed visible splits without changing either source dataset."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

import torch

from aerial.model import CLASSES, SIZES
from aerial.paths import ROOT

V2 = ROOT / "datasets/aerial_v2_Dataset"
FIXED = ROOT / "datasets/civilian_fixed_wing"


def targets(path, expected):
    """Expected is the project class name or 'background' from the manifest."""
    boxes, cells = [], set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        label, x, y, w, h = line.split()
        x, y, w, h = map(float, (x, y, w, h))
        if expected == "FIXED_WING_UAV":
            source, mapped = 0, CLASSES.index("DRONE")
        else:
            source = mapped = CLASSES.index(expected)
        if label != str(source) or not (
            0 < w <= 1
            and 0 < h <= 1
            and 0 < x < 1
            and 0 < y < 1
            and x - w / 2 >= -1e-6
            and x + w / 2 <= 1.000001
            and y - h / 2 >= -1e-6
            and y + h / 2 <= 1.000001
        ):
            raise ValueError(f"Invalid {expected} label in {path}")
        grid = SIZES["V"] // 16
        cell = int(x * grid), int(y * grid)
        if cell in cells:
            raise ValueError(f"Conflicting target cells in {path}")
        cells.add(cell)
        boxes.append([x, y, w, h, mapped])
    if not boxes and expected != "background":
        raise ValueError(f"Missing target in {path}")
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)


def load_reviewed(v2=V2, fixed=FIXED, *, include_test=False):
    records = {"train": [], "val": []}
    if include_test:
        records["test"] = []
    seen, groups = set(), {}
    counts = Counter()

    def add(root, split, name, category, group, digest):
        if Path(name).name != name or not name:
            raise ValueError(f"Invalid sample name {name}")
        image = root / "images" / split / (name + ".jpg")
        if groups.setdefault((root, group), split) != split:
            raise ValueError(f"Split overlap for {group}")
        if digest in seen or hashlib.sha256(image.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Duplicate or modified image {image}")
        seen.add(digest)
        boxes = targets(root / "labels" / split / (name + ".txt"), category)
        records[split].append((image, boxes))
        counts[f"{split}/{category}"] += 1

    with (v2 / "metadata.csv").open() as stream:
        meta = {row["id"]: row for row in csv.DictReader(stream)}
    with (v2 / "review/decisions.csv").open() as stream:
        kept = {
            (r["split"], r["id"])
            for r in csv.DictReader(stream)
            if r["decision"] == "keep" and r["split"] in records
        }
    for split in records:
        for line in (v2 / f"reviewed_{split}.txt").read_text().splitlines():
            name = Path(line).stem
            row = meta[name]
            if (
                line != f"./images/{split}/{name}.jpg"
                or row["split"] != split
                or (split, name) not in kept
            ):
                raise ValueError(f"Unexpected reviewed image {line}")
            kept.remove((split, name))
            add(v2, split, name, row["category"], row["source"], row["sha256"])
    if kept:
        raise ValueError("Reviewed lists are incomplete")
    with (fixed / "manifest.csv").open() as stream:
        for row in csv.DictReader(stream):
            split = row["split"]
            if split == "test" and not include_test:
                continue
            add(fixed, split, row["id"], "FIXED_WING_UAV", row["group"], row["image_sha256"])
    for split in records:
        for category in (*CLASSES, "background", "FIXED_WING_UAV"):
            if not counts[f"{split}/{category}"]:
                raise ValueError(f"No {category} images in {split}")
    if include_test:
        return records, dict(counts)
    return records["train"], records["val"], dict(counts)
