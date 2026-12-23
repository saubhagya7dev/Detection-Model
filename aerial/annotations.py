"""Legacy drone-only VOC and YOLO annotation readers."""

import math
import xml.etree.ElementTree as ET

import torch

from .model import CLASSES, SIZES

DRONE = CLASSES.index("DRONE")


def yolo_boxes(path):
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        label, x, y, w, h = map(float, line.split())
        if label != 0 or not all(map(math.isfinite, (x, y, w, h))):
            raise ValueError(f"Invalid drone label in {path}:{number}")
        yield x - w / 2, y - h / 2, x + w / 2, y + h / 2


def voc_boxes(path):
    root = ET.parse(path).getroot()
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    if min(width, height) <= 0:
        raise ValueError(f"Invalid image size in {path}")
    for obj in root.findall("object"):
        if obj.findtext("name", "").strip().lower() not in {"uav", "drone"}:
            raise ValueError(f"Unexpected class in {path}")
        # Pascal VOC uses one-based inclusive corners.
        x, y, xmax, ymax = (
            int(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")
        )
        yield (x - 1) / width, (y - 1) / height, xmax / width, ymax / height


def read_boxes(path):
    boxes = []
    cells = set()
    grid = SIZES["V"] // 16
    source = voc_boxes if path.suffix == ".xml" else yolo_boxes
    for number, (left, top, right, bottom) in enumerate(source(path), 1):
        left, top = max(0.0, left), max(0.0, top)
        right, bottom = min(1.0, right), min(1.0, bottom)
        if left >= right or top >= bottom:
            raise ValueError(f"Invalid bounding box in {path}:{number}")
        x, y = (left + right) / 2, (top + bottom) / 2
        cell = int(x * grid), int(y * grid)
        if cell in cells:
            raise ValueError(f"Overlapping target cells need anchor matching in {path}")
        cells.add(cell)
        boxes.append([x, y, right - left, bottom - top, DRONE])
    if not boxes:
        raise ValueError(f"Missing annotations in {path}")
    return torch.tensor(boxes, dtype=torch.float32)
