"""Diagnostic for the known ORQA failure clip. Do not treat point hits as box AP."""

import csv
import hashlib
from collections import Counter

import cv2
import torch

from aerial.model import CLASSES, SIZES, decode, transform
from aerial.paths import ROOT

ORQA = ROOT / "examples/ORQA0005.mp4"
DIGEST = "111272abd445da5e1a65cea8ebefaf73b115b632184972d61f7d8af780c8005a"


def points():
    with (ROOT / "datasets/benchmarks/orqa_points.csv").open() as f:
        return {
            int(r["frame"]): (float(r["x320"]) / 320, float(r["y240"]) / 240) if r["x320"] else None
            for r in csv.DictReader(f)
        }


def score_frame(result, point):
    boxes, _, classes = result
    hit = False
    if point is not None:
        x, y = point
        for (l, t, r, b), cls in zip(boxes.tolist(), classes.tolist()):
            if (
                CLASSES[cls] == "DRONE"
                and l <= x <= r
                and t <= y <= b
                and r - l <= 0.15
                and b - t <= 0.15
            ):
                hit = True
                break
    return {
        "samples": 1,
        "visible": int(point is not None),
        "hits": int(hit),
        "extra": len(boxes) - int(hit),
        "empty": int(len(boxes) == 0),
    }


@torch.inference_mode()
def review(model, threshold, device):
    if hashlib.sha256(ORQA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Video does not match the point annotations")
    labels = points()
    cap = cv2.VideoCapture(str(ORQA))
    stats = Counter()
    try:
        for i in range(max(labels) + 1):
            if not cap.grab():
                raise ValueError(f"Missing frame {i}")
            if i not in labels:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {i}")
            x = transform(frame, SIZES["V"])[None].to(device, memory_format=torch.channels_last)
            pred = decode(model(x)[0].cpu(), threshold)
            stats.update(score_frame(pred, labels[i]))
    finally:
        cap.release()
    return dict(stats)
