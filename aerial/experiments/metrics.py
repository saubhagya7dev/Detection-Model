"""Class-aware, one-to-one matching at IoU 0.50 after the application decoder."""

import torch
from torchvision.ops import box_convert, box_iou

from aerial.metrics import macro_f1, scores
from aerial.model import CLASSES, decode

from .data import batches


def match(result, targets):
    boxes, conf, classes = result
    truth = box_convert(targets[:, :4], "cxcywh", "xyxy")
    overlaps = box_iou(boxes, truth)
    correct = []
    for i, cls in enumerate(classes):
        options = (targets[:, 4] == cls) & (overlaps[i] >= 0.5)
        hit = bool(options.any())
        if hit:
            j = overlaps[i].masked_fill(~options, -1).argmax()
            overlaps[:, j] = -1
        correct.append(hit)
    return list(zip(conf.tolist(), classes.tolist(), correct))


def measure(results, threshold):
    table = [[0, 0, 0] for _ in CLASSES]
    backgrounds = alarms = 0
    for labels, predictions in results:
        for cls in labels:
            table[cls][2] += 1
        if not labels:
            backgrounds += 1
            alarms += int(bool(predictions) and predictions[0][0] >= threshold)
        for score, cls, hit in predictions:
            if score >= threshold:
                table[cls][0 if hit else 1] += 1
                table[cls][2] -= int(hit)
    counts = torch.tensor(table)
    p, r, f = scores(counts.sum(0))
    return {
        "threshold": threshold,
        "precision": p,
        "recall": r,
        "f1": f,
        "macro_f1": macro_f1(counts),
        "counts": dict(zip(CLASSES, table)),
        "backgrounds": backgrounds,
        "alarms": alarms,
    }


@torch.inference_mode()
def evaluate(model, records, device, batch, thresholds):
    model.eval()
    results = []
    for images, labels in batches(records, device, batch):
        for pred, targets in zip(model(images).cpu(), labels):
            results.append(
                (targets[:, 4].long().tolist(), match(decode(pred, min(thresholds)), targets))
            )
    return [measure(results, t) for t in thresholds]
