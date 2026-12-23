"""Reproducible training views. All geometry is in normalized coordinates."""

import random
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import cv2
import torch

from aerial.model import SIZES

SIZE = SIZES["V"]


def augment(frame, boxes, rng, jitter=False):
    if jitter and rng.random() < 0.7:
        # Crop only if all labeled objects remain inside the new image.
        side = rng.randint(332, SIZE)
        x0, y0 = rng.randint(0, SIZE - side), rng.randint(0, SIZE - side)
        centers = (boxes[:, :2] * SIZE - boxes.new_tensor([x0, y0])) / side
        extent = boxes[:, 2:4] * (SIZE / side)
        if ((centers - extent / 2 >= 0) & (centers + extent / 2 <= 1)).all():
            frame = cv2.resize(frame[y0 : y0 + side, x0 : x0 + side], (SIZE, SIZE))
            boxes = torch.cat((centers, extent, boxes[:, 4:]), dim=1)
    if rng.random() < 0.5:
        frame = cv2.flip(frame, 1)
        boxes = boxes.clone()
        boxes[:, 0] = 1 - boxes[:, 0]
    if rng.random() < 0.65:
        # Reflect lighting variation without changing object coordinates.
        frame = cv2.addWeighted(frame, rng.uniform(0.62, 1.23), frame, 0, rng.randint(-18, 18))
    if rng.random() < 0.18:
        frame = cv2.GaussianBlur(frame, (3, 3), rng.uniform(0.4, 1.1))
    if rng.random() < 0.45:
        for _ in range(rng.randint(1, 3)):
            text = rng.choice(("REC", "HD", "AUTO", "CAM", "GPS", "ALT", "TIME", "VIDEO"))
            if rng.random() < 0.6:
                text += f" {rng.randrange(1000):03}"
            scale = rng.uniform(0.32, 0.9)
            weight = rng.randint(1, 3)
            (w, h), base = cv2.getTextSize(text, 0, scale, weight)
            x = rng.randint(5, SIZE - w - 5)
            y = rng.choice((h + 6, SIZE - base - 6))
            rect = (x - 4, y - h - 4, x + w + 4, y + base + 4)
            if any(
                abs(cx * SIZE - (x + w / 2)) < (bw * SIZE + w) / 2 + 6
                and abs(cy * SIZE - (y - h / 2)) < (bh * SIZE + h) / 2 + base + 6
                for cx, cy, bw, bh, _ in boxes.tolist()
            ):
                continue
            if rng.random() < 0.4:
                cv2.rectangle(frame, rect[:2], rect[2:], (24,) * 3, -1)
            cv2.putText(frame, text, (x, y), 0, scale, (245,) * 3, weight, cv2.LINE_AA)
    return frame, boxes


def read(item):
    record, seed, jitter = item
    path, boxes = record[:2]
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Unreadable image {path}")
    frame = cv2.resize(frame, (SIZE, SIZE))
    if len(record) == 3 and record[2] == "background":
        frame, boxes = background_view(frame, boxes)
    if seed is not None:
        frame, boxes = augment(frame, boxes, random.Random(seed), jitter)
    return torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), boxes


def batches(records, device, size, seed=None, jitter=False):
    rng = random.Random(seed)
    order = list(records)
    if seed is not None:
        rng.shuffle(order)
    jobs = ((r, None if seed is None else rng.getrandbits(64), jitter) for r in order)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)
    std = torch.tensor([0.229, 0.224, 0.225], device=device)
    with ThreadPoolExecutor(4) as pool:
        for chunk in batched(jobs, size):
            group = pool.map(read, chunk)
            images, labels = zip(*group)
            x = torch.stack(images).to(device).float().div_(255).sub_(mean).div_(std)
            yield x.permute(0, 3, 1, 2), labels


def background_view(frame, boxes):
    """Select the largest edge region at least 4% away from a single source box."""
    ((x, y, w, h, _),) = boxes.tolist()
    left, right = int((x - w / 2 - 0.04) * SIZE), int((x + w / 2 + 0.04) * SIZE) + 1
    top, bottom = int((y - h / 2 - 0.04) * SIZE), int((y + h / 2 + 0.04) * SIZE) + 1
    edges = [
        (left, frame[:, : max(0, left)]),
        (SIZE - right, frame[:, right:]),
        (top, frame[: max(0, top)]),
        (SIZE - bottom, frame[bottom:]),
    ]
    side, crop = max(edges, key=lambda pair: pair[0])
    if side < SIZE // 3:
        raise ValueError("Insufficient background outside labeled object")
    offset = (SIZE - side) // 2
    if crop.shape[0] == SIZE:
        crop = crop[offset : offset + side]
    else:
        crop = crop[:, offset : offset + side]
    return cv2.resize(crop, (SIZE, SIZE)), boxes.new_empty((0, 5))
