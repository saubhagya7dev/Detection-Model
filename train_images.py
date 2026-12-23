"""Fine-tune the visible detector on reviewed four-class or legacy drone images."""

import argparse
import hashlib
import math
import random
from datetime import datetime
from itertools import batched
from pathlib import Path
from time import monotonic

import cv2
import torch

from aerial.annotations import read_boxes
from aerial.model import SIZES, Detector, loss, transform
from aerial.paths import IMAGES
from aerial.training_display import Progress, duration, log, style
from aerial.versions import Version, check_alias, latest

DATA = IMAGES / "yolo"
EXTRA = IMAGES / "test"


def unique_records(folder, labels, seen):
    records = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest not in seen:
            records.append((path, read_boxes(labels(path))))
            seen.add(digest)
    return records


def split_dataset(folder, extra, rng):
    if (folder / "classes.txt").read_text().strip().lower() != "drone":
        raise ValueError("Expected a single YOLO class named drone")
    seen = set()
    records = unique_records(folder, lambda p: p.with_suffix(".txt"), seen)
    if len(records) < 2:
        raise ValueError("Need at least two unique labeled images")
    # Keep the previous validation set stable when continuing from existing weights.
    rng.shuffle(records)
    split = max(1, len(records) // 5)
    validation, training = records[:split], records[split:]
    if extra is not None:
        added = unique_records(extra / "img", lambda p: extra / "xml" / (p.stem + ".xml"), seen)
        log(f"Additional training images from {extra.name}  |  {len(added):,} unique")
        training.extend(added)
    return training, validation


def batches(records, batch_size):
    for group in batched(records, batch_size):
        images, targets, indices = [], [], []
        for i, (path, boxes) in enumerate(group):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            images.append(transform(frame, SIZES["V"]))
            targets.append(boxes)
            indices.extend([i] * len(boxes))
        yield torch.stack(images), torch.cat(targets), torch.tensor(indices, dtype=torch.long)


def run_epoch(model, records, batch_size, device, optimizer=None):
    training = optimizer is not None
    model.head.train(training)
    total = 0.0
    done = 0
    progress = Progress("Train" if training else "Validate", len(records))
    with torch.set_grad_enabled(training):
        for images, targets, indices in batches(records, batch_size):
            pred = model(images.to(device))
            value = loss(pred, targets.to(device), indices.to(device))
            if not torch.isfinite(value):
                raise ValueError("Nonfinite loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                optimizer.step()
            total += value.item() * len(images)
            done += len(images)
            progress.update(done, total / done)
    return total / len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, default=DATA)
    source.add_argument(
        "--reviewed",
        action="store_true",
        help="Use reviewed V2 plus the civilian fixed-wing subset",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Load data and run a backward pass without saving or updating weights",
    )
    parser.add_argument("--weights", type=Path, default=latest("V"))
    parser.add_argument("--output", type=Path, help="Optional link to the numbered checkpoint")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 0 < args.lr < math.inf:
        parser.error("Epochs, batch size and learning rate must be positive and finite")
    check_alias(args.output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = monotonic()
    print(style("\n  AERIAL MONITOR  /  Visible image training", "1;36"))
    log(datetime.now().astimezone().strftime("%d %b %Y %Z") + "  |  Reading image labels")
    torch.manual_seed(42)
    rng = random.Random(42)
    counts = {}
    if args.reviewed:
        from aerial.reviewed import FIXED, V2, load_reviewed

        args.data, extra = V2, FIXED
        training, validation, counts = load_reviewed()
        for split in ("train", "val"):
            log(
                "  ".join(
                    f"{key} {value}" for key, value in counts.items() if key.startswith(split + "/")
                )
            )
    else:
        extra = EXTRA if args.data.resolve() == DATA.resolve() and EXTRA.exists() else None
        training, validation = split_dataset(args.data, extra, rng)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if checkpoint["sensor"] != "V":
        parser.error("Expected visible-light weights")
    model = Detector()
    model.load_state_dict(checkpoint["state"])
    model.to(device).eval()  # Keep the frozen encoder's batch statistics fixed.
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    log(f"{hardware}  |  {len(training):,} train  |  {len(validation):,} validation")
    log(f"{args.epochs} epochs  |  Batch size {args.batch_size}  |  Learning rate {args.lr:g}")
    log(f"Starting weights  {args.weights}")
    if args.check:
        # Include negatives and multi-object images even though manifests are sorted.
        sample = [next((r for r in training if len(r[1]) == n), training[0]) for n in (0, 2, 1)] + [
            training[-1]
        ]
        sample = (sample + training)[: args.batch_size]
        images, targets, indices = next(batches(sample, args.batch_size))
        model.head.train()
        value = loss(model(images.to(device)), targets.to(device), indices.to(device))
        value.backward()
        if not torch.isfinite(value) or not all(
            torch.isfinite(p.grad).all() for p in model.head.parameters()
        ):
            raise ValueError("Nonfinite loss or gradients")
        run_epoch(model, validation[: args.batch_size], args.batch_size, device)
        log("Check passed. No weights saved.")
        return
    version = Version(
        "reviewed" if args.reviewed else "images",
        {"V": args.weights},
        {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "data": args.data,
            "extra": extra,
            "counts": counts,
            "train_count": len(training),
            "validation_count": len(validation),
            "seed": 42,
        },
    )
    output = version.path("V")
    best = math.inf
    best_epoch = 0
    loop_start = monotonic()
    for epoch in range(1, args.epochs + 1):
        epoch_start = monotonic()
        print()
        log(f"Epoch {epoch:02}/{args.epochs:02}  " + "─" * 32, "1;36")
        rng.shuffle(training)
        train_loss = run_epoch(model, training, args.batch_size, device, optimizer)
        val_loss = run_epoch(model, validation, args.batch_size, device)
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            temp = output.with_suffix(".pt.tmp")
            with temp.open("xb") as stream:
                torch.save(
                    {
                        "sensor": "V",
                        "state": model.state_dict(),
                        "epoch": epoch,
                        "threshold": checkpoint.get("threshold", 0.3),
                        "validation_loss": best,
                    },
                    stream,
                )
            temp.replace(output)
            log(f"New best  |  Validation loss {best:.4f}  |  Checkpoint saved", "1;32")
        now = monotonic()
        remaining = (now - loop_start) / epoch * (args.epochs - epoch)
        summary = f"Train {train_loss:.4f}  |  Validation {val_loss:.4f}  |  {duration(now - epoch_start)}"
        if epoch < args.epochs:
            summary += f"  |  Run ETA {duration(remaining)}"
        log(summary)
    print()
    version.publish({"V": args.output})
    log(f"Training complete  |  Total time {duration(monotonic() - started)}", "1;32")
    log(f"Best epoch {best_epoch}/{args.epochs}  |  Validation loss {best:.4f}")
    log(f"Saved model  {output}")


if __name__ == "__main__":
    main()
