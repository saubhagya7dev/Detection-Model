"""Train visible civilian image candidates. Leave publication to the evaluation step."""

import argparse
import json
import random
from copy import deepcopy
from pathlib import Path
from time import monotonic

import cv2
import torch

from aerial.model import Detector, loss
from aerial.paths import ROOT
from aerial.reviewed import load_reviewed

from .data import batches
from .metrics import evaluate
from .prepare import SUPPLEMENT, sha, supplement

THRESHOLDS = tuple(i / 100 for i in range(20, 86, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/versions/v2/V.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/outdoor")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--reviewed-only",
        action="store_true",
        help="Use just the original reviewed splits with stronger background penalty",
    )
    modes.add_argument(
        "--paired", action="store_true", help="Pair each outdoor sample with a background view"
    )
    modes.add_argument(
        "--balanced",
        action="store_true",
        help="Rotate a quarter of the supplement each epoch, crop and average weights",
    )
    parser.add_argument(
        "--glider-views",
        type=int,
        default=1,
        help="Independent training views per reviewed hobby glider image",
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.glider_views) < 1:
        parser.error("epochs, batch and glider views must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val, counts = load_reviewed()
    gliders = [row for row in train if "civilian_fixed_wing" in row[0].parts]
    train.extend(gliders * (args.glider_views - 1))
    counts["train/glider_extra_views"] = len(gliders) * (args.glider_views - 1)
    extra = [] if args.reviewed_only else supplement()
    counts["train/outdoor"] = len(extra)
    if not args.balanced:
        train.extend(extra)
    if args.paired:
        train.extend((p, boxes, "background") for p, boxes in extra)
        counts["train/background_views"] = len(extra)
    random.Random(args.seed).shuffle(extra)
    start = torch.load(args.weights, map_location="cpu", weights_only=True)
    if start["sensor"] != "V":
        raise ValueError("Visible weights required")
    model = Detector()
    model.load_state_dict(start["state"])
    model.to(device, memory_format=torch.channels_last)
    model.encoder[-3:].requires_grad_(True)
    ema = deepcopy(model).requires_grad_(False) if args.balanced or args.paired else None
    head_lr, encoder_lr, penalty = (
        (0.00018, 0.000025, 0.4) if args.reviewed_only else (0.00012, 0.000015, 0.30)
    )
    opt = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": head_lr},
            {"params": model.encoder[-3:].parameters(), "lr": encoder_lr},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = {
        "glider_views": args.glider_views,
        "reviewed_only": args.reviewed_only,
        "paired": args.paired,
        "balanced": args.balanced,
        "weights": str(args.weights.resolve()),
        "source_sha256": sha(args.weights),
        "supplement_sha256": sha(SUPPLEMENT) if extra else None,
        "counts": counts,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": device,
    }
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    print(device, len(train), len(val), args.out, flush=True)
    best = -1
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, args.epochs + 1):
        model.eval()  # Keep encoder batch statistics fixed on small batches.
        model.head.train()
        total = 0.0
        begin = monotonic()
        records = train + extra[(epoch - 1) % 4 :: 4] if args.balanced else train
        for i, (images, labels) in enumerate(
            batches(records, device, args.batch, args.seed + epoch, args.balanced)
        ):
            indices = torch.tensor(
                [j for j, y in enumerate(labels) for _ in range(len(y))],
                dtype=torch.long,
                device=device,
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                raw = model(images)
            value = loss(
                raw.float(), torch.cat(labels).to(device), indices, negative_weight=penalty
            )
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for target, current in zip(ema.parameters(), model.parameters()):
                        if current.requires_grad:
                            target.lerp_(current, 0.01)
                    for target, current in zip(ema.head.buffers(), model.head.buffers()):
                        if target.is_floating_point():
                            target.lerp_(current, 0.01)
            total += value.item() * len(images)
            if i % 200 == 0:
                print(epoch, i, round(value.item(), 4), round(monotonic() - begin, 1), flush=True)
        scheduler.step()
        candidate = ema if ema is not None else model
        sweep = evaluate(candidate, val, device, args.batch, THRESHOLDS)
        selected = max(sweep, key=lambda r: (r["macro_f1"], r["precision"]))
        print(epoch, round(monotonic() - begin, 1), selected, flush=True)
        with (args.out / "epochs.jsonl").open("a") as stream:
            print(
                json.dumps({"epoch": epoch, "loss": total / len(records), "sweep": sweep}),
                file=stream,
            )
        if selected["macro_f1"] > best:
            best = selected["macro_f1"]
            tmp = args.out / "V.tmp"
            torch.save(
                {
                    "sensor": "V",
                    "epoch": epoch,
                    "macro_f1": best,
                    "threshold": selected["threshold"],
                    "state": candidate.state_dict(),
                },
                tmp,
            )
            tmp.replace(args.out / "V.pt")


if __name__ == "__main__":
    main()
