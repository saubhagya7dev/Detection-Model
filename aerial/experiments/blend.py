"""Average related fine-tunes and select one cutoff on validation images only."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from aerial.model import inference_model
from aerial.reviewed import load_reviewed

from .metrics import evaluate
from .prepare import sha
from .train import THRESHOLDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.0,
        help="Only consider validation cutoffs at or above this recall",
    )
    args = parser.parse_args()
    if len(args.weights) < 2:
        parser.error("At least two related checkpoints required")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    states = []
    for path in args.weights:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["sensor"] != "V":
            raise ValueError(path)
        states.append(ckpt["state"])
    state = {}
    for name, first in states[0].items():
        state[name] = (
            torch.stack([s[name] for s in states]).mean(0) if first.is_floating_point() else first
        )
    checkpoint = {"sensor": "V", "state": state}
    model = inference_model(checkpoint, device)
    results = evaluate(model, load_reviewed()[1], device, 24, THRESHOLDS)
    eligible = [r for r in results if r["recall"] >= args.min_recall]
    if not eligible:
        parser.error("No validation threshold meets the requested recall")
    best = max(eligible, key=lambda r: (r["macro_f1"], r["precision"]))
    checkpoint.update(threshold=best["threshold"], macro_f1=best["macro_f1"])
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(checkpoint, args.out / "V.pt")
    config = {
        "min_recall": args.min_recall,
        "sources": {str(p): sha(p) for p in args.weights},
        "validation": results,
    }
    (args.out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    print(best)


if __name__ == "__main__":
    main()
