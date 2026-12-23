"""Evaluate saved score cutoffs on a reviewed split and the ORQA diagnostic."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from aerial.model import inference_model
from aerial.reviewed import load_reviewed

from .metrics import evaluate
from .prepare import sha
from .video import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.split == "test":
        records = load_reviewed(include_test=True)[0]["test"]
    else:
        records = load_reviewed()[1]
    fixed = [row for row in records if "civilian_fixed_wing" in row[0].parts]
    report = {"split": args.split, "images": len(records), "checkpoints": []}
    for path in args.weights:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["sensor"] != "V":
            parser.error(f"{path} is not visible-light")
        threshold = checkpoint.get("threshold", 0.3)
        model = inference_model(checkpoint, device)
        result, control = evaluate(model, records, device, 24, [threshold, 0.35])
        result["at_035"] = control.copy()
        result["fixed_wing"] = evaluate(model, fixed, device, 24, [threshold])[0]
        result.update(weights=str(path), sha256=sha(path))
        if args.video:
            result["orqa"] = review(model, threshold, device)
        print(json.dumps(result), flush=True)
        report["checkpoints"].append(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
