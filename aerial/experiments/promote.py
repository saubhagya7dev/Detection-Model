"""Install a locally evaluated checkpoint without modifying earlier versions."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from aerial.model import inference_model
from aerial.versions import Version, latest

from .prepare import sha


def promote(candidate, report):
    results = json.loads(report.read_text())
    if results["split"] != "test" or len(results["checkpoints"]) != 2:
        raise ValueError("Expected a two-checkpoint test comparison")
    baseline, trial = results["checkpoints"]
    current = latest("V")
    if sha(current) != baseline["sha256"] or sha(candidate) != trial["sha256"]:
        raise ValueError("Checkpoint or active baseline differs from the comparison")
    if any(trial[key] < baseline[key] for key in ("precision", "recall", "macro_f1")):
        raise ValueError("Aggregate results regressed. Keep the current version.")
    checkpoint = torch.load(candidate, weights_only=True, map_location="cpu")
    if checkpoint["sensor"] != "V" or checkpoint["threshold"] != trial["threshold"]:
        raise ValueError("Expected an evaluated visible checkpoint")
    inference_model(checkpoint, "cpu")
    settings = {
        "baseline_sha256": baseline["sha256"],
        "sha256": trial["sha256"],
        "candidate": str(candidate),
        "comparison": str(report),
    }
    config = candidate.with_name("settings.json")
    if config.exists():
        settings["components"] = json.loads(config.read_text()).get("sources", {})
    version = Version("civilian-images", {"V": current}, settings)
    copyfile(candidate, version.path("V"))
    if sha(version.path("V")) != trial["sha256"]:
        raise ValueError("Copy does not match evaluated checkpoint")
    version.publish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    promote(args.candidate, args.report)
