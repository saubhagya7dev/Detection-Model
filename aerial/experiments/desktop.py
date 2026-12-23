"""Count detections using the desktop video path, including ID assignment."""

import argparse
import json
from pathlib import Path

import cv2

from aerial.analysis_worker import Analysis

from .video import ORQA


def count(path):
    model = Analysis(path, "auto")
    if model.sensor != "V":
        raise ValueError("Expected visible weights")
    cap = cv2.VideoCapture(str(ORQA))
    frames = boxes = multiple = empty = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            *_, rows = model.process((frames, 0, frames, frame), False)
            frames += 1
            boxes += len(rows)
            multiple += int(len(rows) > 1)
            empty += int(not rows)
    finally:
        cap.release()
    if frames != 1185:
        raise ValueError(f"Unexpected frame count {frames}")
    return {
        "frames": frames,
        "boxes": boxes,
        "multiple": multiple,
        "empty": empty,
        "threshold": model.threshold,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(path): count(path) for path in args.weights}, indent=2))
