"""Detect and trace one drone in a recorded visible-light video."""

import argparse
import json
import subprocess
import tempfile
from collections import Counter, deque
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from aerial.hybrid import DroneTracker
from hda.model import Predictor


def draw(frame, points, radius):
    """Fade the trail with age and keep the subject unobstructed."""
    x, y = points[-1]
    ink, gold, aa = (30, 26, 14), (46, 228, 255), cv2.LINE_AA
    rx, ry = radius, max(12, round(0.7 * radius))
    window = frame[max(y - ry + 1, 0) : y + ry, max(x - rx + 1, 0) : x + rx]
    clean = window.copy()
    path = np.asarray(points, dtype=np.int32)
    l, t = np.maximum(0, path.min(0) - 6)
    right, bottom = path.max(0) + 7
    roi = frame[t:bottom, l:right]
    path -= (l, t)
    layer = roi.copy()
    for j in range(0, len(path) - 1, 5):
        segment = path[j : j + 6]
        cv2.polylines(layer, [segment], False, ink, 4, aa)
        cv2.polylines(layer, [segment], False, (248, 224, 44), 2, aa)
        alpha = 1 - 0.88 * (len(path) - j) / points.maxlen
        cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0, roi)
        layer[:] = roi
    window[:] = clean
    for dx in (-1, 1):
        for dy in (-1, 1):
            corner = np.int32(
                [
                    [x + dx * rx // 2, y + dy * ry],
                    [x + dx * rx, y + dy * ry],
                    [x + dx * rx, y + dy * ry // 3],
                ]
            )
            for color, width in [(ink, 5), (gold, 2)]:
                cv2.polylines(frame, [corner], False, color, width, aa)
    u = x + rx + 9 if x + rx + 80 < frame.shape[1] else x - rx - 79
    cv2.rectangle(frame, (u, y - 12), (u + 70, y + 12), ink, -1, aa)
    cv2.putText(
        frame, "DRONE", (u + 7, y + 6), cv2.FONT_HERSHEY_DUPLEX, 0.52, gold, 1, aa
    )


def run(source, output, device):
    report = output.with_suffix(".jsonl")
    if output.suffix.lower() != ".mp4" or output.exists() or report.exists():
        raise ValueError("Choose an unused .mp4 and matching .jsonl destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    tracker = DroneTracker()
    model = Predictor("V", tracker.low, device)
    cap = cv2.VideoCapture(str(source))
    counts = Counter()
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, frame = cap.read()
        if not ok or fps <= 0:
            raise ValueError(f"Cannot decode video or frame rate: {source}")
        h, w = frame.shape[:2]
        points = deque(maxlen=max(2, round(2 * fps)))
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            video = Path(folder) / "video.mp4"
            data = Path(folder) / "track.jsonl"
            cmd = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-i",
                str(source),
                "-map",
                "0:v",
                "-map",
                "1:a:0?",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(video),
            ]
            with (
                data.open("w") as log,
                subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
            ):
                index = 0
                while ok:
                    track = tracker.update(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), model(frame)
                    )
                    print(json.dumps({"frame": index, "track": track}), file=log)
                    if track:
                        points.append(track["center"])
                        draw(frame, points, tracker.radius)
                        counts[track["method"]] += 1
                    else:
                        points.clear()
                        counts["absent"] += 1
                    encoder.stdin.write(frame.tobytes())
                    index += 1
                    ok, frame = cap.read()
            if encoder.returncode:
                raise RuntimeError(f"FFmpeg exited with {encoder.returncode}")
            video.rename(output)
            data.rename(report)
    finally:
        cap.release()
    print(output, report, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    run(args.source, args.output, args.device)
