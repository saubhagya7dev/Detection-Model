"""Audit V2 against V1 and write a separate, conservative set of manifests."""
import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mcos_decoder
import numpy as np

ROOT = Path(__file__).resolve().parent
VIDEOS = ROOT.parent / "aerial_v1_Dataset/videos/Video_V"
CLASSES = ("AIRPLANE", "BIRD", "DRONE", "HELICOPTER")
# Source-level holds after inspecting the candidate sheets and nearby frames.
HOLDS = {
    "V_DRONE_074": "sky_specks",
    "V_DRONE_077": "sky_specks",
    "V_HELICOPTER_045": "partial_aircraft",
    "V_HELICOPTER_039": "airfield_clutter",
}


def sky_speck(gray):
    """Screen for a small dark mark surrounded by bright, smooth sky."""
    kernel = np.ones((7, 7), np.uint8)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    peaks = (dark > 22) & (dark == cv2.dilate(dark, kernel)) & (gray > 40)
    for y, x in zip(*np.where(peaks)):
        if min(x, y, gray.shape[0]-1-y, gray.shape[1]-1-x) < 10:
            continue
        patch = gray[y-10:y+11, x-10:x+11]
        rim = np.concatenate((patch[:2].ravel(), patch[-2:].ravel(),
                              patch[2:-2, :2].ravel(), patch[2:-2, -2:].ravel()))
        if rim.mean() > 100 and rim.std() < 5 and rim.mean() - int(gray[y, x]) > 20:
            return True
    return False


def inspect(row, frame, box):
    name, split = row["id"], row["split"]
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    left, top = max(x-1, 0), max(y-1, 0)
    right, bottom = min(x-1+bw, w), min(y-1+bh, h)
    label = (ROOT / "labels" / split / f"{name}.txt").read_text().split()
    path = ROOT / "images" / split / f"{name}.jpg"
    raw = path.read_bytes()
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    reason = ""
    if row["category"] == "background":
        u, v, width, height = map(int, row["roi"].split())
        gap = max(left-u-width, u-right, top-v-height, v-bottom)
        if label or gap < 24 or not (0 <= u <= w-width and 0 <= v <= h-height):
            raise ValueError(f"Invalid background: {name}")
        frame = frame[v:v+height, u:u+width]
        source = Path(row["source"]).stem
        if source.startswith("V_BIRD_"):
            reason = "possible_additional_birds"
        elif source in HOLDS:
            reason = HOLDS[source]
        elif sky_speck(gray):
            reason = "isolated_dark_mark"
    else:
        expected = [(left+right)/(2*w), (top+bottom)/(2*h),
                    (right-left)/w, (bottom-top)/h]
        if (len(label) != 5 or label[0] != str(CLASSES.index(row["category"]))
                or min(expected[2:]) <= 0
                or not np.allclose(list(map(float, label[1:])), expected, atol=1e-8, rtol=0)):
            raise ValueError(f"Label mismatch: {name}")
        patch = gray[int(top):round(bottom), int(left):round(right)]
        if name.startswith("V_BIRD_008_") and 101 <= int(row["frame"]) <= 114:
            reason = "bird_track_drift"
        elif np.ptp(patch) <= 10:
            reason = "low_box_contrast"
    encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    if raw != encoded.tobytes() or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Source or JPEG mismatch: {name}")
    row["hold"] = reason


def audit_clip(group):
    path = VIDEOS / group[0]["source"]
    boxes = mcos_decoder.load_groundtruth(str(path.with_name(path.stem + "_LABELS.mat")))
    frames = defaultdict(list)
    for row in group:
        frames[int(row["frame"])].append(row)
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(max(frames)+1):
            if not cap.grab():
                raise ValueError(f"Missing frame {i} in {path}")
            if i in frames:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Decode failed at {path} frame {i}")
                for row in frames[i]:
                    inspect(row, image, boxes[i])
    finally:
        cap.release()


def main():
    cv2.setNumThreads(1)
    with (ROOT / "metadata.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    if any(len({r["split"] for r in g}) != 1 for g in groups.values()):
        raise ValueError("Clip appears in multiple splits")
    if len(set(r["id"] for r in rows)) != len(rows) or len(rows) != 20000:
        raise ValueError("Unexpected V2 inventory")
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(audit_clip, groups.values()))
    with (ROOT / "review/decisions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "split", "flagged", "decision", "reason"])
        for r in rows:
            flagged = int(float(r["score"] or 0) >= 0.30)
            writer.writerow([r["id"], r["split"], flagged,
                             "hold" if r["hold"] else "keep", r["hold"]])
    config = [f"path: {ROOT}"]
    for split in ("train", "val", "test"):
        kept = [r for r in rows if r["split"] == split and not r["hold"]]
        file = ROOT / f"reviewed_{split}.txt"
        file.write_text("".join(f"./images/{split}/{r['id']}.jpg\n" for r in kept))
        config.append(f"{split}: {file.name}")
        print(split, len(kept), Counter(r["category"] for r in kept))
    config.append("names:")
    config.extend(f"  {i}: {label}" for i, label in enumerate(CLASSES))
    (ROOT / "reviewed.yaml").write_text("\n".join(config)+"\n")
    print(Counter(r["hold"] for r in rows))


if __name__ == "__main__":
    main()
