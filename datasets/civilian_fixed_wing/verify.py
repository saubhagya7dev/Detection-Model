"""Check the standalone educational subset and refresh its local YOLO paths."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
EXPECTED = {"train": 259, "val": 54, "test": 83}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    with (ROOT / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter(row["split"] for row in rows)
    require(counts == EXPECTED, counts)
    groups, sources = {}, {}
    pixels, files = set(), set()
    boxes = 0
    for row in rows:
        name, split = row["id"], row["split"]
        for mapping, key in ((groups, row["group"]), (sources, row["source_path"].split(".rf.")[0])):
            require(mapping.setdefault(key, split) == split, f"Split overlap for {key}")
        image = ROOT / "images" / split / (name + ".jpg")
        label = ROOT / "labels" / split / (name + ".txt")
        for path, field in ((image, "image_sha256"), (label, "label_sha256")):
            require(path not in files, f"Repeated path {path}")
            files.add(path)
            require(hashlib.sha256(path.read_bytes()).hexdigest() == row[field], path)
        frame = cv2.imread(str(image))
        require(frame is not None, image)
        digest = hashlib.sha256(frame.tobytes()).digest()
        require(digest not in pixels, f"Duplicate image {name}")
        pixels.add(digest)
        lines = label.read_text().splitlines()
        require(bool(lines), label)
        for line in lines:
            cls, *coords = line.split()
            x, y, w, h = map(float, coords)
            require(cls == "0" and w > 0 and h > 0 and
                    0 <= x-w/2 <= x+w/2 <= 1 and 0 <= y-h/2 <= y+h/2 <= 1, label)
            boxes += 1
    actual = {p for d in ("images", "labels") for p in (ROOT / d).glob("*/*") if p.is_file()}
    require(files == actual, "Unexpected files in split directories")
    config = [f"path: {ROOT}", *(f"{s}: images/{s}" for s in EXPECTED),
              "nc: 1", "names:", "  0: FIXED_WING_UAV"]
    (ROOT / "data.yaml").write_text("\n".join(config) + "\n")
    print(f"{len(rows)} images, {boxes} boxes. {dict(counts)}")


if __name__ == "__main__":
    main()
