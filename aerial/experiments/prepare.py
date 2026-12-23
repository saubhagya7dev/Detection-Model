"""Build an auditable training supplement from V1's legacy training-only VOC folder."""

import csv
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2

from aerial.annotations import read_boxes
from aerial.paths import IMAGES, ROOT
from aerial.reviewed import FIXED, V2

SUPPLEMENT = ROOT / "datasets/civilian_v3/outdoor_train.csv"
SOURCE = IMAGES / "test"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    seen = set()
    for manifest, field in [
        (V2 / "metadata.csv", "sha256"),
        (FIXED / "manifest.csv", "image_sha256"),
    ]:
        with manifest.open() as stream:
            seen.update(row[field] for row in csv.DictReader(stream))
    rows = []
    counts = Counter()
    for image in sorted((SOURCE / "img").glob("*")):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        digest = sha(image)
        if digest in seen:
            counts["duplicate"] += 1
            continue
        seen.add(digest)
        xml = SOURCE / "xml" / (image.stem + ".xml")
        boxes = read_boxes(xml)
        if len(boxes) != 1 or max(boxes[0, 2:4]) > 0.20:
            counts["outside_scope"] += 1
            continue
        frame = cv2.imread(str(image), 0)
        meta = ET.parse(xml).getroot()
        h, w = frame.shape
        if (w, h) != tuple(int(meta.findtext("size/" + field)) for field in ("width", "height")):
            counts["size_mismatch"] += 1
            continue
        x, y, bw, bh = boxes[0, :4].tolist()
        patch = frame[
            int((y - bh / 2) * h) : round((y + bh / 2) * h),
            int((x - bw / 2) * w) : round((x + bw / 2) * w),
        ]
        if min(patch.shape) < 5 or patch.std() < 5:
            counts["unclear"] += 1
            continue
        rows.append([image.name, digest, sha(xml)])
    with SUPPLEMENT.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["file", "sha256", "xml_sha256"])
        writer.writerows(rows)
    print(len(rows), counts)


def supplement():
    records = []
    with SUPPLEMENT.open() as stream:
        for row in csv.DictReader(stream):
            name = row["file"]
            if name != Path(name).name:
                raise ValueError(name)
            image = SOURCE / "img" / name
            xml = SOURCE / "xml" / (image.stem + ".xml")
            if sha(image) != row["sha256"] or sha(xml) != row["xml_sha256"]:
                raise ValueError(f"Changed training record {name}")
            records.append((image, read_boxes(xml)))
    return records


if __name__ == "__main__":
    prepare()
