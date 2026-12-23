# Visible aerial video export

Derived from 271 local visible clips in the [Svanström collection](https://doi.org/10.5281/zenodo.5500576). See the [repository references](../../README.md#dataset-and-references) for attribution. No external collection was added. Aircraft labels follow the source categories without subtype verification.

| Category | Train | Validation | Test |
|---|---:|---:|---:|
| Airplane | 3500 | 750 | 750 |
| Bird | 2100 | 450 | 450 |
| Drone | 3500 | 750 | 750 |
| Helicopter | 700 | 150 | 150 |
| Provisional background | 4200 | 900 | 900 |
| Total | 14000 | 3000 | 3000 |

## Choosing a configuration

- `data.yaml` includes all 20,000 images. Labels use YOLO normalized center and extent coordinates with IDs in the repository's class order. The existing drone-only image trainer cannot consume this dataset directly.
- `screened.yaml` lists 12,851 training, 2,808 validation and 2,820 test images. It omits background crops from bird videos and those scoring at least 0.30. This is a precaution for initial training. Filtering by model score biases evaluation toward easier examples. Do not use this subset to estimate real-world false alarm rates.
- Positive labels come from single-object MATLAB annotations. Other objects may be unlabeled. Empty label files correspond to square crops at least 24 pixels away from the annotated target. There is no guarantee these crops contain no other objects. They differ from full frames in resolution and composition.

## Quality and review

All images decoded, all label pairs and normalized bounds passed checks, and all JPEG hashes were distinct. Each clip belongs to one split. Nearby frames and similar scenes remain. Recording sessions and locations may repeat across clips. Existing checkpoints may have seen clips in these splits. Independent recordings are needed for evaluation.

The original V.pt checkpoint scored the pre-JPEG crops. The training pool prioritizes high scores. Of the exported crops, 601 train, 57 validation and 58 test scored at least 0.30. These are candidates, not verified false positives. See [review list](review/candidates.csv) and numbered sheets in review/. Both sheet and cell are zero-based, ordered left to right in rows of ten. Inspect the original crop and nearby frames before accepting an empty label. Correct or exclude crops containing additional objects. Keep test examples out of training.

[Metadata](metadata.csv) records zero-based frame index, crop x y width height in source pixels or full, and the JPEG hash. [Sources](sources.csv) maps clips to splits. [Skipped clips](skipped.txt) lists invalid or empty annotations with frame and label counts.

## Rebuild

From the project root, run the following with original data and weights. Back up any manual label corrections first because rebuilding overwrites generated labels.

```bash
.venv/bin/python datasets/aerial_v2_Dataset/build.py
.venv/bin/python datasets/aerial_v2_Dataset/check.py
```

After relocating the dataset, rerun check.py to regenerate the absolute YAML paths. The initial export and review files are tracked in Git. The dataset ignore rules exclude newly generated media and review files from automatic staging.
