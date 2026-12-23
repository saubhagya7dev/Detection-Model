# Fixed-wing model aircraft and gliders

This standalone YOLO subset contains 396 images with 397 boxes. The single label `0 FIXED_WING_UAV` covers model aircraft and gliders together. V2 uses ID 0 for airplanes. Keep the label maps separate.

| Split | Images | Visually grouped scenes |
| --- | ---: | --- |
| Train | 259 | Gliders over open terrain and hills |
| Validation | 54 | Model aircraft and gliders against clouds |
| Test | 83 | Fixed-wing aircraft over woodland and at sunset |

Use [data.yaml](data.yaml) with a YOLO-compatible loader. After moving the directory, run `.venv/bin/python datasets/civilian_fixed_wing/verify.py` from the project root. This checks file hashes, decoding, duplicate pixels, group separation and label bounds and refreshes the local dataset path.

## Source and selection

Adapted from Yaren Koç, [Fixed-Wing UAV Detection Dataset and Model](https://github.com/yarenk/fixed-wing-uav-dataset-and-model), 2024, [version1](https://github.com/yarenk/fixed-wing-uav-dataset-and-model/releases/tag/version1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution when sharing. The source author does not endorse this subset.

Selected from the archive's valid directory after visual review of contact sheets and labeled crops. Images and box files retain their original bytes. Files were renamed, the class display name changed from iha, and the subset was repartitioned by visually related scenes. [manifest.csv](manifest.csv) records original paths, groups and SHA-256 checksums.

Selection favors apparent recreational models and gliders. The source provides no per-image confirmation of civilian use, aircraft identity or flight session. Similar frames and pre-applied augmentations remain. These splits support classroom experiments only. They do not establish independent real-world performance. Every image has a positive label, so the set alone cannot measure false alarms on background-only recordings.
