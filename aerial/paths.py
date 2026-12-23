"""Repository paths shared by the desktop app and training scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs"
DATASET_V1 = ROOT / "datasets" / "aerial_v1_Dataset"
IMAGES = DATASET_V1 / "images"
VIDEOS = DATASET_V1 / "videos"
