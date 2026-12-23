"""Compatibility adapter for the command-line player."""
import torch

from aerial.model import SIZES, inference_model, predictions
from aerial.versions import latest
from .overlay import draw

__all__ = ["Predictor", "draw"]


class Predictor:
    def __init__(self, sensor="V", threshold=None, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and PyTorch build.")
        self.device = torch.device(device)
        checkpoint = torch.load(latest(sensor), map_location="cpu", weights_only=True)
        if checkpoint["sensor"] != sensor:
            raise ValueError("Checkpoint sensor mismatch")
        self.sensor = sensor
        self.model = inference_model(checkpoint, self.device)
        self.threshold = checkpoint.get("threshold", .3) if threshold is None else threshold
        self.size = SIZES[sensor]

    def __call__(self, frame):
        return predictions(self.model, frame, self.sensor, self.threshold)
