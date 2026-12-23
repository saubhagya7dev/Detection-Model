import json
import random
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from aerial.experiments.data import SIZE, augment, background_view, batches
from aerial.experiments.metrics import match, measure
from aerial.experiments.promote import promote
from aerial.experiments.video import score_frame
from aerial.model import transform


class ExperimentTests(unittest.TestCase):
    def test_duplicate_wrong_class_and_missing(self):
        truth = torch.tensor([[0.5, 0.5, 0.5, 0.5, 2], [0.1, 0.1, 0.1, 0.1, 1]])
        result = (
            torch.tensor([[0.25, 0.25, 0.75, 0.75]] * 3),
            torch.tensor([0.9, 0.8, 0.7]),
            torch.tensor([1, 2, 2]),
        )
        preds = match(result, truth)
        stats = measure([([2, 1], preds), ([], match(result, torch.empty(0, 5)))], 0.75)
        self.assertEqual(stats["counts"]["DRONE"], [1, 1, 0])
        self.assertEqual(stats["counts"]["BIRD"], [0, 2, 1])
        self.assertEqual(stats["alarms"], 1)
        self.assertEqual(measure([([2, 1], preds)], 0.6)["counts"]["DRONE"], [1, 1, 0])

    def test_video_hit_requires_drone_and_small_box(self):
        result = (
            torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.45, 0.45, 0.55, 0.55]]),
            torch.ones(2),
            torch.tensor([2, 0]),
        )
        self.assertEqual(score_frame(result, (0.5, 0.5))["hits"], 0)
        result[2][1] = 2
        self.assertEqual(score_frame(result, (0.5, 0.5))["extra"], 1)
        self.assertEqual(score_frame(result, None)["extra"], 2)

    def test_transforms_keep_annotation_and_pixel_aligned(self):
        original = torch.tensor([[0.35, 0.6, 0.08, 0.08, 2.0]])
        for seed in range(20):
            image = np.zeros((SIZE, SIZE, 3), np.uint8)
            cv2.circle(image, (146, 250), 5, (255,) * 3, -1)
            frame, boxes = augment(image, original.clone(), random.Random(seed), True)
            x, y = (boxes[0, :2] * SIZE).round().int()
            self.assertGreater(frame[y, x, 0], 100)
            self.assertEqual(boxes[0, 4], 2)

    def test_background_crop_excludes_marked_object(self):
        for x, y in ((0.5, 0.5), (0.1, 0.2), (0.88, 0.75)):
            frame = np.zeros((SIZE, SIZE, 3), np.uint8)
            cv2.circle(frame, (round(x * SIZE), round(y * SIZE)), 19, (250,) * 3, -1)
            crop, boxes = background_view(frame, torch.tensor([[x, y, 0.1, 0.1, 2.0]]))
            self.assertFalse(crop.any())
            self.assertEqual(boxes.shape, (0, 5))

    def test_promotion_rejects_validation_only(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "stats.json"
            report.write_text(json.dumps({"split": "val"}))
            with self.assertRaises(ValueError):
                promote(Path(temp) / "missing.pt", report)

    def test_evaluation_matches_app_input(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame.png"
            frame = np.random.default_rng(9).integers(0, 256, (120, 160, 3), dtype=np.uint8)
            cv2.imwrite(str(path), frame)
            images, _ = next(batches([(path, torch.empty(0, 5))], "cpu", 1))
            torch.testing.assert_close(images[0], transform(frame, SIZE))
