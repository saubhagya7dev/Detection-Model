from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import torch

from aerial.reviewed import targets
from detector import CLASSES, loss
from train_images import batches


class ReviewedLabels(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "sample.txt"

    def test_zero_depends_on_source(self):
        self.path.write_text("0 .4 .3 .2 .1\n")
        for category, expected in [("AIRPLANE", "AIRPLANE"), ("FIXED_WING_UAV", "DRONE")]:
            self.assertEqual(targets(self.path, category)[0, 4], CLASSES.index(expected))

    def test_background_only_batch(self):
        self.path.write_text("")
        image = self.path.with_suffix(".jpg")
        cv2.imwrite(str(image), np.zeros((16, 16, 3), dtype=np.uint8))
        _, boxes, indices = next(batches([(image, targets(self.path, "background"))], 1))
        self.assertEqual(boxes.shape, (0, 5))
        self.assertEqual(indices.dtype, torch.long)
        pred = torch.zeros(1, 4, 26, 26, 9, requires_grad=True)
        loss(pred, boxes, indices).backward()
        self.assertGreater(pred.grad[..., 4].sum(), 0)

    def test_reject_bad_labels(self):
        for label in ("", "2 .5 .5 .1 .1", "0 .5 .5 nan .1", "0 .98 .5 .1 .1",
                      "0 .5 .5 .1 .1\n0 .5 .5 .2 .2"):
            self.path.write_text(label)
            with self.assertRaises(ValueError):
                targets(self.path, "FIXED_WING_UAV")

    def test_two_boxes(self):
        self.path.write_text("0 .2 .2 .1 .1\n0 .8 .8 .1 .1")
        self.assertEqual(targets(self.path, "FIXED_WING_UAV").shape, (2, 5))
