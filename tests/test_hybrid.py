import unittest

import numpy as np

from aerial.hybrid import DroneTracker


def scene(x):
    gray = np.full((100, 160), 150, np.uint8)
    if x is not None:
        gray[47:54, x - 6 : x + 7] = 35
    return gray


def drone(x, score):
    return {"label": "DRONE", "score": score, "xyxy": [x - 20, 35, x + 20, 65]}


class HybridTests(unittest.TestCase):
    def test_low_score_only_continues(self):
        tracker = DroneTracker()
        self.assertIsNone(tracker.update(scene(60), [drone(60, 0.2)]))
        self.assertEqual(
            tracker.update(scene(60), [drone(60, 0.7)])["method"], "detector"
        )
        self.assertEqual(tracker.update(scene(63), [drone(63, 0.2)])["method"], "low")
        self.assertEqual(tracker.update(scene(66), [])["center"], [66, 50])

    def test_high_score_pass_precedes_closer_weak_box(self):
        tracker = DroneTracker()
        box = np.array([60, 50, 40, 30])
        _, score = tracker.associate(box, [(box, 0.2), (box + [5, 0, 0, 0], 0.7)])
        self.assertEqual(score, 0.7)

    def test_recovery_and_expiration(self):
        tracker = DroneTracker(buffer=2)
        tracker.update(scene(65), [drone(65, 0.8)])
        self.assertIsNone(tracker.update(scene(None), []))
        self.assertEqual(tracker.update(scene(64), [])["id"], 1)
        for _ in range(3):
            self.assertIsNone(tracker.update(scene(None), []))
        self.assertIsNone(tracker.update(scene(64), []))
        self.assertEqual(tracker.update(scene(80), [drone(80, 0.9)])["id"], 2)

    def test_ignore_other_classes_and_blank_frames(self):
        tracker = DroneTracker()
        self.assertIsNone(
            tracker.update(scene(50), [dict(drone(50, 0.9), label="BIRD")])
        )
        self.assertIsNone(tracker.update(scene(None), [drone(50, 0.9)]))
