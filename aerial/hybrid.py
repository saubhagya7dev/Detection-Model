"""Single-drone ByteTrack adaptation with local appearance recovery."""

import cv2
import numpy as np


def silhouette(gray, center, radius):
    """Refine loose detector boxes using a compact dark subject against sky."""
    x, y = map(round, center)
    l, t = max(0, x - radius), max(0, y - radius)
    crop = gray[t : y + radius + 1, l : x + radius + 1]
    if not crop.size:
        return None
    bg = np.median(crop)
    contrast = bg - crop.astype(float)
    peak = contrast.max()
    if peak < 22 or np.percentile(abs(contrast), 75) > peak * 0.32:
        return None
    weights = np.maximum(contrast - peak * 0.32, 0)
    moments = cv2.moments(weights)
    mass, mx, my = (moments[k] for k in ("m00", "m10", "m01"))
    if mass < peak * 3 or mass > peak * crop.size * 0.18:
        return None
    return np.array([mx / mass + l, my / mass + t])


class SingleByteTrack:
    """ByteTrack for one target: Kalman prediction, high then low IoU association.

    With one track the assignment reduces to selecting the best overlap.
    Only strong detections can create a track. Weak ones can maintain it.
    """

    def __init__(self, high=0.35, low=0.08, buffer=45):
        self.high, self.low, self.buffer = high, low, buffer
        self.motion = None
        self.missed = 0
        self.track_id = 0

    def start(self, box):
        k = cv2.KalmanFilter(8, 4)
        k.transitionMatrix = np.eye(8, dtype=np.float32) + np.eye(
            8, k=4, dtype=np.float32
        )
        k.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        k.processNoiseCov = np.diag([2, 2, 0.1, 0.1, 4, 4, 0.01, 0.01]).astype("f")
        k.measurementNoiseCov = np.eye(4, dtype="f") * 4
        k.errorCovPost = np.eye(8, dtype="f") * 20
        k.statePost = np.r_[box, np.zeros(4)].astype("f").reshape(8, 1)
        self.motion = k
        self.track_id += 1
        self.missed = 0

    def associate(self, predicted, candidates):
        xy = predicted[:2]
        size = np.maximum(predicted[2:], 1)
        for high in (True, False):
            if not high and self.missed:
                break
            best, match = (0.12 if high else 0.25), None
            for box, score in candidates:
                if score < self.low or (score >= self.high) != high:
                    continue
                delta = np.abs(box[:2] - xy)
                overlap = np.minimum(
                    np.minimum(size, box[2:]), (size + box[2:]) / 2 - delta
                )
                inter = np.maximum(overlap, 0).prod()
                iou = inter / (size.prod() + box[2:].prod() - inter)
                if iou > best:
                    best, match = iou, (box, score)
            if match is not None:
                return match
        return None


class DroneTracker(SingleByteTrack):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.template = None

    def search(self, gray, predicted):
        h, w = gray.shape
        r = self.radius
        # Keep the search at the exit edge during a brief disappearance.
        x, y = np.clip(predicted[:2], (0, 0), (w - 1, h - 1)).round().astype(int)
        span = 3 * r
        l, t = max(0, x - span), max(0, y - span)
        crop = gray[t : y + span, l : x + span]
        # Permit partial matches when the target crosses a frame boundary.
        if l == 0 or t == 0 or x + span >= w or y + span >= h:
            left, top = r if l == 0 else 0, r if t == 0 else 0
            crop = cv2.copyMakeBorder(
                crop,
                top,
                r if y + span >= h else 0,
                left,
                r if x + span >= w else 0,
                cv2.BORDER_CONSTANT,
                value=float(np.median(crop)),
            )
            l -= left
            t -= top
        if min(crop.shape) < 2 * r + 1:
            return None
        result = cv2.matchTemplate(crop, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(result)
        if score < (0.55 if self.missed else 0.48):
            return None
        return silhouette(gray, (l + u + r, t + v + r), round(0.68 * r))

    def update(self, gray, detections):
        candidates = []
        for item in detections:
            if item["label"] != "DRONE" or item["score"] < self.low:
                continue
            l, t, r, b = item["xyxy"]
            if min(r - l, b - t) >= 4:
                candidates.append(
                    (np.array([(l + r) / 2, (t + b) / 2, r - l, b - t]), item["score"])
                )
        method = "detector"
        if self.motion is None:
            for box, score in sorted(candidates, key=lambda c: -c[1]):
                if score < self.high:
                    return None
                radius = max(10, round(max(box[2:]) * 0.36))
                center = silhouette(gray, box[:2], radius)
                if center is None:
                    continue
                x, y = center.round().astype(int)
                if min(x, y, gray.shape[1] - 1 - x, gray.shape[0] - 1 - y) < radius:
                    continue
                self.radius = radius
                self.template = gray[
                    y - radius : y + radius + 1, x - radius : x + radius + 1
                ].copy()
                self.start(np.r_[center, box[2:]])
                break
            else:
                return None
        else:
            predicted = self.motion.predict().ravel()[:4]
            if self.missed:
                predicted[:2] = self.last
            match = self.associate(predicted, candidates)
            center = self.search(gray, predicted)
            size = self.size
            score = None
            if match is not None:
                box, confidence = match
                refined = silhouette(gray, box[:2], round(0.68 * self.radius))
                if refined is not None and (
                    center is None or np.linalg.norm(refined - center) < self.radius
                ):
                    score = confidence
                    center = refined if center is None else 0.7 * center + 0.3 * refined
                    size = 0.8 * size + 0.2 * box[2:]
            if center is None:
                self.missed += 1
                if self.missed > self.buffer:
                    self.motion = None
                return None
            if score is None:
                method = "template"
            elif score < self.high:
                method = "low"
            if self.missed:
                self.motion.statePre = (
                    np.r_[center, size, np.zeros(4)].astype("f").reshape(8, 1)
                )
            self.motion.correct(np.r_[center, size].astype("f").reshape(4, 1))
            self.missed = 0
            x, y = center.round().astype(int)
            r = self.radius
            patch = gray[y - r : y + r + 1, x - r : x + r + 1]
            if patch.shape == self.template.shape:
                self.template = cv2.addWeighted(self.template, 0.55, patch, 0.45, 0)
            box = np.r_[center, size]
        self.last, self.size = center, box[2:]
        return {
            "id": self.track_id,
            "center": [int(x), int(y)],
            "method": method,
            "score": score,
        }
