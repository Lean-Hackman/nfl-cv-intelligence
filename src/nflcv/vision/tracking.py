"""Image-space trails and a conservative, optional hard-cut heuristic."""
from collections import deque

import cv2
import numpy as np


class CutDetector:
    def __init__(self, threshold=0.45):
        self.threshold = threshold
        self.previous = None

    def update(self, frame):
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36))
        difference = 0.0 if self.previous is None else float(
            np.abs(small.astype(float) - self.previous.astype(float)).mean() / 255
        )
        self.previous = small
        return difference > self.threshold


class Trajectories:
    def __init__(self, length=30):
        self.length = length
        self.points = {}

    def clear(self):
        self.points.clear()

    def update(self, detections):
        active = {d['track_id'] for d in detections if d['track_id'] is not None}
        self.points = {k: v for k, v in self.points.items() if k in active}
        for d in detections:
            identity = d['track_id']
            if identity is None:
                continue
            x1, y1, x2, y2 = d['bbox_xyxy']
            trail = self.points.setdefault(identity, deque(maxlen=self.length))
            trail.append((int((x1 + x2) / 2), int(y2)))
