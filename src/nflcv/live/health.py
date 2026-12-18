"""Capture availability heuristics; these are not football scene classifiers."""

import cv2
import numpy as np


class FrameHealth:
    def __init__(self, frozen_after=5):
        self.previous = None
        self.last_change = None
        self.frozen_after = frozen_after

    def update(self, frame, monotonic_time):
        if frame is None or frame.size == 0:
            return "unavailable"
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36))
        if (
            self.previous is None
            or np.abs(gray.astype(float) - self.previous.astype(float)).mean() > 0.5
        ):
            self.last_change = monotonic_time
            # Keep the reference until enough change accumulates. Comparing
            # only adjacent frames can mislabel slow motion as a frozen image.
            self.previous = gray
        if float(gray.mean()) < 3 and float(gray.std()) < 3:
            return "black"
        if monotonic_time - self.last_change >= self.frozen_after:
            return "frozen"
        return "ok"
