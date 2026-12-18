"""Interchangeable BGR frame sources. No stream interception."""
import time
from pathlib import Path

import cv2
import numpy as np


class VideoFile:
    def __init__(self, path):
        if not Path(path).is_file():
            raise ValueError(f"Video file does not exist: {path}")
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError(f"Could not decode video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.index = -1

    def read(self):
        ok, frame = self.cap.read()
        self.index += 1
        return ok, frame, self.index / self.fps

    def release(self):
        self.cap.release()


class ScreenCapture:
    def __init__(self, monitor=1, region=None):
        import mss

        self.sct = mss.mss()
        if not 1 <= monitor < len(self.sct.monitors):
            self.sct.close()
            raise ValueError("Monitor must identify an individual display (1 or greater).")
        self.monitor = self.sct.monitors[monitor]
        if region is not None:
            left, top, width, height = region
            if min(left, top) < 0 or min(width, height) <= 0 or left + width > self.monitor['width'] or top + height > self.monitor['height']:
                self.sct.close()
                raise ValueError('Region must fit within the selected monitor (left,top,width,height).')
            self.monitor = dict(left=self.monitor['left'] + left, top=self.monitor['top'] + top,
                                width=width, height=height)
        self.start = time.perf_counter()

    def read(self):
        frame = cv2.cvtColor(np.asarray(self.sct.grab(self.monitor)), cv2.COLOR_BGRA2BGR)
        return True, frame, time.perf_counter() - self.start

    def release(self):
        self.sct.close()
