import json

import cv2
import numpy as np
import pytest

from nflcv.vision.app import main, parser
from nflcv.vision.capture import VideoFile
from nflcv.vision.tracking import CutDetector, Trajectories


def test_cut_and_trail_lifecycle():
    cut = CutDetector()
    assert not cut.update(np.zeros((50, 50, 3), dtype=np.uint8))
    assert cut.update(np.full((50, 50, 3), 255, dtype=np.uint8))
    trails = Trajectories(length=2)
    for x in range(4):
        trails.update([dict(track_id=1, bbox_xyxy=[x, 0, x + 2, 4])])
    assert list(trails.points[1]) == [(3, 4), (4, 4)]
    trails.update([])
    assert not trails.points


def test_real_video_capture(tmp_path):
    path = tmp_path / 'test.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    source = VideoFile(path)
    try:
        for i in range(3):
            ok, frame, timestamp = source.read()
            assert ok and frame.shape == (48, 64, 3)
            assert timestamp == pytest.approx(i / 10)
        assert not source.read()[0]
    finally:
        source.release()


def test_cli_requires_video_path():
    with pytest.raises(SystemExit):
        main(['--source', 'video'])
    assert parser().parse_args(['--headless']).headless


def test_headless_pipeline_exports_and_resets_on_cut(tmp_path, monkeypatch):
    from nflcv.vision import app, capture, detector
    frames = iter([np.zeros((48, 64, 3), dtype=np.uint8),
                   np.full((48, 64, 3), 255, dtype=np.uint8)])
    state = dict(released=False, resets=0)

    class Source:
        def __init__(self, path):
            self.index = 0

        def read(self):
            frame = next(frames, None)
            self.index += 1
            return frame is not None, frame, self.index / 10

        def release(self):
            state['released'] = True

    class Detector:
        def __init__(self, *args):
            pass

        def reset(self):
            state['resets'] += 1

        def process(self, frame):
            return [dict(track_id=1, bbox_xyxy=[1, 2, 10, 20], confidence=.9, category='person')]

    monkeypatch.setattr(app, 'runtime', lambda device: 'cpu')
    monkeypatch.setattr(capture, 'VideoFile', Source)
    monkeypatch.setattr(detector, 'PlayerDetector', Detector)
    path = tmp_path / 'out.jsonl'
    main(['--source', 'video', '--path', 'fake.avi', '--camera', 'broadcast',
          '--headless', '--output', str(path)])
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 2 and records[1]['segment_id'] == 1
    assert records[1]['detections'][0]['track_id'] == 1
    assert state == dict(released=True, resets=1)
    with pytest.raises(FileExistsError):
        main(['--source', 'video', '--path', 'fake.avi', '--headless', '--output', str(path)])
