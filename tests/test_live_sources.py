import copy
import json
from pathlib import Path

import numpy as np
import pytest

from nflcv.live.espn import ESPNFeed, games, normalize, scoreboard_url
from nflcv.live.sync import GameState
from nflcv.live.understanding import VisualSummary


def payload():
    return json.loads((Path(__file__).parent / "fixtures/scoreboard.json").read_text())


def test_scoreboard_normalization_and_observed_time_uncertainty():
    data = payload()
    assert games(data)[0]["game_id"] == "test-game"
    event = normalize(data, "test-game", 100)
    assert event.home_score == 7 and event.possession == "HOM"
    assert event.timestamp_basis == "observed" and event.event_time == 100
    state = GameState("test-game", delay=0)
    state.apply(dict(kind="control", mode="live", delay_seconds=0))
    state.apply(dict(kind="event", event=event.to_dict(), arrived_at=100))
    state.apply(
        dict(
            kind="observation",
            observation=dict(captured_at=101, health="ok", segment_id=0, detections=[]),
        )
    )
    assert state.snapshot(101)["alignment"]["confidence"] == "approximate_poll_time"
    data["events"][0]["competitions"][0]["status"]["period"] = 0
    assert normalize(data, "test-game", 100) is None
    with pytest.raises(ValueError):
        normalize(data, "different-game", 100)


def test_scoreboard_revisions_do_not_refresh_unchanged_timestamps(monkeypatch):
    feed = ESPNFeed("test-game", clock=lambda: 100)
    data = payload()
    monkeypatch.setattr(feed.http, "payload", lambda: copy.deepcopy(data))
    first = feed.poll()[0]
    assert feed.poll() == []
    feed.clock = lambda: 110
    data["events"][0]["competitions"][0]["competitors"][0]["score"] = "6"
    correction = feed.poll()[0]
    assert correction.revision == 1 and correction.home_score == 6
    assert correction.event_time == first.event_time == 100
    assert feed.poll() == []
    data["events"][0]["competitions"][0]["status"]["displayClock"] = "12:33"
    assert feed.poll()[0].event_time == 110


def test_scoreboard_date_validation():
    assert scoreboard_url("20261218").endswith("?dates=20261218")
    with pytest.raises(ValueError):
        scoreboard_url("2026&secret=x")


def test_visual_summary_motion_resets_across_segments():
    summary = VisualSummary()

    def observation(at, x, segment=0):
        return dict(
            captured_at=at,
            segment_id=segment,
            health="ok",
            detections=[dict(track_id=1, bbox_xyxy=[x, 0, x + 2, 4], confidence=0.8)],
        )

    assert summary.update(observation(100, 0))["mean_image_speed_px_per_second"] is None
    assert summary.update(observation(102, 10))["mean_image_speed_px_per_second"] == 5
    assert (
        summary.update(observation(103, 50, 1))["mean_image_speed_px_per_second"]
        is None
    )


def test_native_region_selection_scales_back_to_display(monkeypatch):
    from nflcv.live import desktop

    state = {"released": False, "destroyed": False}

    class Capture:
        def __init__(self, monitor):
            assert monitor == 2

        def read(self):
            return True, np.full((1200, 1920, 3), 100, dtype=np.uint8), 0

        def release(self):
            state["released"] = True

    monkeypatch.setattr(desktop, "ScreenCapture", Capture)
    monkeypatch.setattr(desktop.cv2, "selectROI", lambda *a, **kw: (75, 75, 750, 450))
    monkeypatch.setattr(
        desktop.cv2, "destroyWindow", lambda title: state.update(destroyed=True)
    )
    assert desktop.select_region(2) == (100, 100, 1000, 600)
    assert state == dict(released=True, destroyed=True)
    monkeypatch.setattr(desktop.cv2, "selectROI", lambda *a, **kw: (0, 0, 0, 0))
    with pytest.raises(ValueError, match="cancelled"):
        desktop.select_region(2)
