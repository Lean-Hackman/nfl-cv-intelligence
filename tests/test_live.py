import json
import queue
import time

import numpy as np
import pytest

from nflcv.live.app import main, parser
from nflcv.live.feeds import HTTPFeed, JSONLTail, decode_events
from nflcv.live.health import FrameHealth
from nflcv.live.runtime import DemoCapture, DemoDetector, LiveRuntime, put_latest
from nflcv.live.schema import GameEvent
from nflcv.live.session import replay
from nflcv.live.sync import EventHistory, GameState, validate_control


def event(**overrides):
    data = dict(
        event_id="e1",
        game_id="g1",
        revision=0,
        event_time=100.0,
        period=1,
        clock="10:00",
        home_team="HOME",
        away_team="AWAY",
        home_score=7,
        away_score=3,
    )
    return GameEvent.parse(dict(data, **overrides))


def observation(at=110.0, health="ok"):
    return dict(
        kind="observation",
        observation=dict(
            captured_at=at, health=health, detections=[], frame_index=1, segment_id=0
        ),
    )


def config(**overrides):
    return dict(
        dict(
            game_id="g1",
            delay_seconds=0.0,
            mode="live",
            demo=True,
            source="simulated",
            stale_after=30.0,
            history_capacity=100,
            capture_fps=30.0,
            poll_seconds=0.1,
            camera="broadcast",
            cut_threshold=0.45,
        ),
        **overrides,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        dict(revision=-1),
        dict(revision=True),
        dict(event_time=float("nan")),
        dict(clock="10:99"),
        dict(home_score=-1),
        dict(period=0),
        dict(down=5),
        dict(yards_to_go=-1),
        dict(event_id=""),
    ],
)
def test_event_schema_rejects_invalid_updates(overrides):
    with pytest.raises(ValueError):
        event(**overrides)


def test_history_never_uses_future_arrival_or_future_event_time():
    history = EventHistory("g1")
    history.add(event(), 105)
    history.add(event(event_id="e2", event_time=120), 106)
    history.add(event(event_id="e3", event_time=101), 112)
    assert history.latest(110, 110).event.event_id == "e1"
    assert history.latest(113, 110).event.event_id == "e3"
    assert history.latest(130, 130).event.event_id == "e2"
    assert history.latest(104, 110) is None


def test_correction_does_not_resurrect_old_version():
    history = EventHistory("g1")
    history.add(event(), 100)
    history.add(event(revision=1, event_time=120, home_score=0), 105)
    assert history.latest(104, 110).event.revision == 0
    assert history.latest(110, 110) is None
    assert history.latest(125, 125).event.home_score == 0
    assert not history.add(event(), 130)
    assert not history.add(event(game_id="other"), 130)


def test_bounded_history():
    history = EventHistory("g1", capacity=2)
    for i in range(5):
        history.add(event(event_id=str(i)), 100 + i)
    assert len(history.records) == 2 and history.evicted == 3


def test_alignment_delay_health_mode_and_staleness():
    state = GameState("g1", delay=10, stale_after=30)
    state.apply(dict(kind="event", event=event().to_dict(), arrived_at=101))
    state.apply(observation())
    assert state.snapshot(110)["alignment"]["status"] == "playback_unknown"
    state.apply(
        dict(kind="control", **validate_control(dict(mode="live", delay_seconds=10)))
    )
    assert state.snapshot(110)["alignment"]["event"]["event_id"] == "e1"
    state.apply(dict(kind="control", mode="replay", delay_seconds=10))
    assert state.snapshot(110)["alignment"]["event"] is None
    state.apply(dict(kind="control", mode="live", delay_seconds=None))
    assert state.snapshot(110)["alignment"]["status"] == "delay_not_calibrated"
    state.apply(observation(health="black"))
    assert state.snapshot(110)["alignment"]["status"] == "black"
    state.apply(observation())
    assert state.snapshot(150)["alignment"]["status"] == "stale_video"


def test_delayed_data_cannot_inform_already_captured_frame():
    state = GameState("g1", delay=0)
    state.apply(dict(kind="control", mode="live", delay_seconds=0))
    state.apply(dict(kind="event", event=event().to_dict(), arrived_at=111))
    state.apply(observation(at=110))
    snapshot = state.snapshot(112)
    assert snapshot["latest_feed_event"] is not None
    assert snapshot["alignment"]["event"] is None
    state.apply(observation(at=113))
    assert state.snapshot(113)["alignment"]["event"] is not None


@pytest.mark.parametrize(
    "control",
    [
        dict(mode="live", delay_seconds=-1),
        dict(mode="live", delay_seconds=float("nan")),
        dict(mode="bad", delay_seconds=0),
        dict(mode="live", delay_seconds=True),
    ],
)
def test_controls_reject_unsafe_values(control):
    with pytest.raises(ValueError):
        validate_control(control)


def test_frame_health_black_frozen_and_recovery():
    health = FrameHealth(frozen_after=5)
    black = np.zeros((20, 30, 3), dtype=np.uint8)
    assert health.update(black, 0) == "black"
    gray = np.full_like(black, 100)
    assert health.update(gray, 1) == "ok"
    assert health.update(gray, 7) == "frozen"
    assert health.update(np.full_like(black, 110), 8) == "ok"


def test_latest_queue_discards_oldest():
    channel = queue.Queue(maxsize=2)
    assert put_latest(channel, 1) == 0
    assert put_latest(channel, 2) == 0
    assert put_latest(channel, 3) == 1
    assert [channel.get_nowait(), channel.get_nowait()] == [2, 3]


def test_tail_partial_malformed_and_later_valid_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    first = json.dumps(event().to_dict())
    second = json.dumps(event(event_id="e2").to_dict())
    path.write_text(first[:20])
    feed = JSONLTail(path)
    try:
        assert feed.poll() == []
        with path.open("a") as stream:
            stream.write(first[20:] + "\nBAD\n" + second + "\n")
        assert feed.poll()[0].event_id == "e1"
        with pytest.raises(ValueError):
            feed.poll()
        assert feed.poll()[0].event_id == "e2"
        assert feed.poll() == []
    finally:
        feed.close()


def test_feed_contract_and_credential_rules():
    assert decode_events([event().to_dict()])[0].game_id == "g1"
    with pytest.raises(ValueError):
        decode_events({"events": []})
    with pytest.raises(ValueError):
        HTTPFeed("https://user:secret@example.com")
    with pytest.raises(ValueError):
        HTTPFeed("http://example.com", "secret")


def test_runtime_demo_records_replays_and_shuts_down(tmp_path):
    now = time.time()

    class Feed:
        def __init__(self):
            self.closed = False

        def poll(self):
            return [event(event_time=now - 1)]

        def close(self):
            self.closed = True

    feed = Feed()
    engine = LiveRuntime(config(), DemoCapture, DemoDetector, feed)
    path = tmp_path / "session.jsonl"
    result = engine.run(path, max_frames=4, duration=3)
    restored = replay(path)
    assert restored["state"] == result["state"]
    assert result["state"]["observation"]["detections"]
    assert result["state"]["alignment"]["event"]["event_id"] == "e1"
    assert not result["running"] and not engine.failure
    assert feed.closed and all(not thread.is_alive() for thread in engine.threads)
    with pytest.raises(FileExistsError):
        LiveRuntime(config(), DemoCapture, DemoDetector).run(path, duration=0.1)


def test_inference_failure_is_visible_and_capture_stops(tmp_path):
    def fail():
        raise RuntimeError("potential secret should not be logged")

    engine = LiveRuntime(config(), DemoCapture, fail)
    result = engine.run(tmp_path / "failed.jsonl", duration=2)
    assert engine.failure
    assert any(
        "inference: RuntimeError" in error for error in result["state"]["errors"]
    )
    assert "potential secret" not in json.dumps(result)
    assert all(not thread.is_alive() for thread in engine.threads)


def test_slow_inference_drops_capture_frames_instead_of_building_backlog(tmp_path):
    class SlowDetector(DemoDetector):
        def process(self, frame):
            time.sleep(0.08)
            return super().process(frame)

    engine = LiveRuntime(config(capture_fps=100), DemoCapture, SlowDetector)
    result = engine.run(tmp_path / "slow.jsonl", duration=0.6)
    assert engine.frames.maxsize == 2
    assert result["state"]["metrics"]["frames_dropped"] > 0
    assert all(not thread.is_alive() for thread in engine.threads)


def test_capture_region_coordinates_and_validation(monkeypatch):
    import sys
    from types import SimpleNamespace
    from nflcv.vision.capture import ScreenCapture

    class MSS:
        monitors = [{}, dict(left=-100, top=10, width=1000, height=800)]
        closed = False

        def close(self):
            self.closed = True

    mock = MSS()
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(mss=lambda: mock))
    source = ScreenCapture(1, (20, 30, 400, 300))
    assert source.monitor == dict(left=-80, top=40, width=400, height=300)
    source.release()
    with pytest.raises(ValueError):
        ScreenCapture(1, (900, 0, 400, 300))
    assert mock.closed


def test_cli_validation_and_replay_no_gpu(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--duration", ".1"])
    with pytest.raises(SystemExit):
        main(["--demo", "--events-file", "x"])
    assert parser().parse_args(["--region", "0,0,800,600"]).region == (0, 0, 800, 600)
    path = tmp_path / "demo.jsonl"
    assert (
        main(["--demo", "--no-dashboard", "--duration", ".2", "--output", str(path)])
        == 0
    )
    capsys.readouterr()
    assert main(["--replay", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["replay"]


def test_slow_accumulated_changes_are_not_mistaken_for_frozen_video():
    health = FrameHealth(frozen_after=5)
    for i in range(60):
        frame = np.full((36, 64, 3), 100, dtype=np.uint8)
        frame[:, :i] = 105
        assert health.update(frame, i / 10) == "ok"


def test_replay_distinguishes_unfinished_session_from_corrupt_record(tmp_path):
    from nflcv.live.session import Journal

    path = tmp_path / "unfinished.jsonl"
    journal = Journal(path, config())
    journal.close()
    assert replay(path)["session_complete"] is False
    with path.open("a") as stream:
        stream.write('{"kind":')
    with pytest.raises(ValueError, match="incomplete"):
        replay(path)
