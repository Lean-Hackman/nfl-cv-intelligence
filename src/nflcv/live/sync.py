"""Bounded event history with arrival-aware, manually calibrated alignment."""

from collections import deque
from dataclasses import dataclass

from nflcv.live.schema import GameEvent, finite
from nflcv.live.understanding import VisualSummary, football_context


@dataclass(frozen=True)
class Received:
    event: GameEvent
    arrived_at: float


class EventHistory:
    def __init__(self, game_id, capacity=10000):
        if capacity < 1:
            raise ValueError("history capacity must be positive")
        self.game_id = game_id
        self.records = deque(maxlen=capacity)
        self.evicted = 0

    def add(self, event, arrived_at):
        finite(arrived_at, "arrived_at")
        if event.game_id != self.game_id:
            return False
        # Bounded scans avoid an unbounded deduplication index.
        versions = [r for r in self.records if r.event.event_id == event.event_id]
        if versions and event.revision <= max(r.event.revision for r in versions):
            return False
        if len(self.records) == self.records.maxlen:
            self.evicted += 1
        self.records.append(Received(event, arrived_at))
        return True

    def latest(self, observed_at, video_time=None):
        # Select the latest known revision BEFORE filtering event_time: a correction
        # moving an event later must not resurrect its superseded version.
        revisions = {}
        for record in self.records:
            if record.arrived_at > observed_at:
                continue
            old = revisions.get(record.event.event_id)
            if old is None or record.event.revision > old.event.revision:
                revisions[record.event.event_id] = record
        eligible = [
            r
            for r in revisions.values()
            if r.event.event_time <= observed_at
            and (video_time is None or r.event.event_time <= video_time)
        ]
        return max(
            eligible,
            key=lambda r: (r.event.event_time, r.arrived_at, r.event.event_id),
            default=None,
        )


class GameState:
    def __init__(self, game_id, delay=None, stale_after=30.0, history_capacity=10000):
        self.history = EventHistory(game_id, history_capacity)
        self.delay = delay
        self.stale_after = stale_after
        self.mode = "unknown"
        self.last_observation = None
        self.visual_summary = VisualSummary()
        self.visual_features = None
        self.last_event_arrival = None
        self.metrics = {}
        self.errors = deque(maxlen=20)
        self.provider_status = "waiting"

    def apply(self, record):
        kind = record["kind"]
        if kind == "event":
            event = GameEvent.parse(record["event"])
            if self.history.add(event, record["arrived_at"]):
                self.last_event_arrival = record["arrived_at"]
                return True
            return False
        if kind == "observation":
            self.last_observation = record["observation"]
            self.visual_features = self.visual_summary.update(self.last_observation)
        elif kind == "control":
            self.delay = record["delay_seconds"]
            self.mode = record["mode"]
        elif kind == "metrics":
            self.metrics = record["metrics"]
        elif kind == "status":
            self.provider_status = record["status"]
        elif kind == "error":
            self.errors.append(record["message"])
        return True

    def snapshot(self, now):
        latest = self.history.latest(now)
        observation = self.last_observation
        reason, aligned = "waiting_for_frames", None
        video_time = None
        if observation:
            if now - observation["captured_at"] > self.stale_after:
                reason = "stale_video"
            elif observation["health"] != "ok":
                reason = observation["health"]
            elif self.mode != "live":
                reason = f"playback_{self.mode}"
            elif self.delay is None:
                reason = "delay_not_calibrated"
            else:
                video_time = observation["captured_at"] - self.delay
                aligned = self.history.latest(observation["captured_at"], video_time)
                reason = "manual_delay" if aligned else "no_matching_event"
                if aligned and video_time - aligned.event.event_time > self.stale_after:
                    aligned, reason = None, "stale_aligned_event"
        return dict(
            game_id=self.history.game_id,
            playback_mode=self.mode,
            delay_seconds=self.delay,
            alignment=dict(
                status=reason,
                confidence=(
                    "approximate_poll_time"
                    if aligned.event.timestamp_basis == "observed"
                    else "manual"
                )
                if aligned
                else "unknown",
                video_event_time=video_time,
                event=aligned.event.to_dict() if aligned else None,
            ),
            latest_feed_event=latest.event.to_dict() if latest else None,
            feed_age_seconds=max(0, now - self.last_event_arrival)
            if self.last_event_arrival is not None
            else None,
            feed_stale=self.last_event_arrival is None
            or now - self.last_event_arrival > self.stale_after,
            frame_age_seconds=max(0, now - observation["captured_at"])
            if observation
            else None,
            visual_summary=self.visual_features,
            football_context=football_context(
                dict(event=aligned.event.to_dict() if aligned else None)
            ),
            observation=observation,
            metrics=self.metrics,
            history_size=len(self.history.records),
            history_evicted=self.history.evicted,
            provider_status=self.provider_status,
            errors=list(self.errors),
        )


def validate_control(data):
    if not isinstance(data, dict) or set(data) != {"mode", "delay_seconds"}:
        raise ValueError("Control requires mode and delay_seconds only")
    if data["mode"] not in ("unknown", "live", "replay", "paused", "advertisement"):
        raise ValueError("Unsupported playback mode")
    delay = data["delay_seconds"]
    if delay is not None and not 0 <= finite(delay, "delay_seconds") <= 3600:
        raise ValueError("delay_seconds must be null or 0–3600")
    return dict(mode=data["mode"], delay_seconds=delay)
