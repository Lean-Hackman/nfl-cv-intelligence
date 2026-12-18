"""Provider-neutral event contract. Times are UTC Unix seconds, never game clocks."""

from dataclasses import asdict, dataclass
import math


def finite(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class GameEvent:
    event_id: str
    game_id: str
    revision: int
    event_time: float
    period: int
    clock: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    play_id: str | None = None
    possession: str | None = None
    down: int | None = None
    yards_to_go: float | None = None
    description: str = ""
    timestamp_basis: str = "event"

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Each event must be an object")
        try:
            event = cls(**data)
        except TypeError as exc:
            raise ValueError("Event fields do not match the documented schema") from exc
        for key in ("event_id", "game_id", "home_team", "away_team"):
            value = getattr(event, key)
            if not isinstance(value, str) or not value.strip() or len(value) > 128:
                raise ValueError(
                    f"{key} must be a nonempty string of at most 128 characters"
                )
        for key in ("revision", "home_score", "away_score", "period"):
            value = getattr(event, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if event.period < 1:
            raise ValueError("period must be positive")
        if finite(event.event_time, "event_time") < 0:
            raise ValueError("event_time must be nonnegative")
        if event.timestamp_basis not in ("event", "observed"):
            raise ValueError("timestamp_basis must be event or observed")
        if not isinstance(event.clock, str):
            raise ValueError("clock must be MM:SS")
        parts = event.clock.split(":")
        if (
            len(parts) != 2
            or any(not p.isdigit() for p in parts)
            or not 0 <= int(parts[1]) < 60
            or not 0 <= int(parts[0]) <= 15
        ):
            raise ValueError("clock must be MM:SS with minutes 0–15 and seconds 0–59")
        for key in ("play_id", "possession"):
            value = getattr(event, key)
            if value is not None and (not isinstance(value, str) or len(value) > 128):
                raise ValueError(f"{key} must be null or a short string")
        if event.down is not None and (
            type(event.down) is not int or not 1 <= event.down <= 4
        ):
            raise ValueError("down must be null or 1–4")
        if (
            event.yards_to_go is not None
            and finite(event.yards_to_go, "yards_to_go") < 0
        ):
            raise ValueError("yards_to_go must be nonnegative")
        if not isinstance(event.description, str) or len(event.description) > 2000:
            raise ValueError("description must be a string of at most 2000 characters")
        return event

    def to_dict(self):
        return asdict(self)
