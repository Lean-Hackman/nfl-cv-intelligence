"""Append-only observation journal and deterministic state replay (not video replay)."""

import json
from pathlib import Path
import time

from nflcv.live.sync import GameState


class Journal:
    def __init__(self, path, config):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("x", encoding="utf-8")
        self.sequence = 0
        self.write(dict(kind="config", config=config))

    def write(self, record):
        row = dict(
            record, schema_version=1, sequence=self.sequence, recorded_at=time.time()
        )
        self.handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.handle.flush()
        self.sequence += 1
        return row

    def close(self):
        self.handle.close()


def replay(path):
    state = None
    final_time = None
    with Path(path).open(encoding="utf-8") as stream:
        for expected, line in enumerate(stream):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid or incomplete journal record {expected}"
                ) from exc
            if record.get("schema_version") != 1 or record.get("sequence") != expected:
                raise ValueError(
                    f"Invalid journal schema/sequence at record {expected}"
                )
            if expected == 0:
                if record["kind"] != "config":
                    raise ValueError("Journal must begin with config")
                config = record["config"]
                state = GameState(
                    config["game_id"],
                    config["delay_seconds"],
                    config["stale_after"],
                    config["history_capacity"],
                )
            else:
                state.apply(record)
            final_time = record["recorded_at"]
    if state is None:
        raise ValueError("Journal is empty")
    return dict(
        replay=True,
        session_complete=record["kind"] == "end",
        session_failed=record.get("failed") if record["kind"] == "end" else None,
        replay_scope="recorded events, observations and controls; no video pixels",
        as_of=final_time,
        state=state.snapshot(final_time),
    )
