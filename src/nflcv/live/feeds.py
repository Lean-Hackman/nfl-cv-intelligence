"""Explicit adapters: JSONL tail, polled normalized JSON, and labeled demo events."""

import json
import os
import ssl

import certifi
from pathlib import Path
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from nflcv.live.schema import GameEvent

MAX_BYTES = 1024 * 1024


def decode_events(payload):
    if not isinstance(payload, list) or len(payload) > 1000:
        raise ValueError("Feed must return a JSON array with at most 1000 events")
    return [GameEvent.parse(item) for item in payload]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward provider authorization to a redirected host.
        return None


class HTTPFeed:
    def __init__(self, url, token=None):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Feed URL must be http(s) without embedded credentials")
        if (
            token
            and parsed.scheme != "https"
            and parsed.hostname not in ("localhost", "127.0.0.1", "::1")
        ):
            raise ValueError("Bearer credentials require HTTPS outside localhost")
        self.url, self.token = url, token
        context = ssl.create_default_context()
        context.load_verify_locations(certifi.where())
        self.opener = build_opener(NoRedirect(), HTTPSHandler(context=context))

    def payload(self):
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        with self.opener.open(
            Request(self.url, headers=headers), timeout=3
        ) as response:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Feed response exceeds 1 MiB")
        return json.loads(data)

    def poll(self):
        return decode_events(self.payload())

    def close(self):
        pass


class JSONLTail:
    """Append-only producer file; incomplete trailing records wait for the next poll."""

    def __init__(self, path):
        self.path = Path(path)
        self.handle = None

    def poll(self):
        if self.handle is None:
            self.handle = self.path.open("rb")
        if self.path.stat().st_ino != os.fstat(self.handle.fileno()).st_ino:
            raise ValueError("Feed file was replaced; restart with a new session")
        if self.path.stat().st_size < self.handle.tell():
            raise ValueError("Feed file was truncated; restart with a new session")
        events = []
        for _ in range(1000):
            position = self.handle.tell()
            line = self.handle.readline(MAX_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_BYTES:
                raise ValueError("Feed record exceeds 1 MiB")
            if not line.endswith(b"\n"):
                self.handle.seek(position)
                break
            # A malformed complete record is consumed and reported. It never
            # prevents later valid events from being read on the next poll.
            if line.strip():
                try:
                    events.append(GameEvent.parse(json.loads(line)))
                except ValueError:
                    if events:
                        self.handle.seek(position)
                        return events
                    raise
        return events

    def close(self):
        if self.handle is not None:
            self.handle.close()


class DemoFeed:
    def __init__(self, game_id, started):
        self.game_id, self.started = game_id, started
        self.index = -1

    def poll(self):
        index = int((time.time() - self.started) // 2)
        if index == self.index:
            return []
        self.index = index
        seconds = max(0, 900 - index * 5)
        return [
            GameEvent.parse(
                dict(
                    event_id=f"demo-{index}",
                    game_id=self.game_id,
                    revision=0,
                    event_time=self.started + index * 2,
                    period=1,
                    clock=f"{seconds // 60:02}:{seconds % 60:02}",
                    home_team="DEMO HOME",
                    away_team="DEMO AWAY",
                    home_score=0,
                    away_score=0,
                    play_id=str(index),
                    down=index % 4 + 1,
                    yards_to_go=10,
                    description="SIMULATED event: no live provider connected",
                )
            )
        ]

    def close(self):
        pass
