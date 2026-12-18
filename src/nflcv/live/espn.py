"""Best-effort public scoreboard snapshots, not a contracted play-by-play feed.

The endpoint lacks a reliable per-snapshot event wall-clock. Snapshot time is
therefore labeled observed, never passed off as the time a play occurred.
"""

from collections import OrderedDict
import json
import re
import time

from nflcv.live.feeds import HTTPFeed
from nflcv.live.schema import GameEvent

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"


def scoreboard_url(date=None):
    if date is not None and not re.fullmatch(r"\d{8}", date):
        raise ValueError("Scoreboard date must be YYYYMMDD")
    return SCOREBOARD + (f"?dates={date}" if date else "")


def games(payload):
    return [
        dict(
            game_id=str(e["id"]),
            name=e.get("name", ""),
            status=e.get("status", {}).get("type", {}).get("description", "unknown"),
            scheduled=e.get("date"),
        )
        for e in payload.get("events", [])
    ]


def normalize(payload, game_id, observed_at):
    match = next(
        (e for e in payload.get("events", []) if str(e["id"]) == game_id), None
    )
    if match is None:
        raise ValueError("Selected game is not present in this scoreboard response")
    competition = match["competitions"][0]
    competitors = {c["homeAway"]: c for c in competition["competitors"]}
    home, away = competitors["home"], competitors["away"]
    status = competition.get("status", match.get("status", {}))
    period = status.get("period", 0)
    if period < 1:
        return None  # Scheduled games have no in-game snapshot yet.
    situation = competition.get("situation") or {}
    last_play = situation.get("lastPlay") or {}
    play_id = str(last_play["id"]) if last_play.get("id") is not None else None
    clock = status.get("displayClock", "0:00")
    down = situation.get("down")
    team_map = {
        str(c["id"]): c["team"].get("abbreviation", str(c["id"]))
        for c in competition["competitors"]
    }
    return GameEvent.parse(
        dict(
            event_id=f"scoreboard-{period}-{clock}-{play_id or 'snapshot'}",
            game_id=game_id,
            revision=0,
            event_time=observed_at,
            timestamp_basis="observed",
            period=period,
            clock=clock,
            home_team=home["team"]["abbreviation"],
            away_team=away["team"]["abbreviation"],
            home_score=int(home["score"]),
            away_score=int(away["score"]),
            play_id=play_id,
            possession=team_map.get(str(situation.get("possession"))),
            down=down if down in (1, 2, 3, 4) else None,
            yards_to_go=situation.get("distance"),
            description=last_play.get("text")
            or status.get("type", {}).get("description", "Scoreboard update"),
        )
    )


class ESPNFeed:
    def __init__(self, game_id, date=None, clock=time.time):
        self.http = HTTPFeed(scoreboard_url(date))
        self.game_id, self.clock = game_id, clock
        self.versions = OrderedDict()

    def poll(self):
        event = normalize(self.http.payload(), self.game_id, self.clock())
        if event is None:
            return []
        data = event.to_dict()
        # Preserve the first observation time across an unchanged snapshot and
        # revisions, rather than generating fresh "events" at every poll.
        fingerprint = json.dumps(
            {k: v for k, v in data.items() if k not in ("event_time", "revision")},
            sort_keys=True,
        )
        previous = self.versions.get(event.event_id)
        if previous is not None:
            old_fingerprint, first_seen, revision = previous
            if old_fingerprint == fingerprint:
                return []
            data["event_time"], data["revision"] = first_seen, revision + 1
        self.versions[event.event_id] = (
            fingerprint,
            data["event_time"],
            data["revision"],
        )
        self.versions.move_to_end(event.event_id)
        if len(self.versions) > 10000:
            self.versions.popitem(last=False)
        return [GameEvent.parse(data)]

    def close(self):
        self.http.close()
