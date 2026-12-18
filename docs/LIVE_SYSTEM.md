# Live observer: setup, contracts and operating limits

This runtime watches visible browser pixels on the GPU PC and concurrently receives
structured game updates. It does not inspect the browser DOM, automate the browser,
intercept a video stream, or require a physical camera. All-22 and broadcast are
viewing angles. Playback actions (pause/seek/click) are not automated. A native
on-screen region selector lets you choose which pixels to watch.

```mermaid
flowchart LR
    A[Visible browser playback] --> B[Native desktop region capture]
    B --> C[Latest frames: bounded queue]
    C --> D[YOLO and ByteTrack worker]
    E[Structured event provider] --> F[Independent ingestion worker]
    F --> G[Versioned event history]
    D --> H[Time alignment and incremental state]
    G --> H
    H --> I[Local dashboard]
    H --> J[Append-only session journal]
    J --> K[Deterministic state replay]
```

## Start on the GPU PC

Follow the README environment/CUDA setup and `git pull`. Reinstall the editable
package after pulling because this change adds an entry point and a dependency:

```powershell
python -m pip install -e ".[vision,dev]"
nflcv-vision --doctor --device 0
```

First exercise the complete local runtime with clearly labeled synthetic input:

```powershell
nflcv-live --demo --duration 30 --output runs\demo-001.jsonl
```

Open the printed dashboard URL, normally `http://127.0.0.1:8765`. The synthetic
scene and detections are not a trained model benchmark. Demo never silently falls
back from a failed real source.

For visible browser observation with the built-in public scoreboard adapter:

```powershell
nflcv-live --list-monitors
nflcv-live --list-games
nflcv-live --espn --game-id GAME_ID_FROM_LIST --monitor 1 --select-region --device 0 --output runs\browser-001.jsonl
```

Display the authorized game playback before selecting the region. Drag around
only the video in the native selection window; Enter confirms and Esc cancels.
Keep the dashboard outside that region, preferably on another monitor. The CLI
also accepts `--region 100,80,1600,900` in pixels relative to the selected display.
No browser bridge or extension is needed. A minimized, covered or locked desktop
is not equivalent to visible playback. Black/frozen capture is surfaced as a
health problem; the application does not bypass playback protection.

The dashboard shows person tracks, image motion, runtime health, newest structured
feed state, and separately aligned football context. It cannot yet recognize
formations, the football, jerseys, replay graphics or play outcomes visually.
The statistical prediction baseline remains a separate tool; live predictions are
not fabricated from person counts.

Set playback mode and measured delay using the dashboard. Real sessions start
with **unknown** mode and **unknown** delay. Choose live only while watching live
action and mark replay, paused or advertisement when appropriate. If you know
the delay at startup, supply `--mode live --delay-seconds 25`. There is no automatic
scoreboard OCR or replay/advertisement classifier yet. A cut resets tracks but
does not prove footage is live. Use Ctrl+C to stop; `--duration` or `--max-frames`
provides a bounded run. The dashboard closes with the runtime.

## Public scoreboard adapter

`--espn` reads the public
[ESPN NFL scoreboard endpoint](https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard).
`--date YYYYMMDD` selects a scoreboard date for discovery and polling. The adapter
is best effort: response fields/availability can change, and this is not a
contracted low-latency play-by-play service. Polling is limited to once per 10
seconds or slower. Verify source suitability before relying on it operationally.

The adapter normalizes scores, period, clock, and available situation/last-play
fields. Scheduled games produce no in-game event. It cannot retrieve missed
intermediate snapshots or provide a reliable event wall-clock for each play.
Therefore `timestamp_basis` is **observed**, and alignment is explicitly labeled
**approximate_poll_time**. Delay here is relative to polling observation time,
which includes unknown provider latency. This is useful for integration and
scoreboard context, not evidence of exact video/play synchronization.

For precise timing and richer real-time data, use the normalized provider contract
below with a feed that supplies actual event wall-clock timestamps. Both adapters
can operate concurrently with screen perception; choose one structured provider
per session.

## Normalized event contract

Either poll an HTTP endpoint returning an array of event objects, or tail an
append-only UTF-8 JSONL file with one object per newline:

```powershell
nflcv-live --game-id game-123 --events-url https://YOUR_PROVIDER/normalized-events --select-region --device 0 --output runs\provider-001.jsonl
nflcv-live --game-id game-123 --events-file data\live\events.jsonl --select-region --device 0 --output runs\tail-001.jsonl
```

These example endpoints/paths are placeholders for your provider adapter, not
working subscriptions. Optional HTTP bearer authentication is read from
`NFLCV_FEED_TOKEN`, or another variable named by `--token-env`. Credentials and
endpoint URLs are excluded from journals. Provider credentials are not needed
for the public scoreboard adapter. TLS verification remains enabled; the standard
certifi CA bundle supplements system roots. Redirects are rejected.

Each event is a complete situation snapshot, not a field delta:

```json
{
  "event_id": "play-17-state",
  "game_id": "game-123",
  "revision": 0,
  "event_time": 1797613200.0,
  "timestamp_basis": "event",
  "period": 1,
  "clock": "12:34",
  "home_team": "HOME",
  "away_team": "AWAY",
  "home_score": 7,
  "away_score": 3,
  "play_id": "17",
  "possession": "HOME",
  "down": 2,
  "yards_to_go": 5,
  "description": "Provider situation description"
}
```

Required: identifiers, revision, event_time, period, clock, team names and scores.
Optional: timestamp_basis (defaults to event), play_id, possession, down,
yards_to_go and description. Unknown fields are rejected. Use null for optional
unknown values. Clock format is MM:SS; wall-clock timestamps are UTC Unix seconds,
not kickoff time or seconds remaining. Revision is a nonnegative integer and must
increase for corrections to the same event ID. A corrected event must contain
all fields, not just the changed score. Use the configured game ID exactly.

JSON arrays are capped at 1000 events/1 MiB; tail lines are capped at 1 MiB.
Incomplete tail records wait for a newline; malformed complete records are
reported and skipped so later valid lines can progress. Tail files must remain
append-only; rotation/replacement/truncation requires a new session. HTTP feeds
should expose recent events/revisions, not only a current event if full history
matters. Poll failures retry with bounded backoff while visual processing continues.
An event queue uses backpressure rather than silent dropping; a saturated queue
can delay further polling. Provider snapshots may still omit intermediate updates.

## Alignment and causal state

For frame capture time `T` and manually supplied video delay `D`, candidate event
wall-clock is `T-D`. An event can inform that frame only if both its event time is
at or before `T-D` and its local arrival time is at or before `T`. Revisions known
after `T` are unavailable to that frame. Corrections are resolved before time
filtering so a superseded version cannot reappear just because its revision moved
the event later. The latest-feed panel may show a newer event independently.

Frames with unavailable/black/frozen capture, stale video, replay/paused/advertisement
mode, uncalibrated delay, or missing/stale matching events have unknown aligned
context. Staleness threshold defaults to 30 seconds and is configurable. Unchanged
scoreboard snapshots do not refresh event timestamps or event age. Feed status
and time since a changed accepted event are different measurements. Synchronize
the PC clock; large wall-clock adjustments can invalidate manual calibration.

This is a causal association mechanism with an explicit manual assumption, not
a trained multimodal fusion model. Visual summaries count people and estimate
mean image-space motion for matched tracks; camera motion is included. Structured
context supplies game/clock/down, with no unsupported inference about play type.

## Worker and storage behavior

Capture, inference and ingestion run independently. The capture queue retains at
most two frames and drops the oldest on overflow. The observation queue retains
two results, event queue 256 records, control queue 16 commands, and event history
10,000 versions by default. History eviction and frame/result drops are visible.
Only a bounded latency sample window is retained in memory. Journal files grow
on disk for the duration of a session; choose duration/output/storage accordingly.

File sources run at no faster than their declared FPS or requested capture FPS,
whichever is lower. Skipped/dropped frames may affect tracking. File timestamps
remain source-index/FPS and are for fixtures; they do not establish live UTC
alignment for historical footage. Native capture uses actual capture wall-clock.

Inference timing excludes preview encoding and dashboard output. Queue wait and
capture-to-processed time are recorded separately. Processing FPS includes startup
and preview work; p95 uses a rolling sample including warmup. End-to-end frame age
and changed-event age are shown. This is not a hard-real-time scheduler.

Output uses exclusive creation: select a new filename for every run. Journals
record configuration/provenance (including installed versions), accepted events,
observations, controls, metrics, errors and shutdown. Frames/previews are not saved.
The journal is flushed per record, not fsynced; sudden power loss may leave a
partial record. No footage or credentials are committed to Git.

```powershell
nflcv-live --replay runs\browser-001.jsonl > runs\browser-001-state.json
```

Replay reconstructs final state deterministically as of the journal's last record;
it does not re-run YOLO or reproduce video pixels. A cleanly truncated journal can replay its valid prefix with
`session_complete: false`; partial JSON records or corrupt sequences fail explicitly. Replay is for the current session schema/code; it is not a migration
service for arbitrary future schema versions.

## Dashboard and target-machine acceptance

The dashboard binds to 127.0.0.1 only, serves escaped text through DOM textContent,
and requires a per-session token for controls. API paths: `/api/state`,
`/api/preview`, `/api/control`. It is intended for the local desktop, not internet
hosting. HTTP integration and JavaScript syntax are checked automatically. Visual layout
and replay controls were verified in Safari through native desktop actions. Actual
playback capture, the native region selector and CUDA still require GPU-PC checks.

Before accepting a live session: verify CUDA doctor, selected pixels and capture
health, real provider updates, manual timing against multiple visible transitions,
replay/paused behavior, stale-source behavior and latency over an extended session.
Record GPU utilization and memory separately on the target PC. The demo exercises
runtime plumbing; it does not certify football detection accuracy or exact timing.
