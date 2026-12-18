# Live-system build queue

Scope: observe authorized browser playback on the GPU PC while ingesting a
configured structured event stream. Local demo and replay must work without a GPU
or a data subscription. Provider-specific connections and target-machine evidence
must remain explicit rather than simulated as completed integrations.

| Order | Module | Acceptance | Status |
| --- | --- | --- | --- |
| 1 | Capture region and frame health | Validate region; detect black/frozen input; bound frame backlog | Implemented; local tests pass |
| 2 | Event schema and adapters | Validate timestamps/revisions; JSONL tail and HTTP snapshot contracts; explicit demo | Implemented; local tests pass |
| 3 | Synchronization and state | Delay-aware, arrival-aware alignment; correction ordering; replay/paused/unknown handling | Implemented; local tests pass |
| 4 | Concurrent runtime | Independent acquisition/inference/ingestion; bounded queues; errors and clean shutdown | Implemented; local tests pass |
| 5 | Live dashboard | Local-only UI, capture preview, metrics, source health and alignment controls | Implemented; local tests pass |
| 6 | Session journal and replay | Exclusive output, deterministic offline state replay and visible provenance | Implemented; local tests pass |
| 7 | Integration review | Demo, failure/correction/latency tests, documentation and target-PC handoff | Implemented; local tests pass |

## Review evidence

- 47 tests pass, including real localhost HTTP provider/dashboard interaction,
  full concurrent runtime controls, correction ordering, future-arrival exclusion,
  bounded backlog, malformed JSONL recovery, failure shutdown and state replay.
- Python source compilation and dashboard JavaScript syntax pass. Ruff checks
  cover the full source/test tree; an existing duplicate fixture key was removed.
- A 180-second synthetic runtime session completed with no worker errors. This
  validates plumbing, not football accuracy or GPU performance.
- The public scoreboard game listing and normalization were smoke-tested against
  a live response. Its event times are explicitly marked as polling observations.
- Real YOLO11n/ByteTrack inference and tracker reset passed on CPU with
  Ultralytics 8.4.247 / PyTorch 2.10.0. The concurrent runtime also completed
  video-file inference with a normalized synthetic event feed and no worker errors.
  The fixture had no real football content; this is an API/runtime check.
- The dashboard was visually inspected in Safari through native desktop actions,
  including applying replay mode and observing aligned context become unknown.
  The separate browser bridge was unavailable; it was not required for this check.
  Native region-selection UI, real playback capture and CUDA remain GPU-PC checks.

## Remaining capability gates

Target-PC integration acceptance is pending. Football-specific training, automatic
clock/replay reading, calibrated field mapping, player identity, native playback
actions and learned multimodal prediction are separate roadmap milestones. The
runtime does not claim those capabilities. See LIVE_SYSTEM.md and ROADMAP.md.
