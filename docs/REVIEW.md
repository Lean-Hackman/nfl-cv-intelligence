# Implementation review

## Concurrent live runtime review

The live observer now implements native playback-region selection, independent
capture/inference/ingestion workers, validated provider events, versioned bounded
history, arrival-aware manual delay alignment, a local dashboard, visual movement
summaries, an append-only journal and deterministic state replay. A public
scoreboard adapter and generic HTTP/JSONL adapters support actual structured input.
Public scoreboard timestamps are polling observations, explicitly marked as
approximate, rather than claimed event wall-clocks.

47 tests pass, including full localhost dashboard/runtime interaction. Source
compilation, JavaScript syntax and Ruff checks pass. A 180-second synthetic run
completed without worker errors. Live scoreboard discovery and normalization were
smoke-tested. No football detector accuracy or GPU latency is established by these
checks. Real YOLO11n/ByteTrack inference/reset and the concurrent file-source
runtime passed on CPU (Ultralytics 8.4.247, PyTorch 2.10.0), using synthetic footage.
The dashboard was visually verified in Safari with native desktop actions,
including replay controls. Native selection, capture of real browser footage and
CUDA remain target-PC checks.

This is screen-first observation, with no DOM automation or protected-stream
access. It provides measured image features and structured game context, not
a trained football-understanding or fused prediction model. See
[LIVE_SYSTEM.md](LIVE_SYSTEM.md) and [BUILD_QUEUE.md](BUILD_QUEUE.md).

## Initial baseline review (historical)

The original workspace contained a runnable scikit-learn play/game prediction
baseline and six tests. It had no video capture, detector, tracker, overlay,
GPU setup, CI, ignore rules, or Git repository. The statistical code is retained;
it is independent of the video engine rather than presented as visual intelligence.

## Changes

- Added screen and video frame sources, YOLO person detection with ByteTrack,
  bounded trails, movement arrows, original/annotated windows, confidence,
  timing metrics, and structured streaming observations.
- Added All-22 and broadcast modes sharing one engine; broadcast resets on a
  configurable basic cut heuristic, with manual reset available in the UI.
- Added CPU/CUDA selection, actual device execution diagnostic, deterministic
  source cleanup, bounded headless runs, and output overwrite protection.
- Fixed game-model feature grouping to derive columns from its own feature
  frame rather than the independently filtered run/pass feature frame.
- Added installation extras, Windows handoff, ignore rules and Windows/Linux CI.

## Acceptance status and remaining work

Local tests validate the existing prediction baseline, real OpenCV synthetic-video
capture/EOF/timestamps, trail lifecycle, cut detection, argument validation and a
headless end-to-end orchestration run with a mocked detector. This is not a measured
football detection accuracy result. GPU inference, desktop capture, pretrained
weight loading and the GUI require validation on the target machine. No football
video or annotations were supplied. Do not infer FPS, GPU utilization or tracking
accuracy from unit tests.

Run `--doctor --device 0`, then benchmark an authorized All-22 clip and a broadcast
clip independently. Record model/environment, resolution, frame count, latency,
throughput and GPU utilization (`nvidia-smi` on the PC). Inspect boxes/IDs manually
against representative distant players, sidelines, occlusions, zooms and cuts.
Use annotated footage to measure precision/recall and tracking identity switches
before claiming football-specific performance.

The v0.2–v0.5 specification is a roadmap: football/official classification, ball
localization, calibrated field coordinates/camera compensation, player identity
and temporal understanding are not implemented. Image movement includes camera
motion. Neither camera mode guarantees identity continuity.

Local verification: 10 tests passed, source compilation passed, CLI help passed,
and the CPU tensor diagnostic passed (PyTorch 2.10.0). Tests were run with
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` because an unrelated globally installed pytest
plugin tries to open a socket blocked by the sandbox. CUDA is unavailable on
this machine. Ultralytics and mss are not installed here; their live integrations
remain unverified.

A local Git repository has been initialized on `main`.
The project is prepared for publication at `Lean-Hackman/nfl-cv-intelligence`.
GPU-PC validation and connection remain outstanding.
