# NFL CV Intelligence

A modular live football observer plus a separate statistical
play-prediction baseline. See [the review](docs/REVIEW.md) for scope and limitations.
The intended live workflow watches authorized browser playback on the GPU PC
while ingesting structured live game data and updating game understanding in real
time. No physical camera is needed: All-22/broadcast are footage viewing angles.
Screen-region capture, independent event ingestion, manual time alignment,
incremental state, a local dashboard and session replay are implemented. Football
recognition and learned multimodal fusion remain training milestones. Video files
support repeatable testing.

Development priorities, training experiments and acceptance gates are in the
[roadmap](docs/ROADMAP.md). Record measured runs in the
[experiment register](experiments/README.md).

The reference specification is [arccv.md](arccv.md); its historical setup commands
are reference material. The installable `src/nflcv` package is the implementation.

## GPU PC setup (Windows PowerShell)

Install Git and Python 3.11 or 3.12. After this folder is pushed to your repository:

```powershell
Set-Location F:\
git clone https://github.com/Lean-Hackman/nfl-cv-intelligence.git nfl-vision
Set-Location nfl-vision
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a CUDA-enabled PyTorch/torchvision build using the current
[official PyTorch selector](https://pytorch.org/get-started/locally/) for Windows,
pip, and a CUDA build compatible with your RTX 5070 and NVIDIA driver. Do this
inside the virtual environment. If you already have a compatible environment,
activate that instead; no PyTorch reinstall is needed. An older CUDA build may
recognize the card yet fail to execute kernels, so the doctor runs a tensor operation.

```powershell
python -m pip install -e ".[vision,dev]"
nflcv-vision --doctor --device 0
python -m pytest -q
```

If PowerShell activation is blocked, use `.\.venv\Scripts\python.exe` in place
of `python` and `python -m nflcv.vision.app` in place of `nflcv-vision`.
The doctor checks dependencies and device execution; it does not test desktop capture.

## Watch browser playback with live data

See [the live-system guide](docs/LIVE_SYSTEM.md) for setup, event contracts,
alignment assumptions and operating limits. No browser scripts or physical camera
are required.

```powershell
nflcv-live --demo --duration 30 --output runs\demo-001.jsonl
nflcv-live --list-games
nflcv-live --espn --game-id GAME_ID_FROM_LIST --select-region --device 0 --output runs\browser-001.jsonl
```

Open the printed local dashboard URL. Real observation starts with unknown
playback mode/delay; set them in the dashboard after checking timing. The built-in
public scoreboard adapter labels its timestamps as approximate polling times.
For provider-grade timestamps, use `--events-url` or `--events-file` with the
normalized contract. Native capture setup also supports `--list-monitors` and
`--region left,top,width,height`. Ctrl+C stops a session. A PowerShell launcher
is available at `scripts/start-live.ps1`.

## Standalone perception benchmark

```powershell
nflcv-vision --source video --path "F:\nfl-vision\data\raw\test.mp4" --camera all22 --device 0
nflcv-vision --source screen --monitor 1 --camera broadcast --device 0 --output runs\screen.jsonl
```

The first run downloads pretrained `yolo11n.pt` weights through Ultralytics.
Use `--model PATH` for locally available weights. The detector follows the
[Ultralytics persistent tracking API](https://docs.ultralytics.com/modes/track/)
and explicitly selects ByteTrack. It detects COCO **people**, including officials,
coaches, and spectators; it does not identify NFL players or detect the football.

Two windows show the original and annotated frames. Press **q** to quit or **r**
to reset tracking after a cut/replay. Use a separate display for the overlay when
capturing a screen to prevent capturing the overlay itself. Capture only authorized
visible playback; protected playback may appear black. No DRM bypass is implemented.

For a bounded benchmark without windows:

```powershell
nflcv-vision --source video --path data\raw\test.mp4 --camera broadcast --device 0 --headless --max-frames 300 --output runs\broadcast.jsonl
```

Use a new output filename for each run; existing files are never overwritten.
`--device auto` selects CUDA when available, otherwise CPU; `--device cpu` allows
functional testing on other machines. Defaults: confidence 0.25, image size 960,
FP16 on CUDA. Reduce `--image-size 640` if memory or throughput is a problem.

Each JSONL row contains a frame index, source timestamp (seconds), camera mode,
segment ID, cut flag, frame dimensions, latency, throughput and person observations
with confidence, bounding boxes and nullable tracking ID. Coordinates and arrows
are in image pixels, not field yards or physical velocities. Identify a track by
**(run, segment_id, track_id)**; IDs can restart. File timestamps use frame index/FPS
and assume constant frame rate. Latency measures capture, detection and trajectory
update; displayed throughput includes preceding output/display work. Summary p50
and p95 latency includes first-frame model warmup. Files process as fast as possible,
without real-time playback pacing. JSON output is streaming; frames are not buffered.

Broadcast cut detection compares grayscale thumbnails. It can miss cuts or react
to flashes/fast camera movement. Tracking across cuts, replays and occlusions is
not solved. Both camera modes share the same engine/output; All-22 mode disables
this heuristic. Ball detection, field mapping, team/jersey recognition and temporal
transformers remain future milestones.

## Statistical baseline

```powershell
nflcv-train path\to\play_by_play.csv --output artifacts
```

Accepts nflverse-style CSV/CSV.GZ/Parquet. Predicts run/pass, yards and final game
result from pre-play features, with latest-season or complete-game holdout. Input
must include game identifiers and final score label columns (`total_home_score`,
`total_away_score`); final scores must be consistent within a game. Raw cumulative
in-game score columns must first be converted to game-final labels. See
`nflcv.predict.predict` for inference. Only load trusted joblib model bundles.

## Development and repository handoff

```powershell
python -m pip install -e ".[vision,dev]"
python -m pytest -q
python -m compileall -q src main.py
```

GitHub Actions checks Windows and Linux with synthetic video and mocked detections;
it includes localhost HTTP integration tests and does not download weights or require a GPU. Video, weights, model bundles,
virtual environments, secrets and run outputs are excluded by `.gitignore`.
Dependencies have compatibility ranges, not an exact GPU environment lock. After
validating on the GPU PC, save `python -m pip freeze > runs\gpu-environment.txt`
with your benchmark results. Review the applicable Ultralytics code/model license
before distributing or commercializing a derived application.

The public repository is [Lean-Hackman/nfl-cv-intelligence](https://github.com/Lean-Hackman/nfl-cv-intelligence).
After local updates, use the usual commit/push workflow. On the GPU PC, pull and
reinstall the editable package when entry points or dependencies change:

```powershell
git pull --ff-only
python -m pip install -e ".[vision,dev]"
```

## Learn from visible playback during a session

With the vision extra installed, use a training game you have permission to
process. Keep evaluation games out of training. Replace GAME_ID with a value
from nflcv-live --list-games. Omit --espn for visual learning without a feed.

~~~powershell
nflcv-live --select-region --game-id GAME_ID --espn --device 0 --mode live --learn runs/encoder.pt --output runs/game1.jsonl
~~~

Use a new journal filename for each run. Add --resume-learning to continue
the same checkpoint. Use --learn-device cuda:0 for GPU training if inference
has memory and latency headroom. CPU training is the default. Watch training
steps, dropped samples and masked loss on the dashboard. Stop with Ctrl+C.

The optional worker samples healthy frames in live mode up to twice per second.
Mark replays, breaks and pauses manually to stop new samples. Already queued
samples can finish. The worker keeps up to 128 resized 160×96 BGR images in RAM
plus eight pending samples. It masks random patches and trains a small convolutional
autoencoder to reconstruct their pixels. It saves model and optimizer state
after the first step, every 30 steps thereafter and on normal shutdown. Use one
writer per checkpoint. Raw frames are discarded. Old journals cannot supply pixels.
Demo checkpoints stay separate from real sessions.

This experiment learns appearance, including any graphics in the region.
It has no motion objective or player labels. Scoreboard updates remain separate.
The checkpoint is independent of YOLO and does not change live detections.
Assess transfer on held-out games before claiming football-specific gains.
