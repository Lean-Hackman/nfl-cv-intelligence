# Training and development roadmap

Status: standalone perception and concurrent live runtime implemented; target GPU
and real-footage validation pending.
This is the working plan. `arc.md` and `arccv.md` are reference proposals.
Targets below are proposed acceptance criteria, not measured results. Freeze
numerical quality targets after the first labeled baseline and before tuning.

## Intended live system

The production input is authorized game playback visible in a browser on the GPU
PC, captured from the desktop or a selected playback region. No physical camera
is required. “All-22” and “broadcast” describe the source viewing angle, not capture
hardware. Local video files are reproducible development and evaluation fixtures.

The objective is continuous observation: browser pixels → visual observations,
while an independent structured-data adapter receives live game updates. A
synchronization layer associates both streams with game, period, clock, play and
observation time before an incremental state engine updates football context and
predictions. Each update must use only evidence available at that moment.

Browser video and data feeds can have different delays. Record source event time
when provided, local arrival time, frame capture time and alignment confidence.
Do not join streams by wall-clock arrival alone. Handle delayed/corrected events,
replays, paused playback, advertisements, missing data and cuts explicitly. Show
unknown/stale state when alignment is uncertain. Browser playback is the primary
live workflow; file benchmarks are a supporting development tool.

Current implementation supports full-display and selected-region native capture,
independent JSONL/HTTP ingestion, a best-effort public scoreboard adapter, manual
delay alignment, incremental context, dashboard and state replay. Browser playback
control, automatic clock/replay recognition and learned fusion are not implemented.
See [the live-system guide](LIVE_SYSTEM.md) for exact contracts and limitations.

### Immediate live-integration track

- Implemented and tested locally: region selection, timestamped event schema,
  provider adapters, corrections, manually calibrated alignment, bounded workers,
  local dashboard, session recording and deterministic state replay.
- Next on the GPU PC: validate visible browser capture and CUDA inference; confirm
  real feed updates and delay against visible transitions; run an extended session
  including pauses, replays, advertisements and unavailable sources.
- Still a later capability: automatic scoreboard/clock reading, automatic playback
  phase recognition, native playback actions and learned vision/data fusion.

This track proceeds alongside dataset and perception work. It does not wait for
a transformer. A live milestone requires both streams operating together on the
target PC with measured alignment and latency; a synthetic demo does not close it.

## Milestones

| Stage | Deliverable | Evidence required to advance | Status |
| --- | --- | --- | --- |
| M0 / v0.1 | Reliable acquisition, detection and temporary tracking | CUDA doctor succeeds; video and permitted screen capture work; complete bounded runs on both camera types; reproducible timing and reviewed overlays | Implemented, validation pending |
| L1 / live integration | Browser observation plus structured live data and incremental state | Provider configured; timestamp/correction handling; tested stream alignment; bounded queues; extended live session and replay verification | Runtime implemented; target-PC session pending |
| M1 / v0.2a | Dataset and evaluation harness | Versioned annotations, game-disjoint splits, label audit, measured pretrained baseline by camera type and player size | Planned |
| M2 / v0.2b | Football-specific detector and stable tracks | Fine-tuned model improves held-out player detection over pretrained baseline; tracking evaluated separately; latency/VRAM budget met; ball measured separately | Planned |
| M3 / v0.3 | Field coordinates and trajectories | Calibration tested against held-out landmarks; camera motion handled or invalid mapping flagged; position error in yards reported | Planned |
| M4 / v0.4 | Team and player identity | Team/jersey accuracy and identity association measured on unseen games; uncertainty and unknown identity supported | Planned |
| M5 / v0.5 | Temporal football understanding | Simple temporal baseline first; richer model beats it on held-out games with uncertainty and error analysis | Planned |
| M6 | Visual contribution to prediction | Situation-only vs vision-only vs fused models on identical eligible examples and chronological splits; improvement replicated | Planned |

A milestone closes with a recorded experiment, artifacts, failure review and an
explicit decision. A functioning demo or 22 person boxes does not establish accuracy.
Do not schedule transformer training before tracks and sequence labels are usable.

## First work cycle: establish the baseline

1. On the GPU PC, clone and run `nflcv-vision --doctor --device 0`. Save commit,
   Python/package versions, GPU/driver details and available VRAM.
2. Collect authorized short clips: at least three All-22 and three broadcast
   clips from multiple games. Include distant players, sidelines, motion, zoom,
   occlusion, cuts and replays. These are smoke-test assets, not a sufficient
   training set. Preserve source FPS, resolution and provenance in a manifest.
3. Run E001 on each clip. Review original and annotated views; record failures
   with timestamps. Start with a provisional 15 processing FPS target at image
   size 960; confirm the actual desired playback rate before freezing the budget.
4. Annotate a pilot of roughly 200–500 diverse frames across multiple games,
   plus short contiguous sequences for tracking. Audit at least 10% of labels.
   Reserve complete games for validation and test before selecting frames.
5. Build the evaluation harness, then run E002–E003. Lock the baseline report,
   dataset split, metrics and acceptance targets before model fine-tuning.

The pilot estimates annotation effort and failure patterns; expand it based on
learning curves and coverage. Never promise generalization from this sample size.

## Ordered experiment queue

| ID | Question and controlled change | Measurements | Decision |
| --- | --- | --- | --- |
| E001 | Does the current pipeline work on the GPU PC for both camera types? | Capture correctness, frames completed, p50/p95 latency, throughput, peak VRAM, overlay review | Fix runtime faults before tuning |
| E002 | What is the pretrained quality/speed tradeoff? Compare YOLO11n vs YOLO11s at 640 and 960 on identical clips | Person baseline recall/precision and player-coverage recall at declared IoU; tiny/distant-player slices; latency and VRAM | Pick the smallest model meeting the frozen quality/speed budget |
| E003 | Do cut resets and ByteTrack settings improve continuity? Change one setting per run | IDF1/HOTA or an explicitly documented evaluator; ID switches, fragments, cut false/miss rate | Retain settings only with measured benefit; report cuts separately |
| E004 | Does football-specific fine-tuning improve player detection? Compare frozen pretrained baseline against fine-tuned selected detector | Player precision/recall, AP50 and AP50:95, per-class errors, camera and size slices | Advance only with held-out gains and acceptable runtime |
| E005 | Does targeted data expansion fix the largest error category? Add difficult distant/occluded players; hold training budget constant | Same metrics as E004 plus learning curves and class coverage | Prefer data gains before increasing model size |
| E006 | Can the football be localized reliably? Separate ball-labeling and detector/resolution experiment | Ball recall/AP, visibility buckets, false positives per frame, runtime | Keep ball optional until useful; unseen is not ball absence |
| E007 | Are reconstructed positions trustworthy? Calibrate landmarks and account for camera motion | Landmark and player-foot position error in yards; invalid mapping rate | Export field coordinates only where validated |
| E008 | Can team/jersey evidence support identity? Train classifiers with unknown/occluded outcomes | Per-team/jersey accuracy, coverage, association errors, cross-cut identity accuracy | Preserve unknowns instead of forcing identity |
| E009 | Do trajectories support one labeled football task? Start with formation/play-type labels and a simple pooled-feature or recurrent baseline | Macro-F1, confusion matrix, calibration; task-specific temporal splits | Train a transformer only after a stable baseline and sufficient data |
| E010 | Does vision add predictive value? Compare situation-only, vision-only and fused variants | Log loss/Brier/calibration for classification; MAE for yards; game-level uncertainty | Claim benefit only on locked, chronologically held-out games |

E002 needs a mapping from generic person detections to football labels; report
person accuracy and player coverage separately. Do not present COCO person scores
as football-player classification. E003 onward requires evaluation/training code
that has not yet been implemented. This queue is not an executable training suite.

## Training protocol

- Split by game, never by neighboring frames or overlapping play windows. Keep
  alternate camera angles and replays of the same game in the same partition.
  Use chronological held-out games/seasons when dataset size permits. Small
  datasets use game-group validation and explicitly limited claims.
- Track source rights/provenance, game/play IDs, camera type, shot boundaries,
  annotation version and split. Label players, officials and other people using
  a written policy; mark ambiguous/occluded instances. Track IDs are shot-local.
- Use validation for model selection; inspect the locked test set only for a
  planned milestone report. Keep preprocessing and temporal features restricted
  to information available at the prediction cutoff (e.g. pre-snap).
- Fine-tune one model at a time on the GPU. Start with a small batch and increase
  only after measuring peak memory. Record image size, batch, optimizer, learning
  rate, epochs, augmentations, seed and checkpoint selection. Use validation-based
  stopping. Replicate finalists with three seeds when feasible.
- For pretrained vs fine-tuned comparisons, hold clips, labels, inference settings
  and hardware fixed. Change one variable per experiment before larger searches.
- Separate warmup from steady-state timing. Current CLI summary includes warmup;
  record that limitation and derive steady-state metrics from per-frame output.
  Measure capture/display cost separately from model-only speed when needed.
- Save weights, environment, configuration, metrics and example failures outside
  Git. Commit small summaries and immutable artifact references/checksums. No
  copyrighted footage or large checkpoints should enter the repository.

## Progress review

After each work cycle, update the experiment register and milestone status with
measured evidence. Record the largest failure category, the next single change,
and whether the result was accepted, rejected or inconclusive. Revisit numeric
quality/speed targets only with a recorded reason; do not move targets to fit a run.
