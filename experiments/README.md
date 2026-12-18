# Experiment register

The ordered experiments and milestone gates are in [the roadmap](../docs/ROADMAP.md).
Nothing below represents a completed GPU experiment.

| Run ID | Plan | Status | Result / artifact |
| --- | --- | --- | --- |
| E001 | Target GPU and two-camera smoke benchmark | Pending GPU PC execution | None |

For every run, copy [TEMPLATE.md](TEMPLATE.md) to a uniquely named Markdown file,
for example `E001-2026-12-18-all22-smoke.md`, then add a row here. Do not overwrite
previous results. Store local raw outputs under ignored `runs/<run-id>/`.

Current executable baseline (PowerShell; run from the repository):

```powershell
New-Item -ItemType Directory -Force runs\E001-all22
nflcv-vision --doctor --device 0
python -m pip freeze > runs\E001-all22\environment.txt
nvidia-smi
nflcv-vision --source video --path data\raw\all22.mp4 --camera all22 --device 0 --headless --max-frames 300 --output runs\E001-all22\observations.jsonl
```

Repeat with a unique directory/output and `--camera broadcast` on a broadcast
clip. Run without `--headless` separately to review overlays. Save terminal summary
and monitor GPU usage on the PC. This tests operation/speed; labeled evaluation is
required for accuracy. `--max-frames 300` caps the run and does not guarantee a clip
contains 300 frames. Dataset preparation, detector training and quality evaluators
remain to be built.
