# Codex guide

Read [understanding.md](understanding.md) for the architecture and [project_notes/README.md](project_notes/README.md) for course context. Use the implementation for current behavior and the notes for historical decisions. This file is a reference for future sessions.

## Commands

Run these commands from the repository root in an environment with the project dependencies. The recorded development setup and portable package use Python 3.11. See `cell_seg/requirements-lock.txt` for the recorded versions and `portable/requirements-portable.txt` for the Windows bundle.

```powershell
python -m pip install -r cell_seg/requirements.txt
python cell_seg/app.py
python -m pytest -q cell_seg/tests
```

The app binds to loopback and lets Gradio pick a free port, starting at 7860. Full inference needs compatible weights at `cell_seg/weights/unet_cells.pth`. The app and scripts use imports such as `from config import Params`, so use the script entry points above or put `cell_seg/` on the Python path for programmatic calls.

```powershell
python cell_seg/training/train.py --data "D:/path/to/stage1_train"
python cell_seg/tuning.py --data "D:/path/to/stage1_train"
python cell_seg/ablation.py
```

Training initializes its encoder with ImageNet weights and can need download access on the first run. For a small training smoke run, add `--epochs 1 --limit 8 --workers 0 --out <temporary-checkpoint-path>` to avoid overwriting the default checkpoint. Training still updates the history and evaluation artifacts under `cell_seg/outputs/`.

The portable Windows builder requires network access, the checkpoint, and a destination that does not exist yet. It assembles embedded Python 3.11, CPU PyTorch, app code, weights, and samples, then exercises the bundled samples. Pass `-Zip` when an archive is required. The packaged entry point is `Start Cell Segmentation.bat`. See [portable/HOW_TO_RUN.txt](portable/HOW_TO_RUN.txt).

## Where to make changes

| Change | Start here | Verify |
|---|---|---|
| Dashboard, presets, or export | `cell_seg/app.py`, `core/analysis.py` | Both run buttons, layer switching, reset, empty and error states, matching CSV IDs |
| Default parameters | `cell_seg/config.py`, `app.py` | Presets and reset values, ablation baseline, training and inference preprocessing alignment |
| Foreground or instance segmentation | `cell_seg/core/` | Mask values, label IDs, empty masks, touching objects, minimum-area boundaries, cache behavior |
| Model architecture or preprocessing | `core/unet_model.py`, `core/preprocess.py`, `training/dataset.py`, `training/train.py` | Checkpoint compatibility, normalization, odd-sized images and device behavior |
| Tuning or reported scores | `tuning.py`, `ablation.py`, `utils/metrics.py` | Validation-based parameter selection, held-out test reporting, foreground versus instance metrics |
| Windows distribution | `portable/` | CPU sample smoke test, launcher, bundled weights and dependencies |

## Verification notes

- Tests cover preprocessing, postprocessing, watershed, measurements, visualization, metrics, and orchestration. Pipeline tests stub the U-Net for deterministic runs and also check the missing-checkpoint path. Run affected tests, then use a trained checkpoint and the three samples for end-to-end inference changes.
- Preserve the shared model builder and normalization across training and inference. Keep downstream-only controls out of the probability-cache key and include any new setting that changes inference inputs.
- Preserve the ID mapping across labels, overlay, table, and export. Use the raw mask for foreground overlap and the final labels for object matching. Pay attention to processed pixel units when verifying large images.
- Runtime files such as checkpoints, logs, CSVs, experiment output, datasets, and portable ZIPs are local artifacts. The snapshot reviewed here exposes no Git metadata, and the current shell's Python command could not launch, so the recorded historical pass count was not independently verified.
