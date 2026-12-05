# Session 4 evidence

Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = 'cell_seg'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
.venv/Scripts/python.exe project_notes/session4_evidence/run_session4.py *> project_notes/session4_evidence/run.log
.venv/Scripts/python.exe -m pytest -q cell_seg/tests --basetemp (Join-Path .pytest_cache ('session4-'+[guid]::NewGuid())) *> project_notes/session4_evidence/tests.txt
```

[Split manifest](splits.json) records the exact 536/67/67 seed-42 DSB training, validation and test IDs, plus the 15 BBBC003 image names. The split was written before inference or fitting, and validation membership and order matched Session 3. Selection consumed only DSB validation. Demo inference ran after the lock. The sparse demo comes from DSB test, and the dense and low-contrast demos come from DSB training. Demo scores do not enter selection or serve as independent validation. No dataset-level test evaluation ran in this session.

## Comparison

The original benchmark records five CPU epochs from scratch on the same 536 DSB training images. The [training code](../../cell_seg/benchmark_local_unets.py) uses Adam at 0.002, batch size 16, BCE plus Dice, and seeds 42/43/44 for foreground 96, foreground 128 and boundary 128. All three construct targets from instance IDs with nearest-neighbor resizing at 128. The 96 variant subsequently resizes image tensors by area and its binary targets by nearest neighbor. The boundary-target checkpoint is a single-output model trained on foreground with a one-sided contact boundary removed. These settings come from code and the benchmark report. The checkpoints store model weights and input size, with no embedded seeds or training history. Different initialization seeds and the 96 resampling path limit causal attribution to resolution or target alone. Session 4 strictly loaded each artifact with the shared CompactUNet architecture and verified its recorded input size.

Matched configurations share the Session 3 watershed parameters and threshold 0.50. Calibrated configurations use the [original count-MAE calibration](../../cell_seg/outputs/local_unet_calibration.json). Calibrated watershed configurations combine the saved model-specific threshold with Session 3's watershed settings. All inference uses whole-image resizing and native-size watershed, with no tiling. The 160 experiment warm-starts from Foreground 128 to address foreground loss observed in Session 3. It tests a combined resolution and fine-tuning change, with one run at seed 45 and fixed postprocessing.

The [Session 3 scoring definitions](../session3_evidence/README.md#matching-and-overlap-diagnostics) apply unchanged, including one-to-one matching at IoU ≥ 0.5. Selection requires higher mean per-image F1 than the tuned 96 baseline, with count MAE as the tiebreaker between new candidates. Timing uses a warmed CPU model and measures one uncached pipeline call per image including visualization. Model loading, image decoding, matching and the separate marker diagnostic are outside the timed interval. Validation timings are local single-run observations.

## Artifacts

- [Saved-checkpoint comparison before fitting](saved_checkpoint_summary.csv), [full validation comparison](validation_summary.csv), and [per-image validation metrics](validation_per_image.csv)
- [Session 5 lock, checkpoint references and hashes, settings and device](lock.json)
- [Training settings and compute budget](training.json), [experimental checkpoint](unet_foreground_160_experimental.pth), and [evaluation and epoch log](run.log)
- [Demonstration metrics](demonstrations.csv), overlays and measurement CSVs for [sparse](01_sparse/), [dense touching](02_dense_touching/), and [low contrast](03_low_contrast/)
- [Existing test results](tests.txt) and [report paragraph](report.md)

## Verification

The 96 Balanced and tuned configurations reproduced Session 3's per-image F1, predicted count, merge, split, miss and marker values exactly on all 67 validation images. Recorded runs used the Intel Core i5-13450HX CPU with four PyTorch threads and one OpenCV thread. The evaluator checked image and label alignment and integer source labels, and checked that nearest-neighbor resizing preserved membership in the original set of label IDs. Downsampling can still remove tiny instances. Result checks covered probability range and dtype, mask values and dtype, label dtype, common native shape, consecutive IDs, and agreement between measured areas and label pixel counts. All 61 existing tests passed.

The split manifest SHA-256 is `711c06ed63d53e8949f62b96f21bfbba90cb2c7ac4859fa7306fbad467961606`. The two saved 128-pixel artifacts strictly loaded. Foreground 128 has SHA-256 `24ebbe0c1ea5c23b2994e86dda073f5495fc23e5f24d99747cefd332943a74ec`. Boundary 128 has SHA-256 `9b17fe013d60eae854fdec7a73cc4f7fa3c91bca7ca77a020e84939400e1cf06`.

On the 14 validation images with at least 75 annotated nuclei, the matched Foreground 128 checkpoint increased mean F1 from 0.553 to 0.728 versus tuned Foreground 96, lowered count MAE from 20.71 to 17.07, and reduced mean merges from 10.00 to 9.21. Across all 67 images its mean merges were 3.40 versus 3.39. With the same threshold and watershed, Boundary 128 lowered mean merges to 2.61 and missed nuclei to 1.06, with lower mean F1 (0.628), higher MAE (15.19), and a mean signed count error of -10.81. Its best F1 across the three tested settings was 0.635.
