# Session 3 reproducibility and metric definitions

Run from the repository root in PowerShell.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
$env:PYTHONPATH = 'cell_seg'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:GRADIO_TEMP_DIR = Join-Path $PWD ('.pytest_cache/session3-gradio-'+[guid]::NewGuid())
.venv/Scripts/python.exe -m pytest -q cell_seg/tests --basetemp (Join-Path .pytest_cache ('session3-'+[guid]::NewGuid()))
.venv/Scripts/python.exe project_notes/session3_evidence/run_session3.py
```

[Run metadata](run.json) records the loopback URLs, checkpoint digest, settings, split sizes, exact validation IDs and bundled sample provenance. The seed-42 repository split is applied to the full DSB 2018 stage1_train directory. The sweep uses only validation images. The sparse demonstration belongs to the repository test split. Its recorded upload is solely a demonstration and its outcome has no role in selection. Dense and low-contrast belong to the training split. No other test or external examples were run. The same validation split was used in the original calibration, so the scores here describe selection on that split.

The controlled grid crosses peak ratios 0.25, 0.40 and 0.55 with minimum seed distances 3, 5 and 7 pixels, including Balanced. The full Dense preset is a separate comparison. In this implementation Dense changes the peak ratio to 0.30 and distance to 4 pixels. Every comparison uses the same checkpoint and 96-pixel inference size, CLAHE 2.0, blur 3, threshold 0.5, kernel 1 and minimum area 10. The experiment ranks by mean per-image instance F1, then mean absolute count error, preferring Balanced in a tie on both. A replacement candidate requires a strictly higher validation F1. The minimum area was held fixed in both refinement and final filtering.

## Matching and overlap diagnostics

- One-to-one instance matching permits IoU of at least 0.5. The assignment maximizes eligible matches first and total eligible IoU second. Unmatched predictions are FP and unmatched references are FN. Both-empty scores are 1. One-sided empty scores are 0. The script checks perfect, merged, split, both-empty and one-sided empty cases before inference.
- A merge is a predicted region covering at least 50% of each of two or more reference nuclei. A split is a reference nucleus with two or more predicted regions covering at least 20% each. These thresholds also allow a missed IoU match with significant pixel coverage.
- The CSV column missed counts annotated nuclei with zero overlap with any final prediction. Under_half counts nuclei with less than 50% of their area covered by the final prediction union. Foreground coverage CSVs also measure the fraction of each reference above the original threshold and within the refined mask.
- Count error equals prediction minus reference. Validation summary precision, recall and F1 use equal image weights. The summary also gives pooled TP, FP and FN with pooled micro F1. Other summary columns are per-image means.
- Markers are connected seed components passed to watershed. The distance panels plot the actual peak pixels used to form those markers. The downstream region filter can remove individual watershed regions. Timing is a single local observation per upload. The first run on each server can include lazy model loading.

[Validation summary](validation_summary.csv) · [Per-image validation](validation_per_image.csv) · [Live demonstration metrics](demonstrations.csv) · [Tests](tests.txt)
