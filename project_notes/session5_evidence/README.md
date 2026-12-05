# Session 5 release verification · 2026-12-04

**Keep Compact Foreground U-Net 96 + Watershed as the production default.** The locked 128-pixel configuration improved DSB instance F1 and reduced false splits, but it increased count error on both datasets and increased DSB merges and zero-overlap misses. It also left the original dense cluster merged. Both configurations operated at similar CPU latency on this run. [Pre-run criteria](protocol.md)

## Held-out benchmark

| Dataset | Configuration | Count MAE | Exact | Mean precision | Mean recall | Mean F1 | Merges/image | Splits/image | Misses/image | CPU ms/image |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DSB 2018 | FG96 Balanced | 8.76 | 11/67 | 0.658 | 0.664 | 0.654 | 3.16 | 3.91 | 2.07 | 56.8 |
| DSB 2018 | Locked FG128 | 10.07 | 11/67 | 0.788 | 0.746 | 0.759 | 3.87 | 2.15 | 2.28 | 57.1 |
| BBBC003 | FG96 Balanced | 7.13 | 1/15 | — | — | — | — | — | — | 78.4 |
| BBBC003 | Locked FG128 | 9.87 | 1/15 | — | — | — | — | — | — | 77.1 |

The regenerated seed-42 split exactly matched the saved 536/67/67 Session 4 manifest and its disjoint membership. Every test image paired with its sample's nonempty, same-size individual masks, and all mask IDs survived composition using the repository loader's mask ordering. BBBC003 filenames and counts matched the bundled manual-count source and the 15 frozen image paths. BBBC003 supports count metrics only because the local references are embryo-level counts. The workspace has no Git metadata, so the provenance check used repository artifacts and the historical retest CSV. All 82 FG96 count records agreed with that retest on image, dataset, reference and prediction.

The benchmark uses prior luminance decoding for DSB PNGs and native TIFF arrays for BBBC003. Runtime includes preprocessing through render-layer generation with a warmed checkpoint, while the historical compact benchmark timed model inference and counting after preprocessing. The DSB instance measures use the Session 3 matching rules. The two datasets served as comparison sets in earlier model evaluations and were kept out of Session 4 selection. [Summary CSV](benchmark_summary.csv) · [Per-image signed errors and diagnostics](benchmark_per_image.csv) · [Verified input manifest](verified_inputs.csv)

## Gradio demonstrations

| Image | Reference | FG96 count / error / F1 | FG128 count / error / F1 |
|---|---:|---:|---:|
| Sparse | 11 | 11 / 0 / 0.818 | 11 / 0 / 1.000 |
| Dense touching | 87 | 43 / −44 / 0.277 | 33 / −54 / 0.283 |
| Low contrast | 12 | 50 / +38 / 0.194 | 44 / +32 / 0.250 |

Three isolated app instances ran sequentially on loopback port 7861 and closed after their checks. Gradio Client exercised actual file uploads, the Segment cells endpoint, download of the CSV and image outputs, and each registered display layer. Browser rendering and sample-gallery interaction were outside the client checks. FG96 used the production model selector. A test-only pipeline subclass supplied the independently loaded FG128 checkpoint and its locked defaults to the normal builder. Application source remained unchanged.

For all six uploads, the benchmark path on the captured RGB input reproduced probability, mask and final labels exactly. Displayed totals, positive label IDs, actual overlay draw IDs, CSV and table records, areas and centroids agreed. Reset restored each configuration's slider defaults and cleared the result and layer state. Empty input returned the upload warning without inference. The nonexistent checkpoint returned copy guidance and an empty result. Both real checkpoint hashes matched the lock after the checks. Demo pipeline latency was 25–47 ms and client latency was 387–496 ms, one observation per model and image. FG96's first demo included lazy loading, while FG128 was loaded during test instance construction. [Demo CSV with timings](demonstrations.csv) · [Settings, hashes and app checks](app_checks.json) · [Sparse layers and label maps](01_sparse/) · [Dense layers and label maps](02_dense_touching/) · [Low-contrast layers and label maps](03_low_contrast/)

## Original dense merge

The aligned crop uses x=[51,195), y=[14,125) on the same input pixels, derived from the historical region 10 footprint and its 15 majority-covered references. FG96 region 10 and FG128 region 9 each covered at least half the area of all 15 reference nuclei in a single prediction. Neither produced a zero-overlap miss or split among those 15. Across the full dense image, merges rose from 9 to 17, splits fell from 8 to 4, zero-overlap misses stayed at 4, and IoU matches fell from 18 to 17. The slight dense F1 increase reflects higher precision on fewer predictions, with lower recall. Visible annotations measure agreement with labeled nuclei. A single image and its visible contours cannot establish the count or shape of fully occluded nuclei. [Aligned contour figure](02_dense_touching/region10_aligned.png) · [Spatial audit](region10.json)

## Reproduction

Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = 'cell_seg'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:GRADIO_TEMP_DIR = Join-Path $PWD ('.pytest_cache/session5-gradio-' + [guid]::NewGuid())
.venv/Scripts/python.exe project_notes/session5_evidence/run_session5.py
.venv/Scripts/python.exe -m pytest -q --basetemp (Join-Path .pytest_cache ('session5-' + [guid]::NewGuid())) cell_seg/tests
```

All 61 tests passed. The run log includes the expected missing-file traceback from the pipeline logger, which the app handled. PowerShell's combined stream capture surfaced Python's stderr logging as NativeCommandError. [Script](run_session5.py) · [Run log](run.log) · [Test output](tests.txt)
