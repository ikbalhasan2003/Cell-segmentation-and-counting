# Compact Foreground U-Net 96 integration

## Session 1 — 2026-12-04

The normal Gradio app uses Compact Foreground U-Net 96 followed by the existing watershed and measurement stages. The runtime checkpoint is a byte-for-byte copy of `cell_seg/outputs/unet_foreground_96.pth` at `cell_seg/weights/unet_foreground_96.pth`. Both files have SHA-256 `0ebc9a70655fa653b18e53325766d67bdf4aeaec6a3538d64efbdada50f4b662`. The source checkpoint contains 72 state entries and integer `input_size=96`.

The Balanced preset and Reset use the values confirmed in `cell_seg/outputs/local_unet_calibration.json`. They are `clip=2.0`, `blur_k=3`, `thresh=0.5`, `kernel=1`, `peak_ratio=0.4`, `min_dist=5`, and `min_area=10`. The existing slider ranges and steps already support those values. The dense preset now uses a peak distance of 4 px so it still allows more closely spaced seeds than Balanced.

### Changes

- `cell_seg/core/compact_unet.py` shares CompactUNet and probability prediction with `cell_seg/benchmark_local_unets.py`. The loader checks checkpoint metadata, loads state tensors strictly with `weights_only=True` and CPU mapping, then moves the model to the pipeline-selected device and sets evaluation mode. The shared prediction path uses area interpolation to 96 × 96, scales grayscale to [0, 1], applies sigmoid, and bilinearly resizes float32 probabilities to the processed dimensions.
- `cell_seg/core/pipeline.py` selects Compact by the explicit checkpoint filename. ResNet-34 remains available for existing callers and remains the default for bare pipeline construction. `cell_seg/core/unet_model.py` imports the ResNet dependency only when building that model. The pipeline continues to cache the last probability map and uses the existing refinement, watershed, measurement, and display stages.
- `cell_seg/config.py` defines the Compact checkpoint path and calibrated parameters. `cell_seg/app.py` uses both, updates the model description, and reuses the existing preset and Reset callbacks. `portable/build_portable.ps1` checks for the same checkpoint and uses the calibrated settings in its bundled smoke test.
- `.gitignore` allows the small runtime checkpoint to be tracked. `cell_seg/tests/test_pipeline.py` covers real-checkpoint parity, output contracts, cache reuse, missing-file guidance, and input-size validation.

### Verification

- Ran `.venv/Scripts/python.exe -m pytest -q cell_seg/tests`. The default pytest temp directory gave two fixture permission errors. Reran with `.venv/Scripts/python.exe -m pytest -q --basetemp $cellSegTestTemp cell_seg/tests`, using a unique directory under `.pytest_cache`. All 61 tests passed. Albumentations emitted one version-check timeout warning.
- Ran an inline script with `PYTHONPATH=cell_seg` using `.venv/Scripts/python.exe -`. It built Gradio Blocks, checked every Balanced slider value against its range and step, compared app defaults with the JSON, and ran `CellCountingPipeline.run` on the benchmark-loaded bundled `01_sparse.png`. On CPU, the runtime and original benchmark formula produced identical 256 × 256 probability maps with maximum absolute difference 0.0. Both counted 11 cells. The probability, mask, and label arrays were float32, uint8, and int32. Label IDs 1–11 agreed with the cell records.
- Checked source and runtime checkpoint hashes using PowerShell `Get-FileHash`. Parsed `portable/build_portable.ps1` with PowerShell's `Parser.ParseFile` with zero syntax errors.

Browser interaction, broader model-result verification, GPU execution, and a full portable package build were outside the focused checks. No retraining was performed.

## Session 2 — 2026-12-04

Verified Compact Foreground U-Net 96 + Watershed through the Gradio upload and **Segment cells** endpoints on CPU. The normal app builder served on loopback at port 7860, and a second app instance served the missing-checkpoint check at port 7861. Both servers were closed after testing. The runtime checkpoint was [unet_foreground_96.pth](../cell_seg/weights/unet_foreground_96.pth), with input size 96, 72 state entries, and SHA-256 `0ebc9a70655fa653b18e53325766d67bdf4aeaec6a3538d64efbdada50f4b662`. The benchmark copy had the same hash. The effective Balanced defaults matched [the calibration JSON](../cell_seg/outputs/local_unet_calibration.json) for all three runs. Values were `clip=2.0`, `blur_k=3`, `thresh=0.5`, `kernel=1`, `peak_ratio=0.4`, `min_dist=5`, and `min_area=10`.

### Annotated demonstrations

Reference counts are the number of distinct positive IDs in each bundled label PNG. The IDs were consecutive from 1 through the expected count and agreed with the sample README. Signed error is prediction minus reference. Pipeline time covers preprocessing through rendering the result layers and includes lazy model loading for the first image. Client time covers the upload, Gradio request, callback, and output downloads. Each timing is one observation.

| Bundled image | Reference | Predicted | Signed error | Absolute error | Pipeline (s) | Client (s) | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| 01_sparse.png | 11 | 11 | 0 | 0 | 0.043 | 0.684 | [CSV](session2_evidence/01_sparse_cells.csv), [numbered overlay](session2_evidence/01_sparse_overlay.png) |
| 02_dense_touching.png | 87 | 43 | −44 | 44 | 0.042 | 0.414 | [CSV](session2_evidence/02_dense_touching_cells.csv), [numbered overlay](session2_evidence/02_dense_touching_overlay.png), [predicted labels](session2_evidence/02_dense_touching_labels.png) |
| 03_low_contrast.png | 12 | 50 | +38 | 38 | 0.057 | 0.461 | [CSV](session2_evidence/03_low_contrast_cells.csv), [numbered overlay](session2_evidence/03_low_contrast_overlay.png) |

### Integration checks

- The total in the returned summary HTML matched the CSV and measurement table row counts on each run. CSV IDs and the IDs passed to the actual overlay drawing calls matched the positive final label IDs. Per-cell pixel area, two-decimal centroid coordinates, and bounding boxes with exclusive upper bounds were recomputed from the label maps and matched every CSV row.
- The returned overlay, original, probability, mask, and distance images decoded successfully, and every layer selection returned pixels identical to the corresponding runtime layer. The benchmark pipeline used the same Gradio-decoded RGB input and calibrated parameters. Its count matched on all three images, and the maximum absolute probability difference was 0.0 for each image.
- After applying the Dense preset, Reset returned the Balanced preset, calibrated slider values, initial layer, empty summary and outputs, and cleared the layer state. Segment cells with an empty input returned the upload-or-sample warning without calling the pipeline. An isolated app built with a nonexistent path ending in the Compact filename returned checkpoint copy guidance and an empty result. The real runtime checkpoint hash was rechecked after both servers closed.
- The dense overlap check found **nine** predicted regions that each covered at least half the area of two or more annotated nuclei. Predicted region 10 met this criterion for 15 nuclei. **Four** annotated nuclei had zero overlap with any final prediction, and **20** had less than half their area covered by the union of final predictions, including those four. These are area-coverage diagnostics. Instance F1 was not measured. [Raw measurements](session2_evidence/measurements.json)

### Commands and limits

Ran from the repository root with the project virtual environment. The local verification script used `app.build_ui().launch(...)` and `gradio_client.Client.predict` on the endpoints registered by the app. A wrapper timed the actual pipeline and recorded its inputs, outputs, and overlay drawing IDs.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.venv/Scripts/python.exe -m pytest -q --basetemp (Join-Path .pytest_cache ('session2-'+[guid]::NewGuid())) cell_seg/tests
Get-FileHash cell_seg/weights/unet_foreground_96.pth,cell_seg/outputs/unet_foreground_96.pth
$env:PYTHONPATH = 'cell_seg'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:GRADIO_TEMP_DIR = (Join-Path $PWD '.pytest_cache/session2_gradio')
.venv/Scripts/python.exe .pytest_cache/session2_verify.py
```

All **61 tests passed**. The client verified uploads, callback routing, downloadable files, layer selection, and reset. Browser rendering and sample-gallery clicks were untested. Saved overlays are app-generated image files. No integration code changes were needed.

### Report-ready wording

With the calibrated Balanced settings, the Gradio app counted 11, 43, and 50 nuclei in the sparse, dense-touching, and low-contrast demonstrations, whose annotated counts were 11, 87, and 12. The dense example showed both merged detections and nuclei with no overlap with the final predictions. These bundled demonstrations illustrate app behavior on individual images. The previously recorded final-selection retest reported mean absolute count error of **8.76** and **11 exact counts on 67 held-out DSB 2018 images**, plus mean absolute count error of **7.13** and **1 exact count on 15 external BBBC003 images**. Those dataset benchmarks predate Session 2. [Final selection and benchmark table](../AI_model_benchmark_results.md#final-selection-after-retest)

## Initial touching-nuclei result and improvement plan — 2026-12-04

The initial Gradio screenshot supplied by the user showed the Compact Foreground U-Net 96 + Watershed app on `02_dense_touching.png` with the Balanced preset. The app detected **43 regions** against **87 annotated nuclei**, giving a signed count error of **−44** and an absolute error of **44**. The screenshot showed a probability threshold of 0.50, minimum region area of 10 px², watershed peak ratio of 0.40, and minimum peak distance of 5 px. The detected region areas ranged from 11 to 7,411 px², with a mean of 758.4 px² and a median of 495.0 px².

The numbered overlay showed several nuclei outlined together as region 10. Comparison against the annotations found that this region covered at least half the area of 15 reference nuclei. Four reference nuclei had no overlap with any final prediction. This dense demonstration motivated testing both the watershed separation and the model's foreground predictions. [Saved baseline overlay](session2_evidence/02_dense_touching_overlay.png) · [Predicted labels](session2_evidence/02_dense_touching_labels.png) · [Per-region CSV](session2_evidence/02_dense_touching_cells.csv) · [Recorded measurements](session2_evidence/measurements.json)

### Report draft

> In the initial dense-image demonstration, Compact Foreground U-Net 96 followed by watershed detected 43 regions for 87 annotated nuclei. The numbered overlay showed that several touching nuclei were merged into a single region. One predicted region covered at least half the area of 15 annotated nuclei, and four annotated nuclei had no overlap with the final predictions. This result motivated a three-stage improvement plan. First, I would inspect the probability map, foreground mask, and watershed seeds and test watershed settings against the baseline. Second, I would compare higher-resolution foreground and boundary-target models on the same validation images. Third, I would evaluate the selected configuration on held-out data and through the Gradio app, measuring count error, instance F1, merges, splits, missed nuclei, and runtime.

**Figure caption.** Initial Gradio segmentation of the dense-touching demonstration with the Balanced preset. The overlay shows 43 predicted regions for 87 annotated nuclei. Label 10 is a merged cluster.

Sessions 3–5 are planned at the time of this entry. Add their measured outcomes to the report after execution. The baseline figure above uses the saved app overlay as repository evidence for the result shown in the user-supplied screenshot. [Improvement session prompts](../touching_nuclei_session_prompts.md)

## Session 3 — 2026-12-04

The CPU Gradio app reproduced counts of **11, 43 and 50**, against **11, 87 and 12** distinct positive reference IDs. The two isolated runs used http://127.0.0.1:7861/ and both servers closed. The runtime checkpoint SHA-256 was `0ebc9a70655fa653b18e53325766d67bdf4aeaec6a3538d64efbdada50f4b662`, verified again after the runs. All 61 existing tests passed. For each of nine live uploads, the CSV IDs, reported count, and evaluation label IDs agreed, and evaluation on the captured RGB input reproduced the probability, mask, and label arrays exactly. [Run metadata](session3_evidence/run.json) · [Test output](session3_evidence/tests.txt) · [Per-upload metrics and timings](session3_evidence/demonstrations.csv)

### Foreground and instance failures

- **Dense.** Balanced region 10 covered at least half the area of 15 annotations. All 15 already shared foreground component 6, which covered 59.5–100% of each nucleus and had just two watershed markers, yielding final labels 10 and 18. Across the image, nine regions met the merge criterion, eight reference nuclei met the split criterion, and 20 references had less than half their area in the refined foreground. Four nuclei (IDs 10, 63, 66, 84) with zero pixels above threshold and zero refined foreground. A seed change can redistribute existing foreground in component 6. The four fully absent nuclei require a change upstream of watershed. The Dense preset added six markers and six final predictions, and kept the same 18 IoU matches. Its split count rose from 8 to 13. [Aligned region 10 crop](session3_evidence/02_dense_touching/region10.png) · [Full diagnostic](session3_evidence/02_dense_touching/full.png) · [Foreground coverage by annotation](session3_evidence/02_dense_touching/foreground_coverage.csv)
- **Sparse.** The count was exact but only 9 of 11 objects matched at IoU 0.5. Every reference had at least half-area prediction coverage, with zero merges and splits under the overlap rules. [Aligned diagnostic](session3_evidence/01_sparse/full.png)
- **Low contrast.** All 12 references had at least half-area prediction coverage, but only six matched at IoU 0.5. Balanced produced 44 unmatched predictions, two merge events and three split events. Dense added eight predictions without adding a match. [Aligned diagnostic](session3_evidence/03_low_contrast/full.png)

### Validation and Session 4 handoff

The nine-point seed grid and separate built-in Dense comparison were evaluated on the 67-image seed-42 DSB validation split. Selection used mean per-image instance F1. The candidate is **peak ratio 0.55 and minimum seed distance 7 px**, with CLAHE 2.0, blur 3, threshold 0.5, kernel 1, and minimum area 10. Its mean F1 was **0.67855**, up from **0.65260** for Balanced. It reduced pooled false positives from 1,227 to 981 and mean splits per image from 3.49 to 2.10. Pooled matches rose from 1,674 to 1,678. Mean absolute count error rose from **8.36 to 9.37** and mean signed error moved from −0.99 to −4.60. Ratio 0.40 at 7 px scored **0.67855** when rounded to five decimal places, trailing the selected ratio by 0.000004, with lower MAE (8.96). The grid supports examining 7 px in Session 4, with weak evidence for the exact ratio. [Ranked validation metrics](session3_evidence/validation_summary.csv) · [Per-image validation metrics](session3_evidence/validation_per_image.csv)

The full Dense preset averaged 46.85 markers versus 43.33 for Balanced, increased mean splits from 3.49 to 4.82, and lowered F1 to 0.62295. All three 3 px settings increased splits and lowered F1 further. The selected candidate produced live counts of 11, 39 and 35. Dense-touching F1 fell from 0.277 to 0.254 and low-contrast F1 rose from 0.194 to 0.298. App defaults and the checkpoint were preserved. The dense and low-contrast samples belong to DSB training, and the sparse sample belongs to DSB test. These three uploads served as demonstrations only. Validation was previously used for calibration, so an independent evaluation of the candidate remains open. [Commands, overlap rules, and artifact index](session3_evidence/README.md) · [Reproduction script](session3_evidence/run_session3.py)

### Report-ready paragraph

The Compact Foreground U-Net 96 with Balanced watershed detected 43 of 87 annotated nuclei by total count in the dense demonstration, with 18 one-to-one matches at IoU ≥ 0.5. One region covered at least half the area of 15 annotated nuclei within a foreground component that received two watershed markers. Four other nuclei had no pixels above the foreground threshold. Increasing marker density with the Dense preset moved the count to 49 while keeping the same number of matches and increasing splits. On 67 DSB validation images, a peak ratio of 0.55 and 7 px minimum seed distance increased mean instance F1 from 0.653 to 0.679, mostly through fewer false positives, while mean absolute count error increased from 8.36 to 9.37. The candidate worsened the dense demonstration, so the validation gain does not establish improved performance on heavily touching nuclei.

## 2026-12-04 — Session 4. Higher resolution and boundary targets

**Session 5 lock.** Saved Compact Foreground U-Net 128 with input size 128, CLAHE clip 2.0, blur 3, threshold 0.50, kernel 1, peak ratio 0.55, minimum seed distance 7 px, and minimum area 10 px². The frozen DSB validation split matched Session 3 and both 96-pixel configurations reproduced its per-image metrics. Both held-out datasets were sealed during selection. The bundled sparse example, which belongs to DSB test, was scored only after the lock. The production checkpoint hash and Gradio defaults were preserved. No server was started. [Lock and hashes](session4_evidence/lock.json) · [Frozen image lists](session4_evidence/splits.json) · [Reproduction and provenance](session4_evidence/README.md)

| Validation configuration | Mean F1 | Count MAE | Merges/image | Splits/image | Zero-overlap misses/image | Mean CPU ms |
|---|---:|---:|---:|---:|---:|---:|
| Foreground 96 Balanced | 0.653 | 8.36 | 2.90 | 3.49 | 2.10 | 45.2 |
| Foreground 96 tuned watershed | 0.679 | 9.37 | 3.39 | 2.10 | 2.10 | 46.1 |
| **Foreground 128, matched settings** | **0.748** | 7.82 | 3.40 | 2.22 | 2.09 | 48.1 |
| Boundary 128, matched settings | 0.628 | 15.19 | 2.61 | 1.78 | 1.06 | 47.7 |
| Foreground 160 fine-tune, matched settings | 0.737 | 7.55 | 4.10 | 2.54 | 0.61 | 46.6 |

The locked model had the highest mean instance F1. With the saved 0.35 threshold and original watershed it attained lower count MAE (7.31) with lower F1 (0.717) and more splits (3.88 per image). The 160-pixel warm-start experiment completed two CPU epochs and 68 updates at seed 45. It addressed missed foreground but increased merges over both the tuned baseline and the locked candidate. Both saved 128 checkpoints and the bounded training run were usable, with no blocked experiments. Checkpoints differ in initialization and, for the 160 fine-tune, training budget, so this is a comparison of trained configurations. [All nine configurations](session4_evidence/validation_summary.csv) · [Validation per image](session4_evidence/validation_per_image.csv) · [Training settings](session4_evidence/training.json) · [Run log](session4_evidence/run.log)

| Bundled example | Reference | Tuned 96 count / F1 | Locked 128 count / F1 | Locked overlay |
|---|---:|---:|---:|---|
| Sparse | 11 | 11 / 0.818 | 11 / 1.000 | [Sparse overlay](session4_evidence/01_sparse/FG128_matched.png) |
| Dense touching | 87 | 39 / 0.254 | 33 / 0.283 | [Dense overlay](session4_evidence/02_dense_touching/FG128_matched.png) |
| Low contrast | 12 | 35 / 0.298 | 44 / 0.250 | [Low-contrast overlay](session4_evidence/03_low_contrast/FG128_matched.png) |

The dense example had more IoU matches (17 versus 16), more merges (17 versus 10), and the same four zero-overlap misses. Foreground 160 reduced the dense example's zero-overlap misses to zero, with 17 merges. All shape, dtype, label and area checks passed, as did all 61 existing tests. [Demo metrics](session4_evidence/demonstrations.csv) · [Test output](session4_evidence/tests.txt) · [Report paragraph](session4_evidence/report.md)

## Session 5 — 2026-12-04

**Release recommendation.** Keep Compact Foreground U-Net 96 + Watershed. The locked FG128 candidate raised mean DSB instance F1 from 0.654 to 0.759, but raised count MAE from 8.76 to 10.07 on 67 DSB images and from 7.13 to 9.87 on 15 BBBC003 images. Exact counts stayed at 11 and 1 respectively. DSB splits declined while merges and zero-overlap misses increased. Mean DSB CPU pipeline time was 56.8 ms for FG96 and 57.1 ms for FG128. [Report and reproduction commands](session5_evidence/README.md) · [Benchmark summary](session5_evidence/benchmark_summary.csv) · [Per-image counts and diagnostics](session5_evidence/benchmark_per_image.csv) · [Input manifest](session5_evidence/verified_inputs.csv)

Gradio returned FG96 counts of 11, 43 and 50 and FG128 counts of 11, 33 and 44, against references of 11, 87 and 12. The original dense cluster remained merged across all 15 spatially matched reference nuclei. The loopback client passed parity, export, layer, reset, empty-input and missing-checkpoint checks. All 61 existing tests passed. The production default stayed FG96. [Demo results](session5_evidence/demonstrations.csv) · [Effective settings and checkpoint hashes](session5_evidence/app_checks.json) · [Aligned figure](session5_evidence/02_dense_touching/region10_aligned.png) · [Demo overlays, label maps and per-cell CSVs](session5_evidence/README.md#gradio-demonstrations) · [Test output](session5_evidence/tests.txt)
