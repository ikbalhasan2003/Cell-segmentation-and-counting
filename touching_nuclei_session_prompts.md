# Touching-nuclei improvement prompts

Paste one complete block into each new session, in order. These sessions follow the completed Compact U-Net integration and app verification.

## Session 3 — Diagnose merges and tune watershed

```text
Work in the currently open Microscopic Cell Image Adhesion Segmentation and Automatic Counting repository. Diagnose the Compact Foreground U-Net 96 + Watershed app on touching nuclei and find out whether watershed tuning helps. The previous Gradio run counted 43 on the dense sample with 87 annotated nuclei. Region 10 covered at least half the area of 15 annotated nuclei. Reproduce this as a baseline and verify the counts from the label files.

Read first
- Read applicable AGENTS.md files, understanding.md, codex.md, project_notes/compact_unet_integration.md (especially Session 2 and its evidence), and the final-selection section of AI_model_benchmark_results.md.
- Read cell_seg/app.py, cell_seg/config.py, cell_seg/core/compact_unet.py, cell_seg/core/pipeline.py, cell_seg/core/preprocess.py, cell_seg/core/postprocess.py, cell_seg/core/watershed.py, cell_seg/benchmark_local_unets.py, and relevant tests in cell_seg/tests.
- Inspect cell_seg/outputs/local_unet_calibration.json, cell_seg/weights/unet_foreground_96.pth, cell_seg/samples/README.md, and cell_seg/samples/gt/. Inspect repository dataset and split definitions before selecting tuning images.

Skills and tools
- No named skill is required. Use the project Python interpreter, PyTorch, existing evaluation code where suitable, and gradio_client or the browser to exercise the running local app. Use standard Python plotting or existing visualization utilities for report images.

Procedure
1. Run the existing tests. Start an isolated loopback Gradio instance, record its URL, checkpoint hash, device, and effective settings, and run all three sample uploads through Segment cells with Balanced defaults. Verify reference counts from unique positive label IDs (expected 11, 87, and 12). Save true and predicted labels, overlays, settings, counts, and timings. Use a unique pytest --basetemp under the workspace if necessary.
2. On the dense image, inspect the probability map, binary mask before watershed, distance map, seed locations, and final labels. Use aligned crops and reference outlines to document whether nuclei in the region-10 cluster already share a foreground component, whether that component has too few seeds, and where annotations lack foreground coverage. Inspect the other samples for failure modes as well.
3. Keep the checkpoint, input size, preprocessing, threshold, and mask refinement fixed for the controlled sweep. Compare the full built-in Dense preset as a separate run and record all its settings. In the controlled sweep, vary peak ratio and minimum seed distance over a small, documented grid. If testing minimum area, isolate its effect in a separate comparison. Use the repository's DSB validation split to choose a candidate. Keep the DSB test split and external BBBC003 data out of tuning. Treat the three bundled samples as demonstrations, and check their provenance before describing any result as independent.
4. Compute instance precision, recall and F1 using one-to-one matching of prediction and reference at IoU >= 0.5. Maximize the number of eligible matches, then total IoU among ties. Record signed and absolute count errors, merges, splits and missed nuclei. Define and save the overlap rules for these diagnostics separately from the F1 matching rule. Verify the evaluator on perfect, merged, split, and empty cases. Compare whether extra seeds improve identification or mainly introduce false splits. Recheck any selected settings through the live app using the same decoded inputs and verify that result counts agree with the evaluation pipeline and CSV row counts.

Evidence and stop
- Append a dated Session 3 entry to project_notes/compact_unet_integration.md. Save linked artifacts under project_notes/session3_evidence/, including reproducible commands or scripts, seed and split information, effective settings, per-image CSVs or a metrics table, aligned diagnostic crops, test status, limitations, and a report-ready paragraph.
- Stop after reproducing the baseline, documenting the failure modes, and selecting a validation-supported watershed candidate or recording why none improved the result. Leave app defaults and the original checkpoint in place. Close only servers you started. Summarize actual findings and hand off the candidate and evidence paths for Session 4.
```

## Session 4 — Evaluate higher resolution and boundary targets

```text
Work in the currently open Microscopic Cell Image Adhesion Segmentation and Automatic Counting repository. Determine whether a higher-resolution or boundary-aware Compact U-Net improves separation of touching nuclei beyond watershed tuning. Use the Session 3 evidence as a handoff. Keep all experimental candidates separate from the current Compact Foreground U-Net 96 production checkpoint and Gradio defaults.

Read first
- Read applicable AGENTS.md files, understanding.md, codex.md, project_notes/compact_unet_integration.md (Sessions 1-3), project_notes/session3_evidence/, AI_model_benchmark_results.md, and AI_model_selection_procedure.md.
- Read cell_seg/benchmark_local_unets.py, cell_seg/core/compact_unet.py, cell_seg/core/pipeline.py, cell_seg/core/watershed.py, cell_seg/config.py, the training code used by the benchmark, and relevant tests. Inspect available checkpoints, calibration JSON and data split definitions. The benchmark already describes Foreground U-Net 128 and Boundary-target U-Net 128. Verify which artifacts exist locally and how they were trained.

Skills and tools
- No named skill is required. Use the project interpreter, existing PyTorch training and inference code, and the Session 3 evaluator. Use only locally available datasets for this session. Measure runtime on the available hardware and record the device.

Procedure
1. Freeze the existing training, validation and test image lists before experimentation. Use only training data for fitting and DSB validation for model and parameter selection. Preserve original instance IDs through label preprocessing. Check that image and mask dimensions align and that transforms preserve discrete instance labels. Reproduce the Session 3 baseline on validation, including the selected watershed-only candidate if there is one.
2. Evaluate the saved Foreground 128 and Boundary-target 128 checkpoints first if usable. Load each checkpoint strictly with its documented architecture and input size. Compare Foreground 96 with Foreground 128 to test increased resolution and Foreground 128 with Boundary-target 128 to test the target change. Record differences in checkpoint provenance and training so the comparison can be interpreted correctly.
3. If suitable checkpoint artifacts are missing or the existing comparisons leave a concrete failure unaddressed, run one bounded, reproducible training experiment using existing training code where possible. Choose the experiment based on Session 3 evidence, such as a higher-resolution foreground model if small nuclei disappear, or a boundary or center target if foreground survives but touching nuclei lack distinct seeds. For tiled inference, verify overlap handling and seams before evaluating it. Record the compute budget, seed, training settings, and checkpoint hash. Save new checkpoints to separate experimental paths.
4. Compare the candidates on the same validation images with the Session 3 metrics and matching rule, including instance F1, count MAE, merge, split and miss diagnostics, and runtime. Show per-image results on the three bundled demos with overlays. Keep both held-out datasets sealed during candidate selection. Confirm shape and dtype contracts, label and measurement consistency, and rerun the relevant existing tests.

Evidence and stop
- Append a dated Session 4 entry to project_notes/compact_unet_integration.md. Save linked comparison tables, per-image metrics, checkpoints or checkpoint references, calibration settings, training logs if applicable, commands, split identifiers, example overlays, test outcomes, and a report-ready paragraph under project_notes/session4_evidence/.
- Stop after locking a candidate and its parameters for Session 5, or after documenting that the baseline remains preferred. State the validation results and tradeoffs behind the decision and record any blocked experiments. Leave the live app and its default checkpoint in place. Close only servers you started.
```

## Session 5 — Verify the locked candidate and save final report evidence

```text
Work in the currently open Microscopic Cell Image Adhesion Segmentation and Automatic Counting repository. Compare the locked Session 4 candidate with the current Compact Foreground U-Net 96 + Watershed baseline on the held-out benchmark and through Gradio. Use the baseline if Session 4 found no candidate worth advancing. This session is for verification and a release recommendation. Keep the production default unchanged pending the user's decision.

Read first
- Read applicable AGENTS.md files, understanding.md, codex.md, project_notes/compact_unet_integration.md (Sessions 1-4), project_notes/session3_evidence/, project_notes/session4_evidence/, the final-selection section of AI_model_benchmark_results.md, and AI_model_selection_procedure.md.
- Read cell_seg/app.py, cell_seg/config.py, cell_seg/core/pipeline.py, cell_seg/core/compact_unet.py, cell_seg/core/watershed.py, cell_seg/benchmark_local_unets.py, the Session 3 evaluator, and relevant tests. Verify the locked checkpoint hashes, effective settings, and dataset manifests.

Skills and tools
- No named skill is required. Use the project interpreter, existing benchmark and metric code, and the browser or gradio_client on loopback. Use standard plotting tools for report figures.

Procedure
1. Before evaluating, record the candidate, parameters, metric definitions, seed and split, regression criteria, and which direction constitutes improvement. Use the existing DSB 2018 test split and BBBC003 external comparison. Verify image/annotation pairing, checked-in split provenance, and annotation support before metric computation. Run both baseline and candidate on identical inputs. Report dataset sizes, count MAE, exact counts, and per-image signed errors. Compute instance precision, recall, F1, and merge/split/miss diagnostics where instance labels support them, using the Session 3 matching rules. Mark unavailable metrics and explain any differences from prior benchmark protocols. Keep settings locked even if the held-out results are disappointing.
2. Launch isolated local Gradio instances or use an explicit test configuration that selects each checkpoint and its locked settings through the normal app builder. Use the actual upload and Segment cells route on the sparse, dense-touching, and low-contrast demo images. If a candidate requires new runtime wiring, keep it opt-in and verify baseline behavior. Record method, port, checkpoint, device, effective settings, predicted and reference counts, errors, and timing. Save overlays and intermediate layers. If browser testing is unavailable, state what the local client exercised.
3. Verify that app and benchmark results agree for identical decoded input and settings. Check the displayed total, positive final label IDs, overlay IDs, CSV rows, pixel areas, centroids, and available display layers. Verify reset restores the configured instance's defaults and clears the result. Test empty input and a deliberately nonexistent checkpoint path without disturbing the real checkpoints. Run the full existing test suite and rerun any affected checks after integration fixes.
4. Compare dense contours and reference labels around the original merge in region 10 using spatial coordinates to locate the cluster across different runs. Report whether separation improved and whether misses or false splits increased. Recommend keeping the baseline or adopting the candidate using measured accuracy, failure modes, and runtime. State the limits of visible annotations when nuclei are physically occluded.

Evidence and stop
- Append a dated Session 5 entry to project_notes/compact_unet_integration.md. Link the benchmark and demo results separately, along with per-image CSVs, aligned overlays, label maps, reproducible commands, test status, checkpoint hashes, and the report-ready recommendation in project_notes/session5_evidence/.
- Stop when the locked comparison and app checks are complete or the precise environment or data blockers are documented. Close only the test servers you started. Report the actual results and saved paths. Leave deployment, packaging, and any production default change for a separately authorized session.
```
