# Compact Foreground U-Net 96 integration prompts

Run each prompt in a separate Codex session with this repository open. Start the second session after the first has completed its checks and saved the handoff notes. The existing trained checkpoint is used in both sessions.

## Session 1 — Integrate the trained model

```text
Work in the currently open Microscopic Cell Image — Adhesion Segmentation & Automatic Counting repository. Implement Compact Foreground U-Net 96 + Watershed as the model used by the normal Gradio app. Reuse the already-trained checkpoint. This task covers implementation and focused checks. Session 2 will handle end-to-end verification.

Read first
- Read any applicable AGENTS.md instructions, then understanding.md, codex.md, and the final-selection section of AI_model_benchmark_results.md.
- Read cell_seg/benchmark_local_unets.py, cell_seg/outputs/local_unet_calibration.json, cell_seg/config.py, cell_seg/app.py, and cell_seg/core/{pipeline,unet_model,preprocess,postprocess,watershed,analysis}.py.
- Inspect portable/build_portable.ps1 and the pipeline tests to see how checkpoint paths and existing callers are wired.
- Confirm that cell_seg/outputs/unet_foreground_96.pth exists and contains the CompactUNet weights and input_size=96. Check the actual calibration JSON before using its values.

Skills
- This is a local Python, PyTorch, and Gradio task. Use repository guidance and the existing Python environment. No named skill is required in the current repository. Recheck if the source or applicable AGENTS.md indicates otherwise.

Procedure
1. Move the reusable CompactUNet architecture and probability prediction into a runtime module. Have benchmark and runtime code share that implementation so the checkpoint architecture and inference stay aligned. Keep training and dataset dependencies out of the app's model-loading path.
2. Load an explicitly named Compact checkpoint with torch.load using weights_only=True and an appropriate map_location. Make a separate runtime copy of the benchmark artifact under cell_seg/weights and keep the original artifact available for reproducibility. Use evaluation mode and preserve the existing device selection where supported. Validate the checkpoint structure and input size with a clear error.
3. Match the benchmark inference path. Apply existing grayscale preprocessing, resize to 96 × 96 using INTER_AREA, scale grayscale values to [0, 1], run the model and sigmoid, then resize the probability map back to the processed image shape with INTER_LINEAR. Preserve float32 probabilities. Feed them to the existing refinement, watershed, analysis and display code. Preserve the last-result probability cache and existing result shape and label ID contracts.
4. Wire the Gradio entry point to the Compact checkpoint and its validation-selected settings. At the time this prompt was written, these were clip=2.0, blur_k=3, thresh=0.5, kernel=1, peak_ratio=0.4, min_dist=5 and min_area=10. Update the default preset, slider ranges and reset behavior as needed so users actually receive those settings. Preserve the existing ResNet-34 training and benchmark entry points and explicit legacy checkpoint use. Check any portable launcher or build paths that depend on the old checkpoint name and update the path if required for the existing package build workflow.
5. Preserve upload, layer viewer, numbered overlay, area statistics and CSV export behavior. Keep the existing trained weights and benchmark result CSVs available. Avoid unrelated UI redesign and retraining.

Completion and checks
- Use .venv/Scripts/python.exe if available. Run python -m pytest -q cell_seg/tests with that interpreter. Add a focused regression check if existing tests miss the new model-loading path.
- Run the Compact checkpoint through the app's normal pipeline entry point with a bundled sample. Compare resized probabilities and final count against the reference Compact benchmark path on the same input with the same parameters. Verify output shapes and data types, and check that label IDs agree with cell records. Verify that a missing checkpoint gives an actionable error.
- Save a dated Session 1 entry in project_notes/compact_unet_integration.md with files changed, checkpoint source and runtime path, parameter values, commands, actual results and anything still pending. Include meaningful implementation decisions for the report.
- Stop after implementation, focused checks and the handoff note. Report any blocker and which checks remain. Leave browser-level and broader model-result verification for Session 2.
```

## Session 2 — Verify the app and save report evidence

```text
Work in the currently open Microscopic Cell Image — Adhesion Segmentation & Automatic Counting repository. Verify that the Gradio app uses the trained Compact Foreground U-Net 96 + Watershed model end to end. Save measured results for the project report. Use the existing checkpoint and the same calibrated defaults as Session 1.

Read first
- Read any applicable AGENTS.md instructions, project_notes/compact_unet_integration.md, understanding.md, codex.md, and the final-selection section of AI_model_benchmark_results.md.
- Read the actual app entry point, runtime Compact model module, pipeline, config, and tests identified in the Session 1 handoff. Inspect the checkpoint, calibration JSON and any known issues before testing.
- Read cell_seg/samples/README.md and inspect cell_seg/samples/gt/. Use the annotations to calculate reference counts and ensure they match the sample filenames. The expected counts are 11 for sparse, 87 for dense touching and 12 for low contrast. Verify these against the label files.

Skills
- This is a local Python, PyTorch and Gradio verification task. No named skill is required in the current repository. Use available browser or Gradio client tools when appropriate, and record which method was used.

Procedure
1. Run the existing tests. Start the Gradio app on loopback with the project interpreter. Exercise its real upload/sample and Segment cells path, preferably through the browser or a local Gradio client. Record port, model name, checkpoint and effective settings. Use a uniquely named local test server if the default port is busy.
2. Run the sparse, dense-touching and low-contrast samples through the app with identical defaults. For each, record the reference count, predicted count, signed error (prediction minus reference), absolute error and runtime. These are demonstration images. For held-out performance, cite the previously recorded DSB 2018 and BBBC003 benchmark and identify which results are from this session.
3. Verify that the displayed total equals the number of CSV rows, overlay IDs match the final label IDs, and CSV area and coordinates agree with the label map. Check that the selected display layers load, and compare the app's count against the Compact benchmark pipeline using the same decoded input and parameters. If measuring instance F1, use one-to-one matches at IoU 0.5 and report the matching rule.
4. Verify reset restores calibrated defaults and clears the result. Check the empty input and missing-checkpoint behavior without deleting or overwriting the real checkpoint. Inspect the dense sample for merged or missed nuclei and record what the evidence shows. Fix in-scope integration bugs and rerun affected checks. Keep the model and parameters fixed while measuring the sample results.
5. Save a dated Session 2 entry in project_notes/compact_unet_integration.md. Include a per-image result table, commands, test status, links to any saved CSVs or screenshots, limitations, and report-ready wording. Do not copy earlier benchmark numbers into the new sample results table. If browser testing is unavailable, exercise the app callback via a local client or other supported entry point and explicitly record the verification limit.

Completion and stop condition
- Finish when the normal app path has been exercised, the sample predictions and measurement checks are documented, and all in-scope fixes have been retested. Stop the test server started for this session.
- Report the saved notes and actual results, including any checks blocked by the environment. Avoid publishing or packaging the app in this session unless separately requested.
```
