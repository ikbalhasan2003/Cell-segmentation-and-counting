# Cell Segmentation UI Upgrade Session Prompts

Copy one complete `text` block into a new session with this repository open. Run the eight sessions in order. Each session reads the latest code and records its handoff in `project_notes/ui_upgrade_progress.md`, which Session 1 creates. The [UI plan](project_notes/ui_upgrade_plan.md) describes the full workflow.

## Session 1 – Three tabs and image sources

```text
Implement Step 1 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. The app is the local Gradio application launched through cell_seg/app.py.
The new workflow will be Input → preview → Allow → Output, with completed runs available in History.
This session establishes the tabs and image selection.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, Note.md, cell_seg/app.py,
  cell_seg/config.py, and cell_seg/samples/README.md. Inspect cell_seg/requirements-lock.txt and
  portable/requirements-portable.txt. If project_notes/ui_upgrade_progress.md already exists, read it
  before editing.

Skill and tools
- No named skill is required for this Gradio work. Check the installed Gradio version and the portable
  pin. Use the corresponding Gradio source or official docs for tabs, state, dropdowns, and events. Use
  the project Python interpreter and the local browser for the UI checks.

Procedure
1. Establish the baseline by tracing the current upload and sample events, run callback, presets, theme,
   and Reset. Keep the existing app entry point, model, and inference defaults.
2. Change the top-level navigation to exactly Input, Output, and History, with Input selected initially.
   Move the current image and settings controls into Input. Keep the existing result behavior usable
   inside Output during this step. Session 2 will introduce the review and confirmation flow.
3. Add a source dropdown with Upload an image, Select an image from the history, and Select an image
   from the samples. Default to upload. Show the controls for the selected source. Reuse the bundled
   sample list and route selected images through a common loader that preserves the current supported
   inputs. Keep the source name and full-resolution image available for a future report and History,
   alongside the decoded input used for inference.
4. Put the active source and selection in per-session state. Clear stale selections when the user
   changes sources. Reset returns to upload, clears the active image and displayed run, and restores
   Balanced defaults. Give History an honest empty state and wire the source-selection UI so Session 7
   can supply real saved images.

Verification and completion
- Launch the normal app with the project interpreter. Check tab order and initial state, upload a
  supported image, select a bundled sample, switch sources, and exercise Reset. Check the History empty
  state, missing or invalid input, and that two browser sessions have independent selections. Confirm
  the current segmentation route still works for upload and sample. If a browser or interpreter check is
  blocked, record the exact blocker and the checks that did run.

Report and stop
- Create or append a dated Session 1 entry in project_notes/ui_upgrade_progress.md. Record changed files
  and symbols, the source/state contract, version and commands, observed test results, open issues, and
  a short report-ready summary. Link any useful screenshot based on a bundled sample.
- Stop after the tab shell, image sources, and reset behavior work. Hand off the relevant callbacks and
  state fields to Session 2. The segmentation preview, pen corrections, exports, and persistence belong
  to later sessions.
```

## Session 2 – Segmentation preview parameters and zoom

```text
Implement Step 2 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. Build on Session 1’s three tabs and image selection. Segmentation Cell
creates a draft in Input, and Allow confirms the draft and opens Output. Use the existing Compact U-Net
and watershed pipeline.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, and the Session 1 entry
  in project_notes/ui_upgrade_progress.md. Read cell_seg/app.py, cell_seg/config.py,
  cell_seg/core/pipeline.py, cell_seg/utils/visualize.py, and cell_seg/tests/test_pipeline.py. Check the
  Gradio versions in the project environment and portable requirements.

Skill and tools
- No named skill is required. Use the version-matched Gradio docs or source for component visibility,
  state, events, and tab selection. Use the project interpreter, existing pipeline tests, and a local
  browser. Use the bundled sparse and dense-touching samples with the actual checkpoint when available.

Procedure
1. Split draft generation from final result publication. On the first Segmentation Cell click, run the
   pipeline with the existing Balanced settings and keep the result, input identity, and applied
   parameter values in that browser session. Reveal the numbered segmentation overlay in Input on the
   same page. Hide the parameter panel before a successful draft, and show it after one is ready.
2. Keep the existing presets, sliders, validation, and custom preset behavior. Wire Segment with these
   settings to refresh the draft. If the user changes settings and immediately clicks Allow, process
   those values before publication. Reuse the pipeline’s probability cache for downstream-only parameter
   changes. Render the draft with the existing numbered overlay.
3. Add Zoom in, Zoom out, and Fit. Keep display transforms separate from the processed image geometry so
   Session 3 can place pen marks accurately. Clear the draft and zoom state on Reset or image change,
   and guard against an older in-flight response restoring a cleared draft.
4. Enable Allow only for a valid current draft. On confirmation, open Output and use the existing final
   viewer, histogram, measurement table, and CSV behavior. A preview or parameter refresh produces no
   final report or saved CSV. Keep useful missing-image, failed-run, and zero-cell review messages.

Verification and completion
- Run python -m pytest -q cell_seg/tests/test_pipeline.py with the project interpreter. In the browser,
  verify the controls are hidden before the first run, the numbered preview appears in Input, all zoom
  controls work, and Output is populated only on Allow. Compare explicit refresh with direct
  confirmation after a parameter edit. Check Reset, a source change, a failed run, and the handling of
  an older response after the selection changes. Inspect the test output path to verify previews did not
  write a CSV.

Report and stop
- Append a dated Session 2 entry to project_notes/ui_upgrade_progress.md with changed files and
  callbacks, the draft state and coordinate contract, commands, actual results, unresolved checks, and a
  short report-ready summary. Save any useful screenshots with a bundled sample.
- Stop after draft review and unedited confirmation work. Hand Session 3 the preview component, image
  dimensions, parameter refresh path, and Allow callback. Pen editing and new exports belong to later
  sessions.
```

## Session 3 – Pen corrections for touching cells

```text
Implement Step 3 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. Add a pen to the Input preview so a user can mark a missed boundary
between touching cells. Apply the marks when the user clicks Allow and publish the corrected result
through the existing Output flow.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, and the Session 2 handoff
  in project_notes/ui_upgrade_progress.md. Read cell_seg/app.py, cell_seg/config.py,
  cell_seg/core/pipeline.py, cell_seg/core/watershed.py, cell_seg/core/analysis.py, and
  cell_seg/utils/visualize.py. Inspect cell_seg/tests/conftest.py, test_watershed.py, test_pipeline.py,
  and the Gradio development and portable requirements. Read cell_seg/samples/README.md for the
  dense-touching sample.

Skill and tools
- No named skill is required. Check the local and portable Gradio versions. Start with the
  version-matched Gradio ImageEditor, which exposes image layers, and verify its coordinate behavior.
  Use existing SciPy, scikit-image, and OpenCV code where suitable. Test browser interactions separately
  from segmentation math.

Procedure
1. Add a one-click Pen control, one high-contrast color, and a way to undo or clear a stroke. Show the
   marks on a transparent layer over the segmented preview. Read the marks from that layer, using the
   processed label map as the coordinate reference. Keep zoom, pan, fit, and browser resizing consistent
   with this mapping. Clear strokes when the draft is discarded and retain strokes across parameter
   refreshes for the same source.
2. Apply pending parameters before processing marks. Use a valid line crossing a merged region as a
   boundary guide for a local watershed split. Derive guidance from the foreground on each side and
   limit the correction to the marked region. Preserve a correct split that the revised settings already
   produced. For a line that cannot split the region or would create a fragment below the minimum area,
   show a specific review message and let the user revise the mark. Allow confirmation with no marks.
3. Turn the corrected instance labels into the final result through CellAnalyzer and the existing
   visualization path. Keep final labels, numbered contours, count, areas, and CSV rows consistent. Keep
   the existing checkpoint and the default pipeline path for callers without edits.

Verification and completion
- Run the existing watershed, pipeline, analysis, and visualization tests. Verify an intentionally
  merged pair becomes two labels after a valid cut. Cover a short or misplaced stroke, a too-small
  fragment, a boundary already split by changed settings, undo or clear, and no edits. Check that
  unmarked cells retain their geometry. Confirm drawing and label coordinates at multiple zoom levels,
  including on an image the pipeline downsizes. Use the bundled dense-touching sample for a browser
  demonstration. Report the observed effect on the targeted region.

Report and stop
- Append a dated Session 3 entry to project_notes/ui_upgrade_progress.md with the algorithm and editor
  behavior, changed files, commands and results, a reproducible merged-pair case, optional before/after
  evidence, limitations, and a report-ready summary. Identify the final label and result handoff for
  Session 4.
- Stop after Allow applies and measures a valid correction, and invalid marks return to review. Leave
  output formatting, new downloads, and History to their scheduled sessions.
```

## Session 4 – Final Output and shared measurements

```text
Implement Step 4 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. Render Output from the confirmed result and make its measurements
reusable by the future ZIP, PDF, and History. The Image selector, preview tools, and parameters belong
to Input.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, and Session 2 and 3
  entries in project_notes/ui_upgrade_progress.md. Read cell_seg/app.py, cell_seg/config.py,
  cell_seg/core/pipeline.py, cell_seg/core/analysis.py, cell_seg/utils/visualize.py, and
  cell_seg/tests/test_analysis.py. Read the finalized-result path introduced by Session 3.

Skill and tools
- No named skill is required. Use the current Gradio viewer/table components, CellAnalyzer, pandas CSV
  generation, and the existing Matplotlib chart. Use the project interpreter and local browser. Check
  component behavior against the portable Gradio pin when changing APIs.

Procedure
1. Consolidate the values produced at confirmation into one result that can supply the viewer, report,
   and History. Carry the confirmed labels and cells, source image information, final parameters, a
   stable run ID, the time-zone-aware confirmation time, and warnings. Keep this compatible with the
   earlier draft and pen flow. Generate a fresh identity for a new run and keep the same identity when
   retrying the same confirmation.
2. Reuse CellAnalyzer for count, mean, median, standard deviation, histogram, and CSV. Reuse the current
   min–max range convention and derive minimum, maximum, and sum from existing per-cell areas. Keep all
   displays and CSV fields tied to the same final cell IDs and measurements. Label area as processed px²
   and show the pipeline’s downscaling notice when applicable. For zero cells, show count and area sum
   zero, an empty histogram, and unavailable min, max, and range.
3. On Allow, select Output and show the numbered segmentation by default. Keep the existing diagnostic
   views, cell-area histogram, per-cell table, and CSV download. Display the raw input image through
   Input and keep the source available for History and the PDF. Make the final result read-only in
   Output.

Verification and completion
- Run python -m pytest -q cell_seg/tests/test_analysis.py cell_seg/tests/test_visualize.py with the
  project interpreter. Test a known set of final areas and a zero-cell result. Compare displayed count
  and all statistics with the confirmed cell rows. Check ID and count agreement across labels, overlay,
  table, and CSV after a manual split. Check the downscaling notice, that Output appears on Allow, and
  that Reset clears the active result. Preserve the existing CSV header and area convention.

Report and stop
- Append a dated Session 4 entry to project_notes/ui_upgrade_progress.md. Record changed files, where to
  obtain the confirmed result and source image, field names and units, empty-result behavior,
  verification commands and results, and a report-ready summary. Include a small verified measurement
  example if useful.
- Stop after the shared result and Output pass their checks. Hand Session 5 the run ID, final label
  array, stable cell ID mapping, and CSV data path. ZIP, PDF, and SQLite are later steps.
```

## Session 5 – Per-cell mask gallery and ZIP download

```text
Implement Step 5 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. Add the Output mask gallery and ZIP download for confirmed runs. Create a
reusable ZIP artifact that the History tab can also serve in Session 7.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, and the Session 4 handoff
  in project_notes/ui_upgrade_progress.md. Read cell_seg/app.py, cell_seg/config.py,
  cell_seg/core/analysis.py, and any finalization code added by earlier sessions. Inspect a few PNGs in
  datasets/dsb2018/stage1_train/0a7d30b252359a10fd298b638b90cb9ada3acced4e0c0e5a3692013f432ee4e9/masks
  to verify their shape and one-cell-per-file layout.

Skill and tools
- No named skill is required. Use NumPy with the project’s existing PNG encoder, Python zipfile, and
  Gradio’s file/download controls. Use the project interpreter and inspect decoded PNGs and ZIP entries
  directly. The masks come from the confirmed segmentation labels.

Procedure
1. For each confirmed CellInfo.id, extract exactly that instance from the final label map. Write a
   lossless binary PNG at the full processed image size, using black for background and white for the
   selected cell. Name files consistently, for example cell_0001_area_128px2.png. Show each cell number
   and area below its preview in the Output gallery. Keep captions outside the mask pixels.
2. Write one ZIP containing cells.csv and a masks/ directory. Reuse the established per-cell CSV data
   and headers. For a zero-cell run, include a header-only CSV and an empty masks/ directory. Avoid
   holding all full-size masks in memory together for dense images. Use bounded previews as needed to
   keep the gallery responsive.
3. Use an app-owned per-run directory keyed by the stable run ID from Session 4. Stage and finish the
   archive before exposing its download path, so a failed ZIP write can be retried. Add Download ZIP to
   confirmed Output and make the complete file path available to the later History integration. Keep the
   standalone CSV download from the current Output.

Verification and completion
- Inspect a ZIP from a confirmed demo run and a zero-cell run. Read the CSV, decode every PNG for a
  small test run, and verify image dimensions, binary values, IDs, count, and foreground pixel areas.
  The number of masks and CSV rows must agree with Output, including after a pen correction. Test that
  the ZIP opens from the Output button, a preview produces no ZIP, and a failed write cannot expose a
  partial archive. Check the gallery captions against the filenames and CSV.

Report and stop
- Append a dated Session 5 entry to project_notes/ui_upgrade_progress.md with changed files, the archive
  structure and filename convention, where future sessions find the ZIP, observed test results and
  commands, and a report-ready summary. Save a compact artifact listing or a verified public-sample
  example if useful.
- Stop after the confirmed Output ZIP and mask gallery are verified. Hand the run directory and artifact
  lifecycle to Session 6. History retrieval is part of Session 7.
```

## Session 6 – Automatic PDF report

```text
Implement Step 6 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. Generate a PDF automatically on successful Allow using a reusable backend
report layout. The completed PDF must be available from Output and reusable in History.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, and the Session 4 and 5
  handoffs in project_notes/ui_upgrade_progress.md. Read cell_seg/app.py, cell_seg/core/analysis.py,
  cell_seg/config.py, and the confirmed result and artifact code added earlier. Inspect
  cell_seg/requirements-lock.txt and portable/requirements-portable.txt for Matplotlib and image
  dependencies.

Skill and tools
- No named skill is required. Use the existing Matplotlib dependency for a backend PDF layout and the
  current cell-area histogram. Use the version-matched Matplotlib PDF docs as needed. Verify using a
  local PDF viewer and an available local text extractor if useful.

Procedure
1. Build a reusable report layout that reads the confirmed run and uses the original microscopy image at
   its correct aspect ratio, the segmentation date and time with a time zone, the cell-area histogram,
   cells detected, mean area, median area, standard deviation, area range, minimum, maximum, and total
   area. Reuse the shared values, units, and empty-result convention from Session 4. Include the
   downscaling note where applicable. Keep the per-cell mask images out of the report.
2. Keep the layout readable at its intended page size for both portrait and landscape images. Use the
   existing histogram data and labels. Keep plotted axes and summary text readable. Use the one
   confirmation timestamp from the run record.
3. Generate one PDF in the run’s artifact directory during Allow, following the ZIP’s completed-file
   publication pattern. Bind Download PDF to that completed file. A failed PDF write surfaces an
   actionable error and allows retry for the same run. Expose the PDF path with the ZIP path for Session
   7.

Verification and completion
- Confirm a normal result and inspect the downloaded PDF. Check the original image, histogram, timestamp
  and zone, and all eight summary fields against Output. Test a zero-cell run and a downscaled source,
  and check layout with both image orientations. Verify the report is generated on confirmation, can be
  downloaded again without regenerating or changing its timestamp, and contains no per-cell masks.
  Exercise a generation failure and retry if feasible.

Report and stop
- Append a dated Session 6 entry to project_notes/ui_upgrade_progress.md with changed files, report
  fields and layout, PDF location or retrieval contract, commands, observed checks, and a short
  report-ready summary. Link a PDF made from a bundled sample if useful.
- Stop after automatic generation and download work in Output. Hand Session 7 the full run metadata and
  completed ZIP/PDF paths. SQLite and the History UI belong to Session 7.
```

## Session 7 – Persistent History and reuse as input

```text
Implement Step 7 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. Save completed segmentation runs locally, display all requested History
fields, and allow a saved source image to start a new draft in Input.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, and the Session 1 and
  Session 4–6 handoffs in project_notes/ui_upgrade_progress.md. Read cell_seg/app.py,
  cell_seg/config.py, the source-selection code, and the confirmed run and artifact code from earlier
  sessions. Read portable/build_portable.ps1 and portable/requirements-portable.txt for offline
  packaging assumptions.

Skill and tools
- No named skill is required. Use Python sqlite3 and the existing Gradio component stack. Check
  version-matched Gradio docs or source for table actions, popups, and downloads. Use an isolated test
  output directory, a local browser, and SQLite queries for verification.

Procedure
1. Add a local SQLite index opened or initialized on launch or first use. Associate each stable run ID
   with an assigned serial number, confirmation timestamp, source information, finalized parameters,
   shared summary values, and paths to the source image, thumbnail, ZIP and PDF. Store these files under
   the app-owned run directory so they survive a restart and are available without network access. Keep
   old standalone CSVs on disk. Structured History starts with confirmed runs from this workflow.
2. Persist a History record once confirmation and required files succeed. Use a unique constraint or
   equivalent guard so repeated Allow clicks or a retry reuse the same run. Keep failed or incomplete
   runs out of the table. Use the same timestamp and statistics as the confirmed Output and PDF.
3. Show newest first with all 13 columns in this order. Number, Image, Time & Date, Cells detected, Mean
   area, Median area, Std. deviation, Area range, Cell size min, Cell size max, Cell size sum, Download
   ZIP, Download PDF. Number is the run serial. Image is a clickable thumbnail that opens a
   full-resolution view of that run’s original image in a popup. Serve the stored ZIP and PDF for the
   selected row. Use a browser-compatible full-resolution view for a source format the browser cannot
   display directly.
4. Populate Select an image from the history on Input from the saved runs. Selecting an entry loads its
   original as a fresh draft source, and later confirmation creates a new run. Clear the active
   selection and draft on Reset while keeping completed History available. Handle empty History and
   unavailable files with useful messages.

Verification and completion
- Test an empty database, at least two confirmed runs, a zero-cell run, a preview without confirmation,
  a failed finalization and retry, and duplicate Allow clicks. Verify one row per completed run, sort
  order, serial/count distinction, all column values, thumbnails, the full-resolution popup, and both
  downloads on the intended row. Restart the app and reopen the same files. Reuse a History image,
  verify it matches the stored source, and confirm the new run gets its own serial. Compare row
  statistics, timestamp, and download contents against Output and PDF.

Report and stop
- Append a dated Session 7 entry to project_notes/ui_upgrade_progress.md with changed files, schema and
  storage paths, retry behavior, restart and reanalysis evidence, commands and results, and a
  report-ready summary. Use the bundled samples for shareable evidence.
- Stop after persistent History and source reuse work through the normal app. Hand Session 8 the test
  paths, known limitations, and artifact locations for end-to-end verification.
```

## Session 8 – End to end verification and report evidence

```text
Perform Step 8 of the UI upgrade in the current Microscopic Cell Image Adhesion Segmentation and
Automatic Counting repository. Verify the complete user workflow through the regular Gradio launcher and
the offline Windows portable package. Fix in-scope defects found during verification and rerun their
affected checks.

Files to read
- Read applicable AGENTS.md files, codex.md, project_notes/ui_upgrade_plan.md, and all entries in
  project_notes/ui_upgrade_progress.md. Read cell_seg/app.py, the changed pipeline, editor, export and
  History code, and the relevant tests under cell_seg/tests. Read cell_seg/samples/README.md,
  portable/build_portable.ps1, portable/requirements-portable.txt, portable/HOW_TO_RUN.txt, and
  portable/Start Cell Segmentation.bat. Check the actual interpreter, dependencies, and checkpoint used
  by each launch path.

Skill and tools
- No named skill is required. Use the project interpreter, pytest, a local browser, and the Windows
  portable launcher. Use Python ZIP, image, and SQLite inspection and a local PDF viewer to check
  generated artifacts. A programmatic Gradio client can verify backend events alongside browser checks
  for layout, drawing, zoom, and popups.

Procedure
1. Run python -m pytest -q cell_seg/tests with the project interpreter and record the actual counts.
   Start an isolated instance through the normal launcher. Use the bundled sparse, dense-touching, and
   low-contrast samples. Test upload, samples, history reuse, invalid input, Reset, hidden parameters
   before preview, pending parameter changes, zoom and pen alignment on regular and downscaled images,
   and confirmation with and without edits. Verify a known merged region splits as expected. Test a
   zero-cell result, a save failure and retry, and repeated confirmation.
2. For verified runs, compare displayed count with the positive final label IDs, CSV rows, and mask
   count. Decode the PNGs and check their areas against the matching CSV entries. Check the PDF image,
   histogram, timestamp and summary, the 13 History columns, popup, and ZIP/PDF downloads from both
   Output and History. Restart and verify the saved entries and files. Make sure previews create no
   completed History records.
3. Use a portable build containing this revision. If a fresh build is needed, use the existing builder
   with an isolated destination and review its dependencies. Check portable Python can import Gradio,
   Matplotlib, and sqlite3. Launch with Start Cell Segmentation.bat and check the same workflow offline,
   including editor controls, report generation, and History after restart. Record the exact portable
   build/version and any checks limited by the environment.

Verification and completion
- Record pass, fail, or blocked for each workflow check, with the command or steps, input used, expected
  result, actual result, and relevant artifact. Rerun affected tests after fixes. Report browser checks
  and backend-only checks explicitly. Use bundled or synthetic images for retained evidence. Close test
  servers you started.

Report and stop
- Append a dated Session 8 entry to project_notes/ui_upgrade_progress.md with final changed files,
  environment and versions, test totals, demo results, artifact paths, fixes and retests, remaining
  limits, and a concise report-ready summary. Save relevant evidence under
  project_notes/ui_upgrade_evidence/ and link it from the entry. Include a small verification matrix and
  before/after correction evidence where available.
- Stop after the eight-step workflow is verified or a specific blocker prevents the remaining checks.
  State exactly what passed, what remains unverified, and why. Release, publication, and distribution
  are outside this session.
```
