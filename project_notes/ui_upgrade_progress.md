# UI upgrade progress

## 2026-12-04 · Session 1 · Three tabs and image sources

The previous Gradio dashboard fed uploads, clipboard images, and bundled examples into the same image widget. Both run buttons passed its decoded array and the slider values to the Compact Foreground U-Net 96 pipeline. Reset cleared the image and results and reapplied the Balanced preset. The theme toggle stored its setting in browser local storage.

### Changes and state contract

- `build_ui` now opens **Input**, **Output**, and **History** in that order. Input contains the image source, image controls, presets, sliders, both run buttons, and Reset. Successful runs select Output, which contains the existing numbered viewer, diagnostic layers, histogram, measurements, guide, and CSV.
- `selection` is a per-session `gr.State` holding an `ImageSelection`. Its `source` is `upload`, `history`, or `samples`. A successful selection has the source `name`, untouched file `original_bytes`, and full-resolution decoded `pixels`. A failed selection carries an `error` and clears the image data. The pipeline applies its existing size limit after loading.
- `select_upload`, `select_sample`, and `select_history` funnel through `select_image` and `_load_image`. `_sample_images` indexes the bundled files by name. Uploads and clipboard paste use the Gradio image widget. TIFF uploads get a PNG display copy for Chromium while their original bytes are retained.
- `change_source` clears the previous source selection and updates control visibility. The last displayed run remains available while the user picks a different image. `reset` clears the selection, viewer layers, summary, table, histogram, and CSV control, then returns to Input and upload. Balanced restores threshold 0.50, minimum area 10 px², peak ratio 0.40, minimum distance 5 px, CLAHE clip 2.0, and kernel 1. The pipeline blur default is 3.
- The History tab and its Input picker show **No saved runs yet**. Session 7 can populate `_history_images()` with a mapping from stable run ID to `(source name, app-owned image path)`. The picker looks up the ID and uses the common loader. [App code](../cell_seg/app.py)

### Verification

Python 3.13.17 from the project `.venv` ran Gradio 6.33.0 and CPU inference with the bundled Compact Foreground U-Net 96 checkpoint. Both requirement files pin Gradio 6.30.0. Checked the installed Tabs, State, Dropdown, Image, and event source and the pinned implementation for event handling and file payloads. Runtime browser checks used the installed version. [Pinned Gradio event source](https://raw.githubusercontent.com/gradio-app/gradio/gradio%406.30.0/gradio/events.py), [Pinned Gradio Blocks source](https://raw.githubusercontent.com/gradio-app/gradio/gradio%406.30.0/gradio/blocks.py)

```powershell
New-Item -ItemType Directory -Force cell_seg/outputs/ui_session1_gradio_20261204
$env:GRADIO_TEMP_DIR = (Resolve-Path cell_seg/outputs/ui_session1_gradio_20261204).Path
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -u cell_seg/app.py
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session1_pytest_final_20261204
```

- The normal entry point used `http://127.0.0.1:7861`. Playwright drove Chromium 156.0.8078.4 with two independent browser contexts. Both opened on Input with upload selected. Source switches hid the other controls, cleared earlier selections, and kept the displayed run. Reset cleared a populated Output and restored all six sliders and the Balanced preset. The other context retained its upload and could rerun it.
- The sparse PNG upload, equivalent TIFF upload, and clipboard paste each produced 11 detections. Choosing the dense-touching bundled sample produced 43 detections. Both run buttons worked. The PNG and sample CSV IDs matched their counts. The numbered overlay, layer switch, histogram, pipeline stages, and measurements were visible. Dark mode persisted on reload. [Sample Input](ui_upgrade_evidence/session1-sample-input.png), [Sample Output](ui_upgrade_evidence/session1-sample-output.png)
- Checked empty History in both locations, a missing image, a corrupt PNG, and a 16 × 16 PNG. An in-memory provider verified the saved-image lookup and load path. A loader check matched Gradio's prior decoded arrays for PNG, JPG, JPEG, TIF, TIFF, BMP, and GIF at 4,300 × 40 pixels, confirmed original byte retention, and checked EXIF rotation.
- All 61 existing tests passed. The first pytest invocation hit Windows access denied in the default `pytest-of-AMMAR` temp folder. The workspace `--basetemp` resolved it.

### Session 2 handoff

Use `selection.pixels` in the segmentation preview callback and retain its `name` and `original_bytes` with that draft. Clear the draft through `change_source`, `select_image`, and `reset`. `segment` currently renders the complete run and selects Output. Session 2 can move that transition to Allow and place the numbered preview in Input. `layers` is the current Output display state.

The evidence scripts from earlier sessions used a single Gradio client call with an image and sliders. The current callback contract is `/select_upload` followed by `/segment` with six slider values on the same client. That sequence was verified against the running app. Portable runtime smoke testing remains open for Session 8.

### Report summary

The microscopy dashboard now separates image selection, segmentation results, and History into three tabs. A common loader supports upload, paste, and sample selection while retaining the original image for future reports and saved runs. In two independent Chromium sessions, the existing pipeline reproduced the Balanced sample counts of 11 for the sparse upload and 43 for the dense-touching sample. Reset cleared the active run and restored the Balanced settings.

## 2026-12-04 · Session 2 · Segmentation preview parameters and zoom

### Changes and state contract

- In `cell_seg/app.py`, **Segmentation Cell** computes a Balanced draft and reveals the numbered overlay, presets, sliders, and zoom controls in Input. **Segment with these settings** refreshes the draft. Presets update the slider values in the browser so **Allow** can read them immediately. Manual edits select **Custom**.
- `segment` reads the selected image, its browser revision, and the current draft. It runs the existing Compact U-Net and watershed pipeline into `pending_review`, a private session state. `finish_review` shares a queue with `change_source`, `select_image`, and `reset`. It checks the pending image revision before changing any visible component or publishing a result. The progress indicator leaves Reset available during inference.
- `draft` is a per-session `gr.State` holding a `SegmentationDraft` with the original `ImageSelection`, applied `Params`, and full `PipelineResult`. Clearing or replacing the selection clears this state, removes the zoom viewport, and restores Balanced controls for the next first run. Reset also clears the active Output. Image changes leave the last confirmed Output available.
- **Allow** reuses the current draft when its parameters match the controls. Pending edits run through the same pipeline before `finish_review` calls `allow` to build the existing Output viewer, layers, histogram, measurement table, and CSV. The pipeline can reuse its last probability map on downstream-only edits. [App callbacks](../cell_seg/app.py)

### Session 3 handoff

- Use `draft_preview` (`gr.Image`, DOM ID `draft-preview`) as the current review surface. `draft.image_size` is the processed `(width, height)`. The PNG overlay and `draft.result.labels` share that geometry, and the label array is indexed by `[row, column]`. `draft.selection.pixels` and `original_bytes` retain the source image.
- Zoom changes the display size and scroll position of the browser image. For a pointer inside the image, divide its offset from the native `img.getBoundingClientRect()` left and top by the displayed width and height, then multiply by the processed width and height respectively. Floor to get the column and row and clamp inside the processed bounds. The image rectangle already accounts for scroll.
- The parameter refresh path is `segment` → `finish_review`. For Allow, process pending slider changes along that path and use the accepted `pending.draft` in `finish_review` as the input to the pen split before calling `allow`. Preserve the revision check for the editor and clear its marks through `clear_review`. [Preview and publication code](../cell_seg/app.py)

### Verification

Python 3.13.17 from the project `.venv` ran the pipeline tests and the app with the bundled Compact Foreground U-Net 96 checkpoint on CPU. Chromium 156.0.8078.4 exercised the installed Gradio 6.33.0 and the portable Gradio 6.30.0 pin in an isolated package directory. The Gradio sources were checked for session state, layout visibility, tab selection, event chaining, and the image frame. [Pinned event source](https://raw.githubusercontent.com/gradio-app/gradio/gradio%406.30.0/gradio/events.py), [Pinned state source](https://raw.githubusercontent.com/gradio-app/gradio/gradio%406.30.0/gradio/components/state.py), [Pinned preview source](https://raw.githubusercontent.com/gradio-app/gradio/gradio%406.30.0/js/image/shared/ImagePreview.svelte)

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests/test_pipeline.py --basetemp=cell_seg/outputs/ui_session2_pytest_20261204
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session2_all_pytest_20261204
.\.venv\Scripts\python.exe -m compileall -q cell_seg/app.py
.\.venv\Scripts\python.exe -m pip install --target cell_seg/outputs/ui_session2_browser_deps playwright
.\.venv\Scripts\python.exe -m pip install --no-deps --target cell_seg/outputs/ui_session2_gradio_pin gradio==6.30.0
```

The browser harnesses in `cell_seg/outputs` ran against `build_ui().launch()` with the usual theme and CSS. The launcher used isolated CSV and Gradio temporary paths. For the race checks, `ui_session2_race_server.py` held one actual pipeline call until the browser changed or cleared the selection. Example below for the installed Gradio version. To exercise 6.30.0, use `cell_seg/outputs/ui_session2_gradio_pin` as the server's `PYTHONPATH`, port 7867, and the matching CSV directory in the browser shell.

```powershell
# Server shell
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
$env:GRADIO_TEMP_DIR = Join-Path (Get-Location) 'cell_seg/outputs/ui_session2_gradio_633_race_20261204'
$env:CELLSEG_TEST_PORT = '7866'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session2_race_server.py

# Browser shell
$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_browser_deps).Path
$env:CELLSEG_TEST_URL = 'http://127.0.0.1:7866'
$env:CELLSEG_TEST_CSV = 'cell_seg/outputs/ui_session2_race_6.33.0/csv'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session2_race_check.py
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session2_browser_check.py
```

- All 13 pipeline tests and all 61 existing tests passed. The browser opened on Input with settings hidden and Allow disabled. Balanced produced 11 cells for the sparse upload and 43 for the dense-touching sample. Input showed the numbered overlays. The first Output remained empty until confirmation, which showed the viewer, histogram, measurements, and CSV.
- At threshold 0.65, the dense-touching sample yielded 70 cells. Explicit refresh followed by Allow and a direct Allow after editing the threshold generated byte-identical CSVs with IDs 1–70. Selecting the Dense, touching clumps preset and immediately confirming yielded 49 cells. The pipeline log recorded probability-cache hits for downstream edits. CSV directory snapshots matched before and after draft creation and refresh.
- Zoom in, Zoom out, and Fit preserved the dense overlay's intrinsic 320 × 256 pixels while changing its displayed size. Scrolling exposed the zoomed image, and a parameter refresh retained its zoom. The source change and Reset started the next draft at Fit. A separate 4,300 × 100 upload produced a 4,096 × 95 processed preview that also fit, zoomed, and scrolled.
- Checked a missing image, a panorama that fell below the minimum height after downscaling, a valid zero-cell draft, and Reset from a populated Output. Confirming the zero-cell draft generated a header-only CSV. The delayed-run checks passed on both Gradio versions. A sample change discarded an older initial run, a source change discarded an older refresh, and Reset discarded an older Allow without writing a CSV. A second browser context retained its own draft.
- The offline Windows launcher and packaged distribution remain open for Session 8. This session exercised the pinned Gradio wheel in the project interpreter. [Dense draft in Input](ui_upgrade_evidence/session2-dense-preview.png), [Confirmed Output](ui_upgrade_evidence/session2-confirmed-output.png)

### Report summary

The dashboard now lets users review a numbered segmentation in Input, inspect it at multiple zoom levels, and refine its parameters before confirming it. Confirmation creates the measurements, histogram, and CSV and opens Output. In Chromium, the dense-touching sample produced the same 70-cell CSV whether the changed threshold was applied explicitly or through Allow. Image changes and Reset prevented in-flight results from restoring a cleared draft.

## 2026-12-04 · Session 3 · Pen corrections for touching cells

### Editor and correction

- **Pen** toggles a magenta brush over the numbered preview. **Undo** removes the latest stroke and **Clear strokes** clears the layer. With Pen off, users can drag a zoomed image to pan. The image and transparent canvas share a display rectangle through zoom, pan, Fit, and browser resizing. The canvas backing size is the processed label map size. Parameter refreshes replace the image while keeping the canvas, strokes, and viewport for the same source. Changing the image or clicking Reset clears the preview and pen state.
- The initial ImageEditor probe used local Gradio 6.33.0 and portable-pinned 6.30.0. Both returned a PNG drawing layer at 320 × 256 for the test image, but supplying a replacement preview through the editor dropped that layer. The dashboard uses a Gradio HTML component and its own transparent canvas so the preview refresh can retain the layer and viewport. [Gradio 6.30.0 ImageEditor source](https://raw.githubusercontent.com/gradio-app/gradio/gradio%406.30.0/gradio/components/image_editor.py)
- **Allow** applies pending parameter changes first and reads the revision-tagged PNG alpha channel in processed coordinates. Within one marked instance, cutting the guide out temporarily must leave exactly two 8-connected foreground sides. Those sides seed a watershed on the negative distance transform inside the original instance. Watershed assigns the guide pixels back to either side, preserving the foreground area and unmarked cell geometry. When nearby existing labels each match a different side with at least 90% agreement in both directions outside a two-pixel margin, Allow keeps those labels.
- Short, misplaced, ambiguous, and below-minimum cuts return to Input with a review message and keep the strokes editable. All marks must pass before publishing. Allow also works with an empty layer. The same CellAnalyzer reading-order numbering drives the final overlay, count, histogram, area table, and CSV.

### Changed files

- [App callbacks and final result state](../cell_seg/app.py), [preview canvas](../cell_seg/utils/pen_preview.js), and [development Gradio minimum](../cell_seg/requirements.txt).
- [Local correction](../cell_seg/core/boundary_correction.py), [pipeline finalization](../cell_seg/core/pipeline.py), [cell measurement](../cell_seg/core/analysis.py), [distance transform](../cell_seg/core/watershed.py), and [regression cases](../cell_seg/tests/test_pipeline.py).

### Verification

From the repository root in PowerShell, with the project virtual environment and bundled Compact Foreground U-Net 96 checkpoint.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests/test_watershed.py cell_seg/tests/test_pipeline.py cell_seg/tests/test_analysis.py cell_seg/tests/test_visualize.py --basetemp=cell_seg/outputs/ui_session3_targeted_verified
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session3_all_verified
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests/test_pipeline.py -k boundary
```

- The targeted modules passed 37 tests. The full suite passed 67 tests. The synthetic fixture has five discs, with centers at `(row, col) = (95, 90)` and `(95, 112)` for the touching pair. Run `test_boundary_mark_finalizes_only_the_merged_pair` to reproduce the deliberate merge with minimum peak distance 40. Marking rows 80 through 110 and columns 100 through 102 restores five instances from four while leaving the other three cell masks pixel-identical. Additional tests cover short and misplaced strokes, a below-minimum child, an already split boundary, an empty layer, and a valid first mark followed by a rejected second mark.
- Chromium 156.0.8078.4 exercised the real checkpoint through both Gradio versions. Run the server command once in each of two PowerShell shells. For Gradio 6.33.0 use port 7876 with the project virtual environment. For Gradio 6.30.0 set `PYTHONPATH` to the isolated `cell_seg/outputs/ui_session2_gradio_pin` directory and use port 7877. Then run the browser command from a third shell.

```powershell
# Server shell
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:CELLSEG_TEST_PORT = '7876'
$env:GRADIO_TEMP_DIR = Join-Path $PWD ('cell_seg/outputs/ui_session3_gradio_verified_' + $env:CELLSEG_TEST_PORT)
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session3_server.py

# Browser shell
$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_browser_deps).Path
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session3_browser.py
```

- With Balanced and `02_dense_touching.png`, draw from about `(x, y) = (237, 105)` to `(262, 92)` in the 320 × 256 processed preview. The marked region was initially cell 14 with 753 px². Allow increased the total from 43 to 44. The two fragments were numbered 14 and 16 and measured 218 and 535 px² in the browser run on both versions. [Marked preview](ui_upgrade_evidence/session3-dense-mark.png), [Confirmed Output](ui_upgrade_evidence/session3-dense-output.png)
- A short mark and the same valid line with a pending 300 px² minimum both returned to review without writing CSVs. Restoring the minimum and pressing Allow used the retained mark. At a pending threshold of 0.55 the automatic settings already separated the marked region. Allow preserved the 46-cell result and produced a byte-identical CSV to confirmation at 0.55 with an empty layer. The browser also verified Undo, Clear strokes, image replacement, Reset, and no-mark confirmation.
- Pointer tests compared the canvas alpha pixels to their intended label coordinates before and after zooming, panning, Fit, and viewport resizing. A 4,300 × 100 upload produced a 4,096 × 95 canvas and overlay, and strokes landed within the expected brush footprint at Fit and after zooming and scrolling.

### Limitations and Session 4 handoff

- Intersecting strokes form one connected guide. Use a separate line across each missed boundary. The algorithm partitions existing foreground pixels, so missing foreground must be recovered through the automatic parameters. The portable check used the pinned Gradio wheel in the project interpreter. Offline launcher verification remains in Session 8.
- Read `finalized.result.labels` for the approved, renumbered instance map. `finalized.result.cells`, `count`, and `images` come from those labels. The `finalized` session state holds the finalized `SegmentationDraft`, including its `params` and source `selection`, after successful publication. `allow()` uses the finalized cells for the existing Output and CSV. The editable Input draft remains available when the user returns to Input.

### Report summary

The Input preview now supports drawing a boundary between touching cells and applying it through Allow. In Chromium on development and portable-pinned Gradio, a line across a merged region in the dense sample split 753 px² into two measured cells, increasing the count from 43 to 44. Confirmation preserved the automatic split when a parameter change already separated the pair. Invalid marks returned to review with a specific message, and the final measurements matched the numbered overlay and CSV.

## 2026-12-04 · Session 4 · Final Output and shared measurements

### Confirmed result and Session 5 handoff

- Read the `FinalizedResult` in the `finalized` Gradio session state after Allow succeeds. It contains `run_id`, `confirmed_at` (an aware UTC datetime), the applied `params`, the source `selection`, the final pipeline `result`, the shared `summary`, and the saved `csv_path`. The selection exposes `source`, `name`, untouched `original_bytes`, and full-resolution decoded `pixels`. Pipeline notices are in `result.warnings`.
- Use `finalized.result.labels` for the processed `int32` label array, with zero as background. For each row in `finalized.result.cells`, pixels where `labels == cell.id` form that cell's full-size mask, and `cell.area` is the foreground pixel count. These IDs match the numbered overlay, table, and CSV. Use `finalized.run_id` as the run key and `finalized.csv_path` for the CSV bytes. The app writes `cell_seg/outputs/<run_id>_cells.csv`.
- The confirmation key combines the review ID, final parameters, and processed pen mask. Retrying the same confirmation keeps the run ID and timestamp, including after a CSV write failure. An explicit segmentation or settings refresh starts a new review. A change to the final parameters or pen mask creates a new run at confirmation. Reset clears the active result and returns to Input.

### Measurements and Output

- Allow opens Output on the Result tab with the numbered overlay. The layer selector, diagnostic images, histogram, per-cell table, and CSV are available for inspection. Input retains the raw source preview, parameter controls, and editable pen layer. The Output diagnostic labeled **Processed image** uses the geometry of the final labels.
- Summary fields are `count`, `mean_area`, `median_area`, `std_area` (population standard deviation), `area_range` (minimum and maximum), `min_area`, `max_area`, and `sum_area`. All area values are in processed px². Output and a future report can use `CellAnalyzer().histogram(finalized.result.cells, finalized.summary)`. Output shows the pipeline's downscaling notice when present.
- The CSV header is `id,area_px,centroid_y,centroid_x,bbox_min_row,bbox_min_col,bbox_max_row,bbox_max_col`. Coordinates are in processed pixels, centroids are given in row/column order and rounded to two decimals, and the upper bounding-box bounds are exclusive.
- A confirmed empty result shows zero count and total area, mean, median, and standard deviation of 0.0, dashes for unavailable minimum, maximum, and range, and a histogram with no bars. The three unavailable fields are `None` in the shared summary. The table has no cell rows and the CSV contains only its header.

### Changed files

- [App and Output publication](../cell_seg/app.py), [shared result and units](../cell_seg/config.py), [analysis and histogram](../cell_seg/core/analysis.py), [downscaling notice](../cell_seg/core/pipeline.py), and [measurement regression tests](../cell_seg/tests/test_analysis.py).

### Verification

The project interpreter was Python 3.13.17. The targeted analysis and visualization suite passed 12 tests, and the full suite passed 68. The two-cell fixture with areas of 225 and 400 processed px² gave a count of 2, mean and median of 312.5, standard deviation of 87.5, range of 225–400, and sum of 625.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests/test_analysis.py cell_seg/tests/test_visualize.py
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session4_all
```

Chromium 156.0.8078.4 exercised the real Compact Foreground U-Net 96 checkpoint with development Gradio 6.33.0 and portable-pinned Gradio 6.30.0. The browser check ran against the pinned wheel in the project interpreter. Offline launcher verification remains in Session 8.

- Both browser runs verified the default numbered view on Allow, manual layer selection, all diagnostic images, the read-only measurement table, the CSV download, and Reset. An injected partial CSV write left the destination empty. Retrying published the same ID and timestamp, another unchanged Allow reused the CSV, and clearing the pen produced a fresh ID.
- A pen line across the dense sample's merged cell raised the count from 43 to 44. Cells 14 and 16 measured 218 and 535 processed px². All 44 IDs and areas agreed across the final labels, numbered overlay, table, and CSV. The displayed mean was 741.1, the median 485.0, the standard deviation 1168.5, the range 11–7411, and the sum 32610 processed px².
- A blank 4300 × 100 upload stayed full size in Input. The finalized 4096 × 95 result showed the downscaling notice, zero detections, the empty histogram and table, and a header-only CSV. Every displayed statistic matched the confirmed cell rows in both the dense and empty runs.

The local browser harnesses are `cell_seg/outputs/ui_session4_server.py` and `cell_seg/outputs/ui_session4_browser.py`. Use a fresh suffix for reruns and the same suffix in both shells. For Gradio 6.30.0, set server `PYTHONPATH` to `cell_seg/outputs/ui_session2_gradio_pin`, use port 7885, and set browser `CELLSEG_TEST_VERSION` to `6.30.0` and `CELLSEG_TEST_PORT_630` to `7885`.

```powershell
# Server shell for Gradio 6.33.0
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
$env:CELLSEG_TEST_PORT = '7886'
$env:CELLSEG_TEST_SUFFIX = '_rerun'
$env:GRADIO_TEMP_DIR = Join-Path $PWD 'cell_seg/outputs/ui_session4_gradio_7886'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session4_server.py

# Browser shell for Gradio 6.33.0
$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_browser_deps).Path
$env:PYTHONIOENCODING = 'utf-8'
$env:CELLSEG_TEST_VERSION = '6.33.0'
$env:CELLSEG_TEST_PORT_633 = '7886'
$env:CELLSEG_TEST_SUFFIX = '_rerun'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session4_browser.py
```

### Report summary

Allow now opens a read-only Output backed by one confirmed result. Its numbered segmentation, histogram, measurements, and CSV share the same final cell IDs and processed-pixel areas. A manual split in the dense sample produced 44 consistent measurements totaling 32610 processed px². The confirmed result retains its source image, applied parameters, and a stable run identity for subsequent export and History work.

## 2026-12-04 · Session 5 · Per-cell masks and ZIP download

### Changes and archive format

- Confirmed Output has a **Download ZIP** button and a **Cell masks** tab. The gallery shows up to 24 cropped previews per page, with a 160-pixel maximum preview side. The cell ID and area in processed px² appear below each image. The standalone CSV download still uses `cell_seg/outputs/<run_id>_cells.csv`. [Output controls](../cell_seg/app.py)
- `cells.zip` contains that same CSV as `cells.csv`, an explicit `masks/` directory, and one lossless grayscale PNG per final cell. Filenames follow `masks/cell_0001_area_128px2.png`. A mask uses the processed label map's full width and height, with 255 for the selected ID and 0 elsewhere. The exporter reuses one full-size mask buffer. The zero-cell archive contains the header-only CSV and the empty directory. [Mask exporter](../cell_seg/core/mask_export.py)

### Session 6 handoff

- Read `finalized.zip_path` for the absolute completed archive path at `cell_seg/outputs/runs/<run_id>/cells.zip`. Use `finalized.zip_path.parent` as the app-owned directory for the same run's PDF in Session 6. Session 7 can record the completed archive path and serve it from History. [Confirmed result type](../cell_seg/config.py)
- Allow writes the standalone CSV before building the ZIP. A temporary archive in the run directory is replaced atomically once all entries are written and the archive closes. A failed ZIP write can leave a completed CSV and an empty run directory. The app removes the staging file and retains the confirmation ID and timestamp for a retry. Repeated Allow on the same confirmation reuses the archive. Reset clears the active controls and leaves completed files on disk.

### Verification

The project interpreter was Python 3.13.17. Four of the 27 masks in the supplied DSB2018 reference folder decoded to the source image's 256 × 256 geometry. Each had binary values of 0 and 255 and one connected foreground region, with areas of 200, 270, 171, and 605 pixels.

The browser harness ran Chromium 156.0.8078.4 with the bundled Compact Foreground U-Net 96 checkpoint on CPU. It passed with Gradio 6.33.0 and with the portable-pinned Gradio 6.30.0 wheel. Both runs downloaded the ZIP through the Output button and opened the downloaded file with Python. Each entry passed the ZIP integrity check, and each decoded mask matched the corresponding final label ID pixel for pixel. Filenames, CSV rows, foreground areas, Output count, and gallery captions agreed. The harness also checked the caption placement and gallery pagination.

| Browser download | Processed size | CSV rows | Mask PNGs |
| --- | --- | ---: | ---: |
| Sparse sample | 256 × 256 | 11 | 11 |
| Dense sample without pen | 320 × 256 | 43 | 43 |
| Dense sample with pen | 320 × 256 | 44 | 44 |
| Blank panorama | 4096 × 95 | 0 | 0 |

The sparse example includes `masks/cell_0001_area_65px2.png` and `masks/cell_0002_area_78px2.png`. The two corrected cells in the dense example were IDs 14 and 16 with areas of 218 and 535 processed px². The blank panorama ZIP had exactly two entries, `cells.csv` and `masks/`. [Verified sparse archive](../cell_seg/outputs/ui_session5_verify_6.33.0_verified/sparse.zip)

A preview created no archive. An injected error after the first PNG left no partial archive or download, and retry published the complete archive with the same run ID and timestamp. Confirming again reused the ZIP without rewriting it. Reset hid the download and cleared the gallery. The full existing suite passed 68 tests.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session5_pytest

$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:PYTHONIOENCODING = 'utf-8'
$env:CELLSEG_TEST_PORT = '7891'
$env:CELLSEG_TEST_SUFFIX = '_rerun'
$env:GRADIO_TEMP_DIR = Join-Path $PWD 'cell_seg/outputs/ui_session5_gradio_633'
$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_browser_deps).Path
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session5_check.py

$env:CELLSEG_TEST_PORT = '7892'
$env:GRADIO_TEMP_DIR = Join-Path $PWD 'cell_seg/outputs/ui_session5_gradio_630'
$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_gradio_pin).Path + ';' + $env:PYTHONPATH
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session5_check.py
```

### Report summary

The confirmed segmentation now provides a per-cell mask gallery and a downloadable ZIP. Each binary mask uses the processed image dimensions and shares its ID and area with the numbered result and measurement CSV. The dense sample exported 44 matching masks and CSV rows after a pen correction, and the zero-cell run exported an empty mask directory and the measurement header. The app saves the completed archive under the stable run ID for later retrieval.

## 2026-12-04 · Session 6 · Automatic PDF report

### Report layout and publication

- The reusable Matplotlib layout places the UTC confirmation time, original microscopy image and dimensions, eight measurements, and cell-area histogram on one A4 portrait page. The image follows its original aspect ratio and EXIF orientation. The histogram reuses Output's bins, axis labels, and mean and median lines. The downscaling notice appears below the histogram when applicable. The report's only image is the original microscopy image. [PDF layout and writer](../cell_seg/core/pdf_report.py)
- The eight fields are cells detected, mean area, median area, population standard deviation, area range, minimum, maximum, and total area. The report and Output share labels, precision, and processed px² units. An empty result shows zero count and total area, `0.0` for mean, median, and standard deviation, dashes for range, minimum, and maximum, and an empty histogram. [Shared formatting and plot](../cell_seg/core/analysis.py)
- Allow writes the PDF to a temporary file beside the ZIP, then atomically publishes `report.pdf` after the writer closes. Output enables **Download PDF** for the completed file. A PDF failure returns the user to the review with retry instructions and logs the exception. Retrying the same confirmation preserves its ID and timestamp, including the PDF creation time. Repeated Allow and subsequent downloads reuse the completed PDF. [Output and retry handling](../cell_seg/app.py)

### Session 7 handoff

- Read the `FinalizedResult` in Gradio's `finalized` state after Allow succeeds. It contains the stable `run_id`, timezone-aware UTC `confirmed_at`, applied `params`, original source `selection`, final pipeline `result`, and shared `summary`. Use `selection.source`, `selection.name`, `selection.original_bytes`, and `selection.pixels` for source details, full image persistence, and thumbnail generation. The pipeline result exposes the final cells, label map, display layers, and downscaling notice in `result.warnings`. [Confirmed result type](../cell_seg/config.py)
- Read the absolute completed `zip_path` and `pdf_path` at `cell_seg/outputs/runs/<run_id>/cells.zip` and `cell_seg/outputs/runs/<run_id>/report.pdf`. Use these files directly for History downloads. The standalone CSV is still available at `csv_path`, `cell_seg/outputs/<run_id>_cells.csv`. The artifact directory may already contain the ZIP during a PDF retry. Use the successful finalized result to publish the History record.

### Verification

The full suite passed 68 tests on Python 3.13.17. Browser verification used the bundled checkpoint on CPU with Chromium 156.0.8078.4 and both Gradio 6.33.0 and the portable-pinned 6.30.0 wheel. The downloaded reports were opened in Chrome's local PDF viewer at 100%, and Xpdf `pdftotext` 4.06 checked the timestamp, histogram labels, and all eight fields against Output and the confirmed CSV. The browser check counted one raster image per report.

| Download | Original size | Processed size | Cells | Total area (processed px²) |
| --- | ---: | ---: | ---: | ---: |
| Dense sample, landscape | 320 × 256 | 320 × 256 | 43 | 32610 |
| Rotated dense sample, portrait | 256 × 320 | 256 × 320 | 57 | 30095 |
| Blank panorama | 4300 × 100 | 4096 × 95 | 0 | 0 |

The blank panorama retained the source proportions and displayed the downscaling notice and empty histogram. A preview created no run artifacts. An injected partial PDF write removed the temporary file and exposed the retry message while preserving the completed ZIP. Retry kept the run ID and timestamp. A second download and an unchanged Allow returned the same bytes and did not update the PDF modification time. Reset cleared the active download buttons. [Bundled sample PDF](../cell_seg/outputs/ui_session6_6.33.0_accepted/dense-landscape.pdf)

Use a fresh suffix for additional runs of the local verification scripts.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session6_pytest_rerun

$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:PYTHONIOENCODING = 'utf-8'
$env:CELLSEG_TEST_SUFFIX = '_rerun'
$browserDeps = (Resolve-Path cell_seg/outputs/ui_session2_browser_deps).Path
$env:PYTHONPATH = $browserDeps
$env:CELLSEG_TEST_PORT = '7893'
$env:GRADIO_TEMP_DIR = Join-Path $PWD 'cell_seg/outputs/ui_session6_gradio_633'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session6_check.py

$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_gradio_pin).Path + ';' + $browserDeps
$env:CELLSEG_TEST_PORT = '7894'
$env:GRADIO_TEMP_DIR = Join-Path $PWD 'cell_seg/outputs/ui_session6_gradio_630'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session6_check.py

$env:PYTHONPATH = $browserDeps
$reports = "cell_seg/outputs/ui_session6_6.33.0$env:CELLSEG_TEST_SUFFIX"
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session6_view.py `
    "$reports/dense-landscape.pdf" "$reports/dense-portrait.pdf" "$reports/zero-downscaled.pdf"
```

### Report summary

Allow now produces a downloadable PDF with the original microscopy image, UTC confirmation time, and the same histogram and eight measurements shown in Output. The dense sample report recorded 43 cells and 32610 processed px². The PDF and mask ZIP are stored together under the confirmed run ID so History can serve those same files in Session 7.

## 2026-12-04 · Session 7 · Persistent History and source reuse

### Storage and publication

- The app opens `cell_seg/outputs/history.sqlite3` on first History access or confirmation. Its `runs` table stores an auto-assigned `serial`, unique `run_id`, UTC `confirmed_at`, `source_kind`, `source_name`, and optional `source_run_id` for reanalysis. The applied settings and shared measurements are stored as `params_json` and `summary_json`. The five file paths are relative to the outputs directory. [SQLite store](../cell_seg/core/history.py)
- `cell_seg/outputs/runs/<run_id>/` holds the byte-exact `source.<ext>`, `thumbnail.png`, `cells.zip`, and `report.pdf`. A source that needs a browser-compatible or orientation-corrected view also has a full-resolution `original.png`. The standalone CSV remains at `cell_seg/outputs/<run_id>_cells.csv`. Existing CSVs remain on disk. Structured History starts with new confirmations. [Artifact publication and History UI](../cell_seg/app.py)
- Allow writes the files before inserting the SQLite row. A failed write leaves the review available for retry. Retrying the same review preserves its run ID and timestamp, reuses completed files, and inserts one row after the required files are ready. Repeated Allow on an unchanged review reuses the same serial. Unconfirmed previews leave no run directory or row.
- History lists all 13 fields in descending confirmation order, with the serial as the tie-breaker. Thumbnails open a dialog with a fit view and an **Actual size** toggle. The row downloads come from the stored ZIP and PDF. Output, History, and the PDF share the UTC timestamp and area formatting. [Popup and downloads](../cell_seg/utils/history.js), [shared confirmation time](../cell_seg/config.py), [PDF timestamp](../cell_seg/core/pdf_report.py)
- The Input picker identifies saved images by serial and source name. Selecting one loads the original through the common image loader, clears the review, and resets the segmentation settings to Balanced. Confirming the new review assigns a new serial and records its source run. Reset clears the picker selection and draft while keeping the saved rows available.

### Verification

All 68 existing tests passed on Python 3.13.17. The local browser harness used Chromium 156.0.8078.4, the bundled Compact Foreground U-Net 96 checkpoint on CPU, and SQLite 3.50.4. It passed with Gradio 6.33.0 and the portable-pinned 6.30.0 wheel. The table and row actions use the installed versions' `gr.Tab.select`, `gr.HTML` server functions, and Gradio file serving.

| Serial | Source | Cells detected | Total area (processed px²) |
| ---: | --- | ---: | ---: |
| 1 | `01_sparse.png` | 11 | 830 |
| 2 | `02_dense_touching.png` | 43 | 32610 |
| 3 | Blank 4300 × 100 TIFF | 0 | 0 |
| 4 | Run 2 reused after restart | 43 | 32610 |

- A fresh database showed empty History and a disabled picker. Previewing the sparse sample created no record or artifacts. A SQLite trigger then rejected the first confirmation insert after the required files were saved. The table stayed empty. Retry and repeated Allow kept the same run ID, timestamp, serial, and artifact modification times.
- The browser checked all column headers and values, newest-first order, distinct serials and cell counts, and row-specific downloads. ZIP and PDF bytes matched the files downloaded from Output. The standalone CSV matched the ZIP entry, the area statistics reconciled with its rows, and `pdftotext` matched the eight measurements and UTC time in the PDF. The zero-cell ZIP contained its header-only CSV and empty masks directory. The TIFF popup decoded a 4300 × 100 PNG and displayed it at native size when toggled.
- A new app process and browser context reopened History from the same SQLite database with a fresh Gradio cache. Run 2's original and downloads reopened successfully. Temporarily moving a saved PDF and source image produced unavailable-file messages. Reusing the dense source reproduced its bytes and decoded pixels and created serial 4 with the same 43 detections. Reset cleared the current selection and left four saved rows. SQLite `PRAGMA integrity_check` returned `ok` and the legacy CSV fixture retained its contents.
- Shareable bundled-sample evidence includes the [History table](ui_upgrade_evidence/session7-sample-history.png), [original-image popup](ui_upgrade_evidence/session7-original-popup.png), and [dense sample PDF](../cell_seg/outputs/ui_session7_6.33.0_final/history-2.pdf).

### Session 8 handoff

Use the [browser and SQLite harness](../cell_seg/outputs/ui_session7_check.py) with a fresh suffix. The completed checks are in `cell_seg/outputs/ui_session7_6.33.0_final/` and `cell_seg/outputs/ui_session7_6.30.0_final/`, including `history.sqlite3`, `runs/`, `output-<serial>.pdf`, `output-<serial>.zip`, and the History downloads for serials 1–3. The server logs include the expected injected SQLite exception. The two Gradio caches are isolated by server process.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session7_pytest_rerun

$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:CELLSEG_TEST_SUFFIX = '_rerun'
$browserDeps = (Resolve-Path cell_seg/outputs/ui_session2_browser_deps).Path
$env:PYTHONPATH = $browserDeps
$env:CELLSEG_TEST_PORT = '7899'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session7_check.py

$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_gradio_pin).Path + ';' + $browserDeps
$env:CELLSEG_TEST_PORT = '7900'
.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session7_check.py
```

The final SQLite check returned serials `4, 3, 2, 1` with cell counts `43, 0, 43, 11` in both databases. It also checked that all five indexed files existed for each row and that run 4's `source_run_id` matched run 2.

```sql
PRAGMA integrity_check;
SELECT serial, source_kind, source_name,
       json_extract(summary_json, '$.count') AS cells,
       json_extract(summary_json, '$.sum_area') AS total_area,
       source_run_id, run_id, source_path, thumbnail_path, display_path, zip_path, pdf_path
FROM runs
ORDER BY confirmed_at DESC, serial DESC;
```

The History table refreshes on tab entry. It scrolls horizontally in narrow windows and displays all saved rows in one table. A failed save can leave completed files in its run directory for retry. The portable builder already copies the app code and excludes the developer outputs directory, so each new portable build starts with its own local History. Testing the packaged Windows launcher on an offline machine remains part of Session 8.

### Report summary

Confirmed segmentations now persist locally with their original image, measurements, mask ZIP, and report PDF. The dense bundled sample reopened after an app restart with 43 cells and 32610 processed px². Reanalysis loaded the same original pixels and saved an independent run. A failed SQLite write followed by retry and repeated confirmation produced one row for that review.

## 2026-12-04 · Session 8 · End-to-end verification

The regular Gradio launch and the corrected Windows portable batch launch completed the same workflow through restart. The project suite passed all 68 tests at baseline and after the launcher fix. The final suite took 3.62 seconds with the project interpreter and an isolated pytest temporary directory. [Verification matrix, commands and evidence](ui_upgrade_evidence/session8/verification.md), [pytest output](ui_upgrade_evidence/session8/pytest.txt)

### Environment and fixes

- On Windows x64 build 26300, the regular launcher used the project `.venv` with Python 3.13.17, Gradio 6.33.0, PyTorch 2.15.0+cpu, Matplotlib 3.11.2, and SQLite 3.50.4. The test staged a byte-matched copy of the app to isolate its saved runs. [Regular runtime](ui_upgrade_evidence/session8/regular-runtime.json)
- The 1,893 MB portable build at `cell_seg/outputs/ui_session8_portable_retry` used embedded Python 3.11.9, Gradio 6.30.0, PyTorch 2.6.0+cpu, Matplotlib 3.11.2, and SQLite 3.45.1. The existing builder and dependency pins passed their CPU sample smoke test. Packaged imports and `pip check` passed. Both launch paths used the same Compact Foreground U-Net 96 checkpoint, SHA-256 `0ebc9a70655fa653b18e53325766d67bdf4aeaec6a3538d64efbdada50f4b662`. [Portable runtime](ui_upgrade_evidence/session8/portable-runtime.json), [build manifest](ui_upgrade_evidence/session8/build-manifest.json)
- The original batch file failed for the quoted relative invocation from the package root. After `cd`, the second `%~dp0` expansion pointed under `app\`, where the embedded Python executable was unavailable. The fixed batch file captures the package root before changing directories. The corrected file was copied into the isolated build and byte-checked. The same command then passed startup, the complete browser workflow, and restart. [Launcher](../portable/Start%20Cell%20Segmentation.bat), [original failure and path probe](ui_upgrade_evidence/session8/portable-launcher-before.txt), [passing portable browser log](ui_upgrade_evidence/session8/portable-browser.jsonl)
- Updated the portable instructions to cover preview, Allow, Output downloads, and persistent History. The final changes are the launcher, portable instructions, this entry, and the Session 8 evidence. [Portable instructions](../portable/HOW_TO_RUN.txt)

### Verification matrix

| Check | Regular | Portable | Observed result |
| --- | --- | --- | --- |
| Upload, samples, invalid images, Reset, and confirmation gating | Pass | Pass | Settings appeared only after a successful preview. Unconfirmed previews made no History rows. |
| Zoom, Pen, pending parameters, and empty result | Pass | Pass | Pixel alignment held at 320 × 256 and 4096 × 95. The dense correction produced 44 cells. Threshold 0.55 produced 46. The blank TIFF confirmed zero. |
| Failed save, retry, and repeated Allow | Pass | Pass | A rejected SQLite insert left zero rows. Retry and repeated confirmation produced one row with the original run ID and unchanged files. |
| Measurements, downloads, and PDFs | Pass | Pass | Output and History downloads matched byte for byte. PDF image, histogram, UTC time and eight measurements checked. Backend replay verified every label ID and 194 mask PNGs per launch path. |
| History columns, popup, reuse, and restart | Pass | Pass | All 13 columns and full-resolution popup passed. Five saved runs reopened, and reuse added an independent sixth run linked to the source run. SQLite integrity was `ok`. |

### Demonstration results

| Input and review | Cells on each launch path | Total area (processed px²) |
| --- | ---: | ---: |
| Sparse PNG upload | 11 | 830 |
| Dense sample after pen correction | 44 | 32,610 |
| Dense sample at pending threshold 0.55 | 46 | 30,391 |
| Low-contrast sample at Balanced | 50 | 32,346 |
| Synthetic blank TIFF | 0 | 0 |
| Dense source reused from History at Balanced | 43 | 32,610 |

Chromium exercised both live launchers. Python separately replayed each confirmed input with the saved parameters and, for the edited run, the captured pen alpha mask. It checked the positive label IDs against the displayed count and CSV IDs, and compared each exported PNG pixel for pixel with its label. Chrome opened representative PDFs locally at 100%. The unabridged test outputs are under `cell_seg/outputs/ui_session8_work/regular3` and `cell_seg/outputs/ui_session8_work/portable3`. The two History databases and their run directories are under the regular staged app and portable app's respective `outputs` directories. [Regular browser](ui_upgrade_evidence/session8/regular-browser.jsonl), [portable browser](ui_upgrade_evidence/session8/portable-browser.jsonl), [regular replay](ui_upgrade_evidence/session8/regular-replay.jsonl), [portable replay](ui_upgrade_evidence/session8/portable-replay.jsonl)

The portable test blocked external browser requests, directed external server HTTP(S) through unavailable proxies, and used offline model settings. The host network remained connected. The test runner opened Chromium directly, so the Windows default-browser handoff and a physically disconnected or second Windows machine remain unverified. All Session 8 test servers were stopped.

### Report summary

In the dense sample, a pen mark split one merged 753 px² region into 218 and 535 px² cells. The count increased from 43 to 44, and total measured foreground was 32,610 processed px² before and after the split. Both launch paths produced matching counts across Output, final label IDs, CSV rows and mask PNGs. The confirmed results and reports reopened from History after restart. [Marked preview](ui_upgrade_evidence/session8/portable-dense-before.png), [confirmed result](ui_upgrade_evidence/session8/portable-dense-after.png), [PDF report](ui_upgrade_evidence/session8/portable-dense.pdf), [History table](ui_upgrade_evidence/session8/portable-history.png)
