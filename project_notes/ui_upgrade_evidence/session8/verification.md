# Session 8 verification · 2026-12-04

The regular Gradio app and the corrected Windows portable launcher completed the same Chromium workflow on Windows x64 build 26300. Each app had its own SQLite database, artifact directory, and Gradio cache. The test used the three bundled images and synthetic invalid and blank inputs.

## Workflow checks

The browser checks used Playwright with Chromium 156.0.8078.4. The Python replay and archive inspection were separate checks. The recorded browser actions and replay results identify each run by its serial and run ID. [Regular browser log](regular-browser.jsonl), [portable browser log](portable-browser.jsonl), [regular replay](regular-replay.jsonl), [portable replay](portable-replay.jsonl)

| Method and input | Steps and expected result | Observed on both launch paths |
| --- | --- | --- |
| Browser, empty Input and invalid images | Start on Input with upload selected, settings hidden and Allow disabled. Try Segment with no selection, a corrupt PNG, and a 16 × 16 PNG. | Pass. Missing, unreadable, and undersized inputs showed their respective messages and left the review and settings hidden. |
| Browser and SQLite, sparse PNG upload | Preview 11 cells. History and Output downloads should stay empty. Reject the first SQLite insert with a temporary trigger, then remove the trigger and retry. Repeat Allow. | Pass. Preview created no completed row or run directory. The failure displayed retry guidance and left zero rows. Retry used the prepared directory and saved one row. Repeated Allow kept the same run and file modification times. |
| Browser, dense sample at Balanced | Draw a short mark inside the known merged region and try Allow. Undo it, zoom, scroll, and draw a full boundary from about (237, 105) to (262, 92) in processed coordinates. Refresh settings, zoom out, and Fit. | Pass. The short mark returned to review. Undo cleared the layer. The full stroke landed within two pixels of the intended bounding coordinates. The alpha mask survived refresh and zoom changes. Confirmation increased the count from 43 to 44. |
| Browser, edited dense Output and pending settings | Review diagnostic layers, measurements, and gallery pagination. Clear pen strokes, change the threshold to 0.55 and click Allow without explicitly refreshing. | Pass. Gallery captions and pagination, four pipeline images, measurement headers, and layer selector were available. Allow saved threshold 0.55 and 46 cells. |
| Browser, low-contrast sample and Reset | Replace the dense sample with the low-contrast sample, preview and confirm. Reset and check the next draft's settings. | Pass. The sample produced 50 cells. Reset cleared the review and active downloads, selected upload, and restored all six Balanced values. |
| Browser, 4300 × 100 blank TIFF | Preview should downscale to 4096 × 95. Draw at Fit and after zooming and horizontal scrolling, undo, then confirm. | Pass. Both strokes landed within two processed pixels of their target bounds. Undo removed the last mark. Allow reported zero cells and the downscale notice. The zero ZIP contained only the CSV header and empty masks directory. |
| Browser and file inspection, six runs | Download ZIP and PDF from Output and History. Compare archived CSV, counts, timestamp and all eight measurements. Reopen representative PDFs locally. | Pass. The corresponding downloads were byte-identical. PDF text matched the UTC time, source dimensions, histogram labels and all eight displayed measurements. Chrome rendered the corrected dense and zero-cell reports at 100%, including the original image, histogram or empty state, and downscaling note where applicable. |
| Browser and SQLite, History and restart | Check the 13 columns and newest-first sorting, open full-resolution popups, inspect Actual size, restart with a fresh browser context and cache, and reuse the dense source. | Pass. All columns and row values matched. The blank TIFF popup opened at 4300 × 100. Five rows and the selected files reopened after restart. Reuse retained the source bytes and linked run 6 to run 2. Run 6 reproduced 43 cells at Balanced. SQLite integrity was `ok` and all indexed files existed. |
| Backend only, replay every confirmed run | Load the saved source and applied parameters using the corresponding interpreter and checkpoint. Replay the edited run with the captured browser canvas alpha. Decode every ZIP mask and compare it with its final label ID and CSV area. | Pass. Across six runs per launcher, displayed counts, positive IDs, CSV rows and PNG counts agreed. All 194 binary masks per launcher matched the processed shape, CSV area and label pixels. The selected 753 px² region split into 218 and 535 px² while the total foreground and the other cell masks were preserved. |
| Packaged launcher, quoted relative invocation | Run `cmd.exe /d /c "Start Cell Segmentation.bat"` from the package root. The batch file should launch the packaged interpreter from the app directory. | Fail before the fix. The second expansion of `%~dp0` pointed under `app\` in this invocation. Pass after capturing the package root before `cd`. The same command opened the app twice and the restart check passed. [Original error and path probe](portable-launcher-before.txt) |
| Packaged offline workflow | Use loopback-only browser routing, unavailable proxies for external server HTTP(S), `HF_HUB_OFFLINE=1`, and the local checkpoint. | Pass. Both browser sessions completed with zero external requests observed by the route monitor. The Windows host remained connected and server traffic controls were process-scoped. |

## Reproduction

From the repository root in PowerShell, use fresh scratch names and an empty package output directory. Commands use the Session 8 local harness and the existing Chrome viewer harness. The regular harness stages an exact copy of the app runtime, then invokes `app.py` with the project interpreter. Both browser runs start an isolated loopback server and close it when done.

```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
.\.venv\Scripts\python.exe -m pytest -q cell_seg/tests --basetemp=cell_seg/outputs/ui_session8_pytest_postfix

$env:PYTHONPATH = (Resolve-Path cell_seg/outputs/ui_session2_browser_deps).Path
$harness = 'cell_seg/outputs/ui_session8_work/verify.py'
.\.venv\Scripts\python.exe -u $harness browser regular_rerun 7922
.\.venv\Scripts\python.exe -u $harness replay cell_seg/outputs/ui_session8_work/regular_rerun/app cell_seg/outputs/ui_session8_work/regular_rerun

# Use a fresh destination and an isolated TEMP/TMP directory when building.
$package = 'cell_seg/outputs/ui_session8_portable_rerun'
powershell -NoProfile -ExecutionPolicy Bypass -File portable/build_portable.ps1 -Dest (Join-Path $PWD $package)
& "$package/python/python.exe" $harness env "$package/app"
& "$package/python/python.exe" -m pip check
.\.venv\Scripts\python.exe -u $harness browser portable_rerun 7925 $package
& "$package/python/python.exe" -u $harness replay "$package/app" cell_seg/outputs/ui_session8_work/portable_rerun

.\.venv\Scripts\python.exe -u cell_seg/outputs/ui_session6_view.py `
    cell_seg/outputs/ui_session8_work/portable_rerun/output-2.pdf `
    cell_seg/outputs/ui_session8_work/portable_rerun/output-5.pdf
```

The actual portable build is `cell_seg/outputs/ui_session8_portable_retry`, built with the existing script and pins. The first download attempt failed on the Python download. The network-enabled retry finished the bundle and passed the builder's bundled-sample CPU smoke test. After reproducing the batch defect, the fixed launcher was copied into that build and matched to the repository by SHA-256. The test runner opened Chromium directly. Windows default-browser handoff and a second or physically disconnected host were outside this verification. [Build and file hashes](build-manifest.json), [regular imports](regular-runtime.json), [portable imports](portable-runtime.json), [pytest](pytest.txt)

## Retained examples

| Evidence | Regular | Portable |
| --- | --- | --- |
| Dense sample correction | [Marked preview](regular-dense-before.png), [44-cell result](regular-dense-after.png) | [Marked preview](portable-dense-before.png), [44-cell result](portable-dense-after.png) |
| Dense sample exports | [ZIP](regular-dense.zip), [PDF](regular-dense.pdf), [Chrome view](regular-dense-pdf-viewer.png) | [ZIP](portable-dense.zip), [PDF](portable-dense.pdf), [Chrome view](portable-dense-pdf-viewer.png) |
| Zero-cell exports | [ZIP](regular-zero.zip), [PDF](regular-zero.pdf), [Chrome view](regular-zero-pdf-viewer.png) | [ZIP](portable-zero.zip), [PDF](portable-zero.pdf), [Chrome view](portable-zero-pdf-viewer.png) |
| History | [Table](regular-history.png), [full-resolution TIFF popup](regular-history-popup.png) | [Table](portable-history.png), [full-resolution TIFF popup](portable-history-popup.png) |
