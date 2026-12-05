# Cell Segmentation UI Upgrade Plan

**Planning only · 8 implementation steps**

## User workflow

| Tab | What the user can do |
| --- | --- |
| **Input** | Choose **Upload an image**, **Select an image from the history**, or **Select an image from the samples**. Click **Segmentation Cell** to reveal the numbered segmentation preview on the same page. Review it with the existing parameter controls, zoom in or out, or activate the pen to mark a missed boundary between touching cells. Click **Allow** to finalize. **Reset** clears the current input and draft and restores the default parameters. |
| **Output** | Opens after **Allow** and shows the finalized segmentation, histogram, summary, per-cell measurements, and downloads. Image selection and parameter controls live in **Input**. |
| **History** | Browse completed runs, click a thumbnail to open the full source image, download that run’s ZIP or PDF, or select its source image for a new run from **Input**. |

## 1. Set up the three tabs and image sources

- Rework the existing Gradio layout into **Input**, **Output**, and **History**. Default to **Input** and the upload source. Reuse the bundled sample list and route all three sources through the same image loading and validation path. Keep the source image available for reports, History, and reanalysis.
- Track the selected image, draft, parameters, and active finalized result per browser session. Changing the source image or clicking **Reset** clears the draft and pen marks. **Reset** also clears the active Output and restores the Balanced preset. Saved runs remain available in History. [Current Gradio app](../cell_seg/app.py), [Current defaults](../cell_seg/config.py)

## 2. Add the segmentation preview and review controls

- Run the current Compact U-Net and watershed pipeline with the Balanced defaults on the first click of **Segmentation Cell**. Once it succeeds, show the numbered segmentation overlay in **Input**, reveal the existing presets and sliders, and enable **Allow**. Keep the histogram, statistics, downloads, and History entry gated on confirmation.
- Provide **Zoom in**, **Zoom out**, and **Fit** on the preview. Apply zoom to the display and map pen marks back to the processed image. Reuse **Segment with these settings** to refresh the draft and retain the strokes for the current image. If **Allow** is clicked with pending parameter changes, apply those values before processing the strokes and finalizing. Use the existing probability cache for changes that affect only postprocessing. [Current Gradio app](../cell_seg/app.py), [Pipeline](../cell_seg/core/pipeline.py)

## 3. Use pen marks to split touching cells

- Use a one-click **Pen** toggle with a fixed, conspicuous color and an undo or clear control. Keep the strokes on a transparent layer over the segmented image. Read that layer separately from the overlay, and align its coordinates to the processed label map at every zoom level. Start with Gradio’s `ImageEditor` and verify zoom and layer alignment on the development and portable versions. [Gradio ImageEditor source for the pinned portable release](https://github.com/gradio-app/gradio/blob/gradio%406.30.0/gradio/components/image_editor.py)
- Treat a line drawn across a merged cell region as a boundary guide. Use the foreground on each side to guide a watershed split within the marked region. Show a message and return to review if a stroke fails to produce a valid split, for example when it stops inside the merged region or leaves a fragment below the minimum area. If revised parameters already separated the cells at the marked boundary, retain that split. **Allow** also supports confirming a preview without pen edits.
- Pass the final labels through the existing cell analyzer to renumber the cells and update the overlay, count, measurements, and exports. Verify the correction on a known merged region. [Watershed splitter](../cell_seg/core/watershed.py), [Cell analyzer](../cell_seg/core/analysis.py), [scikit-image watershed reference](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed)

## 4. Render the finalized Output and share one set of statistics

- Reuse the current numbered viewer, diagnostic layers, cell-area histogram, per-cell table, and CSV generation. Show the numbered overlay as the default. Keep the raw source image available through Input, History, and the PDF.
- Reuse the current count, mean, median, standard deviation, and min–max range. Add minimum area, maximum area, and total area from the same existing `area_px` measurements. Use the same values for Output, History, and the report. Report areas in processed `px²` and include the existing downscaling notice when applicable. For zero cells, show a zero count and total area, an empty histogram, and no min/max/range values. [Current range display](../cell_seg/app.py#L268), [Analysis and histogram](../cell_seg/core/analysis.py), [Image sizing](../cell_seg/core/pipeline.py)

## 5. Export the per-cell masks and ZIP

- Generate one black-and-white PNG per confirmed cell from the final label map. Each mask uses the full processed image dimensions, as in the supplied DSB2018 example. In the Output mask gallery, place the cell number and area below each preview. Use filenames such as `cell_0001_area_128px2.png` so the same information travels with the binary PNG and the ID matches the overlay and CSV.
- Offer **Download ZIP** in Output and History. The archive contains `cells.csv` and a `masks/` folder. An approved zero-cell run has a header-only CSV and an empty masks folder. [Reference mask folder](../datasets/dsb2018/stage1_train/0a7d30b252359a10fd298b638b90cb9ada3acced4e0c0e5a3692013f432ee4e9/masks), [Python ZIP reference](https://docs.python.org/3/library/zipfile.html)

## 6. Generate the PDF automatically

- Build a reusable backend report layout using the existing Matplotlib dependency. Populate it automatically when **Allow** succeeds with the original microscopy image, final segmentation date and time with time zone, cell-area histogram, total count, mean, median, standard deviation, area range, minimum, maximum, and sum. Keep chart and report text legible at print size. Include the downscaling note where applicable and omit the per-cell mask images.
- Save one PDF per run and expose the same file through **Download PDF** in Output and History. [Matplotlib PDF example](https://matplotlib.org/stable/gallery/misc/multipage_pdf.html)

## 7. Store completed runs and build the History table

- Use local SQLite for the run serial number, confirmation timestamp, source information, finalized parameters, and summary measurements. Keep the source image, thumbnail, and downloadable files under an app-owned per-run folder. Publish the History row after the files are ready, and use a stable run ID so repeated clicks or retries do not duplicate a run. Keep existing standalone CSV files accessible on disk. Start structured History with confirmed runs from the new workflow, since the current CSV export contains cell rows and lacks the source image and masks needed to reconstruct a complete entry. [Current CSV export](../cell_seg/app.py#L310), [Python SQLite reference](https://docs.python.org/3/library/sqlite3.html)
- Include all **13 requested columns** in the listed order. **Number** is the run serial. The remaining columns are **Image**, **Time & Date**, **Cells detected**, **Mean area**, **Median area**, **Std. deviation**, **Area range**, **Cell size min**, **Cell size max**, **Cell size sum**, **Download ZIP**, and **Download PDF**.
- Open a full-resolution image popup when the thumbnail is clicked. Show the newest runs first. Populate the Input history selector from the saved source images and create a fresh draft when one is selected. Verify that history and its files are readable after restarting the app.

## 8. Verify the complete workflow

- Run the existing pipeline, watershed, analysis, and visualization tests. Check upload, samples, history reuse, reset, invalid images, and that drafts stay out of History. Use the dense-touching sample to exercise the editor and a known merged case to verify that a boundary changes the intended labels and count.
- Check zoom alignment on large and downscaled images, parameter changes before **Allow**, repeated clicks, a failed save followed by retry, and zero-cell output. Verify that the count matches the number of CSV rows and mask PNGs, that each PNG’s foreground pixel count matches its CSV area, and that Output, History, and PDF agree on measurements. Open both downloads from both tabs.
- Smoke-test the three tabs, pen, and downloads from the normal launcher and the offline Windows portable package. [Portable launcher instructions](../portable/HOW_TO_RUN.txt)
