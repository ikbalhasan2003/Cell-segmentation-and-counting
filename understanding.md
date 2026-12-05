# Project understanding

This Introduction to AI course project segments nuclei in stained or fluorescence microscopy images, separates touching objects, and counts and measures the resulting instances. A local Gradio dashboard displays intermediate images, numbered contours, a size histogram, and a per-object table and CSV. The model predicts foreground pixels. The watershed and measurement stages determine the object count.

## Repository map

| Path | Role |
|---|---|
| `cell_seg/app.py` | Gradio dashboard, presets and parameter sliders, image and layer selection, status, and CSV export |
| `cell_seg/config.py` | Parameter defaults, artifact paths, and shared result types |
| `cell_seg/core/` | Preprocessing, U-Net inference, mask cleanup, watershed, measurements, and orchestration |
| `cell_seg/training/` | Dataset loading, augmentation, BCE plus Dice loss, training, and held-out evaluation |
| `cell_seg/tuning.py`, `cell_seg/ablation.py` | Validation grid search and sample-level comparison |
| `cell_seg/utils/` | Device selection, stage logging, display rendering, and evaluation metrics |
| `cell_seg/tests/`, `cell_seg/samples/` | Automated tests and three annotated examples |
| `cell_seg/weights/`, `cell_seg/outputs/` | Local checkpoint and generated files |
| `portable/` | Windows build script, dependency pins, launcher, and end-user instructions |
| `Docs/`, `Architechture.ai`, `project_notes/` | Course materials, design diagrams, and implementation history |

## From image to count

1. Both Gradio run buttons call the same callback, which converts slider inputs to a `Params` object and invokes `CellCountingPipeline.run`. Results populate the dashboard and are exported as a timestamped CSV in `cell_seg/outputs/`.
2. The pipeline validates the parameters and downscales images whose longest side exceeds 4096 pixels. `Preprocessor` accepts grayscale, RGB, or RGBA arrays with sides of at least 32 pixels and converts supported image dtypes to 8-bit grayscale. It applies CLAHE and optional Gaussian blur. Measurements use the processed image's pixel coordinates and area units, and a warning explains the downscale when it occurs.
3. `UNetSegmenter` lazily loads the ResNet34 U-Net checkpoint. It repeats grayscale into three channels, applies ImageNet normalization, reflect-pads to a multiple of 32, and crops the sigmoid output back to the processed image dimensions. Memory recovery retries with overlapping tiles and can move inference to CPU. The pipeline remembers the latest probability map by image content, shape, dtype, CLAHE clip limit, and blur size. Changing a downstream setting can reuse inference.
4. `MaskRefiner` uses a strict probability threshold, elliptical opening and closing, hole filling, and 8-connected component filtering. `WatershedSplitter` computes a foreground distance transform, selects peaks relative to each component's own maximum, ensures each component has a seed, and runs watershed on the negative distance map within the mask.
5. `CellAnalyzer` filters small watershed regions and assigns consecutive IDs in approximate reading order. IDs in the label map, numbered overlay, and CSV agree. Each row gives the area in pixels squared, centroid in row/column order, and a bounding box in min-row, min-column, max-row, max-column order with exclusive upper bounds.

`PipelineResult` contains the count, cell records, warnings, display layers, and raw arrays. The probability map is float32 in [0, 1], the binary mask is uint8 with values 0 and 255, and the final instance map is int32 with zero as background. The binary mask describes cleaned foreground before watershed and final instance filtering. Use the raw arrays for evaluation. The display layer labeled distance map with seeds uses the final label regions to place its markers.

Defaults in `Params` are CLAHE clip 2.0, blur 3, threshold 0.5, morphology kernel 3, peak ratio 0.4, minimum peak distance 10, and minimum area 20. Minimum area applies both before and after watershed, so it can remove a small isolated foreground component or a small watershed fragment. The historical mockup used kernel 5 and minimum area 50. For present behavior, use the code defaults and check the active UI preset.

## Training and evaluation

- The DSB 2018 loader expects `stage1_train/<id>/images/<id>.png` and `stage1_train/<id>/masks/*.png`. It builds a deterministic 80/10/10 split with seed 42, combines instance masks into binary training targets, caches preprocessed and resized images in RAM, and applies paired augmentation on the training split.
- Training defaults to 256 × 256 inputs, batch size 8, Adam at 0.0001, and up to 50 epochs with patience 8. The checkpoint follows the best validation Dice. Training writes history, curves, and test metrics, including mask overlap at resized and native resolution and native-resolution instance precision, recall, and count error.
- Tuning reuses the probability map per image, ranks 288 downstream parameter combinations by validation instance F1, then evaluates the selected and default settings on the test split. Ablation compares four settings on the dense sample and produces a CSV and figure with count, overlap, image similarity, instance scores, and cached-run timing.
- Samples cover sparse (11 annotated nuclei), dense touching (87), and low-contrast (12) cases. Their binary masks and instance IDs are in `samples/gt/`. The project history records that the dense and low-contrast examples fell in the training split and the sparse image in the test split. Treat sample runs as demonstrations. Dense images can have reasonable binary overlap while merged objects still lower the count.

## Workspace status

The source, fixtures, and sample images are present. This copy contains the weights and outputs directories as placeholders, so inference, tuning, ablation, and the portable build need a trained `cell_seg/weights/unet_cells.pth`. The full training dataset is also external. The metrics and test results recorded in `project_notes/` describe earlier runs. This review did not reproduce them.
