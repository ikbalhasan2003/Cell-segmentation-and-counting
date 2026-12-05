# Cell counting benchmark results

## Data and method

- **DSB 2018** — 536 images for training, 67 for validation, and 67 for testing, using the repository's seed-42 split. Ground-truth counts are the number of annotated instance masks per image.
- **BBBC003v1** — All 15 external DIC mouse-embryo images and the published manual counts. These images were used for evaluation. This benchmark measures transfer to a different imaging domain. [Dataset source](https://bbbc.broadinstitute.org/BBBC003)
- **Models** — Three compact U-Net checkpoints trained from scratch for five epochs each on CPU. The first two learned a binary foreground target at 96 × 96 and 128 × 128. The third learned a foreground target with boundaries between adjacent annotated nuclei removed at 128 × 128. All three used watershed and the same nine candidate postprocessing configurations. The configuration with the lowest mean absolute count error on DSB validation was selected per model.
- **Ensemble** — The median of the three per-image counts. This experiment combines counts. Its outputs do not include a combined instance mask.

## Calibrated test results

Mean absolute error (MAE) is measured in objects per image. Exact means the predicted count equals the reference count.

| Model | DSB 2018 MAE | DSB exact / 67 | BBBC003 MAE | BBBC003 exact / 15 |
|---|---:|---:|---:|---:|
| Foreground U-Net 96 | **8.76** | **11** | 7.13 | **1** |
| Foreground U-Net 128 | 10.25 | 10 | 9.13 | 0 |
| Boundary-target U-Net 128 | 11.85 | 9 | 16.47 | 0 |
| Three-model median | 9.28 | 8 | **6.87** | **1** |

The Foreground U-Net 96 is the best individual model in both tests by MAE. On DSB 2018, the median increases MAE by 0.52 and loses three exact matches against that checkpoint. On BBBC003, the median lowers MAE by 0.26 and ties the individual model for exact matches. With only 15 external images and one exact match, that result supports another trial of the ensemble, with a larger representative sample.

## Model group for the next project iteration

Use the **Foreground U-Net 96** as the primary model in a prototype, and run **Foreground U-Net 128** and **Boundary-target U-Net 128** as independent checks. Keep the primary model's instance mask and count paired. Show meaningful disagreement for human review, since a median count alone cannot identify which nuclei were merged, split, or missed. The primary-plus-review workflow is a proposed design. The benchmark measures the individual models and the median count.

For the next architecture-level comparison, evaluate the full ResNet-34 U-Net checkpoint, StarDist, and a Cellpose model with documented training data. The original ResNet-34 checkpoint was absent. Cellpose checkpoint transfers did not complete, and StarDist and YOLO were not run in this experiment. A StarDist fluorescence checkpoint trained on DSB 2018 requires overlap checks before interpreting its score on the DSB split as held out. The current benchmark reports counts only. Matching the reference count does not establish correct instance boundaries.

## Reproducibility

Run the calibrated benchmark from the repository root using the saved checkpoints.

```powershell
.\.venv\Scripts\python.exe cell_seg/benchmark_local_unets.py --dsb datasets/dsb2018/stage1_train --external datasets/evaluation/BBBC003 --reuse --calibrate
```

Omit `--reuse` to retrain the three compact U-Nets before evaluation.

- [Benchmark script](cell_seg/benchmark_local_unets.py)
- [Default-settings results](cell_seg/outputs/local_unet_counts.csv)
- [Calibrated per-image results](cell_seg/outputs/local_unet_calibrated_counts.csv)
- [Validation-selected parameters](cell_seg/outputs/local_unet_calibration.json)
- [BBBC003 ground-truth counts](datasets/evaluation/BBBC003/ground_truth_counts.csv)

The three compact model checkpoints are saved under `cell_seg/outputs/`. They use the architecture defined in the benchmark script.

## Follow-up comparison with ResNet-34, Cellpose, and StarDist

The follow-up used the same 67 DSB 2018 and 15 BBBC003 images. ResNet-34 U-Net was trained from scratch for eight epochs on 536 DSB images at 96 × 96 pixels. It reached validation Dice 0.816 at epoch 8. The inference pipeline ran at native image size and used one of nine watershed configurations selected on DSB validation. Cellpose 3.1.1.1 used the official nuclei checkpoint with grayscale input and default evaluation settings. StarDist 0.9.2 used the official fluorescence and H&E presets, with percentile normalization and their supplied thresholds. On BBBC003, the H&E preset received replicated grayscale as RGB.

| Model or count ensemble | DSB MAE | DSB exact / 67 | DSB mean instance F1 at IoU 0.5 | BBBC003 MAE | BBBC003 exact / 15 |
|---|---:|---:|---:|---:|---:|
| Compact Foreground U-Net 96 | 8.76 | 11 | — | 7.13 | 1 |
| ResNet-34 U-Net + Watershed | 23.60 | 8 | 0.625 | 18.00 | 0 |
| Cellpose 3 nuclei | 15.25 | 1 | 0.662 | 6.07 | 0 |
| StarDist fluorescence | 7.49 | 8 | 0.779 | 6.87 | 0 |
| StarDist H&E | 39.57 | 0 | 0.106 | 10.87 | 0 |
| Compact U-Net + ResNet-34 + Cellpose median | 9.00 | 10 | — | 4.80 | 1 |
| Compact U-Net + StarDist fluorescence + Cellpose median | 8.58 | 10 | — | 6.27 | 0 |

StarDist fluorescence was pretrained on a subset of DSB 2018. Image-level overlap with this project's test split was not checked, so its DSB scores and those of the ensemble containing it are exploratory. Cellpose checkpoint training-image overlap was also not checked. The independently held-out result for the locally trained compact model remains the comparison baseline. The new ResNet-34 checkpoint represents one short CPU training run, and its scores apply to that checkpoint. YOLO was not evaluated in this follow-up. [StarDist pretrained model provenance](https://github.com/stardist/stardist/blob/main/README.md), [Cellpose 3 model documentation](https://cellpose.readthedocs.io/en/v3.1.1.1/models.html)

The **Compact U-Net 96 + ResNet-34 + Cellpose nuclei** median gave the lowest count MAE on the external images. It produced one exact count and slightly increased DSB count MAE versus the compact model alone. For DSB-like microscopy, retain the compact model as the primary output and trial the three-model group for disagreement review. For a count-only BBBC003 prototype, the median is the strongest tested candidate. The ensembles were compared on the same evaluation images, so confirm the group choice on a fresh annotated set. Median count fusion provides no fused contours or area measurements.

- [ResNet-34 per-image scores](cell_seg/outputs/resnet34_counts.csv) and [calibration](cell_seg/outputs/resnet34_calibration.json)
- [Cellpose per-image scores](cell_seg/outputs/count_benchmark.csv)
- [StarDist per-image scores](cell_seg/outputs/stardist_counts.csv)
- [Compact U-Net, ResNet-34 and Cellpose median scores](cell_seg/outputs/diverse_ensemble_counts.csv)
- [Compact U-Net, StarDist and Cellpose median scores](cell_seg/outputs/stardist_cellpose_unet_ensemble.csv)
- [New benchmark checkpoint](cell_seg/outputs/resnet34_benchmark.pth)

## Final selection after retest

Select **Compact Foreground U-Net 96 + Watershed** as the single model for this project's current DSB-like nucleus counting and measurement workflow. Rerunning the saved compact checkpoints with validation calibration reproduced 8.76 mean absolute count error and 11 exact counts on 67 DSB test images. The compact U-Net, ResNet-34 and Cellpose median gave 9.00 mean absolute error and 10 exact counts on those images, though it lowered external BBBC003 mean absolute error from 7.13 to 4.80. The StarDist fluorescence comparisons on DSB may include images seen during StarDist training. The retest reused the same images.

The selected model undercounted 30 DSB test images and overcounted 26. Mean absolute error was 4.20 for the 55 images with fewer than 75 annotated nuclei, and 29.67 for the 12 images with 75 or more. On the largest-error image, the model counted 257 of 369 annotated nuclei by total count, with instance F1 of 0.198 at IoU 0.5. Mask inspection showed that 122 annotated nuclei had less than half their area covered by any prediction, and 32 predicted regions covered at least half the area of two or more annotated nuclei. The model resizes inputs to 96 × 96 for inference, which can discard small structures. Watershed separation also depends on the markers found within each foreground region.

- [Retest predictions](cell_seg/outputs/local_unet_calibrated_counts.csv)
- [Largest-error test image](datasets/dsb2018/stage1_train/0ea221716cf13710214dcd331a61cea48308c3940df1d28cfc7fd817c83714e1/images/0ea221716cf13710214dcd331a61cea48308c3940df1d28cfc7fd817c83714e1.png)
