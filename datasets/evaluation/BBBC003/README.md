# BBBC003v1 cell-count benchmark

The Broad Bioimage Benchmark Collection provides 15 differential interference contrast (DIC) images of mouse embryos and an integer reference cell count for each image. The source counts were made manually using Hoechst-stained confocal images. The 15 reference counts range from 8 to 26 cells. [Official dataset and citation guidance](https://bbbc.broadinstitute.org/BBBC003)

Use the images as an external count benchmark for models trained with DSB 2018. Match predictions to the image filenames in the reference count table. For each image, compute the absolute difference between the predicted and reference counts. Report the mean absolute error in cells, exact-count matches out of 15, and signed error to show undercounting or overcounting.

The reference counts support count evaluation. The source's embryo foreground masks describe the entire embryo, so individual-cell instance F1 cannot be derived from them. DIC images of embryos differ from many DSB 2018 images, so report these results as performance on this external imaging domain.
