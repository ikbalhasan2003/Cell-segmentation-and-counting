# AI Model Selection Procedure

**Project** — Microscopic Cell Image — Adhesion Segmentation & Automatic Counting

## 1. Problem and selection criteria

The software must identify each visible nucleus, count the nuclei, and measure each object's pixel area and boundary. Nuclei vary in size, and adjacent nuclei sometimes touch. A suitable method therefore needs to retain small nuclei, avoid splitting large nuclei into fragments, and separate touching nuclei. The Data Science Bowl 2018 masks used in this project annotate nuclei. Whole-cell boundary accuracy would require corresponding whole-cell annotations.

## 2. Existing method

The current system uses a ResNet-34 U-Net to predict a foreground probability for every pixel. Thresholding and morphological processing produce a binary mask. Distance-transform peaks then serve as watershed markers, and the final regions are counted and measured.

The U-Net can correctly identify foreground pixels even when two nuclei form one connected region. Watershed can split that region if it finds suitable markers. One marker can leave two nuclei merged, while extra markers can split one nucleus. In the existing implementation, increasing the minimum peak distance can suppress nearby markers, and increasing the minimum area can remove small objects. A boundary-aware U-Net is an optional extension. It would learn nucleus regions and boundaries from the instance annotations, and the boundary prediction could assist the separation stage.

## 3. Candidate models

| Model | Reason for considering it |
|---|---|
| ResNet-34 U-Net + Watershed | Existing baseline. It shows how much of the error comes from foreground prediction versus instance separation. |
| StarDist 2D | Represents each nucleus using a star-convex polygon. It is a candidate for crowded images with approximately round or oval nuclei. [StarDist paper](https://arxiv.org/abs/1806.03535) |
| Cellpose-SAM | A microscopy segmentation model to evaluate on images with varying nucleus sizes and shapes. [Cellpose model documentation](https://cellpose.readthedocs.io/en/latest/models.html) |
| CellSAM | A microscopy foundation model to consider if the project expands to whole-cell segmentation. [CellSAM paper](https://www.nature.com/articles/s41592-025-02879-w) |
| YOLO26-seg | An instance segmentation model for evaluating accuracy alongside inference speed. Fine-tuning requires per-object segmentation annotations, which can be derived from the dataset's instance masks. The YOLO detection variant provides bounding boxes. The segmentation variant also provides masks for area measurement. [Ultralytics segmentation documentation](https://docs.ultralytics.com/tasks/segment) |
| Mask R-CNN | A comparison model that predicts a box and a mask for each object. [Mask R-CNN paper](https://arxiv.org/abs/1703.06870) |
| Mask2Former | A transformer-based alternative that supports instance segmentation. [Mask2Former paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.pdf) |

The initial shortlist is **U-Net + Watershed, StarDist 2D, and Cellpose-SAM**. YOLO26-seg can be included if inference speed is a priority. The age of a model is recorded for context. Selection is based on performance on representative images.

## 4. Evaluation procedure

1. Prepare annotated images covering sparse nuclei, dense touching nuclei, low contrast, and a range of nucleus sizes. Retain one ground-truth mask per nucleus.
2. Use training and validation images for fitting and parameter selection. Reserve an independent test set representative of the intended microscopy images. Record the model and checkpoint used. The bundled dense sample has 87 annotated nuclei and is suitable for demonstration, but the project notes place it in the training split.
3. Tune the settings for each candidate on the validation set. Evaluate the selected settings on the same test images and record the hardware and image resolution used for timing.
4. Report **mean absolute count error** in nuclei per image, **instance F1** from one-to-one mask matching at an intersection-over-union (IoU) threshold of 0.5, and **runtime per image**. If boundary or area accuracy is important, also report mask IoU for matched nuclei and their absolute area error.
5. Review the errors by nucleus size and crowding. Record missed small nuclei, falsely split large nuclei, and merged touching nuclei. A predicted count of 87 can match an annotation count of 87 even if one nucleus was missed and another was split.

## 5. Optional ensemble

An ensemble combines predictions from several models. Start with StarDist 2D and Cellpose-SAM and include U-Net + Watershed when its trained checkpoint is available.

1. Align all predicted masks to the same image coordinates. Use mask IoU to identify predictions that refer to the same nucleus and count those as one object.
2. Flag split and merge disagreements, such as a single mask from one model overlapping two masks from another model. Examine these cases on the validation set and use the findings to choose a rule for accepting predictions or flagging uncertain regions for review.
3. Compare the ensemble with the best individual model on the held-out test set using the same metrics. Adopt it if the count and instance-level gains justify the extra processing time.

The model recommendations and ensemble in this document are proposed experiments. No comparison scores or winning model were established in this discussion.

## 6. References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI. [Paper](https://arxiv.org/abs/1505.04597)
2. Schmidt, U., Weigert, M., Broaddus, C., & Myers, G. (2018). *Cell Detection with Star-convex Polygons*. MICCAI. [Paper](https://arxiv.org/abs/1806.03535)
3. Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). *Cellpose: a generalist algorithm for cellular segmentation*. Nature Methods, 18, 100–106. [Paper](https://doi.org/10.1038/s41592-020-01018-x)
4. Pachitariu, M., Rariden, M., & Stringer, C. (2025). *Cellpose-SAM: superhuman generalization for cellular segmentation*. bioRxiv preprint. [Preprint](https://doi.org/10.1101/2025.04.28.651001)
5. *CellSAM: a foundation model for cell segmentation*. (2025). Nature Methods, 22, 2585–2593. [Paper and author list](https://doi.org/10.1038/s41592-025-02879-w)
6. He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). *Mask R-CNN*. ICCV. [Paper](https://openaccess.thecvf.com/content_ICCV_2017/html/He_Mask_R-CNN_ICCV_2017_paper.html)
7. Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., & Girdhar, R. (2022). *Masked-attention Mask Transformer for Universal Image Segmentation*. CVPR. [Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.pdf)

**Technical documentation**

- Ultralytics. *Instance Segmentation with Ultralytics YOLO*. Describes the YOLO26 segmentation models, mask outputs, and training interface. [Official documentation](https://docs.ultralytics.com/tasks/segment)
- Cellpose. *Models*. Describes the available Cellpose checkpoints and their model identifiers. [Official documentation](https://cellpose.readthedocs.io/en/latest/models.html)

## 7. Completed benchmark

The compact U-Net experiment evaluated three individual models and their median count on 67 held-out DSB 2018 images and 15 external BBBC003 images. The [benchmark results](AI_model_benchmark_results.md) include the accuracy table, experimental limitations, proposed model group, and links to the per-image predictions.
