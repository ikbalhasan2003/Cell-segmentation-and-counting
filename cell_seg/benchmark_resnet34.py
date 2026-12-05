"""Evaluate a trained ResNet-34 U-Net on both count benchmarks."""
import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from benchmark_counts import cases, read_image
from benchmark_local_unets import count
from config import OUTPUTS_DIR, Params
from core.pipeline import CellCountingPipeline
from training.dataset import read_instances, split_ids
from utils.metrics import cell_precision_recall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dsb", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Checkpoint missing: {args.weights}")
    torch.set_num_threads(4)
    pipeline = CellCountingPipeline(str(args.weights), torch.device("cpu"))
    baseline = Params()
    options = [
        replace(baseline, thresh=threshold, kernel=kernel, min_dist=distance, min_area=area)
        for threshold in (0.35, 0.5, 0.65)
        for kernel, distance, area in ((3, 10, 20), (1, 5, 10), (3, 5, 20))
    ]
    errors = np.zeros(len(options))
    for sid in split_ids(str(args.dsb))["val"]:
        sample = args.dsb / sid
        image, _ = pipeline._limit_size(read_image(sample / "images" / f"{sid}.png"))
        gray = pipeline.preprocessor.run(image, clip=baseline.clip, blur_k=baseline.blur_k)
        prob = pipeline._prob(image, gray, baseline)
        truth = sum(1 for _ in (sample / "masks").glob("*.png"))
        for index, option in enumerate(options):
            errors[index] += abs(count(prob, gray, option) - truth)
    params = options[int(errors.argmin())]
    (OUTPUTS_DIR / "resnet34_calibration.json").write_text(
        json.dumps(asdict(params), indent=2), encoding="utf-8")
    with (OUTPUTS_DIR / "resnet34_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "image", "ground_truth", "predicted_count",
                         "seconds", "instance_f1_at_0.5"))
        for dataset, path, truth in cases(args.dsb, args.external, 67):
            image = read_image(path)
            start = time.perf_counter()
            result = pipeline.run(image, params)
            duration = time.perf_counter() - start
            f1 = ""
            if dataset == "DSB2018":
                labels = read_instances(path.parent.parent)
                if labels.shape != result.labels.shape:
                    raise ValueError(f"Annotation and prediction dimensions differ for {path}")
                precision, recall = cell_precision_recall(result.labels, labels)
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            writer.writerow((dataset, path.name, truth, result.count, duration, f1))
            file.flush()


if __name__ == "__main__":
    main()
