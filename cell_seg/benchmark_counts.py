"""Exploratory count benchmark for three Cellpose 3 checkpoints."""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

from config import OUTPUTS_DIR
from training.dataset import read_instances, split_ids
from utils.metrics import cell_precision_recall

CHECKPOINTS = ("nucleitorch_0", "cyto3", "livecell_cp3")


def cases(dsb, external, limit):
    with (external / "ground_truth_counts.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            yield "BBBC003", external / row["image"], int(row["ground_truth_count"])

    ids = split_ids(str(dsb))["test"]
    indices = np.linspace(0, len(ids) - 1, min(len(ids), limit), dtype=int)
    for index in indices:
        sample_id = ids[index]
        sample = dsb / sample_id
        count = sum(1 for _ in (sample / "masks").glob("*.png"))
        yield "DSB2018", sample / "images" / f"{sample_id}.png", count


def read_image(path):
    if path.suffix.lower() in {".tif", ".tiff"}:
        return tifffile.imread(path)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").convert("L"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsb", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--dsb-limit", type=int, default=15)
    parser.add_argument("--models", nargs="+", choices=CHECKPOINTS, default=CHECKPOINTS)
    args = parser.parse_args()
    if args.dsb_limit < 1:
        parser.error("--dsb-limit must be positive")

    sys.path.insert(0, str(OUTPUTS_DIR / "benchmark_packages"))
    from cellpose import models

    torch.set_num_threads(4)
    checkpoints = OUTPUTS_DIR / "benchmark_models"
    for name in args.models:
        path = checkpoints / name
        if not path.is_file() or path.stat().st_size == 0:
            parser.error(f"Missing checkpoint: {path}")
    networks = {
        name: models.CellposeModel(gpu=False, pretrained_model=str(checkpoints / name))
        for name in args.models
    }
    results = OUTPUTS_DIR / "count_benchmark.csv"
    fields = ("dataset", "image", "ground_truth", "model", "predicted_count", "seconds",
              "instance_f1_at_0.5")
    with results.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for dataset, path, ground_truth in cases(args.dsb, args.external, args.dsb_limit):
            image = read_image(path)
            reference = read_instances(path.parent.parent) if dataset == "DSB2018" else None
            predictions = []
            duration = 0.0
            for name, network in networks.items():
                start = time.perf_counter()
                labels, _, _ = network.eval(image, channels=[0, 0])
                elapsed = time.perf_counter() - start
                count = np.count_nonzero(np.unique(labels))
                f1 = ""
                if reference is not None:
                    precision, recall = cell_precision_recall(labels, reference)
                    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                writer.writerow((dataset, path.name, ground_truth, name, count, elapsed, f1))
                predictions.append(count)
                duration += elapsed
            if len(predictions) == 3:
                writer.writerow(
                    (dataset, path.name, ground_truth, "median_of_three",
                     statistics.median(predictions), duration, "")
                )
            file.flush()
            print(dataset, path.name, ground_truth, predictions, flush=True)


if __name__ == "__main__":
    main()
