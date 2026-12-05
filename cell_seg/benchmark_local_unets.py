"""Train compact U-Nets on DSB 2018 and compare counting on two test sets."""
import argparse
import csv
import json
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark_counts import cases, read_image
from config import OUTPUTS_DIR, Params
from core.analysis import CellAnalyzer
from core.compact_unet import CompactUNet, predict
from core.postprocess import MaskRefiner
from core.preprocess import Preprocessor
from core.watershed import WatershedSplitter
from training.dataset import read_instances, split_ids
from training.losses import BCEDiceLoss


def training_data(root, pre, size):
    images, targets = [], []
    for sid in split_ids(str(root))["train"]:
        sample = root / sid
        image = pre.run(read_image(sample / "images" / f"{sid}.png"))
        labels = read_instances(sample)
        labels = cv2.resize(labels.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)
        foreground = labels > 0
        boundary = np.zeros_like(foreground)
        boundary[1:] |= foreground[1:] & foreground[:-1] & (labels[1:] != labels[:-1])
        boundary[:, 1:] |= foreground[:, 1:] & foreground[:, :-1] & (labels[:, 1:] != labels[:, :-1])
        images.append(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA))
        targets.append((foreground, foreground & ~boundary))
    return (
        torch.from_numpy(np.stack(images)[:, None]).float() / 255,
        torch.from_numpy(np.asarray(targets)).float(),
    )


def train(images, targets, name, size, epochs, seed):
    torch.manual_seed(seed)
    if images.shape[-1] != size:
        images = nn.functional.interpolate(images, (size, size), mode="area")
        targets = nn.functional.interpolate(targets, (size, size), mode="nearest")
    batches = DataLoader(TensorDataset(images, targets), batch_size=16, shuffle=True)
    model = CompactUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_fn = BCEDiceLoss()
    for epoch in range(epochs):
        for batch, target in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), target)
            loss.backward()
            optimizer.step()
        print(f"{name} epoch {epoch + 1}/{epochs}", flush=True)
    torch.save({"model": model.state_dict(), "input_size": size},
               OUTPUTS_DIR / f"{name}.pth")
    return model.eval()


def count(prob, gray, params):
    mask = MaskRefiner().run(prob, params.thresh, params.kernel, params.min_area)
    _, labels = WatershedSplitter().run(gray, mask, params.peak_ratio, params.min_dist)
    return int(CellAnalyzer().renumber(labels, params.min_area).max())


def calibration(root, pre, models, variants):
    base = Params()
    options = [
        replace(base, thresh=threshold, kernel=kernel, min_dist=distance, min_area=area)
        for threshold in (0.35, 0.5, 0.65)
        for kernel, distance, area in ((3, 10, 20), (1, 5, 10), (3, 5, 20))
    ]
    errors = np.zeros((len(models), len(options)))
    for sid in split_ids(str(root))["val"]:
        sample = root / sid
        gray = pre.run(read_image(sample / "images" / f"{sid}.png"))
        truth = sum(1 for _ in (sample / "masks").glob("*.png"))
        for model_index, (model, (_, size, _, _)) in enumerate(zip(models, variants)):
            prob = predict(model, gray, size)
            for option_index, params in enumerate(options):
                errors[model_index, option_index] += abs(count(prob, gray, params) - truth)
    return [options[index] for index in errors.argmin(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsb", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--reuse", action="store_true", help="load existing compact U-Net checkpoints")
    parser.add_argument("--calibrate", action="store_true", help="select counting settings on DSB validation")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    pre = Preprocessor()
    variants = [
        ("unet_foreground_96", 96, 0, 42),
        ("unet_foreground_128", 128, 0, 43),
        ("unet_boundary_128", 128, 1, 44),
    ]
    if args.reuse:
        models = []
        for name, _, _, _ in variants:
            checkpoint = torch.load(OUTPUTS_DIR / f"{name}.pth", map_location="cpu", weights_only=True)
            model = CompactUNet()
            model.load_state_dict(checkpoint["model"])
            models.append(model.eval())
    else:
        images, targets = training_data(args.dsb, pre, 128)
        models = [
            train(images, targets[:, target:target + 1], name, size, args.epochs, seed)
            for name, size, target, seed in variants
        ]
    settings = [Params()] * len(models)
    result_name = "local_unet_counts.csv"
    if args.calibrate:
        settings = calibration(args.dsb, pre, models, variants)
        (OUTPUTS_DIR / "local_unet_calibration.json").write_text(json.dumps(
            {name: asdict(params) for (name, _, _, _), params in zip(variants, settings)},
            indent=2), encoding="utf-8")
        result_name = "local_unet_calibrated_counts.csv"
    with (OUTPUTS_DIR / result_name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "image", "ground_truth", "model", "predicted_count", "seconds"))
        for dataset, path, ground_truth in cases(args.dsb, args.external, 67):
            gray = pre.run(read_image(path))
            predictions = []
            duration = 0.0
            for model, (name, size, _, _), params in zip(models, variants, settings):
                start = time.perf_counter()
                prediction = count(predict(model, gray, size), gray, params)
                elapsed = time.perf_counter() - start
                writer.writerow((dataset, path.name, ground_truth, name, prediction, elapsed))
                predictions.append(prediction)
                duration += elapsed
            writer.writerow((dataset, path.name, ground_truth, "median_of_three",
                             statistics.median(predictions), duration))
            file.flush()


if __name__ == "__main__":
    main()
