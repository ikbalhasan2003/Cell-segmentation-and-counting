"""Screen official pretrained StarDist models on the two count datasets."""
import argparse
import csv
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from benchmark_counts import cases, read_image
from config import OUTPUTS_DIR
from training.dataset import read_instances
from utils.metrics import cell_precision_recall

MODELS = ("2D_versatile_fluo", "2D_versatile_he")


def single_batch_predict(network):
    """Run one batch directly instead of starting a tf.data worker pool per image."""
    def predict(batch, **kwargs):
        return [tensor.numpy() for tensor in network([batch], training=False)]

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsb", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(OUTPUTS_DIR / "stardist_packages"))
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tensorflow as tf
    from csbdeep.utils import normalize
    from stardist.models import StarDist2D

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model_dir = OUTPUTS_DIR / "benchmark_models"
    models = {}
    for name in MODELS:
        destination = model_dir / name
        destination.mkdir(exist_ok=True)
        with zipfile.ZipFile(model_dir / f"{name}.zip") as archive:
            for entry in ("config.json", "thresholds.json", "weights_best.h5"):
                (destination / entry).write_bytes(archive.read(entry))
        model = StarDist2D(None, name=name, basedir=str(model_dir))
        model.keras_model.predict = single_batch_predict(model.keras_model)
        models[name] = model

    with (OUTPUTS_DIR / "stardist_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "image", "ground_truth", "model",
                         "predicted_count", "seconds", "instance_f1_at_0.5"))
        for dataset, path, truth in cases(args.dsb, args.external, 67):
            gray = read_image(path)
            if dataset == "DSB2018":
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                reference = read_instances(path.parent.parent)
            else:
                rgb = np.repeat(gray[..., None], 3, axis=-1)
            for name, image in zip(MODELS, (gray, rgb)):
                start = time.perf_counter()
                labels, _ = models[name].predict_instances(normalize(image, 1, 99.8, axis=(0, 1)))
                duration = time.perf_counter() - start
                f1 = ""
                if dataset == "DSB2018":
                    precision, recall = cell_precision_recall(labels, reference)
                    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                writer.writerow((dataset, path.name, truth, name, int(labels.max()), duration, f1))
                file.flush()


if __name__ == "__main__":
    main()
