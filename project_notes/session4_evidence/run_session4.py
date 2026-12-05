"""Run from the repository root with PYTHONPATH=cell_seg."""
import csv
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "session3_evidence"))
import run_session3 as prior
import benchmark_local_unets as benchmark
from config import COMPACT_WEIGHTS_PATH, OUTPUTS_DIR, SAMPLES_DIR, Params
from core.compact_unet import CompactUNet, predict
from core.pipeline import CellCountingPipeline
from training.dataset import read_instances, split_ids

TUNED = "FG96_watershed"


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_labels(sample, shape):
    ids = read_instances(sample)
    assert ids.shape == shape and ids.dtype == np.int32
    return ids


def verify_resize(ids, size):
    resized = cv2.resize(ids.astype(np.float32), (size, size),
                         interpolation=cv2.INTER_NEAREST)
    assert np.isin(np.unique(resized), np.unique(ids)).all()


def evaluate(candidates, examples, demos=False):
    rows = []
    for name, (path, size, params) in candidates.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert type(state["input_size"]) is int and state["input_size"] == size
        model = CompactUNet()
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        pipe = CellCountingPipeline(device=torch.device("cpu"))
        with patch.object(pipe, "_prob", side_effect=lambda image, gray, p: predict(model, gray, size)):
            pipe.run(examples[0][1], params)
            for sid, image, gt in examples:
                start = time.perf_counter()
                result = pipe.run(image, params)
                elapsed = time.perf_counter() - start
                assert result.prob.shape == result.mask.shape == result.labels.shape == gt.shape
                assert result.prob.dtype == np.float32 and (0 <= result.prob.min() <= result.prob.max() <= 1)
                assert result.mask.dtype == np.uint8 and np.isin(np.unique(result.mask), (0, 255)).all()
                assert result.labels.dtype == np.int32
                areas = np.bincount(result.labels.ravel())
                assert [c.id for c in result.cells] == list(range(1, len(areas)))
                assert [c.area for c in result.cells] == areas[1:].tolist()
                gray = result.images["preprocessed"]
                dist, _ = pipe.splitter.run(gray, result.mask, params.peak_ratio, params.min_dist)
                _, _, seeds = prior.markers(pipe, result.mask, dist, params)
                metrics = prior.scores(gt, result.labels)
                assert result.count == metrics["predicted"]
                rows.append(dict(setting=name, image=sid, **metrics, markers=int(seeds.max()),
                                 pipeline_s=elapsed))
                if demos:
                    folder = OUT / sid
                    folder.mkdir(exist_ok=True)
                    Image.fromarray(result.images["overlay"]).save(folder / f"{name}.png")
                    pipe.analyzer.to_dataframe(result.cells).to_csv(folder / f"{name}_cells.csv", index=False)
        print(f"Evaluated {name}", flush=True)
    return rows


def summary(rows, candidates):
    table = prior.summarize(rows, candidates)
    for row in table:
        elapsed = [r["pipeline_s"] for r in rows if r["setting"] == row["setting"]]
        row.update(mean_ms=1000 * float(np.mean(elapsed)), median_ms=1000 * float(np.median(elapsed)))
    return sorted(table, key=lambda row: (-row["f1"], row["absolute_error"], row["setting"] != TUNED))


def fit(splits):
    size, epochs, seed = 160, 2, 45
    def validate(sample):
        with Image.open(sample / "images" / f"{sample.name}.png") as source:
            ids = checked_labels(sample, (source.height, source.width))
        verify_resize(ids, size)
        return ids

    with patch.object(benchmark, "split_ids", return_value=splits), patch.object(
            benchmark, "read_instances", side_effect=validate):
        images, targets = benchmark.training_data(prior.ROOT, CellCountingPipeline().preprocessor, size)
    # Reuse the benchmark optimizer, loss and loop, initializing from the saved 128 foreground model.
    def warm_model():
        model = CompactUNet()
        state = torch.load(OUTPUTS_DIR / "unet_foreground_128.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        return model

    name = "unet_foreground_160_experimental"
    start = time.perf_counter()
    with patch.object(benchmark, "CompactUNet", side_effect=warm_model), patch.object(
            benchmark, "OUTPUTS_DIR", OUT):
        benchmark.train(images, targets[:, :1], name, size, epochs, seed)
    save_json("training.json", dict(seed=seed, epochs=epochs, input_size=size, train_images=len(images),
                                    batch_size=16, updates=epochs * ((len(images) + 15) // 16),
                                    optimizer="Adam", lr=.002, loss="BCE + Dice", device="cpu",
                                    warm_start="unet_foreground_128.pth", fit_seconds=time.perf_counter()-start))
    return OUT / f"{name}.pth"


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    prior.OUT = OUT
    prior.check_scores()
    splits = split_ids(str(prior.ROOT))
    handoff = json.loads((OUT.parent / "session3_evidence/run.json").read_text())
    assert splits["val"] == handoff["validation_ids"]
    external = Path("datasets/evaluation/BBBC003/ground_truth_counts.csv")
    with external.open(newline="", encoding="utf-8") as file:
        external_ids = [row["image"] for row in csv.DictReader(file)]
    assert len(set().union(*map(set, splits.values()))) == sum(map(len, splits.values()))
    save_json("splits.json", dict(seed=42, dsb=splits, external_manifest=str(external), external=external_ids))
    calibration = json.loads((OUTPUTS_DIR / "local_unet_calibration.json").read_text())
    base = Params(**calibration["unet_foreground_96"])
    assert base == prior.BASE
    tuned = Params(**handoff["settings"][handoff["selected"]])
    original_hash = digest(COMPACT_WEIGHTS_PATH)
    assert original_hash == handoff["sha256"] == digest(OUTPUTS_DIR / "unet_foreground_96.pth")
    candidates = {"FG96_balanced": (COMPACT_WEIGHTS_PATH, 96, base),
                  TUNED: (COMPACT_WEIGHTS_PATH, 96, tuned)}
    for short, key in (("FG128", "unet_foreground_128"), ("Boundary128", "unet_boundary_128")):
        path = OUTPUTS_DIR / f"{key}.pth"
        candidates[f"{short}_matched"] = (path, 128, tuned)
        calibrated = Params(**calibration[key])
        candidates[f"{short}_calibrated"] = (path, 128, calibrated)
        candidates[f"{short}_calibrated_watershed"] = (
            path, 128, replace(tuned, thresh=calibrated.thresh))
    examples = []
    for sid in splits["val"]:
        sample = prior.ROOT / sid
        image = prior.decode(sample / "images" / f"{sid}.png")
        gt = checked_labels(sample, image.shape[:2])
        for size in (96, 128, 160):
            verify_resize(gt, size)
        examples.append((sid, image, gt))
    rows = evaluate(candidates, examples)
    table = summary(rows, candidates)
    with (OUT.parent / "session3_evidence/validation_per_image.csv").open(newline="", encoding="utf-8") as f:
        historical = {(r["setting"], r["image"]): r for r in csv.DictReader(f)}
    for row in rows:
        names = {"FG96_balanced": "Balanced", TUNED: handoff["selected"]}
        if row["setting"] in names:
            old = historical[(names[row["setting"]], row["image"])]
            for field in ("f1", "predicted", "merges", "splits", "missed", "markers"):
                assert row[field] == float(old[field]), (row, old, field)
    prior.write_csv("saved_checkpoint_summary.csv", table)
    prior.write_csv("validation_per_image.csv", rows)
    # The dense handoff identifies missing foreground independently of seed placement.
    path = fit(splits)
    experiment = {"FG160_watershed": (path, 160, tuned)}
    rows.extend(evaluate(experiment, examples))
    candidates.update(experiment)
    table = summary(rows, candidates)
    prior.write_csv("validation_per_image.csv", rows)
    prior.write_csv("validation_summary.csv", table)
    baseline = next(row for row in table if row["setting"] == TUNED)
    selected = table[0]["setting"] if table[0]["f1"] > baseline["f1"] else TUNED
    save_json("lock.json", dict(selected=selected, criterion="strictly higher mean image F1 than Session 3; ties by count MAE",
                              device="CPU", processor=os.environ.get("PROCESSOR_IDENTIFIER"),
                              torch=torch.__version__, torch_threads=4, opencv_threads=1,
                              candidates={name: dict(path=str(path.relative_to(Path.cwd()) if path.is_absolute() else path),
                                                     sha256=digest(path), size=size, params=asdict(p))
                                          for name, (path, size, p) in candidates.items()}))
    demos = []
    for file in sorted(SAMPLES_DIR.glob("*.png")):
        with Image.open(SAMPLES_DIR / "gt" / f"{file.stem}_labels.png") as reference:
            demos.append((file.stem, prior.decode(file), np.array(reference)))
    prior.write_csv("demonstrations.csv", evaluate(candidates, demos, demos=True))
    assert digest(COMPACT_WEIGHTS_PATH) == original_hash
    print(f"Locked {selected}", flush=True)


if __name__ == "__main__":
    main()
