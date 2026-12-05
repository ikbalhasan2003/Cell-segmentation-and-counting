"""Run from repository root with PYTHONPATH=cell_seg."""
import csv
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import shutil
import time
from unittest.mock import patch

import cv2
from gradio_client import Client, handle_file
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries
import torch

import app
from core.watershed import CONNECTIVITY
from training.dataset import SPLIT_SEED, read_instances, split_ids

OUT = Path(__file__).resolve().parent
ROOT = Path("datasets/dsb2018/stage1_train")
DENSE = "Dense, touching clumps"
BASE = app.DEFAULTS


def overlaps(truth, pred):
    assert truth.shape == pred.shape
    true_ids, t = np.unique(truth, return_inverse=True)
    pred_ids, p = np.unique(pred, return_inverse=True)
    table = np.bincount(t.ravel() * len(pred_ids) + p.ravel(),
                        minlength=len(true_ids) * len(pred_ids))
    table = table.reshape(len(true_ids), len(pred_ids))
    return (true_ids[true_ids > 0], pred_ids[pred_ids > 0],
            table[true_ids > 0][:, pred_ids > 0],
            table.sum(1)[true_ids > 0], table.sum(0)[pred_ids > 0])


def scores(truth, pred):
    tids, pids, inter, ta, pa = overlaps(truth, pred)
    iou = inter / (ta[:, None] + pa - inter)
    eligible = iou >= .5
    # One additional eligible edge outweighs the IoU sum of any assignment.
    weight = eligible * (min(iou.shape) + 1 + iou)
    r, c = linear_sum_assignment(weight, maximize=True)
    nt, npred, tp = len(tids), len(pids), int(eligible[r, c].sum())
    frac = inter / ta[:, None]
    union = frac.sum(1)
    return dict(reference=nt, predicted=npred, tp=tp, fp=npred-tp, fn=nt-tp,
                precision=tp/npred if npred else float(nt == 0),
                recall=tp/nt if nt else float(npred == 0),
                f1=2*tp/(nt+npred) if nt+npred else 1.,
                signed_error=npred-nt, absolute_error=abs(npred-nt),
                merges=int(((frac >= .5).sum(0) >= 2).sum()),
                splits=int(((frac >= .2).sum(1) >= 2).sum()),
                missed=int((union == 0).sum()), under_half=int((union < .5).sum()))


def check_scores():
    truth = np.array([[1, 1, 2, 2]])
    blank = np.zeros_like(truth)
    merged = scores(truth, np.ones_like(truth))
    split = scores(np.ones_like(truth), truth)
    assert scores(truth, truth)["f1"] == 1
    assert (merged["tp"], merged["merges"], merged["fn"]) == (1, 1, 1)
    assert (split["tp"], split["splits"], split["fp"]) == (1, 1, 1)
    assert scores(blank, blank)["f1"] == 1
    assert scores(truth, blank)["missed"] == 2
    assert scores(blank, truth)["fp"] == 2


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def decode(file):
    with Image.open(file) as image:
        return np.array(image.convert("RGB"))


def stages(pipe, image, p):
    gray = pipe.preprocessor.run(image, p.clip, p.blur_k)
    prob = pipe._prob(image, gray, p)
    mask = pipe.refiner.run(prob, p.thresh, p.kernel, p.min_area)
    return gray, prob, mask


def split(pipe, gray, mask, p):
    dist, raw = pipe.splitter.run(gray, mask, p.peak_ratio, p.min_dist)
    return dist, pipe.analyzer.renumber(raw, p.min_area)


def summarize(rows, settings):
    result = []
    for name in settings:
        group = [row for row in rows if row["setting"] == name]
        means = {k: float(np.mean([row[k] for row in group])) for k in (
            "precision", "recall", "f1", "signed_error", "absolute_error",
            "merges", "splits", "missed", "under_half", "markers")}
        totals = {k: sum(row[k] for row in group) for k in ("tp", "fp", "fn")}
        tp = totals["tp"]
        result.append(dict(setting=name, images=len(group), **means, **totals,
                           micro_f1=2*tp/(2*tp+totals["fp"]+totals["fn"])))
    return result


def markers(pipe, mask, dist, p):
    components, n = ndimage.label(mask > 0, structure=CONNECTIVITY)
    seeds = (pipe.splitter._seeds(dist, components, n, p.peak_ratio, p.min_dist)
             if n else np.zeros(mask.shape, bool))
    marker_labels, _ = ndimage.label(seeds, structure=CONNECTIVITY)
    return components, seeds, marker_labels


def diagnostic(folder, image, gt, prob, mask, dist, labels, components, seeds, marker_labels):
    tids, pids, inter, area, _ = overlaps(gt, labels)
    fractions = inter / area[:, None]
    region = labels == 10
    cluster = tids[fractions[:, list(pids).index(10)] >= .5] if region.any() else []
    component_ids = np.unique(components[region])
    outline = find_boundaries(gt, mode="inner")
    covered = np.bincount(gt.ravel(), weights=(mask > 0).ravel())[tids] / area
    write_csv(str(folder.relative_to(OUT) / "foreground_coverage.csv"), [
        dict(reference_id=int(t), above_threshold=float((prob[gt == t] > BASE.thresh).mean()),
             refined_fraction=float(f), final_fraction=float(fr.sum()))
        for t, f, fr in zip(tids, covered, fractions)
    ])
    np.savez_compressed(folder / "balanced_stages.npz", probability=prob, mask=mask,
                        distance=dist, components=components, seeds=seeds,
                        markers=marker_labels)
    crops = {"full": (slice(None), slice(None))}
    details = {}
    if folder.name.startswith("02"):
        assert len(cluster) == 15
        cluster_mask = np.isin(gt, cluster)
        y, x = np.where(region | cluster_mask)
        crops["region10"] = (slice(max(0, y.min()-8), y.max()+9),
                             slice(max(0, x.min()-8), x.max()+9))
        details = dict(region10_reference_ids=cluster.tolist(),
                       component_ids=component_ids.tolist(),
                       component_markers=int(np.unique(marker_labels[
                           np.isin(components, component_ids) & (marker_labels > 0)]).size),
                       component_final_labels=np.unique(labels[
                           np.isin(components, component_ids) & (labels > 0)]).tolist(),
                       component_cluster_coverage={
                           str(t): float(np.isin(components[gt == t], component_ids).mean())
                           for t in cluster},
                       zero_foreground_ids=tids[covered == 0].tolist(),
                       under_half_foreground_ids=tids[covered < .5].tolist())
    for name, crop in crops.items():
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        panels = (("Input", image, None), ("Foreground probability", prob, "viridis"),
                  ("Refined mask", mask, "gray"), ("Distance + actual seeds", dist, "magma"),
                  ("Final labels", labels, "nipy_spectral"),
                  ("Missing foreground (red)", (gt > 0) & (mask == 0), "Reds"))
        for ax, (title, data, cmap) in zip(axes.flat, panels):
            kwargs = {"vmin": 0, "vmax": 1} if title in (panels[1][0], panels[-1][0]) else {}
            ax.imshow(data[crop], cmap=cmap, interpolation="nearest", **kwargs)
            ax.imshow(np.ma.masked_where(~outline[crop], outline[crop]),
                      cmap="cool", vmin=0, vmax=2, alpha=.7, interpolation="nearest")
            if data is dist:
                y, x = np.where(seeds[crop])
                ax.scatter(x, y, marker="+", color="lime", s=32)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle("Balanced | cyan: reference outlines")
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)
    return details


def live(settings, pipe, metadata, names):
    capture = {}
    original_run = app.CellCountingPipeline.run

    def record(self, image, p):
        start = time.perf_counter()
        result = original_run(self, image, p)
        capture.update(image=image.copy(), result=result, p=p, device=str(self.device),
                       pipeline_s=time.perf_counter()-start)
        return result

    rows = []
    with patch.object(app.CellCountingPipeline, "run", record):
        ui = app.build_ui()
        button = next(c["id"] for c in ui.config["components"]
                      if c["type"] == "button" and c["props"].get("value") == "Segment cells")
        endpoint = next(d["api_name"] for d in ui.config["dependencies"]
                        if (button, "click") in map(tuple, d["targets"]))
        try:
            url = ui.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True,
                            theme=app.THEME, css=app.CSS)[1]
            metadata.setdefault("urls", []).append(url)
            client = Client(url, verbose=False)
            for name in names:
                p = settings[name]
                values = [getattr(p, slider[0]) for slider in app.SLIDERS]
                if name in ("Balanced", "Dense"):
                    preset = app.DEFAULT_PRESET if name == "Balanced" else DENSE
                    assert list(client.predict(preset, api_name="/apply_preset")[:6]) == values
                for file, expected in zip(sorted(app.SAMPLES_DIR.glob("*.png")), (11, 87, 12)):
                    gt_file = app.SAMPLES_DIR / "gt" / f"{file.stem}_labels.png"
                    with Image.open(gt_file) as ref:
                        gt = np.array(ref)
                    assert np.count_nonzero(np.unique(gt) > 0) == expected
                    start = time.perf_counter()
                    out = client.predict(handle_file(file), *values, api_name="/" + endpoint)
                    client_s = time.perf_counter()-start
                    res = capture["result"]
                    image = capture["image"]
                    assert np.array_equal(image, decode(file)) and capture["p"] == p
                    gray, prob, mask = stages(pipe, image, p)
                    dist, labels = split(pipe, gray, mask, p)
                    for a, b in ((res.prob, prob), (res.mask, mask), (res.labels, labels)):
                        np.testing.assert_array_equal(a, b)
                    with open(out[7], newline="") as file_csv:
                        ids = [int(row["id"]) for row in csv.DictReader(file_csv)]
                    assert ids == np.unique(labels[labels > 0]).tolist()
                    assert int(re.search(r'Cells detected</div><div class="v">(\d+)', out[6])[1]) == len(ids) == res.count
                    folder = OUT / file.stem
                    folder.mkdir(exist_ok=True)
                    shutil.copyfile(gt_file, folder / "reference.png")
                    shutil.copyfile(out[0], folder / f"{name}_overlay.png")
                    shutil.copyfile(out[7], folder / f"{name}_cells.csv")
                    Image.fromarray(labels.astype(np.uint16)).save(folder / f"{name}_labels.png")
                    components, seeds, marker_labels = markers(pipe, mask, dist, p)
                    if name == "Balanced":
                        details = diagnostic(folder, image, gt, prob, mask, dist, labels,
                                             components, seeds, marker_labels)
                        metadata.update(details)
                        assert res.count == {11: 11, 87: 43, 12: 50}[expected]
                    rows.append(dict(setting=name, image=file.stem, **scores(gt, labels),
                                     markers=int(marker_labels.max()), device=capture["device"],
                                     pipeline_s=capture["pipeline_s"], client_s=client_s,
                                     csv_rows=len(ids)))
        finally:
            ui.close()
    return rows


def main():
    check_scores()
    torch.set_num_threads(4)
    pipe = app.CellCountingPipeline(str(app.COMPACT_WEIGHTS_PATH))
    settings = {"Balanced": BASE, "Dense": replace(BASE, **app.PRESETS[DENSE][1])}
    for ratio, distance in product((.25, .4, .55), (3, 5, 7)):
        if (ratio, distance) != (.4, 5):
            settings[f"r{ratio}_d{distance}"] = replace(BASE, peak_ratio=ratio, min_dist=distance)
    calibration = json.loads((Path("cell_seg/outputs") / "local_unet_calibration.json").read_text())
    assert calibration["unet_foreground_96"] == asdict(BASE)
    digest = hashlib.sha256(app.COMPACT_WEIGHTS_PATH.read_bytes()).hexdigest()
    checkpoint = torch.load(app.COMPACT_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    splits = split_ids(str(ROOT))
    prefixes = ("ec486143ecfec847", "a31deaf0ac279d5f", "4193474b2f1c72f7")
    provenance = {prefix: [(key, sid) for key, ids in splits.items() for sid in ids
                           if sid.startswith(prefix)] for prefix in prefixes}
    assert [hits[0][0] for hits in provenance.values()] == ["test", "train", "train"]
    metadata = dict(sha256=digest, model_input=checkpoint["input_size"],
                    state_entries=len(checkpoint["model"]), device=str(pipe.device),
                    split_seed=SPLIT_SEED, variant_training_seed=42,
                    split_sizes={k: len(v) for k, v in splits.items()},
                    validation_ids=splits["val"], sample_provenance=provenance,
                    settings={k: asdict(v) for k, v in settings.items()})
    demo_rows = live(settings, pipe, metadata, ["Balanced", "Dense"])
    rows = []
    for sid in splits["val"]:
        sample = ROOT / sid
        gt = read_instances(sample)
        gray, _, mask = stages(pipe, decode(sample / "images" / f"{sid}.png"), BASE)
        for name, p in settings.items():
            dist, labels = split(pipe, gray, mask, p)
            _, _, marker_labels = markers(pipe, mask, dist, p)
            rows.append(dict(setting=name, image=sid, **scores(gt, labels),
                             markers=int(marker_labels.max())))
    summary = summarize(rows, settings)
    ranked = sorted(summary, key=lambda row: (-row["f1"], row["absolute_error"],
                                               row["setting"] != "Balanced", row["setting"]))
    baseline = next(row for row in ranked if row["setting"] == "Balanced")
    best = ranked[0]["setting"] if ranked[0]["f1"] > baseline["f1"] else "Balanced"
    metadata["selected"] = best
    if best not in ("Balanced", "Dense"):
        demo_rows += live(settings, pipe, metadata, [best])
    write_csv("validation_per_image.csv", rows)
    write_csv("validation_summary.csv", ranked)
    write_csv("demonstrations.csv", demo_rows)
    assert digest == hashlib.sha256(app.COMPACT_WEIGHTS_PATH.read_bytes()).hexdigest()
    (OUT / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Selected:", best)


if __name__ == "__main__":
    main()
