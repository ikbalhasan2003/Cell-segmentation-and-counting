"""Run from the repository root with PYTHONPATH=cell_seg."""
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "session4_evidence"))
import run_session4 as s4
from benchmark_counts import cases, read_image
from gradio_client import Client, handle_file

prior = s4.prior
app = prior.app
prior.OUT = OUT
BASE = "FG96_balanced"
LOCK = json.loads((OUT.parent / "session4_evidence/lock.json").read_text())
SELECTED = LOCK["selected"]
PIPE = app.CellCountingPipeline
CPU = torch.device("cpu")


def pixels(path):
    with Image.open(path) as image:
        return np.array(image)


def endpoint(ui, label):
    button = next(c["id"] for c in ui.config["components"]
                  if c["type"] == "button" and c["props"].get("value") == label)
    return "/" + next(d["api_name"] for d in ui.config["dependencies"]
                      if (button, "click") in map(tuple, d["targets"]))


def inputs():
    frozen = json.loads((OUT.parent / "session4_evidence/splits.json").read_text())
    splits = s4.split_ids(str(prior.ROOT))
    assert splits == frozen["dsb"] and frozen["seed"] == prior.SPLIT_SEED == 42
    assert [len(splits[key]) for key in ("train", "val", "test")] == [536, 67, 67]
    assert len(set().union(*map(set, splits.values()))) == 670
    external = Path(frozen["external_manifest"]).parent
    original = dict((name, int(count)) for name, count in
                    (line.split("\t") for line in
                     (external / "BBBC003_v1_counts.txt").read_text().splitlines()[1:]))
    examples, manifest = [], []
    for dataset, path, count in cases(prior.ROOT, external, 67):
        assert path.is_file() and count > 0
        image = read_image(path)
        assert image.ndim == 2 and max(image.shape) <= 4096
        truth = None
        if dataset == "DSB2018":
            sample = path.parent.parent
            assert list(path.parent.glob("*.png")) == [path]
            truth = s4.checked_labels(sample, image.shape)
            assert np.unique(truth[truth > 0]).tolist() == list(range(1, count + 1))
            for mask in (sample / "masks").glob("*.png"):
                data = pixels(mask)
                assert data.shape == image.shape and data.any()
        else:
            assert original[path.name] == count
        manifest.append(dict(dataset=dataset, path=str(path), sha256=s4.digest(path),
                             reference=count, height=image.shape[0], width=image.shape[1],
                             instance_labels=truth is not None))
        examples.append((dataset, path, count, image, truth))
    assert [p.stem for d, p, *_ in examples if d == "DSB2018"] == splits["test"]
    assert [p.relative_to(external).as_posix() for d, p, *_ in examples if d == "BBBC003"] == frozen["external"]
    assert len(original) == len(set(frozen["external"])) == 15
    prior.write_csv("verified_inputs.csv", manifest)
    return examples


def model_for(spec):
    path = Path(spec["path"])
    assert s4.digest(path) == spec["sha256"]
    checkpoint = torch.load(path, map_location=CPU, weights_only=True)
    assert checkpoint["input_size"] == spec["size"]
    model = s4.CompactUNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


def benchmark_pipe(model, size):
    pipe = PIPE(device=CPU)
    pipe._prob = lambda image, gray, params: s4.predict(model, gray, size)
    return pipe


def heldout(examples, models):
    rows = []
    for name, (spec, params, model) in models.items():
        pipe = benchmark_pipe(model, spec["size"])
        pipe.run(examples[0][3], params)
        for dataset, path, count, image, truth in examples:
            start = time.perf_counter()
            result = pipe.run(image, params)
            elapsed = time.perf_counter() - start
            error = result.count - count
            metrics = {k: "" for k in prior.scores(np.zeros((1, 1)), np.zeros((1, 1)))}
            if truth is not None:
                metrics = prior.scores(truth, result.labels)
                assert metrics["predicted"] == result.count and metrics["reference"] == count
            metrics.update(reference=count, predicted=result.count, signed_error=error,
                           absolute_error=abs(error))
            rows.append(dict(dataset=dataset, setting=name, image=path.name,
                             **metrics, pipeline_s=elapsed))
    prior.write_csv("benchmark_per_image.csv", rows)
    summary = []
    for name in models:
        for dataset in ("DSB2018", "BBBC003"):
            group = [r for r in rows if (r["setting"], r["dataset"]) == (name, dataset)]
            means = {k: float(np.mean([r[k] for r in group])) if group[0][k] != "" else ""
                     for k in ("absolute_error", "precision", "recall", "f1", "merges",
                               "splits", "missed", "under_half", "pipeline_s")}
            summary.append(dict(dataset=dataset, setting=name, images=len(group),
                                exact=sum(r["signed_error"] == 0 for r in group), **means))
    prior.write_csv("benchmark_summary.csv", summary)


def live(name, spec, params, model, missing=False):
    captured = {}
    put_text = cv2.putText
    path = (OUT / "absent_checkpoint" / Path(spec["path"]).name
            if missing else Path(spec["path"]))
    if missing:
        assert not path.exists()

    def draw(image, label, *args, **kwargs):
        captured["ids"].append(int(label))
        return put_text(image, label, *args, **kwargs)

    def run(pipe, image, settings):
        captured.update(ids=[], image=image.copy(), settings=settings, device=str(pipe.device))
        start = time.perf_counter()
        with patch.object(cv2, "putText", draw):
            result = PIPE.run(pipe, image, settings)
        captured.update(result=result, seconds=time.perf_counter() - start)
        return result

    class TestPipeline(PIPE):
        def __init__(self, weights):
            super().__init__(weights, device=CPU)
            if name != BASE and not missing:
                # The production selector supports only FG96. Supply the locked
                # checkpoint via the test instance; retain all downstream stages.
                net = model_for(spec)
                self._segmenter = self
                self.predict_prob = lambda gray: s4.predict(net, gray, spec["size"])

        def run(self, image, settings):
            return run(self, image, settings)

    with patch.multiple(app, DEFAULTS=params, COMPACT_WEIGHTS_PATH=path,
                        CellCountingPipeline=TestPipeline,
                        OUTPUTS_DIR=Path(".pytest_cache/session5_exports").resolve()):
        ui = app.build_ui()
        segment = endpoint(ui, "Segment cells")
        values = [getattr(params, s[0]) for s in app.SLIDERS]
        rows = []
        try:
            url = ui.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True,
                            theme=app.THEME, css=app.CSS)[1]
            client = Client(url, verbose=False)
            reference = benchmark_pipe(model, spec["size"])
            for file, count in zip(sorted(app.SAMPLES_DIR.glob("*.png")), (11, 87, 12), strict=True):
                start = time.perf_counter()
                response = client.predict(handle_file(file), *values, api_name=segment)
                elapsed = time.perf_counter() - start
                if missing:
                    assert "status error" in response[-1] and "weights not found" in response[-1]
                    assert response[7] is None and 'class="empty"' in response[6]
                    return [], dict(url=url, status=response[-1])
                assert captured["settings"] == params
                np.testing.assert_array_equal(captured["image"], prior.decode(file))
                result = captured["result"]
                expected = reference.run(captured["image"], params)
                for key in ("prob", "mask", "labels"):
                    np.testing.assert_array_equal(getattr(result, key), getattr(expected, key))
                ids = np.unique(result.labels[result.labels > 0]).tolist()
                assert captured["ids"] == [i for i in ids for _ in range(2)]
                assert int(re.search(r'Cells detected</div><div class="v">(\d+)', response[6])[1]) == len(ids) == result.count
                with open(response[7], newline="") as stream:
                    cells = list(csv.DictReader(stream))
                assert [int(r["id"]) for r in cells] == ids
                assert len(response[8]["data"]) == len(ids)
                for cell, table in zip(cells, response[8]["data"], strict=True):
                    y, x = np.where(result.labels == int(cell["id"]))
                    assert table == [int(cell["id"]), len(y), round(y.mean(), 2), round(x.mean(), 2)]
                    assert table[1:] == [int(cell["area_px"]), float(cell["centroid_y"]), float(cell["centroid_x"])]
                folder = OUT / file.stem
                folder.mkdir(exist_ok=True)
                for (label, key), index in zip(app.LAYERS.items(), (0, 2, 3, 4, 5), strict=True):
                    np.testing.assert_array_equal(pixels(response[index]), result.images[key])
                    selected = client.predict(label, api_name="/show_layer")
                    np.testing.assert_array_equal(pixels(selected), result.images[key])
                    shutil.copyfile(selected, folder / f"{name}_{key}.png")
                shutil.copyfile(response[7], folder / f"{name}_cells.csv")
                ref_file = app.SAMPLES_DIR / "gt" / f"{file.stem}_labels.png"
                truth = pixels(ref_file)
                shutil.copyfile(ref_file, folder / "reference_labels.png")
                Image.fromarray(result.labels.astype(np.uint16)).save(folder / f"{name}_labels.png")
                metrics = prior.scores(truth, result.labels)
                assert metrics["reference"] == count
                rows.append(dict(setting=name, image=file.stem, url=url, device=captured["device"],
                                 pipeline_s=captured["seconds"], client_s=elapsed, **metrics))
            changed = client.predict("Dense, touching clumps", api_name="/apply_preset")
            assert list(changed[:6]) != values
            cleared = client.predict(api_name=endpoint(ui, "Reset"))
            assert list(cleared[:6]) == values and cleared[6] == app.DEFAULT_PRESET
            assert all(v is None for v in cleared[8:15])
            assert 'class="empty"' in cleared[15] and cleared[16] is None
            assert app.NO_IMAGE_MSG in cleared[-1]
            assert client.predict(app.DEFAULT_LAYER, api_name="/show_layer") is None
            before = captured["result"]
            empty = client.predict(None, *values, api_name=segment)
            assert "status warn" in empty[-1] and app.NO_IMAGE_MSG in empty[-1]
            assert captured["result"] is before
            return rows, dict(url=url, endpoint=segment, reset=True, empty=True, parity=True)
        finally:
            ui.close()


def dense(names):
    folder = OUT / "02_dense_touching"
    truth = pixels(folder / "reference_labels.png")
    old = pixels(OUT.parent / "session2_evidence/02_dense_touching_labels.png")
    tids, pids, inter, areas, _ = prior.overlaps(truth, old)
    cluster = tids[inter[:, list(pids).index(10)] / areas >= .5]
    assert len(cluster) == 15
    y, x = np.where((old == 10) | np.isin(truth, cluster))
    bounds = [max(0, y.min()-8), min(truth.shape[0], y.max()+9),
              max(0, x.min()-8), min(truth.shape[1], x.max()+9)]
    y0, y1, x0, x1 = map(int, bounds)
    image = prior.decode(app.SAMPLES_DIR / "02_dense_touching.png")
    counts = {}
    plt = prior.plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, title, labels in zip(axes, ("Reference", *names),
                                 (truth, *(pixels(folder / f"{n}_labels.png") for n in names))):
        ax.imshow(image, cmap="gray")
        edge = prior.find_boundaries(labels, mode="inner")
        rgba = np.zeros((*edge.shape, 4))
        rgba[edge] = (1, .3, .1, 1)
        ax.imshow(rgba)
        ax.set(xlim=(x0, x1-1), ylim=(y1-1, y0), title=title, xlabel="x (px)")
    axes[0].set_ylabel("y (px)")
    fig.savefig(folder / "region10_aligned.png", dpi=180)
    plt.close(fig)
    for name in names:
        labels = pixels(folder / f"{name}_labels.png")
        tids, pids, inter, areas, _ = prior.overlaps(truth, labels)
        frac = inter[np.isin(tids, cluster)] / areas[np.isin(tids, cluster), None]
        counts[name] = dict(majority_groups={int(p): int(n) for p, n in zip(pids, (frac >= .5).sum(0)) if n},
                            missed=int((frac.sum(1) == 0).sum()),
                            splits=int(((frac >= .2).sum(1) >= 2).sum()),
                            under_half=int((frac.sum(1) < .5).sum()))
    s4.OUT = OUT
    s4.save_json("region10.json", dict(bounds_y0_y1_x0_x1=[y0, y1, x0, x1],
                                      reference_ids=cluster.tolist(), results=counts))


def main():
    s4.OUT = OUT
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    prior.check_scores()
    models = {}
    for name in (BASE, SELECTED):
        spec = LOCK["candidates"][name]
        models[name] = spec, s4.Params(**spec["params"]), model_for(spec)
    assert models[BASE][1] == app.DEFAULTS
    examples = inputs()
    heldout(examples, models)
    rows, metadata = [], {}
    for name, model in models.items():
        runs, checks = live(name, *model)
        rows.extend(runs)
        metadata[name] = dict(**model[0], **checks)
    _, metadata["missing"] = live(BASE, *models[BASE], missing=True)
    prior.write_csv("demonstrations.csv", rows)
    s4.save_json("app_checks.json", metadata)
    dense(tuple(models))
    for spec, _, _ in models.values():
        assert s4.digest(Path(spec["path"])) == spec["sha256"]


if __name__ == "__main__":
    main()
