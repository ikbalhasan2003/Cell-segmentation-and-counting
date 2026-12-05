import dataclasses

import numpy as np
import pytest
import torch

import core.pipeline as cp
from config import Params
from core.boundary_correction import BoundaryReviewError
from tests.conftest import N_CELLS

KEYS = {"original", "preprocessed", "prob", "mask", "distance", "overlay"}
PARAMS = Params(kernel=3, min_dist=5, min_area=30)


@pytest.fixture
def pipeline(monkeypatch, prob):
    """Pipeline with a fake U-Net that returns the synthetic prob map and counts calls."""
    calls = {"n": 0}

    class FakeSegmenter:
        def __init__(self, weights, device):
            pass

        def predict_prob(self, gray):
            calls["n"] += 1
            return prob

    monkeypatch.setattr(cp, "UNetSegmenter", FakeSegmenter)
    p = cp.CellCountingPipeline("unused.pth", torch.device("cpu"))
    p.calls = calls
    return p


def test_count_and_keys(pipeline, rgb_image):
    res = pipeline.run(rgb_image, PARAMS)
    assert res.count == N_CELLS == len(res.cells) == res.labels.max()
    assert set(res.images) == KEYS
    assert res.prob.dtype == np.float32 and set(np.unique(res.mask)) <= {0, 255}


def test_cache_hit_on_threshold_change(pipeline, rgb_image):
    pipeline.run(rgb_image, PARAMS)
    pipeline.run(rgb_image, dataclasses.replace(PARAMS, thresh=0.6, kernel=5))
    assert pipeline.calls["n"] == 1
    pipeline.run(rgb_image, dataclasses.replace(PARAMS, clip=3.0))
    assert pipeline.calls["n"] == 2


def test_boundary_mark_finalizes_only_the_merged_pair(pipeline, rgb_image):
    merged = pipeline.run(rgb_image, dataclasses.replace(PARAMS, min_dist=40))
    mark = np.zeros(merged.labels.shape, bool)
    mark[80:111, 100:103] = True
    result = pipeline.apply_boundary_marks(merged, mark, PARAMS.min_area)
    assert merged.count == N_CELLS - 1
    assert result.count == N_CELLS
    target = merged.labels[95, 90]
    assert target == merged.labels[95, 112]
    child_ids = np.unique(result.labels[merged.labels == target])
    assert len(child_ids) == 2
    assert result.labels[95, 90] != result.labels[95, 112]
    for cell in merged.cells:
        if cell.id != target:
            original = merged.labels == cell.id
            new_id = result.labels[original][0]
            np.testing.assert_array_equal(result.labels == new_id, original)
    np.testing.assert_array_equal(result.labels > 0, merged.labels > 0)
    assert not np.array_equal(result.images["overlay"], merged.images["overlay"])
    rows = pipeline.analyzer.to_dataframe(result.cells)
    np.testing.assert_array_equal(rows.id, np.arange(1, N_CELLS + 1))
    np.testing.assert_array_equal(rows.area_px, np.bincount(result.labels.ravel())[1:])


@pytest.mark.parametrize("stroke, min_area, message", [
    ((slice(93, 98), slice(100, 103)), 30, "does not split"),
    ((slice(50, 72), slice(65, 68)), 30, "misses all cells"),
    ((slice(78, 113), slice(113, 116)), 400, "below the 400 px² minimum"),
])
def test_invalid_boundary_mark_leaves_draft_intact(pipeline, rgb_image, stroke, min_area, message):
    merged = pipeline.run(rgb_image, dataclasses.replace(PARAMS, min_dist=40))
    baseline = merged.labels.copy()
    mark = np.zeros_like(merged.labels, dtype=bool)
    mark[stroke] = True
    with pytest.raises(BoundaryReviewError, match=message):
        pipeline.apply_boundary_marks(merged, mark, min_area)
    np.testing.assert_array_equal(merged.labels, baseline)


def test_empty_mark_and_already_split_boundary_reuse_result(pipeline, rgb_image):
    correct = pipeline.run(rgb_image, PARAMS)
    mark = np.zeros_like(correct.labels, dtype=bool)
    assert pipeline.apply_boundary_marks(correct, mark, PARAMS.min_area) is correct
    mark[80:111, 100:103] = True
    assert pipeline.apply_boundary_marks(correct, mark, PARAMS.min_area) is correct


def test_invalid_second_mark_does_not_apply_first_cut(pipeline, rgb_image):
    merged = pipeline.run(rgb_image, dataclasses.replace(PARAMS, min_dist=40))
    baseline = merged.labels.copy()
    mark = np.zeros_like(merged.labels, dtype=bool)
    mark[80:111, 100:103] = True
    mark[119:123, 130] = True
    with pytest.raises(BoundaryReviewError, match="Mark 2 misses all cells"):
        pipeline.apply_boundary_marks(merged, mark, PARAMS.min_area)
    np.testing.assert_array_equal(merged.labels, baseline)


@pytest.mark.parametrize("with_edge_circle", [False, True])
def test_circle_reruns_inference_and_adds_only_enclosed_cells(pipeline, monkeypatch, with_edge_circle):
    image = np.full((96, 120, 3), 220, dtype=np.uint8)
    y, x = np.ogrid[:96, :120]
    target = (y - 40) ** 2 + (x - 40) ** 2 <= 25
    neighbor = (y - 40) ** 2 + (x - 61) ** 2 <= 25
    counted = (y - 57) ** 2 + (x - 44) ** 2 <= 25
    image[target | neighbor] = 100
    image[counted] = 25
    calls = []

    def predict(gray):
        calls.append(int((gray == 100).sum()))
        probability = np.where(gray == 25, 0.9, 0.05).astype(np.float32)
        if gray.shape != image.shape[:2]:
            probability[gray == 100] = 0.44
        return probability

    monkeypatch.setattr(pipeline.preprocessor, "run", lambda img, **kwargs: img[..., 0])
    monkeypatch.setattr(pipeline, "_infer_prob", predict)
    params = dataclasses.replace(PARAMS, kernel=1, min_area=10)
    baseline = pipeline.run(image, params)
    radius = np.hypot(y - 40, x - 40)
    circle = (radius >= 10) & (radius <= 12)

    if with_edge_circle:
        # A clipped selection with no cell must leave the successful circle usable.
        selected = (radius < 10) | (np.hypot(y + 2, x - 20) < 8)
        corrected = pipeline.apply_pen_marks(baseline, np.zeros_like(circle), params,
                                             circle_mask=selected)
        assert "The model found no cell inside circle 1." in corrected.warnings
    else:
        corrected = pipeline.apply_pen_marks(baseline, circle, params)

    assert baseline.count == 1 and corrected.count == 2
    assert sorted(cell.area for cell in corrected.cells) == [81, 81]
    np.testing.assert_array_equal(corrected.labels > 0, target | counted)
    np.testing.assert_array_equal(corrected.mask > 0, target | counted)
    np.testing.assert_array_equal(corrected.prob[target], np.full(81, 0.44, dtype=np.float32))
    assert np.all(corrected.prob[neighbor] == baseline.prob[neighbor])
    assert pipeline.run(image, params).count == 1
    assert calls[-1] > np.count_nonzero(target)
    assert len(calls) == (3 if with_edge_circle else 2)


def test_circle_without_a_detection_returns_to_review(pipeline, rgb_image, monkeypatch):
    baseline = pipeline.run(rgb_image, PARAMS)
    monkeypatch.setattr(pipeline._segmenter, "predict_prob",
                        lambda gray: np.full(gray.shape, 0.05, dtype=np.float32))
    y, x = np.ogrid[:rgb_image.shape[0], :rgb_image.shape[1]]
    radius = np.hypot(y - 60, x - 60)
    circle = (radius >= 10) & (radius <= 12)

    with pytest.raises(BoundaryReviewError, match="found no cell inside circle 1"):
        pipeline.apply_pen_marks(baseline, circle, PARAMS)

    assert baseline.count == N_CELLS


@pytest.mark.parametrize("bad", [dict(thresh=1.0), dict(kernel=0), dict(peak_ratio=0.0),
                                 dict(min_dist=0), dict(min_area=-5), dict(clip=0.0)])
def test_invalid_params(pipeline, rgb_image, bad):
    with pytest.raises(ValueError, match=list(bad)[0]):
        pipeline.run(rgb_image, dataclasses.replace(PARAMS, **bad))


def test_empty_image_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline.run(np.zeros((0, 0, 3), np.uint8), PARAMS)


def test_missing_weights_raised_on_run(rgb_image):
    p = cp.CellCountingPipeline("does/not/exist.pth", torch.device("cpu"))
    with pytest.raises(FileNotFoundError):
        p.run(rgb_image, PARAMS)


def test_compact_checkpoint_matches_benchmark():
    from benchmark_local_unets import CompactUNet, count, predict, read_image
    from config import COMPACT_WEIGHTS_PATH, SAMPLES_DIR, compact_params
    from core.preprocess import Preprocessor

    image = read_image(SAMPLES_DIR / "01_sparse.png")
    params = compact_params()
    pipeline = cp.CellCountingPipeline(str(COMPACT_WEIGHTS_PATH), torch.device("cpu"))
    result = pipeline.run(image, params)

    checkpoint = torch.load(COMPACT_WEIGHTS_PATH,
                            map_location="cpu", weights_only=True)
    reference = CompactUNet()
    reference.load_state_dict(checkpoint["model"])
    gray = Preprocessor().run(image, params.clip, params.blur_k)
    expected = predict(reference.eval(), gray, checkpoint["input_size"])

    np.testing.assert_array_equal(result.prob, expected)
    assert result.count == count(expected, gray, params)
    for array, dtype in ((result.prob, np.float32), (result.mask, np.uint8),
                         (result.labels, np.int32)):
        assert array.shape == image.shape
        assert array.dtype == dtype
    assert set(np.unique(result.mask)) <= {0, 255}
    assert [cell.id for cell in result.cells] == np.unique(result.labels[result.labels > 0]).tolist()
    assert set(result.images) == KEYS
    cached = pipeline.run(image, dataclasses.replace(params, thresh=0.6))
    assert cached.prob is result.prob
    print(f"Compact sample: {image.shape}, {result.count} cells, max probability difference "
          f"{np.max(np.abs(result.prob - expected))}")


def test_missing_compact_checkpoint_has_copy_instructions(tmp_path, rgb_image):
    from config import COMPACT_WEIGHTS_PATH, compact_params

    missing = tmp_path / COMPACT_WEIGHTS_PATH.name
    pipeline = cp.CellCountingPipeline(str(missing), torch.device("cpu"))
    with pytest.raises(FileNotFoundError, match=r"Copy cell_seg/outputs/unet_foreground_96.pth") as error:
        pipeline.run(rgb_image, compact_params())
    assert str(missing) in str(error.value)


def test_compact_checkpoint_rejects_wrong_input_size(tmp_path, rgb_image):
    from config import COMPACT_WEIGHTS_PATH, compact_params

    wrong = tmp_path / COMPACT_WEIGHTS_PATH.name
    torch.save({"model": {}, "input_size": 128}, wrong)
    pipeline = cp.CellCountingPipeline(str(wrong), torch.device("cpu"))
    with pytest.raises(ValueError, match="requires input_size=96"):
        pipeline.run(rgb_image, compact_params())
