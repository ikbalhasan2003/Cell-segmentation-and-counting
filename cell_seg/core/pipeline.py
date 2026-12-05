"""Orchestrator: runs all stages in order, returns every intermediate result."""
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy import ndimage

from config import AREA_UNIT, COMPACT_WEIGHTS_PATH, WEIGHTS_PATH, Params, PipelineResult
from core.analysis import CellAnalyzer
from core.boundary_correction import BoundaryReviewError, separate_pen_marks, split_marked_instances
from core.compact_unet import CompactUNetSegmenter
from core.postprocess import MaskRefiner
from core.preprocess import MIN_SIDE, Preprocessor
from core.unet_model import UNetSegmenter
from core.watershed import CONNECTIVITY, WatershedSplitter
from utils.device import get_device
from utils.logger import get_logger, stage_timer
from utils.visualize import distance_map_view, mask_view, overlay_contours, prob_heatmap, to_rgb_uint8

MAX_SIDE = 4096  # larger images are downscaled (memory / UI response time)
CIRCLE_RETRY_THRESHOLD = 0.35

_logger = get_logger(__name__)


class CellCountingPipeline:
    def __init__(self, weights: str = str(WEIGHTS_PATH),
                 device: Optional[torch.device] = None) -> None:
        """Create stage objects; the U-Net is loaded lazily on the first run."""
        self.weights = str(weights)
        self.device = device if device is not None else get_device()
        self.preprocessor = Preprocessor()
        self.refiner = MaskRefiner()
        self.splitter = WatershedSplitter()
        self.analyzer = CellAnalyzer()
        self._segmenter: Optional[UNetSegmenter | CompactUNetSegmenter] = None
        self._cache_key: Optional[Tuple] = None
        self._cache_prob: Optional[np.ndarray] = None

    def run(self, img: np.ndarray, params: Params) -> PipelineResult:
        """Preprocess -> U-Net (cached) -> refine -> watershed -> analyse -> RGB views."""
        self._validate_params(params)
        img, warnings = self._limit_size(img)
        with stage_timer(_logger, "preprocess"):
            gray = self.preprocessor.run(img, clip=params.clip, blur_k=params.blur_k)
            original = to_rgb_uint8(img)
        prob = self._prob(img, gray, params)
        with stage_timer(_logger, "refine"):
            mask = self.refiner.run(prob, params.thresh, params.kernel, params.min_area)
        with stage_timer(_logger, "watershed"):
            dist, raw_labels = self.splitter.run(gray, mask, params.peak_ratio, params.min_dist)
        with stage_timer(_logger, "analysis"):
            labels = self.analyzer.renumber(raw_labels, params.min_area)
            cells = self.analyzer.measure(labels)
        with stage_timer(_logger, "visualize"):
            images = {"original": original, "preprocessed": gray, "prob": prob_heatmap(prob),
                      "mask": mask_view(mask), "distance": distance_map_view(dist, labels),
                      "overlay": overlay_contours(original, labels, cells)}
        _logger.info("Detected %d cells", len(cells))
        return PipelineResult(images=images, cells=cells, count=len(cells),
                              prob=prob, mask=mask, labels=labels, warnings=warnings)

    def apply_boundary_marks(self, result: PipelineResult, ink: np.ndarray,
                             min_area: int) -> PipelineResult:
        """Finalize pen corrections from an automatic result in processed pixels."""
        corrected = split_marked_instances(result.labels, ink, min_area)
        if corrected is result.labels:
            return result
        return self._finalize_marks(result, corrected, min_area)

    def apply_pen_marks(self, result: PipelineResult, ink: np.ndarray,
                        params: Params, *, circle_mask: np.ndarray | None = None) -> PipelineResult:
        """Apply split strokes and rerun inference in filled circle selections."""
        shape = result.labels.shape
        if ink.shape != shape or (circle_mask is not None and circle_mask.shape != shape):
            raise BoundaryReviewError("The pen layer does not match the preview. Clear it and redraw.")
        if circle_mask is None:
            lines, circles = separate_pen_marks(ink)
        else:
            lines = ink
            regions, _ = ndimage.label(circle_mask, structure=CONNECTIVITY)
            circles = [(box, regions[box] == index)
                       for index, box in enumerate(ndimage.find_objects(regions), start=1)]
        if not circles:
            return self.apply_boundary_marks(result, lines, params.min_area)

        corrected = split_marked_instances(result.labels, lines, params.min_area).copy()
        prob = result.prob.copy()
        mask = result.mask.copy()
        next_id = int(corrected.max())
        used_lower_threshold = False
        missed = []
        for index, (box, interior) in enumerate(circles, start=1):
            margin = max(MIN_SIDE // 2, max(s.stop - s.start for s in box) // 2)
            crop = tuple(slice(max(0, s.start - margin), min(size, s.stop + margin))
                         for s, size in zip(box, corrected.shape))
            inner_box = tuple(slice(s.start - c.start, s.stop - c.start) for s, c in zip(box, crop))
            local = corrected[crop]
            selected = np.zeros(local.shape, dtype=bool)
            selected[inner_box] = interior
            pixels = result.images["original"][crop]
            height, width = local.shape
            padded = np.pad(pixels, ((0, max(0, MIN_SIDE - height)),
                                     (0, max(0, MIN_SIDE - width)), (0, 0)), mode="edge")
            gray = self.preprocessor.run(padded, clip=params.clip, blur_k=params.blur_k)
            local_prob = self._infer_prob(gray)[:height, :width]
            gray = gray[:height, :width]
            matched = False
            for threshold in dict.fromkeys((params.thresh, min(params.thresh, CIRCLE_RETRY_THRESHOLD))):
                local_mask = self.refiner.run(local_prob, threshold, params.kernel, params.min_area)
                _, detected = self.splitter.run(gray, local_mask, params.peak_ratio, params.min_dist)
                added, existing = _circle_additions(detected, selected, local > 0, params.min_area)
                matched |= existing
                if added.any():
                    accepted = added > 0
                    local[accepted] = added[accepted] + next_id
                    next_id += int(added.max())
                    prob[crop][accepted] = local_prob[accepted]
                    mask[crop][accepted] = 255
                    used_lower_threshold |= threshold < params.thresh
                    break
            else:
                if not matched:
                    missed.append(f"The model found no cell inside circle {index}.")

        if len(missed) == len(circles) and np.array_equal(corrected, result.labels):
            raise BoundaryReviewError(
                " ".join([*missed, "Draw around the entire cell or undo the circle to confirm."]))
        warnings = [*result.warnings, *missed]
        if used_lower_threshold:
            warnings.append(
                f"The marked area needed a local probability threshold of {CIRCLE_RETRY_THRESHOLD:g}.")
        if warnings:
            result = replace(result, warnings=warnings)
        if np.array_equal(corrected, result.labels):
            return result
        return self._finalize_marks(result, corrected, params.min_area, prob=prob, mask=mask)

    def _finalize_marks(self, result: PipelineResult, corrected: np.ndarray, min_area: int,
                        *, prob: np.ndarray | None = None, mask: np.ndarray | None = None) -> PipelineResult:
        labels = self.analyzer.renumber(corrected, min_area)
        cells = self.analyzer.measure(labels)
        dist = self.splitter.distance(result.mask if mask is None else mask)
        images = {**result.images, "overlay": overlay_contours(result.images["original"], labels, cells),
                  "distance": distance_map_view(dist, labels)}
        if mask is not None:
            images["mask"] = mask_view(mask)
        if prob is not None:
            images["prob"] = prob_heatmap(prob)
        return replace(result, labels=labels, cells=cells, count=len(cells), images=images,
                       mask=result.mask if mask is None else mask,
                       prob=result.prob if prob is None else prob)

    @staticmethod
    def _limit_size(img: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Downscale so the longest side is <= MAX_SIDE; areas are then in downscaled pixels."""
        if not isinstance(img, np.ndarray) or img.ndim not in (2, 3) or img.size == 0:
            return img, []  # Preprocessor raises the proper ValueError
        h, w = img.shape[:2]
        if max(h, w) <= MAX_SIDE:
            return img, []
        scale = MAX_SIDE / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        msg = (f"Image {w}x{h} downscaled by {scale:.3f} to {size[0]}x{size[1]}. "
               f"Areas are in {AREA_UNIT}. Multiply by {1 / scale ** 2:.2f} "
               "to estimate area in original-image px².")
        _logger.warning(msg)
        return small, [msg]

    def _prob(self, img: np.ndarray, gray: np.ndarray, params: Params) -> np.ndarray:
        """U-Net prob map; reused when image, clip and blur_k are unchanged (last entry only)."""
        key = (hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest(), img.shape,
               str(img.dtype), float(params.clip), int(params.blur_k))
        if key == self._cache_key and self._cache_prob is not None:
            _logger.info("unet skipped (cache hit)")
            return self._cache_prob
        prob = self._infer_prob(gray)
        self._cache_key, self._cache_prob = key, prob
        return prob

    def _infer_prob(self, gray: np.ndarray) -> np.ndarray:
        with stage_timer(_logger, "unet"):
            if self._segmenter is None:
                segmenter = (CompactUNetSegmenter if Path(self.weights).name == COMPACT_WEIGHTS_PATH.name
                             else UNetSegmenter)
                self._segmenter = segmenter(self.weights, self.device)
            return self._segmenter.predict_prob(gray)

    @staticmethod
    def _validate_params(p: Params) -> None:
        if not isinstance(p, Params):
            raise ValueError(f"params must be a Params instance, got {type(p).__name__}.")
        checks = [
            ("thresh", 0.0 < p.thresh < 1.0, "in (0, 1)"),
            ("peak_ratio", 0.0 < p.peak_ratio < 1.0, "in (0, 1)"),
            ("clip", p.clip > 0, "> 0"),
            ("kernel", _is_int(p.kernel) and p.kernel >= 1, "an integer >= 1"),
            ("min_dist", _is_int(p.min_dist) and p.min_dist >= 1, "an integer >= 1"),
            ("min_area", _is_int(p.min_area) and p.min_area >= 0, "an integer >= 0"),
            ("blur_k", _is_int(p.blur_k) and p.blur_k >= 0, "an integer >= 0"),
        ]
        for name, ok, rule in checks:
            if not ok:
                raise ValueError(f"Params.{name} must be {rule}, got {getattr(p, name)!r}.")


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer, float)) and float(v).is_integer()


def _circle_additions(detected: np.ndarray, selected: np.ndarray, occupied: np.ndarray,
                      min_area: int) -> tuple[np.ndarray, bool]:
    """Keep candidates whose main connected area is inside the mark and still uncounted."""
    added = np.zeros_like(detected)
    matched = False
    for cell_id, box in enumerate(ndimage.find_objects(detected), start=1):
        if box is None:
            continue
        pixels = detected[box] == cell_id
        minimum = pixels.sum() // 2 + 1
        inside = pixels & selected[box]
        if inside.sum() < minimum:
            continue
        if (inside & occupied[box]).sum() >= minimum:
            matched = True
            continue
        parts, _ = ndimage.label(inside & ~occupied[box], structure=CONNECTIVITY)
        sizes = np.bincount(parts.ravel())
        sizes[0] = 0
        largest = sizes.argmax()
        if sizes[largest] >= max(minimum, min_area):
            added[box][parts == largest] = cell_id
    return added, matched
