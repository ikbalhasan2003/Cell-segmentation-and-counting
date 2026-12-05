"""Split marked instances while preserving their foreground pixels."""
from itertools import combinations

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from core.watershed import CONNECTIVITY

SPLIT_AGREEMENT = 0.9
BOUNDARY_MARGIN = 2


class BoundaryReviewError(ValueError):
    """A mark needs to be revised before the result can be confirmed."""


def separate_pen_marks(ink: np.ndarray) -> tuple[np.ndarray, list[tuple[tuple[slice, ...], np.ndarray]]]:
    """Return open strokes and the interiors of closed loops in preview coordinates."""
    marks, _ = ndimage.label(ink, structure=CONNECTIVITY)
    lines = ink.copy()
    circles = []
    for index, box in enumerate(ndimage.find_objects(marks), start=1):
        mark = marks[box] == index
        interior = ndimage.binary_fill_holes(mark) & ~mark
        if interior.any():
            circles.append((box, interior))
            lines[box][mark] = False
    return lines, circles


def _include_bounds(a, b):
    return tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(a, b))


def _already_split(labels, band, ids, bounds, stroke_bounds, target):
    """Look for two existing instances on opposite sides of the guide."""
    nearby = labels[stroke_bounds]
    for first, second in combinations(ids, 2):
        if target is not None and target not in (first, second):
            continue
        edge = ndimage.binary_dilation((nearby == first) & band, structure=CONNECTIVITY,
                                       iterations=2)
        if not np.any(edge & band & (nearby == second)):
            continue
        area = _include_bounds(_include_bounds(bounds[first - 1], bounds[second - 1]),
                               stroke_bounds)
        local = labels[area]
        pair = (local == first) | (local == second)
        band_slice = tuple(slice(s.start - a.start, s.stop - a.start)
                           for s, a in zip(stroke_bounds, area))
        pair[band_slice] &= ~band
        sides, count = ndimage.label(pair, structure=CONNECTIVITY)
        if count != 2:
            continue
        overlap = np.array([
            [np.count_nonzero((local == cell_id) & (sides == side)) for cell_id in (first, second)]
            for side in (1, 2)
        ])
        # A nearby curved automatic boundary can deviate slightly from the pen.
        # Require a one-to-one match in both directions outside the stroke band.
        dominant = overlap.argmax(axis=1)
        if dominant[0] != dominant[1]:
            matched = overlap[np.arange(2), dominant]
            if np.all(matched >= SPLIT_AGREEMENT * overlap.sum(axis=1)) and np.all(
                    matched >= SPLIT_AGREEMENT * overlap.sum(axis=0)[dominant]):
                return True
    return False


def split_marked_instances(labels: np.ndarray, ink: np.ndarray, min_area: int) -> np.ndarray:
    """Apply each connected mark atomically in processed label coordinates."""
    if ink.shape != labels.shape:
        raise BoundaryReviewError("The pen layer does not match the preview. Clear it and redraw.")

    strokes, count = ndimage.label(ink, structure=CONNECTIVITY)
    if count == 0:
        return labels
    corrected = labels.copy()
    bounds = ndimage.find_objects(corrected)
    changed = False
    for index, box in enumerate(ndimage.find_objects(strokes), start=1):
        padded = tuple(slice(max(0, sl.start - BOUNDARY_MARGIN),
                             min(size, sl.stop + BOUNDARY_MARGIN))
                       for sl, size in zip(box, labels.shape))
        guide = strokes[padded] == index
        nearby = ndimage.binary_dilation(guide, structure=CONNECTIVITY,
                                         iterations=BOUNDARY_MARGIN)
        local_labels = corrected[padded]
        ids = np.unique(local_labels[nearby])
        ids = ids[ids > 0]
        if ids.size == 0:
            raise BoundaryReviewError(f"Mark {index} misses all cells. Draw it across a cell.")

        candidates = []
        guide_area = guide.sum()
        hit_ids, hit_areas = np.unique(local_labels[guide], return_counts=True)
        for cell_id, hit_area in zip(hit_ids, hit_areas):
            if cell_id == 0 or hit_area == guide_area:
                continue
            area = bounds[cell_id - 1]
            region = corrected[area] == cell_id
            cut = strokes[area] == index
            sides, n_sides = ndimage.label(region & ~cut, structure=CONNECTIVITY)
            if n_sides == 2:
                candidates.append((cell_id, area, region, sides))
                if len(candidates) > 1:
                    break

        if len(candidates) <= 1 and ids.size >= 2:
            target = candidates[0][0] if candidates else None
            if _already_split(corrected, nearby, ids, bounds, padded, target):
                continue
        if hit_ids[-1] == 0:
            raise BoundaryReviewError(f"Mark {index} misses all cells. Draw it across a cell.")
        if len(candidates) != 1:
            message = ("crosses more than one cell" if candidates else "does not split a cell in two")
            raise BoundaryReviewError(
                f"Mark {index} {message}. Draw one line across a single cell, past both edges.")

        _, area, region, markers = candidates[0]
        # The connected foreground on either side seeds the local watershed.
        # Watershed assigns the marked pixels back to one side or the other.
        elevation = -ndimage.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
        split = watershed(elevation, markers, mask=region, connectivity=2)
        smallest = np.bincount(split.ravel(), minlength=3)[1:].min()
        if smallest < min_area:
            raise BoundaryReviewError(
                f"Mark {index} would create a {smallest} px² fragment, below the "
                f"{min_area} px² minimum. Move the line or revise the minimum area.")
        new_id = len(bounds) + 1
        local = corrected[area]
        local[split == 2] = new_id
        bounds.append(area)
        changed = True
    return corrected if changed else labels
