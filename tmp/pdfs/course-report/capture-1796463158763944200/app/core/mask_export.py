"""Export finalized instance masks and prepare small gallery previews."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from PIL import Image

from config import AREA_UNIT, CellInfo, FinalizedResult

PREVIEW_SIDE = 160


def _cell_region(cell: CellInfo) -> tuple[slice, slice]:
    top, left, bottom, right = cell.bbox
    return slice(top, bottom), slice(left, right)


def mask_previews(labels: np.ndarray, cells: list[CellInfo]) -> list[tuple[Image.Image, str]]:
    previews = []
    for cell in cells:
        pixels = (labels[_cell_region(cell)] == cell.id).astype(np.uint8) * 255
        image = Image.fromarray(pixels)
        image.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.Resampling.NEAREST)
        previews.append((image, f"Cell {cell.id} · {cell.area} {AREA_UNIT}"))
    return previews


def write_mask_archive(run: FinalizedResult) -> None:
    """Atomically publish a ZIP containing the CSV and full-size binary PNGs."""
    labels = run.result.labels
    if labels is None:
        raise ValueError("Finalized labels are required for mask export.")
    run.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=run.zip_path.parent, suffix=".tmp", delete=False) as file:
        staging = Path(file.name)
    try:
        with ZipFile(staging, "w") as archive:
            archive.write(run.csv_path, "cells.csv")
            archive.writestr("masks/", b"")
            if run.result.cells:
                # Reuse one image-sized buffer and compare labels only inside each bounding box.
                mask = np.zeros(labels.shape, dtype=np.uint8)
                for cell in run.result.cells:
                    region = _cell_region(cell)
                    mask[region] = (labels[region] == cell.id).astype(np.uint8) * 255
                    name = f"masks/cell_{cell.id:04d}_area_{cell.area}px2.png"
                    with archive.open(name, "w") as entry:
                        Image.fromarray(mask).save(entry, format="PNG")
                    mask[region] = 0
        staging.replace(run.zip_path)
    finally:
        staging.unlink(missing_ok=True)
