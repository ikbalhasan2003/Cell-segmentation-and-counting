"""Default parameters, paths and shared @dataclass types."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TypedDict
from uuid import uuid4

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = ROOT_DIR / "weights" / "unet_cells.pth"
COMPACT_WEIGHTS_PATH = ROOT_DIR / "weights" / "unet_foreground_96.pth"
SAMPLES_DIR = ROOT_DIR / "samples"
OUTPUTS_DIR = ROOT_DIR / "outputs"
AREA_UNIT = "processed px²"


@dataclass
class Params:
    """All slider values from the UI."""
    clip: float = 2.0          # CLAHE clip limit
    blur_k: int = 3            # Gaussian blur kernel
    thresh: float = 0.5        # probability threshold tau
    kernel: int = 3            # morphology kernel size (tuned on val split; mockup had 5)
    peak_ratio: float = 0.4    # distance-map peak ratio r
    min_dist: int = 10         # min peak distance (px)
    min_area: int = 20         # min cell area px^2 (tuned on val split; mockup had 50)


def compact_params() -> Params:
    """Balanced settings selected on the Compact U-Net validation split."""
    return Params(clip=2.0, blur_k=3, thresh=0.5, kernel=1,
                  peak_ratio=0.4, min_dist=5, min_area=10)


@dataclass
class CellInfo:
    id: int
    area: int
    centroid: Tuple[float, float]
    bbox: Tuple[int, int, int, int]


@dataclass
class PipelineResult:
    images: Dict[str, np.ndarray] = field(default_factory=dict)  # RGB uint8 views for the UI
    cells: List[CellInfo] = field(default_factory=list)
    count: int = 0
    prob: Optional[np.ndarray] = None    # raw H x W probability map, float32 [0, 1]
    mask: Optional[np.ndarray] = None    # raw binary mask, uint8 {0, 255}
    labels: Optional[np.ndarray] = None  # renumbered label image, int32, ids match cells
    warnings: List[str] = field(default_factory=list)  # non-fatal notes for the UI (e.g. downscaled)


@dataclass(frozen=True)
class ImageSelection:
    source: str = "upload"
    name: str | None = None
    original_bytes: bytes | None = None
    pixels: np.ndarray | None = None
    error: str | None = None
    revision: str = field(default_factory=lambda: uuid4().hex)
    history_run_id: str | None = None


class AreaSummary(TypedDict):
    """Area statistics in processed px². Range contains the minimum and maximum."""

    count: int
    mean_area: float
    median_area: float
    std_area: float
    area_range: tuple[int, int] | None
    min_area: int | None
    max_area: int | None
    sum_area: int


@dataclass(frozen=True)
class FinalizedResult:
    """The confirmed run shared by Output and downstream exports."""

    run_id: str
    confirmed_at: datetime
    selection: ImageSelection
    params: Params
    result: PipelineResult
    summary: AreaSummary
    csv_path: Path
    zip_path: Path
    pdf_path: Path


def format_confirmation_time(confirmed_at: datetime) -> str:
    return f"{confirmed_at:%Y-%m-%d %H:%M:%S %Z}"
