"""Cell numbering, area measurement, histogram."""
from typing import List

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from skimage.measure import regionprops

from config import AREA_UNIT, AreaSummary, CellInfo

CSV_COLUMNS = ["id", "area_px", "centroid_y", "centroid_x",
               "bbox_min_row", "bbox_min_col", "bbox_max_row", "bbox_max_col"]


def area_summary_items(stats: AreaSummary | None) -> tuple[tuple[str, str], ...]:
    """Use the same labels, precision, and missing values in Output and reports."""
    labels = ("Cells detected", "Mean area", "Median area", "Std. deviation",
              "Area range", "Minimum area", "Maximum area", "Total area")
    if stats is None:
        return tuple((label, "–") for label in labels)
    areas = stats["area_range"]
    values = (str(stats["count"]), f"{stats['mean_area']:.1f}", f"{stats['median_area']:.1f}",
              f"{stats['std_area']:.1f}", f"{areas[0]}–{areas[1]}" if areas else "–",
              str(stats["min_area"]) if areas else "–", str(stats["max_area"]) if areas else "–",
              str(stats["sum_area"]))
    return tuple(zip(labels, values))


class CellAnalyzer:
    def renumber(self, labels: np.ndarray, min_area: int) -> np.ndarray:
        """Drop regions < min_area, renumber 1..N in reading order (top-left first)."""
        self._validate(labels, min_area)
        regions = [r for r in regionprops(labels.astype(np.int32)) if r.area >= min_area]
        out = np.zeros(labels.shape, np.int32)
        if not regions:
            return out
        # Row bucket ~ typical cell height, so cells on one visual "line" read left to right.
        bucket = max(float(np.median([r.bbox[2] - r.bbox[0] for r in regions])), 1.0)
        regions.sort(key=lambda r: (int(r.centroid[0] // bucket), r.centroid[1]))
        lut = np.zeros(int(labels.max()) + 1, np.int32)
        for new_id, r in enumerate(regions, start=1):
            lut[r.label] = new_id
        return lut[labels]

    def run(self, labels: np.ndarray, min_area: int) -> List[CellInfo]:
        """Renumber, then measure id / area / centroid (row, col) / bbox per cell."""
        return self.measure(self.renumber(labels, min_area))

    @staticmethod
    def measure(labels: np.ndarray) -> List[CellInfo]:
        """Measure an already renumbered label map without changing its IDs."""
        return [CellInfo(id=int(r.label), area=int(r.area),
                         centroid=(float(r.centroid[0]), float(r.centroid[1])),
                         bbox=tuple(int(v) for v in r.bbox))
                for r in regionprops(labels)]

    def histogram(self, cells: List[CellInfo], summary: AreaSummary | None = None) -> Figure:
        """Cell area histogram with mean and median lines."""
        fig = Figure(figsize=(5, 3.5), dpi=100)
        self.plot_histogram(fig.add_subplot(111), cells, summary)
        if cells:
            fig.tight_layout()
        return fig

    def plot_histogram(self, ax: Axes, cells: List[CellInfo],
                       summary: AreaSummary | None = None) -> None:
        """Draw the shared histogram into an existing layout."""
        if not cells:
            ax.text(0.5, 0.5, "No cells detected", ha="center", va="center",
                    fontsize=12, transform=ax.transAxes)
            ax.set_axis_off()
            return
        areas = np.array([c.area for c in cells])
        ax.hist(areas, bins="auto", color="#1D45D8", edgecolor="white")
        stats = summary if summary is not None else self.summary(cells)
        mean, median = stats["mean_area"], stats["median_area"]
        ax.axvline(mean, color="#0F766E", linestyle="--", label=f"mean = {mean:.1f}")
        ax.axvline(median, color="#64748B", linestyle=":", label=f"median = {median:.1f}")
        ax.set_xlabel(f"Cell area ({AREA_UNIT})")
        ax.set_ylabel("Count")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)

    def summary(self, cells: List[CellInfo]) -> AreaSummary:
        """Count and area statistics, using population standard deviation."""
        if not cells:
            return {"count": 0, "mean_area": 0.0, "median_area": 0.0, "std_area": 0.0,
                    "area_range": None, "min_area": None, "max_area": None, "sum_area": 0}
        areas = np.array([c.area for c in cells], dtype=np.int64)
        minimum, maximum = int(areas.min()), int(areas.max())
        return {"count": len(cells), "mean_area": float(areas.mean()),
                "median_area": float(np.median(areas)), "std_area": float(areas.std()),
                "area_range": (minimum, maximum), "min_area": minimum, "max_area": maximum,
                "sum_area": int(areas.sum())}

    def to_dataframe(self, cells: List[CellInfo]) -> pd.DataFrame:
        """One row per cell, columns CSV_COLUMNS."""
        rows = [(c.id, c.area, round(c.centroid[0], 2), round(c.centroid[1], 2), *c.bbox)
                for c in cells]
        return pd.DataFrame(rows, columns=CSV_COLUMNS)

    @staticmethod
    def _validate(labels: np.ndarray, min_area: int) -> None:
        if not isinstance(labels, np.ndarray) or labels.ndim != 2 or labels.size == 0:
            raise ValueError(f"Labels must be a non-empty 2-D array, got "
                             f"{getattr(labels, 'shape', type(labels).__name__)}.")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"Labels must be an integer array, got {labels.dtype}.")
        if labels.min() < 0:
            raise ValueError("Labels must be non-negative (0 = background).")
        if int(min_area) != min_area or min_area < 0:
            raise ValueError(f"Min area must be an integer >= 0, got {min_area}.")
