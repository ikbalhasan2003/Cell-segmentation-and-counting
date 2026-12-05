"""Render and publish a single-page report for a confirmed segmentation."""
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill

from matplotlib.figure import Figure
from PIL import Image, ImageOps

from config import AREA_UNIT, FinalizedResult, format_confirmation_time
from core.analysis import CellAnalyzer, area_summary_items

REPORT_TITLE = "Cell Segmentation Report"
PAGE_SIZE = (8.27, 11.69)  # A4 portrait, in inches
IMAGE_BOX = (0.08, 0.498, 0.84, 0.354)  # left, bottom, width, height in page fractions
IMAGE_DPI = 180


class PdfReportError(RuntimeError):
    """The report could not be rendered or saved."""


def build_pdf_report(run: FinalizedResult) -> Figure:
    """Lay out the original image, shared measurements, and histogram on A4."""
    original = run.selection.original_bytes
    if original is None:
        raise ValueError("The confirmed run has no original image.")
    with Image.open(BytesIO(original)) as image:
        ImageOps.exif_transpose(image, in_place=True)
        width, height = image.size
        image.thumbnail((round(PAGE_SIZE[0] * IMAGE_BOX[2] * IMAGE_DPI),
                         round(PAGE_SIZE[1] * IMAGE_BOX[3] * IMAGE_DPI)))
        source = image.convert("RGB")

    fig = Figure(figsize=PAGE_SIZE, dpi=IMAGE_DPI, facecolor="white")
    fig.text(0.08, 0.952, REPORT_TITLE, fontsize=22, weight="bold", va="top")
    fig.text(0.08, 0.904, f"Segmentation confirmed {format_confirmation_time(run.confirmed_at)}",
             fontsize=10)
    fig.text(0.08, 0.865, "Original microscopy image", fontsize=12, weight="bold")
    fig.text(0.92, 0.865, f"{width} × {height} pixels", fontsize=10, ha="right")
    image_axes = fig.add_axes(IMAGE_BOX)
    image_axes.imshow(source, extent=(0, width, 0, height), aspect="equal", origin="upper")
    image_axes.set_axis_off()

    fig.text(0.08, 0.464, "Measurements", fontsize=12, weight="bold")
    fig.text(0.92, 0.464, f"Areas in {AREA_UNIT}", fontsize=10, ha="right")
    for index, (label, value) in enumerate(area_summary_items(run.summary)):
        row, column = divmod(index, 4)
        x, y = 0.08 + column * 0.218, 0.434 - row * 0.063
        fig.text(x, y, label, fontsize=10, va="top")
        fig.text(x, y - 0.020, value, fontsize=13, weight="bold", va="top")

    fig.text(0.08, 0.302, "Cell area distribution", fontsize=12, weight="bold")
    chart = fig.add_axes((0.155, 0.125, 0.745, 0.147))
    CellAnalyzer().plot_histogram(chart, run.result.cells, run.summary)
    if run.result.warnings:
        notes = "\n".join(fill(note, width=98) for note in run.result.warnings)
        fig.text(0.08, 0.068, notes, fontsize=9, va="top")
    return fig


def write_pdf_report(run: FinalizedResult) -> None:
    """Publish the PDF only after Matplotlib has finished writing it."""
    path = run.pdf_path
    try:
        figure = build_pdf_report(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            staging = Path(file.name)
        try:
            figure.savefig(staging, format="pdf", metadata={
                "Title": REPORT_TITLE, "CreationDate": run.confirmed_at,
            })
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    except Exception as exc:
        raise PdfReportError("Could not save the PDF report.") from exc
