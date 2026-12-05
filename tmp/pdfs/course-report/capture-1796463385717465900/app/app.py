"""Gradio UI entry point."""
import base64
import dataclasses
import html
import json
import sqlite3
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple
from uuid import uuid4

import gradio as gr
import numpy as np
from gradio.processing_utils import save_img_array_to_cache
from PIL import Image, ImageOps

from config import (
    AREA_UNIT, COMPACT_WEIGHTS_PATH, OUTPUTS_DIR, SAMPLES_DIR, AreaSummary,
    FinalizedResult, ImageSelection, Params, PipelineResult, compact_params,
    format_confirmation_time,
)
from core.analysis import area_summary_items
from core.boundary_correction import BoundaryReviewError
from core.history import HistoryStore
from core.mask_export import mask_previews, write_mask_archive
from core.pdf_report import PdfReportError, write_pdf_report
from core.pipeline import CellCountingPipeline
from core.preprocess import MIN_SIDE
from utils.device import device_label
from utils.logger import get_logger

TITLE = "Cell Segmentation & Counting"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
SOURCE_CHOICES = [
    ("Upload an image", "upload"),
    ("Select an image from the history", "history"),
    ("Select an image from the samples", "samples"),
]
NO_IMAGE_MSG = "Choose an image, then press Segmentation Cell."
NO_OUTPUT_MSG = "Review a segmentation in Input and press Allow to see results here."
NO_HISTORY_MSG = "No saved runs yet."
HISTORY_ERROR_MSG = "Could not read saved runs. Check the outputs folder and try again."
NO_CELLS_MSG = "No cells found. Try the “Faint / low contrast” preset or lower τ and the minimum area."
DEFAULTS = compact_params()
# Parameter groups in UI order: (group title, [(field, label, min, max, step, help)]).
# blur_k stays at its default (not in mockup).
PARAM_GROUPS = [
    ("Detection", [
        ("thresh", "Probability threshold τ", 0.05, 0.95, 0.01,
         "Pixels above τ count as cell. Lower it for faint cells."),
        ("min_area", "Minimum cell area (px²)", 0, 1000, 10,
         "Smaller objects are discarded as debris."),
    ]),
    ("Splitting touching cells", [
        ("peak_ratio", "Peak ratio r", 0.1, 0.9, 0.05,
         "Lower values split clumps into more cells."),
        ("min_dist", "Minimum peak distance (px)", 1, 50, 1,
         "Roughly the radius of the smallest cell."),
    ]),
    ("Image cleanup", [
        ("clip", "Contrast boost (CLAHE clip)", 0.5, 8.0, 0.1,
         "Raise for dim or low-contrast images."),
        ("kernel", "Smoothing kernel size", 1, 15, 2,
         "Larger values fill holes and remove specks."),
    ]),
]
SLIDERS = [s for _, group in PARAM_GROUPS for s in group]
INT_FIELDS = {"kernel", "min_dist", "min_area"}
CUSTOM = "Custom"
# Preset name -> (one-line description, overrides of DEFAULTS). Starting points, not tuned.
PRESETS: Dict[str, Tuple[str, Dict[str, float]]] = {
    "Balanced (default)": ("Tuned on the validation split. Start here.", {}),
    "Faint / low contrast": ("Stronger contrast boost and a lower threshold.",
                             {"clip": 4.0, "thresh": 0.35}),
    "Dense, touching clumps": ("Splits clumps more aggressively.",
                               {"peak_ratio": 0.3, "min_dist": 4}),
    "Sparse, large cells": ("Fewer splits; ignores small fragments.",
                            {"peak_ratio": 0.5, "min_dist": 20, "min_area": 100, "kernel": 5}),
    "Noisy / debris": ("Heavier smoothing and a larger minimum area.",
                       {"thresh": 0.55, "kernel": 5, "min_area": 80}),
}
DEFAULT_PRESET = next(iter(PRESETS))
# Layer dropdown label -> key in PipelineResult.images.
LAYERS = {
    "Segmented cells (numbered)": "overlay",
    "Processed image": "original",
    "Cell probability (U-Net)": "prob",
    "Binary mask": "mask",
    "Distance map with seeds": "distance",
}
DEFAULT_LAYER = next(iter(LAYERS))
TABLE_HEADERS = ["id", "area_px", "centroid_y", "centroid_x"]
HISTORY_HEADERS = (
    "Number", "Image", "Time & Date", "Cells detected", "Mean area", "Median area",
    "Std. deviation", "Area range", "Cell size min", "Cell size max", "Cell size sum",
    "Download ZIP", "Download PDF",
)
HISTORY_FILES = {"image": ("display_path", "full-resolution image"),
                 "zip": ("zip_path", "ZIP"), "pdf": ("pdf_path", "PDF")}
OUT_H = 300  # px; equal panel height keeps the stage grid aligned
MASKS_PER_PAGE = 24

_logger = get_logger("app")

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#EFF4FF", c100="#DBE6FE", c200="#BFD3FE", c300="#93B4FD", c400="#6090FA",
        c500="#3B6FF6", c600="#2557EB", c700="#1D45D8", c800="#1E3AAF", c900="#1E348A",
        c950="#172254"),
    secondary_hue="teal",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_md,
    spacing_size=gr.themes.sizes.spacing_md,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#F6F8FB",
    body_background_fill_dark="#0E1420",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#151C2B",
    block_border_color="#E3E8EF",
    block_border_color_dark="#263042",
    block_border_width="1px",
    block_shadow="none",
    block_label_text_weight="500",
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_600",
    button_primary_background_fill_hover_dark="*primary_700",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_background_fill_hover="#F1F4F9",
    button_secondary_border_color="#D5DCE6",
    button_secondary_border_color_dark="#33405A",
    button_border_width="1px",
    slider_color="*primary_700",
    slider_color_dark="*primary_500",
)

CSS = """
:root { --blue: #1D45D8; --teal: #0F766E; --ink: #0F172A; --muted: #5B6779; --line: #E3E8EF;
  --card: #FFFFFF; --warn: #B45309; --err: #C62828; }
.dark { --blue: #7FA6FF; --teal: #2DD4BF; --ink: #E6EAF2; --muted: #93A0B4; --line: #263042;
  --card: #151C2B; --warn: #F2A93B; --err: #F47174; }
.gradio-container { max-width: none !important; width: 100% !important;
  padding: 0 28px 24px !important; }
footer { display: none !important; }

/* Top bar: quiet, one line */
#topbar { align-items: center; gap: 12px; padding: 14px 0; margin-bottom: 12px;
  border-bottom: 1px solid var(--line); }
#topbar > div { background: transparent !important; border: 0 !important; padding: 0 !important; }
#app-header { display: flex; align-items: center; justify-content: space-between; gap: 16px;
  flex-wrap: wrap; }
#app-header .brand { display: flex; align-items: center; gap: 12px; }
#app-header .logo { width: 32px; height: 32px; flex: none; }
#app-header h1 { margin: 0; font-size: 1.12rem; font-weight: 600; color: var(--ink); }
#app-header p { margin: 1px 0 0; font-size: 0.86rem; color: var(--muted); }
.device { display: inline-flex; align-items: center; gap: 8px; font-size: 0.84rem;
  color: var(--muted); white-space: nowrap; }
.device::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--teal); }
#theme-btn { flex: none !important; width: 36px; min-width: 36px !important; height: 36px;
  padding: 0 !important; font-size: 0 !important; box-shadow: none !important;
  display: flex !important; align-items: center; justify-content: center; line-height: 0; }
#theme-btn:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
#theme-btn::before { content: ""; width: 18px; height: 18px; background: var(--muted);
  -webkit-mask: var(--icon) center / contain no-repeat; mask: var(--icon) center / contain no-repeat;
  --icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z'/%3E%3C/svg%3E"); }
.dark #theme-btn::before {
  --icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='4'/%3E%3Cpath d='M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4'/%3E%3C/svg%3E"); }

/* Side panels: one flat surface each, no cards inside cards */
.panel { background: var(--card) !important; border: 1px solid var(--line) !important;
  border-radius: 10px !important; padding: 16px !important; gap: 12px !important; }
.panel .block:not(#inp), .panel .form { border: 0 !important; box-shadow: none !important;
  background: transparent !important; }
.panel .block:not(#inp) { padding-left: 0 !important; padding-right: 0 !important; }
.panel .html-container, .html-container:has(#summary) { padding: 0 !important; }
.section-title { margin: 0; font-size: 0.95rem; font-weight: 600; color: var(--ink); }
.group-title { margin: 6px 0 -4px; padding-top: 14px; border-top: 1px solid var(--line);
  font-size: 0.86rem; font-weight: 600; color: var(--ink); }
.hint { margin: -8px 0 0; color: var(--muted); font-size: 0.84rem; line-height: 1.45; }
#run-btn { min-height: 42px; font-weight: 600; }
#draft-preview .image-frame {
  display: flex; width: 100%; height: 400px; overflow: auto; background: var(--color-background-primary);
}
#draft-preview .pen-stage { position: relative; flex: none; margin: auto; }
#draft-preview .pen-stage img, #draft-preview canvas {
  position: absolute; inset: 0; width: 100%; height: 100%; max-width: none;
}
#draft-preview canvas { cursor: grab; }
#draft-preview canvas:active { cursor: grabbing; }
#draft-preview .drawing canvas { cursor: crosshair; touch-action: none; }
#draft-preview .preview-tools { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
#draft-preview button { padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px; }
#draft-preview button[aria-pressed="true"] { border-color: var(--blue); color: var(--blue); }
#draft-preview button:disabled { opacity: 0.45; }
#draft-preview .pen-color {
  display: inline-block; vertical-align: middle; width: 9px; height: 9px;
  border-radius: 50%; background: #ff00c8; margin-right: 4px;
}
#draft-preview .hint { margin: 8px 0 0; }

/* Confirmed measurements */
#summary { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: var(--card);
  border: 1px solid var(--line); border-radius: 10px; }
#summary .kpi { padding: 14px 18px; border-left: 1px solid var(--line); }
#summary .kpi:nth-child(4n+1) { border-left: 0; }
#summary .kpi:nth-child(n+5) { border-top: 1px solid var(--line); }
#summary .k { font-size: 0.8rem; color: var(--muted); }
#summary .v { margin-top: 4px; font-size: 1.3rem; font-weight: 500; color: var(--ink);
  font-variant-numeric: tabular-nums; }
#summary .main .v { font-size: 2.1rem; line-height: 1.05; font-weight: 600; color: var(--blue); }
#summary.empty .v { color: var(--muted); font-weight: 400; }
.area-unit { margin: 4px 2px 0; font-size: 0.8rem; color: var(--muted); }

#history-table .history-scroll { overflow: auto; margin: 8px 0; border: 1px solid var(--line);
  border-radius: 10px; background: var(--card); }
#history-table table { width: 100%; margin: 0; font-variant-numeric: tabular-nums; }
#history-table th, #history-table td { padding: 8px 9px; text-align: left;
  border: 0; border-bottom: 1px solid var(--line); }
#history-table thead th { background: var(--color-background-primary); }
#history-table tbody tr:last-child > * { border-bottom: 0; }
#history-table td { white-space: nowrap; }
#history-table td img { width: 72px; max-width: none; height: 54px; object-fit: contain; display: block; }
#history-table button { color: var(--blue); padding: 4px; }
#history-table button[data-action="image"] { padding: 2px; }
#history-table button:disabled { opacity: 0.6; }
#history-table dialog { max-width: 90vw; max-height: 90vh; min-width: min(320px, 85vw);
  margin: auto; padding: 16px; border: 1px solid var(--line); border-radius: 10px;
  background: var(--card); color: var(--ink); }
#history-table dialog::backdrop { background: rgb(0 0 0 / 65%); }
#history-table dialog header { display: flex; align-items: center; justify-content: space-between;
  gap: 12px; margin-bottom: 8px; overflow-wrap: anywhere; }
#history-table dialog form { display: flex; flex: none; gap: 8px; }
#history-table .history-image-frame { max-width: min(80vw, 1280px); max-height: 75vh; overflow: auto; }
#history-table dialog img { max-width: 100%; max-height: 75vh; object-fit: contain; margin: auto; }
#history-table dialog.actual-size img { max-width: none; max-height: none; }
#history-table dialog img[hidden] { display: none; }

/* Gallery captions occupy their own row below the mask image. */
#cell-mask-gallery .grid-container {
  grid-template-columns: repeat(auto-fill, minmax(145px, 1fr));
  grid-template-rows: none; grid-auto-rows: auto;
}
#cell-mask-gallery .thumbnail-lg {
  display: flex; flex-direction: column; align-items: stretch;
  aspect-ratio: auto;
}
#cell-mask-gallery .thumbnail-lg img { height: 110px; background: #000; border-radius: 0; }
#cell-mask-gallery .caption-label {
  position: static; max-width: none; border: 0; border-top: 1px solid var(--line);
  border-radius: 0; text-align: center; white-space: normal;
}
#cell-mask-gallery .thumbnail-lg:hover .caption-label { opacity: 1; }

/* Status: plain line; colour only for problems */
.status { display: flex; gap: 8px; align-items: flex-start; padding: 2px;
  color: var(--muted); font-size: 0.88rem; }
.status svg { width: 16px; height: 16px; flex: none; margin-top: 2px; }
.status.ok svg { color: var(--teal); }
.status.warn, .status.error { padding: 9px 12px; border-radius: 8px; color: var(--ink); }
.status.warn { background: color-mix(in srgb, var(--warn) 9%, transparent); }
.status.warn svg { color: var(--warn); }
.status.error { background: color-mix(in srgb, var(--err) 9%, transparent); }
.status.error svg { color: var(--err); }
.status ul { margin: 4px 0 0; padding-left: 18px; color: var(--muted); }

/* How it works */
.guide { max-width: 72ch; margin: 8px 0 0; padding: 0 0 0 1.4em; color: var(--ink); }
.guide li { margin-bottom: 14px; padding-left: 4px; }
.guide li::marker { color: var(--blue); font-weight: 600; }
.guide b { display: block; font-weight: 600; }
.guide p { display: block; margin: 2px 0 0 !important; color: var(--muted) !important; font-size: 0.9rem; line-height: 1.5; }
.guide em { font-style: normal; color: var(--ink); }
/* Matplotlib renders a light PNG; invert it in dark mode (hue-rotate keeps the blue bars blue). */
.dark #hist img { filter: invert(0.9) hue-rotate(180deg); }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
@media (max-width: 720px) {
  .gradio-container { padding: 0 12px 16px !important; }
  #summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  #summary .kpi:nth-child(odd) { border-left: 0; }
  #summary .kpi:nth-child(n+3) { border-top: 1px solid var(--line); }
}
"""

LOGO_SVG = (
    '<svg class="logo" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
    '<rect width="32" height="32" rx="8" fill="#1D45D8"/>'
    '<ellipse cx="13" cy="14" rx="6" ry="5.4" stroke="#fff" stroke-width="1.6"/>'
    '<ellipse cx="20.5" cy="19" rx="5.2" ry="4.6" stroke="#5EEAD4" stroke-width="1.6"/>'
    '</svg>')
# Lucide-style 24x24 stroke icons.
_ICON_PATHS = {
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "ok": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "warn": '<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3Z"/>'
            '<path d="M12 9v4M12 17h.01"/>',
    "error": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
}


def _icon(name: str) -> str:
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{_ICON_PATHS[name]}</svg>')


GUIDE_HTML = (
    '<ol class="guide">'
    '<li><b>Enhance contrast</b><p>CLAHE brightens dim regions, then a light blur removes '
    'noise. Setting: <em>contrast boost</em>.</p></li>'
    '<li><b>Find cell pixels</b><p>Compact Foreground U-Net 96 gives every pixel a probability '
    'of belonging to a cell.</p></li>'
    '<li><b>Make the mask</b><p>Pixels above the threshold become the mask; smoothing fills '
    'holes and removes specks. Settings: <em>probability threshold τ</em>, '
    '<em>smoothing kernel</em>.</p></li>'
    '<li><b>Split touching cells</b><p>Peaks of the distance map seed a watershed, giving one '
    'region per cell. Settings: <em>peak ratio r</em>, <em>minimum peak distance</em>.</p></li>'
    '<li><b>Count and measure</b><p>Regions below the minimum area are dropped; the rest are '
    'numbered in reading order and measured. Setting: <em>minimum cell area</em>.</p></li>'
    '</ol>')


THEME_KEY = "cellseg-theme"
# Gradio puts the "dark" class on <body>; we flip it and remember the choice per browser.
TOGGLE_THEME_JS = f"""() => {{
  const dark = !document.body.classList.contains('dark');
  document.body.classList.toggle('dark', dark);
  try {{ localStorage.setItem('{THEME_KEY}', dark ? 'dark' : 'light'); }} catch (e) {{}}
}}"""
RESTORE_THEME_JS = f"""() => {{
  let saved = null;
  try {{ saved = localStorage.getItem('{THEME_KEY}'); }} catch (e) {{}}
  if (saved) document.body.classList.toggle('dark', saved === 'dark');
}}"""

PEN_PREVIEW = """
<div class="image-frame">
  <div class="pen-stage">
    <img alt="Numbered segmentation preview" draggable="false">
    <canvas aria-label="Cell correction marks"></canvas>
  </div>
</div>
<div class="preview-tools">
  <button type="button" data-action="pen" aria-pressed="false">
    <span class="pen-color" aria-hidden="true"></span>Pen
  </button>
  <button type="button" data-action="split" aria-pressed="false">Split line</button>
  <button type="button" data-action="undo" disabled>Undo</button>
  <button type="button" data-action="clear" disabled>Clear strokes</button>
  <button type="button" data-action="zoom-in">Zoom in</button>
  <button type="button" data-action="zoom-out">Zoom out</button>
  <button type="button" data-action="fit">Fit</button>
</div>
<p class="hint">Use Pen to circle a missed cell, then click Allow to scan it again.
Use Split line to draw between touching cells and extend the line past both edges.
Turn off the active tool to drag the zoomed preview.</p>
"""
PEN_PREVIEW_JS = (Path(__file__).parent / "utils" / "pen_preview.js").read_text(encoding="utf-8")
HISTORY_JS = (Path(__file__).parent / "utils" / "history.js").read_text(encoding="utf-8")
HISTORY_TEMPLATE = """
${value}
<div role="status" class="history-message"></div>
<dialog aria-labelledby="history-image-title">
  <header><strong id="history-image-title"></strong>
    <form method="dialog">
      <button class="history-actual-size" type="button" aria-pressed="false" hidden>Actual size</button>
      <button type="submit">Close</button>
    </form></header>
  <div role="status" class="history-image-message"></div>
  <div class="history-image-frame"><img alt="Original microscopy image" hidden></div>
</dialog>
"""
READ_PEN_JS = """(selection, revision, draft, snapshot, ...values) => {
    const canvas = document.querySelector("#draft-preview canvas");
    const layer = canvas?.readPenMarks?.() ?? "";
    return [selection, revision, draft, layer, ...values];
}"""


@dataclasses.dataclass(frozen=True)
class SegmentationDraft:
    selection: ImageSelection
    params: Params
    result: PipelineResult
    review_id: str = dataclasses.field(default_factory=lambda: uuid4().hex)

    @property
    def image_size(self) -> tuple[int, int]:
        """Processed (width, height) shared by the overlay and label map."""
        height, width = self.result.labels.shape
        return width, height


@dataclasses.dataclass(frozen=True)
class ReviewResult:
    revision: str
    draft: SegmentationDraft | None
    approved: PipelineResult | None = None
    pen_digest: bytes = b""
    status: str | None = None


@dataclasses.dataclass(frozen=True)
class ConfirmationIdentity:
    """Keep the original ID and timestamp when the same review is confirmed again."""

    key: tuple[str, Params, bytes]  # review ID, applied settings, and processed pen mask digest
    run_id: str = dataclasses.field(default_factory=lambda: uuid4().hex)
    confirmed_at: datetime = dataclasses.field(default_factory=lambda: datetime.now(timezone.utc))


def _read_pen_masks(snapshot: str, draft: SegmentationDraft) -> tuple[np.ndarray, np.ndarray | None]:
    """Read split strokes and filled circle selections at processed resolution."""
    header = "data:image/png;base64,"

    def decode(data):
        if data is None:
            return np.zeros(draft.result.labels.shape, dtype=bool)
        if not data.startswith(header):
            raise ValueError("Wrong layer format")
        with Image.open(BytesIO(base64.b64decode(data[len(header):], validate=True)),
                        formats=["PNG"]) as layer:
            if layer.size != draft.image_size or layer.mode != "RGBA":
                raise ValueError("Wrong layer dimensions or channels")
            return np.asarray(layer.getchannel("A")) >= 128

    try:
        revision, *layers = json.loads(snapshot)
        if revision != draft.selection.revision or len(layers) not in (1, 2):
            raise ValueError("Wrong preview revision or layer count")
        lines = decode(layers[0])
        circles = decode(layers[1]) if len(layers) == 2 else None
    except (ValueError, TypeError, AttributeError, OSError, Image.DecompressionBombError) as exc:
        raise BoundaryReviewError(
            "Could not read the pen layer for this preview. Clear it and redraw.") from exc
    if len(layers) == 2 and layers[1] is not None and not circles.any():
        raise BoundaryReviewError("Draw a circle around the whole cell with Pen, or undo the mark.")
    return lines, circles


def _sample_images() -> dict[str, Path]:
    if not SAMPLES_DIR.is_dir():
        return {}
    return {p.name: p for p in sorted(SAMPLES_DIR.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXT}


def _load_image(source: str, path: Path, name: str, history_run_id=None) -> ImageSelection:
    """Read the original file and decode full-size pixels for the pipeline."""
    try:
        original_bytes = path.read_bytes()
        with Image.open(BytesIO(original_bytes)) as image:
            if min(image.size) < MIN_SIDE:
                raise ValueError(f"Image must be at least {MIN_SIDE} × {MIN_SIDE} pixels.")
            oriented = ImageOps.exif_transpose(image)
            # Match the previous Gradio RGB decoding and its exception for GIFs.
            pixels = np.array(oriented if image.format == "GIF" else oriented.convert("RGB"))
    except ValueError as exc:
        return ImageSelection(source=source, error=f"Invalid image: {exc}")
    except (OSError, SyntaxError, Image.DecompressionBombError):
        return ImageSelection(source=source, error="Could not read the image. Choose a valid image file.")
    return ImageSelection(source=source, name=name, original_bytes=original_bytes, pixels=pixels,
                          history_run_id=history_run_id)


def _out_image(label: str, height: int = OUT_H) -> gr.Image:
    return gr.Image(label=label, format="png", interactive=False, height=height,
                    buttons=["download", "fullscreen"])


def _heading(text: str, cls: str = "section-title") -> gr.HTML:
    return gr.HTML(f'<div class="{cls}">{text}</div>')


def _summary_html(stats: AreaSummary | None = None) -> str:
    cls = ' class="empty"' if stats is None else ""
    tiles = "".join(
        f'<div class="kpi{" main" if i == 0 else ""}"><div class="k">{k}</div>'
        f'<div class="v">{v}</div></div>' for i, (k, v) in enumerate(area_summary_items(stats)))
    return (f'<div id="summary"{cls} aria-live="polite">{tiles}</div>'
            f'<p class="area-unit">Areas in {AREA_UNIT}</p>')


def _download(path: Path | None = None):
    return gr.update(value=str(path) if path is not None else None, visible=path is not None)


def _status_html(text: str, kind: str = "info", notes: List[str] = ()) -> str:
    items = "".join(f"<li>{html.escape(n)}</li>" for n in notes)
    extra = f"<ul>{items}</ul>" if items else ""
    return (f'<div class="status {kind}" role="status">{_icon(kind)}'
            f'<div>{html.escape(text)}{extra}</div></div>')


def _preset_values(name: str) -> List[float]:
    overrides = PRESETS[name][1]
    return [overrides.get(field, getattr(DEFAULTS, field)) for field, *_ in SLIDERS]


def _preset_hint(name: str) -> str:
    text = PRESETS[name][0] if name in PRESETS else "Your own settings."
    return f'<p class="hint">{html.escape(text)}</p>'


def _empty(status: str) -> Tuple:
    # overlay, hist, 4 stages, summary, csv, table, layer dropdown, status
    return ((None,) * 6 + (_summary_html(), None, None, DEFAULT_LAYER, status))


def build_ui() -> gr.Blocks:
    pipeline = CellCountingPipeline(str(COMPACT_WEIGHTS_PATH))
    device_text = device_label(pipeline.device)
    sample_images = _sample_images()
    outputs_dir = OUTPUTS_DIR.resolve()
    history = HistoryStore(outputs_dir)
    empty_output_status = _status_html(NO_OUTPUT_MSG)
    initial_selection = ImageSelection()

    def segment(event: gr.EventData, selected, revision, current, snapshot, *values):
        if revision != selected.revision:
            return None
        confirm = event.target is not None and event.target.elem_id == "allow-btn"
        if selected.error:
            return ReviewResult(revision, None, status=_status_html(selected.error, "error"))
        if selected.pixels is None:
            return ReviewResult(revision, None, status=_status_html(NO_IMAGE_MSG, "warn"))
        if confirm and (current is None or current.selection is not selected):
            return ReviewResult(revision, None, status=_status_html(
                "Create a segmentation preview before pressing Allow.", "warn"))
        try:
            if current is None:
                params = compact_params()
            else:
                values_by_name = {name: (int(v) if name in INT_FIELDS else float(v))
                                  for (name, *_), v in zip(SLIDERS, values)}
                params = dataclasses.replace(DEFAULTS, **values_by_name)
            if confirm and current.params == params:
                reviewed = current
            else:
                result = pipeline.run(selected.pixels, params)
                reviewed = (dataclasses.replace(current, params=params, result=result) if confirm
                            else SegmentationDraft(selected, params, result))
        except FileNotFoundError as e:
            status = _status_html(str(e), "error")
        except ValueError as e:
            status = _status_html(f"Invalid input: {e}", "error")
        except Exception as e:  # app must never crash (architecture p.6)
            _logger.exception("Segmentation failed")
            status = _status_html(
                f"Segmentation failed ({type(e).__name__}). Details are in outputs/app.log.",
                "error")
        else:
            if not confirm:
                return ReviewResult(revision, reviewed)
            try:
                result = reviewed.result
                pen_digest = b""
                if snapshot:
                    lines, circles = _read_pen_masks(snapshot, reviewed)
                    result = pipeline.apply_pen_marks(result, lines, params, circle_mask=circles)
                    digest = sha256(lines.tobytes())
                    if circles is not None:
                        digest.update(circles.tobytes())
                    pen_digest = digest.digest()
            except BoundaryReviewError as e:
                return ReviewResult(revision, reviewed, status=_status_html(str(e), "warn"))
            except Exception:
                _logger.exception("Could not apply pen marks")
                return ReviewResult(revision, reviewed, status=_status_html(
                    "Could not apply the pen marks. Details are in outputs/app.log.", "error"))
            return ReviewResult(revision, reviewed, result, pen_digest)
        return ReviewResult(revision, None, status=status)

    def show_mask_page(start, active):
        if active is None or start is None:
            return []
        res = active.result
        return mask_previews(res.labels, res.cells[start:start + MASKS_PER_PAGE])

    def mask_output(active):
        count = active.summary["count"] if active is not None else 0
        pages = [(f"{start + 1}–{min(start + MASKS_PER_PAGE, count)}", start)
                 for start in range(0, count, MASKS_PER_PAGE)]
        return {
            out_gallery: gr.update(value=show_mask_page(0, active), visible=bool(count)),
            mask_page: gr.update(choices=pages, value=0 if pages else None, visible=len(pages) > 1),
            no_masks: gr.update(visible=active is not None and count == 0),
        }

    def allow(pending, identity, active):
        """Prepare Output and save exports from the same confirmed cells."""
        new_run = active is None or active.run_id != identity.run_id
        if new_run:
            res = pending.approved
            run_dir = outputs_dir / "runs" / identity.run_id
            active = FinalizedResult(
                run_id=identity.run_id, confirmed_at=identity.confirmed_at,
                selection=pending.draft.selection, params=pending.draft.params, result=res,
                summary=pipeline.analyzer.summary(res.cells),
                csv_path=outputs_dir / f"{identity.run_id}_cells.csv",
                zip_path=run_dir / "cells.zip", pdf_path=run_dir / "report.pdf",
            )
        res, stats = active.result, active.summary
        df = pipeline.analyzer.to_dataframe(res.cells)
        histogram = pipeline.analyzer.histogram(res.cells, stats)
        confirmed = format_confirmation_time(active.confirmed_at)
        message = f"Confirmed {active.selection.name} at {confirmed}."
        notes = [NO_CELLS_MSG, *res.warnings] if stats["count"] == 0 else res.warnings
        status = _status_html(message, "warn" if notes else "ok", notes)
        im = res.images
        rendered = (im["overlay"], histogram,
                    im["original"], im["prob"], im["mask"], im["distance"],
                    _summary_html(stats), str(active.csv_path), df[TABLE_HEADERS],
                    DEFAULT_LAYER, status)
        updates = {**dict(zip(outputs, rendered)), **mask_output(active)}
        if not active.csv_path.is_file():
            active.csv_path.parent.mkdir(parents=True, exist_ok=True)
            staging = active.csv_path.with_suffix(".tmp")
            try:
                df.to_csv(staging, index=False)
                staging.replace(active.csv_path)
            finally:
                staging.unlink(missing_ok=True)
        if not active.zip_path.is_file():
            write_mask_archive(active)
        if not active.pdf_path.is_file():
            write_pdf_report(active)
        history.save(active)
        updates.update({out_zip: _download(active.zip_path), out_pdf: _download(active.pdf_path)})
        return active, updates

    def finish_review(selected, pending, identity, active):
        # Selection, reset, and this commit share a queue. The worker cannot
        # update visible components or publish files for a superseded image.
        updates = {pending_review: None}
        if pending is None or pending.revision != selected.revision:
            return updates
        if pending.draft is None:
            return {**updates, input_status: pending.status}
        result = pending.draft.result
        status = pending.status or (
            _status_html(NO_CELLS_MSG, "warn", result.warnings) if not result.count else
            _status_html(f"Preview ready · {result.count} cells detected.", "ok", result.warnings))
        path = save_img_array_to_cache(result.images["overlay"], draft_preview.GRADIO_CACHE, "png")
        width, height = pending.draft.image_size
        image = draft_preview.serve_static_file(path)
        updates.update({
            draft: pending.draft, draft_preview: json.dumps({
                "url": image["url"], "revision": pending.revision, "width": width, "height": height,
            }),
            review_panel: gr.update(visible=True), settings_panel: gr.update(visible=True),
            allow_btn: gr.update(interactive=True), run_btn: gr.update(visible=False),
            input_status: status,
        })
        if pending.approved is not None:
            key = (pending.draft.review_id, pending.draft.params, pending.pen_digest)
            if identity is None or identity.key != key:
                identity = ConfirmationIdentity(key)
            updates[confirmation] = identity
            try:
                run, rendered = allow(pending, identity, active)
            except PdfReportError:
                _logger.exception("Could not publish PDF report")
                updates[input_status] = _status_html(
                    "Could not save the PDF report. Check that the outputs folder is writable "
                    "and has free space, then press Allow to try again. Details are in outputs/app.log.",
                    "error")
            except sqlite3.Error:
                _logger.exception("Could not index confirmed run")
                updates[input_status] = _status_html(
                    "Could not save the run to History. Press Allow to try again.", "error")
            except Exception:
                _logger.exception("Could not publish segmentation")
                updates[input_status] = _status_html(
                    "Could not save the results. Press Allow to try again.", "error")
            else:
                updates.update(rendered)
                updates[finalized] = run
                updates[output_tabs] = gr.update(selected="result")
                updates[tabs] = gr.update(selected="output")
        return updates

    def show_layer(layer, active):
        return active.result.images.get(LAYERS[layer]) if active is not None else None

    def show_history():
        try:
            records = history.list_runs()
            rows = []
            for record in records:
                serial = record["serial"]
                run_id = html.escape(record["run_id"])
                name = html.escape(record["source_name"])
                thumbnail = history.available_file(record, "thumbnail_path")
                image_available = history.available_file(record, "display_path") is not None
                image = "Image unavailable"
                if thumbnail is not None and image_available:
                    url = html.escape(history_table.serve_static_file(thumbnail)["url"])
                    image = f'<img src="{url}" alt="" loading="lazy">'
                if image_available:
                    if thumbnail is None:
                        image = "Open image"
                    image = (f'<button type="button" data-action="image" data-run="{run_id}" '
                             f'data-name="{name}" aria-label="Open image for run {serial} · {name}">'
                             f'{image}</button>')
                confirmed = format_confirmation_time(datetime.fromisoformat(record["confirmed_at"]))
                stats = [value for _, value in area_summary_items(json.loads(record["summary_json"]))]
                downloads = []
                for kind in ("zip", "pdf"):
                    field, label = HISTORY_FILES[kind]
                    if history.available_file(record, field) is None:
                        downloads.append(f"{label} unavailable")
                    else:
                        downloads.append(
                            f'<button type="button" data-action="{kind}" data-run="{run_id}" '
                            f'aria-label="Download {label} for run {serial}">Download {label}</button>')
                cells = "".join(f"<td>{value}</td>" for value in (image, confirmed, *stats, *downloads))
                rows.append(f'<tr><th scope="row">{serial}</th>{cells}</tr>')
        except (OSError, sqlite3.Error, ValueError):
            _logger.exception("Could not load History")
            return _status_html(HISTORY_ERROR_MSG, "error")
        if not rows:
            return _status_html(NO_HISTORY_MSG)
        headers = "".join(f'<th scope="col">{html.escape(label)}</th>' for label in HISTORY_HEADERS)
        return (f'<p class="area-unit">Areas in {AREA_UNIT}</p><div class="history-scroll">'
                f'<table aria-label="Completed runs"><thead><tr>{headers}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>')

    def serve_history_file(request: dict) -> dict:
        if not isinstance(request, dict):
            return {"error": "Unknown History file."}
        run_id, kind = request.get("run"), request.get("kind")
        if not isinstance(run_id, str) or not isinstance(kind, str) or kind not in HISTORY_FILES:
            return {"error": "Unknown History file."}
        field, label = HISTORY_FILES[kind]
        try:
            record = history.get_run(run_id)
            path = history.available_file(record, field) if record is not None else None
            if path is not None:
                url = history_table.serve_static_file(path)["url"]
                return {"url": url, "name": path.name}
        except (OSError, sqlite3.Error, ValueError):
            _logger.exception("Could not serve History file")
        return {"error": f"The stored {label} is unavailable."}

    def history_choices():
        try:
            return [(f'{record["serial"]} · {record["source_name"]}', record["run_id"])
                    for record in history.list_runs()]
        except (OSError, sqlite3.Error):
            _logger.exception("Could not load History choices")
            return None

    def refresh_history_picker(selected):
        if selected.source != "history":
            return gr.skip()
        choices = history_choices()
        if choices is None:
            return gr.skip()
        return gr.update(choices=choices, interactive=bool(choices), value=selected.history_run_id)

    def clear_review(selected):
        return {
            selection: selected, selection_revision: selected.revision,
            draft: None, pending_review: None, confirmation: None, draft_preview: None,
            review_panel: gr.update(visible=False),
            settings_panel: gr.update(visible=False), allow_btn: gr.update(interactive=False),
            run_btn: gr.update(visible=True), preset_dd: DEFAULT_PRESET,
            preset_hint: _preset_hint(DEFAULT_PRESET),
            **dict(zip(sliders, _preset_values(DEFAULT_PRESET))),
        }

    def change_source(source):
        choices = history_choices() if source == "history" else []
        message = NO_IMAGE_MSG
        if choices is None:
            message = HISTORY_ERROR_MSG
        elif source == "history" and not choices:
            message = NO_HISTORY_MSG
        elif source == "samples" and not sample_images:
            message = "No bundled samples available."
        return {
            **clear_review(ImageSelection(source=source)),
            inp: gr.update(value=None, visible=source == "upload"),
            sample_dd: gr.update(value=None, visible=source == "samples"),
            history_dd: gr.update(value=None, visible=source == "history",
                                  choices=choices or [], interactive=bool(choices)),
            image_preview: gr.update(value=None, visible=False),
            input_status: _status_html(message),
        }

    def select_image(current, source, path=None, name=None, *, history_run_id=None, error=None):
        if current.source != source:  # Ignore events from a source that is no longer active.
            return gr.skip()
        selected = (_load_image(source, path, name, history_run_id) if path is not None
                    else ImageSelection(source, error=error, history_run_id=history_run_id))
        if selected.error:
            status = _status_html(selected.error, "error")
        elif selected.name:
            status = _status_html(f"Loaded {selected.name}.", "ok")
        else:
            status = _status_html(NO_IMAGE_MSG)
        show_preview = source != "upload" and selected.pixels is not None
        preview = gr.update(value=selected.pixels if show_preview else None, visible=show_preview)
        upload_preview = gr.skip()
        if source == "upload":
            if selected.error:
                upload_preview = None
            elif selected.name and Path(selected.name).suffix.lower() in {".tif", ".tiff"}:
                # Browsers such as Chromium need a PNG display copy of the TIFF.
                upload_preview = selected.pixels
        return {**clear_review(selected), image_preview: preview,
                input_status: status, inp: upload_preview}

    def select_upload(file, current):
        # Keep Gradio's validated file payload so corrupt uploads reach the common loader.
        if not file or not file["path"]:
            return select_image(current, "upload")
        path = Path(file["path"])
        return select_image(current, "upload", path, file.get("orig_name") or path.name)

    def select_sample(name, current):
        return select_image(current, "samples", sample_images.get(name), name)

    def select_history(run_id, current):
        if current.source != "history" or not run_id:
            return select_image(current, "history")
        try:
            record = history.get_run(run_id)
            path = history.available_file(record, "source_path") if record is not None else None
            if path is not None:
                return select_image(current, "history", path, record["source_name"],
                                    history_run_id=run_id)
        except (OSError, sqlite3.Error):
            _logger.exception("Could not load saved source")
        return select_image(current, "history", history_run_id=run_id,
                            error="The saved source image is unavailable. Choose another image.")

    def reset():
        return {**change_source("upload"), **dict(zip(outputs, _empty(empty_output_status))),
                **mask_output(None), out_zip: _download(), out_pdf: _download(),
                source_dd: "upload", finalized: None, tabs: gr.update(selected="input"),
                output_tabs: gr.update(selected="result")}

    with gr.Blocks(title=TITLE, fill_width=True) as demo:
        with gr.Row(elem_id="topbar", equal_height=True):
            gr.HTML(
                f'<header id="app-header"><div class="brand">{LOGO_SVG}<div><h1>{TITLE}</h1>'
                "<p>Count and measure touching cells in stained microscopy images.</p></div>"
                f'</div><span class="device">{html.escape(device_text)}</span></header>')
            theme_btn = gr.Button("Toggle dark mode", elem_id="theme-btn", scale=0, min_width=36)
        selection = gr.State(initial_selection)
        selection_revision = gr.Textbox(value=initial_selection.revision, visible=False)
        pen_snapshot = gr.Textbox(visible=False)
        draft = gr.State()
        confirmation = gr.State()
        finalized = gr.State()
        pending_review = gr.State()
        with gr.Tabs(selected="input", elem_id="workflow-tabs") as tabs:
            with gr.Tab("Input", id="input") as input_tab:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=290, variant="panel"):
                        source_dd = gr.Dropdown(SOURCE_CHOICES, value="upload",
                                                label="Image source", elem_id="image-source")
                        inp = gr.Image(label="Microscopy image (PNG, JPG, TIF, BMP)", format="png",
                                       sources=["upload", "clipboard"], height=300, elem_id="inp")
                        sample_dd = gr.Dropdown(list(sample_images), value=None, label="Sample image",
                                                interactive=bool(sample_images), visible=False,
                                                elem_id="sample-image")
                        history_dd = gr.Dropdown([], value=None, label="Saved image",
                                                 interactive=False, visible=False,
                                                 elem_id="history-image")
                        image_preview = gr.Image(label="Selected image", format="png", height=300,
                                                 interactive=False, visible=False,
                                                 buttons=["fullscreen"], elem_id="selected-image")
                        input_status = gr.HTML(_status_html(NO_IMAGE_MSG))
                        with gr.Row():
                            run_btn = gr.Button("Segmentation Cell", variant="primary", scale=3,
                                                min_width=0, elem_id="run-btn")
                            allow_btn = gr.Button("Allow", variant="primary", scale=3,
                                                  min_width=0, elem_id="allow-btn", interactive=False)
                            reset_btn = gr.Button("Reset", variant="secondary", scale=1, min_width=0)
                        with gr.Column(visible=False, elem_id="review-panel") as review_panel:
                            _heading("Segmentation preview")
                            draft_preview = gr.HTML(html_template=PEN_PREVIEW,
                                                    js_on_load=PEN_PREVIEW_JS,
                                                    elem_id="draft-preview")

                    with gr.Column(scale=1, min_width=300, variant="panel",
                                   visible=False, elem_id="settings-panel") as settings_panel:
                        _heading("Settings")
                        preset_dd = gr.Dropdown(list(PRESETS) + [CUSTOM], value=DEFAULT_PRESET,
                                                label="Preset")
                        preset_hint = gr.HTML(_preset_hint(DEFAULT_PRESET))
                        sliders = []
                        for group_title, group in PARAM_GROUPS:
                            _heading(group_title, "group-title")
                            sliders += [gr.Slider(lo, hi, value=getattr(DEFAULTS, name), step=step,
                                                  label=label, info=info)
                                        for name, label, lo, hi, step, info in group]
                        run_btn_2 = gr.Button("Segment with these settings", variant="secondary")

            with gr.Tab("Output", id="output"):
                summary = gr.HTML(_summary_html())
                status = gr.HTML(empty_output_status)
                with gr.Tabs(selected="result") as output_tabs:
                    with gr.Tab("Result", id="result"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3, min_width=360):
                                layer_dd = gr.Dropdown(list(LAYERS), value=DEFAULT_LAYER,
                                                       label="Layer")
                                out_view = _out_image("Viewer", height=440)
                            with gr.Column(scale=2, min_width=320):
                                out_hist = gr.Plot(label="Cell area distribution", elem_id="hist")
                                out_csv = gr.File(label="Per-cell measurements (CSV)",
                                                  interactive=False)
                                with gr.Row():
                                    out_zip = gr.DownloadButton("Download ZIP", visible=False,
                                                                elem_id="download-zip")
                                    out_pdf = gr.DownloadButton("Download PDF", visible=False,
                                                                elem_id="download-pdf")
                    with gr.Tab("Pipeline stages", id="stages"):
                        with gr.Row():
                            out_orig = _out_image("Processed image")
                            out_prob = _out_image("Cell probability (U-Net)")
                        with gr.Row():
                            out_mask = _out_image("Binary mask")
                            out_dist = _out_image("Distance map with seeds")
                    with gr.Tab("Measurements", id="measurements"):
                        out_table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False,
                                                 max_height=560,
                                                 label=f"Per-cell measurements (area in {AREA_UNIT})")
                    with gr.Tab("Cell masks", id="cell-masks"):
                        mask_page = gr.Dropdown(label="Cells on this page", visible=False,
                                                interactive=True, elem_id="mask-page")
                        out_gallery = gr.Gallery(
                            label="Cell mask previews", show_label=False, interactive=False,
                            allow_preview=False, buttons=[], object_fit="contain", format="png",
                            visible=False, elem_id="cell-mask-gallery",
                        )
                        no_masks = gr.Markdown("No cell masks for this run.", visible=False)
                    with gr.Tab("How it works", id="guide"):
                        gr.HTML(GUIDE_HTML)

            with gr.Tab("History", id="history") as history_tab:
                history_table = gr.HTML(html_template=HISTORY_TEMPLATE, js_on_load=HISTORY_JS,
                                        server_functions=[serve_history_file], elem_id="history-table")

        outputs = [out_view, out_hist, out_orig, out_prob, out_mask, out_dist,
                   summary, out_csv, out_table, layer_dd, status]
        artifact_outputs = [out_zip, out_pdf, out_gallery, mask_page, no_masks]
        review_outputs = [draft, draft_preview, review_panel, settings_panel, allow_btn, run_btn]
        clear_outputs = [selection, selection_revision, pending_review, confirmation, *review_outputs,
                         preset_dd, preset_hint, *sliders, image_preview, input_status, inp]
        source_outputs = [*clear_outputs, sample_dd, history_dd]
        workflow = {"concurrency_id": "workflow", "concurrency_limit": 1}
        history_tab.select(show_history, outputs=history_table, show_progress="minimal", **workflow)
        input_tab.select(refresh_history_picker, inputs=selection, outputs=history_dd,
                         show_progress="hidden", **workflow)
        source_dd.input(change_source, inputs=source_dd, outputs=source_outputs,
                        trigger_mode="multiple", **workflow)
        inp.input(select_upload, inputs=[inp, selection], outputs=clear_outputs,
                  preprocess=False, trigger_mode="multiple", **workflow)
        sample_dd.input(select_sample, inputs=[sample_dd, selection], outputs=clear_outputs,
                        trigger_mode="multiple", **workflow)
        history_dd.input(select_history, inputs=[history_dd, selection], outputs=clear_outputs,
                         trigger_mode="multiple", **workflow)
        review_event = gr.on([run_btn.click, run_btn_2.click, allow_btn.click], segment,
                             inputs=[selection, selection_revision, draft, pen_snapshot, *sliders],
                             js=READ_PEN_JS,
                             outputs=pending_review, show_progress="minimal",
                             show_progress_on=input_status,
                             concurrency_id="inference", concurrency_limit=1)
        review_event.success(finish_review, inputs=[selection, pending_review, confirmation, finalized],
                             outputs=[pending_review, *review_outputs, input_status, *outputs,
                                      *artifact_outputs, confirmation, finalized, output_tabs, tabs],
                             show_progress="hidden", **workflow)
        layer_dd.input(show_layer, inputs=[layer_dd, finalized], outputs=out_view, **workflow)
        mask_page.input(show_mask_page, inputs=[mask_page, finalized], outputs=out_gallery,
                        show_progress="hidden", **workflow)
        # Set the controls in the browser so a subsequent Allow reads the new values immediately.
        preset_options = {name: [*_preset_values(name), _preset_hint(name)] for name in PRESETS}
        preset_dd.input(None, inputs=[preset_dd, *sliders], outputs=[*sliders, preset_hint],
                        js=f"(name, ...values) => ({json.dumps(preset_options)})[name] "
                           f"?? [...values, {json.dumps(_preset_hint(CUSTOM))}]")
        for slider in sliders:
            slider.input(None, outputs=[preset_dd, preset_hint],
                         js=f"() => {json.dumps([CUSTOM, _preset_hint(CUSTOM)])}")
        reset_btn.click(reset, outputs=[source_dd, *source_outputs, *outputs, *artifact_outputs,
                                       finalized, output_tabs, tabs], **workflow)
        theme_btn.click(None, js=TOGGLE_THEME_JS)
        demo.load(None, js=RESTORE_THEME_JS)
    return demo


if __name__ == "__main__":
    # server_port=None: Gradio tries 7860 first, then the next free port.
    build_ui().launch(server_name="127.0.0.1", server_port=None, inbrowser=True,
                      theme=THEME, css=CSS)
