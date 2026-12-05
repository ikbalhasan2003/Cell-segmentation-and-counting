"""Local index of completed runs and their original-image artifacts."""
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps

from config import FinalizedResult


class HistoryStore:
    def __init__(self, outputs_dir: Path):
        self.root = outputs_dir.resolve()

    @contextmanager
    def _connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.root / "history.sqlite3")
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS runs (
                        serial INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL UNIQUE,
                        confirmed_at TEXT NOT NULL,
                        source_kind TEXT NOT NULL,
                        source_name TEXT NOT NULL,
                        source_run_id TEXT,
                        params_json TEXT NOT NULL,
                        summary_json TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        thumbnail_path TEXT NOT NULL,
                        display_path TEXT NOT NULL,
                        zip_path TEXT NOT NULL,
                        pdf_path TEXT NOT NULL
                    )
                """)
                yield connection
        finally:
            connection.close()

    def list_runs(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM runs ORDER BY confirmed_at DESC, serial DESC"
            ).fetchall()

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            return connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()

    def available_file(self, record: sqlite3.Row, field: str) -> Path | None:
        try:
            run_dir = self.root / "runs" / record["run_id"]
            path = (self.root / record[field]).resolve()
            if run_dir.parent == self.root / "runs" and path.parent == run_dir and path.is_file():
                return path
        except (OSError, ValueError):
            pass
        return None

    def save(self, run: FinalizedResult) -> None:
        """Publish the row only after all confirmed-run files are available."""
        original = run.selection.original_bytes
        if not original or not run.selection.name:
            raise ValueError("The confirmed run has no original image.")
        run_dir = run.zip_path.parent
        thumbnail_path = run_dir / "thumbnail.png"
        with Image.open(BytesIO(original)) as image:
            extensions = {"PNG": ".png", "JPEG": ".jpg", "TIFF": ".tiff",
                          "BMP": ".bmp", "GIF": ".gif", "WEBP": ".webp"}
            source_path = run_dir / ("source" + extensions.get(image.format, ".img"))
            display_path = run_dir / "original.png"
            if image.format in {"PNG", "JPEG"} and image.getexif().get(274, 1) == 1:
                display_path = source_path
            if not source_path.is_file():
                _write_atomic(source_path, original)
            needs_display = display_path != source_path and not display_path.is_file()
            if needs_display or not thumbnail_path.is_file():
                oriented = ImageOps.exif_transpose(image)
                if needs_display:
                    _write_atomic(display_path, oriented)
                if not thumbnail_path.is_file():
                    oriented.thumbnail((160, 112))
                    _write_atomic(thumbnail_path, oriented)

        paths = (source_path, thumbnail_path, display_path, run.zip_path, run.pdf_path)
        if not all(path.is_file() for path in (*paths, run.csv_path)):
            raise FileNotFoundError("Some confirmed-run files are missing.")
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO runs (
                    run_id, confirmed_at, source_kind, source_name, source_run_id,
                    params_json, summary_json, source_path, thumbnail_path, display_path,
                    zip_path, pdf_path
                )
                SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (SELECT 1 FROM runs WHERE run_id = ?)
            """, (
                run.run_id, run.confirmed_at.isoformat(), run.selection.source,
                run.selection.name, run.selection.history_run_id, json.dumps(asdict(run.params)),
                json.dumps(run.summary), *(path.relative_to(self.root).as_posix() for path in paths),
                run.run_id,
            ))


def _write_atomic(path: Path, data: bytes | Image.Image) -> None:
    # Close the temporary file before replacing the destination on Windows.
    staging = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            staging = Path(file.name)
            if isinstance(data, bytes):
                file.write(data)
            else:
                data.convert("RGBA" if data.has_transparency_data else "RGB").save(file, format="PNG")
        staging.replace(path)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
