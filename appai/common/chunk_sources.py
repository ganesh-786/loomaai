"""Load extracted text (PDF pages, video captions, other resources) and group it into items ready for chunking.

What: reads JSON-lines files from the extraction steps, decides each row's kind (PDF, video or resource), checks it
and groups rows into items. A row that can't be trusted is rejected with a reason; nothing is guessed.
Why: each kind needs its own chunking, so the kind must be certain before the pipeline routes it.
How: imported by appai/cli/chunk.py; no command of its own.
Inputs: pages.jsonl from appai/cli/ingest_pdfs.py (schema looma.pdf_page/1), and dataset.jsonl from
    appai/cli/manifest_to_dataset.py: one row per text and language. A video has video_id (its schema field is
    optional); a Wikipedia article, lesson, worksheet, quiz or game has item_id and resource_type.
Outputs: SourceItem objects and a list of rejected rows.
Side effects: reads local files only.
"""

import json
from dataclasses import dataclass

from .page_metadata import SCHEMA as PDF_SCHEMA

PDF, VIDEO, RESOURCE = "pdf", "video", "resource"
KINDS = (PDF, VIDEO, RESOURCE)
VIDEO_SCHEMA = "looma.video_caption/1"
PDF_KEYS = {"source", "looma", "text"}
VIDEO_KEYS = {"video_id", "source_file", "text"}
RESOURCE_KEYS = {"item_id", "resource_type", "source_file", "text"}


class RowError(Exception):
    """A row can't be used; args are (reason, detail)."""


@dataclass(frozen=True)
class SourceItem:
    """One PDF item (its pages, in page order), or one video or resource (a single row)."""

    kind: str
    item_id: str
    lang: str
    rows: list[dict]


def row_kind(row) -> str:
    """Returns PDF, VIDEO or RESOURCE.

    Raises:
        RowError: the row matches no kind, or more than one.
    """
    if not isinstance(row, dict):
        raise RowError("unknown_schema", type(row).__name__)
    schema = row.get("schema")
    is_pdf = schema == PDF_SCHEMA
    # The video extraction has no schema field yet, so its own column names identify it.
    is_video = schema in (None, VIDEO_SCHEMA) and VIDEO_KEYS <= row.keys()
    is_resource = schema is None and RESOURCE_KEYS <= row.keys()
    if (is_pdf and (VIDEO_KEYS <= row.keys() or RESOURCE_KEYS <= row.keys())
            or (is_video or is_resource) and PDF_KEYS <= row.keys() or is_video and is_resource):
        raise RowError("ambiguous_kind", str(schema))
    if not (is_pdf or is_video or is_resource):
        raise RowError("unknown_schema", str(schema))
    return PDF if is_pdf else VIDEO if is_video else RESOURCE


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise RowError("invalid_row", detail)


def _pdf_key(row: dict) -> tuple[str, str]:
    source, looma = row.get("source"), row.get("looma")
    _require(isinstance(source, dict) and isinstance(looma, dict), "source and looma must be objects")
    page = source.get("pdf_page")
    _require(type(page) is int and page >= 1, f"pdf_page {page!r}")  # type(): True is an int to isinstance
    _require(isinstance(row.get("text"), str), "text must be a string")
    _require(isinstance(source.get("item_id"), str) and bool(source["item_id"]), "item_id is missing")
    _require(isinstance(looma.get("grade"), dict), "grade must be an object")
    return source["item_id"], looma.get("lang") or "unknown"


def _video_key(row: dict) -> tuple[str, str]:
    if row.get("video_id") is None:
        raise RowError("video_not_matched", str(row.get("source_file")))
    _require(isinstance(row["video_id"], str) and bool(row["video_id"]), "video_id must be a string")
    _require(isinstance(row["text"], str), "text must be a string")
    if not row["text"].strip():
        raise RowError("empty_text", row["video_id"])
    return row["video_id"], row.get("lang") or "unknown"


def _resource_key(row: dict) -> tuple[str, str]:
    for column in ("item_id", "resource_type"):
        _require(isinstance(row[column], str) and bool(row[column]), f"{column} must be a string, not empty")
    _require(isinstance(row["text"], str), "text must be a string")
    if not row["text"].strip():
        raise RowError("empty_text", row["item_id"])
    return row["item_id"], row.get("lang") or "unknown"


ROW_KEYS = {PDF: _pdf_key, VIDEO: _video_key, RESOURCE: _resource_key}  # kind -> (item id, language) of a row


def _item_problem(kind: str, rows: list[dict]) -> str | None:
    """Why a whole item can't be used, or None. A duplicate means two runs disagree, so neither is picked."""
    if kind != PDF:
        return f"duplicate_{kind}" if len(rows) > 1 else None
    pages = [row["source"]["pdf_page"] for row in rows]
    if len(set(pages)) < len(pages):
        return "duplicate_page"
    files = {(row["source"].get("file"), row["source"].get("file_sha256")) for row in rows}
    return "mixed_sources" if len(files) > 1 else None


def load_sources(paths: list[str]) -> tuple[list[SourceItem], list[dict]]:
    """Reads JSON-lines files into items.

    Args:
        paths: files from any extraction step, in any mix.

    Returns:
        (items sorted by kind, id and language; rejected entries with file, line, reason and detail).
    """
    groups: dict[tuple[str, str, str], list[dict]] = {}
    rejected: list[dict] = []
    for path in paths:
        with open(path, "rb") as handle:
            for number, raw in enumerate(handle, start=1):
                if not raw.strip():
                    continue
                try:
                    try:
                        row = json.loads(raw.decode("utf-8"))
                    except ValueError as error:  # bad JSON or bad UTF-8
                        raise RowError("bad_json", str(error)) from error
                    kind = row_kind(row)
                    key = ROW_KEYS[kind](row)
                except RowError as error:
                    rejected.append({"file": path, "line": number, "reason": error.args[0], "detail": error.args[1]})
                    continue
                groups.setdefault((kind, *key), []).append(row)

    items = []
    for (kind, item_id, lang), rows in sorted(groups.items()):
        problem = _item_problem(kind, rows)
        if problem:
            rejected.append({"file": None, "line": None, "reason": problem, "detail": f"{item_id}:{lang}"})
            continue
        if kind == PDF:
            rows = sorted(rows, key=lambda row: row["source"]["pdf_page"])
        items.append(SourceItem(kind, item_id, lang, rows))
    return items, rejected
