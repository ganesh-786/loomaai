"""Shared helpers for the local unittest suite of the PDF ingest work.

What: builds small PDFs in memory with PyMuPDF and provides a fake, read-only Looma database.
Why: the tests must run offline with no Mongo, no network and no binary fixtures in the repo.
How: imported by the tests under tests/; run the suite with
    python -m unittest discover -s tests -t .
Side effects: none (everything stays in memory or in temporary directories).
"""

import copy
import json
import os
import tempfile
from typing import Any

import fitz

PAGE_WIDTH = 595  # A4 in points
PAGE_HEIGHT = 842
LINE_HEIGHT = 16


def make_pdf(pages: list[list[str]]) -> bytes:
    """Builds a PDF whose text layer holds the given lines, one list per page.

    Args:
        pages: lines for each page, top to bottom. An empty list makes a page with no text.

    Returns:
        The PDF file as bytes.
    """
    document = fitz.open()
    for lines in pages:
        page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        y = 72
        for line in lines:
            page.insert_text((72, y), line, fontsize=11)
            y += LINE_HEIGHT
    data = document.tobytes()
    document.close()
    return data


def write_file(directory: str, relative_path: str, data: bytes) -> str:
    """Writes bytes to directory/relative_path, creating folders, and returns the full path."""
    path = os.path.join(directory, relative_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def write_transcript_run(directory: str, header: dict, rows: list[Any]) -> str:
    """Writes a transcript run (report.json + pages.jsonl) and returns its folder.

    Args:
        directory: parent folder; the run folder is named after header["run"] (or "run").
        header: the report.json content.
        rows: dicts are written as JSON lines; strings are written verbatim (to test bad lines).
    """
    run_dir = os.path.join(directory, str(header.get("run", "run")))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(header, handle)
    with open(os.path.join(run_dir, "pages.jsonl"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write((row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)) + "\n")
    return run_dir


class WriteAttempted(AssertionError):
    """Raised when code under test tries to change the fake database."""


def _matches(document: dict, query: dict) -> bool:
    """Implements the small subset of Mongo query syntax that the ingest code uses."""
    for key, condition in query.items():
        value = document.get(key)
        if isinstance(condition, dict) and "$in" in condition:
            options = condition["$in"]
            if isinstance(value, list):
                if not any(item in options for item in value):
                    return False
            elif value not in options:
                return False
        elif isinstance(value, list):
            if condition not in value:
                return False
        elif value != condition:
            return False
    return True


class FakeCollection:
    """A read-only in-memory collection: find/find_one work, every write raises WriteAttempted."""

    def __init__(self, documents: list[dict]):
        self._documents = [copy.deepcopy(d) for d in documents]

    def find(self, query: dict | None = None, *args: Any, **kwargs: Any) -> list[dict]:
        return [copy.deepcopy(d) for d in self._documents if _matches(d, query or {})]

    def find_one(self, query: dict | None = None, *args: Any, **kwargs: Any) -> dict | None:
        found = self.find(query)
        return found[0] if found else None

    def __getattr__(self, name: str) -> Any:
        if name.startswith(("insert", "update", "replace", "delete", "drop", "bulk", "find_one_and")):
            raise WriteAttempted(f"write method {name} called")
        raise AttributeError(name)


class FakeDb:
    """A read-only stand-in for the `looma` database with activities, chapters and textbooks."""

    def __init__(self, activities: list[dict] = (), chapters: list[dict] = (), textbooks: list[dict] = ()):
        self.activities = FakeCollection(list(activities))
        self.chapters = FakeCollection(list(chapters))
        self.textbooks = FakeCollection(list(textbooks))

    def __getitem__(self, name: str) -> FakeCollection:
        return getattr(self, name)

    def get_collection(self, name: str) -> FakeCollection:
        return getattr(self, name)

    def command(self, name: str) -> dict:
        if name != "ping":
            raise WriteAttempted(f"command {name} called")
        return {"ok": 1}


def temp_dir(test_case) -> str:
    """Creates a temporary folder that is removed when the test finishes."""
    holder = tempfile.TemporaryDirectory()
    test_case.addCleanup(holder.cleanup)
    return holder.name
