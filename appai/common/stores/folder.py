"""What the databases that run inside our own process share (Zvec, LanceDB, SQLite).

What: they keep their data in a folder instead of behind a server, their packages are optional, and they filter on
labels.
Why: the filters of a VectorStore work on any field, and on a value inside a list, which each of these databases
writes differently. So every chunk is stored with a list of plain labels, such as lang="np" and ch_id="10S04", and a
filter only asks for labels. The rule is then the same in all of them.
Side effects: none.
"""

import importlib
import json
import os
from collections.abc import Callable
from types import ModuleType
from typing import Any

from .base import Hit

STORES_DIR = os.path.join(".data", "vector-stores")  # a folder per database. Docker owns data/ on some machines
REQUIREMENTS = "requirements-vector-stores.txt"
NOT_FILTERED = "text"  # the long field: a label would store it twice
FIRST_LIMIT = 100  # chunks asked for at first when results are grouped by item


def load_package(name: str) -> ModuleType:
    """Imports a database's package when the database is opened, so nobody else needs to install it.

    Raises:
        ValueError: it is not installed.
    """
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ValueError(f"{name} can't be imported ({error}); run: pip install -r {REQUIREMENTS}") from error


def default_folder(name: str) -> str:
    """Where the database called name keeps its data when a command gets no --url."""
    return os.path.join(STORES_DIR, name)


def check_folder(url: str) -> str:
    """Returns the folder. Raises ValueError for a server address, which would become a folder with a strange name."""
    if not url or "://" in url:
        raise ValueError(f"this database needs a folder, not {url!r}")
    return url


def label(field: str, value: Any) -> str:
    """One label, such as lang="np" or chunk_no=1."""
    return f"{field}={json.dumps(value, ensure_ascii=False)}"


def chunk_labels(chunk: dict) -> list[str]:
    """The labels of a chunk: one per plain value, and one per value of a list."""
    return sorted({label(field, value) for field, values in chunk.items() if field != NOT_FILTERED
                   for value in (values if isinstance(values, list) else [values])
                   if isinstance(value, (str, int, float))})


def filter_labels(filters: dict[str, Any] | None) -> list[str]:
    """The labels a chunk must have to match the filters. Raises ValueError for a field without labels."""
    if NOT_FILTERED in (filters or {}):
        raise ValueError(f"{NOT_FILTERED} can't be used as a filter")
    return [label(field, value) for field, value in (filters or {}).items()]


def group_by_item(closest: Callable[[int, str | None], list[tuple[str, Hit]]], items: int,
                  chunks_per_item: int) -> list[tuple[str, list[Hit]]]:
    """Groups the closest chunks by item, for a database that can't do it exactly.

    More chunks are asked for until enough items are found. Then the items that miss chunks are searched on their own.

    Args:
        closest: called with a limit and an item_id (None: any item); returns (item_id, hit) of the closest chunks
            that match the search's filters and minimum score, best first.
        items: most groups.
        chunks_per_item: most chunks in a group.
    """
    limit = max(FIRST_LIMIT, items * chunks_per_item)
    while True:
        hits = closest(limit, None)
        groups: dict[str, list[Hit]] = {}
        for item_id, hit in hits:
            groups.setdefault(item_id, []).append(hit)
        complete = len(hits) < limit  # no other chunk matches
        if complete or len(groups) >= items:
            break
        limit *= 4
    best = [(item_id, group[:chunks_per_item]) for item_id, group in list(groups.items())[:items]]
    if complete:
        return best
    return [(item_id, group if len(group) == chunks_per_item else
             [hit for _, hit in closest(chunks_per_item, item_id)]) for item_id, group in best]
